# CMS prescribing data loader

Uses Snowpark Python sessions and DataFrame writes to load the CMS dataset into
`AGENT_OBSERVABILITY.PRESCRIBING.PRESCRIBER_DRUG` using warehouse `AGENT_WH`.

## Run (PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
# Edit .env with your Snowflake account and authentication settings.
uv run python data\load_cms_data.py
```

The warehouse, database, and schema must already exist. Your role needs warehouse
and database/schema USAGE, schema CREATE TABLE, and OWNERSHIP on the destination
if it already exists. It also needs permission to apply the prescriber identity
masking policy and sensitivity tag, which must already exist. Password
authentication, interactive browser SSO, and key-pair (JWT) authentication
are supported; do not commit credentials or keys.

For key-pair auth, generate keys, register the public key with your Snowflake
user, and set `SNOWFLAKE_PRIVATE_KEY_PATH` in `.env`:

```bash
openssl genrsa 2048 | openssl pkcs8 -topk8 -inform PEM -out rsa_key.p8 -nocrypt
openssl rsa -in rsa_key.p8 -pubout -out rsa_key.pub
```

The loader requests Wyoming providers (`Prscrbr_State_Abrvtn=WY`) from the
latest annual dataset available at the CMS endpoint (2024 as of December 2026).
It requests `size=5000`, advances `offset` by the rows received, and stops on an
empty page. HTTP rate limits and transient server/network failures are retried,
with timeouts. If reading a response body times out, the same page is retried
up to three times. One page is held in memory at a time.

All columns are loaded as uppercase-named VARCHAR columns, preserving CMS text,
identifiers, blank strings, and suppression flags; JSON null becomes SQL NULL.
The loader rejects changing fields or unexpected value types.

Each run replaces the destination with the Wyoming subset, not an append.
Data loads into a uniquely named temporary table. After verifying the staging row
count, a single `CREATE OR REPLACE TABLE ... COPY GRANTS AS SELECT ...` publishes
the result.
Empty responses and failures before publication leave the existing table intact.
Temporary tables are removed when the connection closes. Publishing materializes
the data again, so allow warehouse time and storage for the refresh.
An interrupted or failed run cannot resume and must restart from the first page.
Existing explicit grants are retained. The identity masking policy and
sensitivity tags are applied during the atomic replacement; if the identity
columns or governance objects are missing, publication fails. Other custom
policies, constraints, tags, and table metadata are not preserved, and dependent
streams may become stale. Use a dedicated raw-data destination.

## Snowflake access

The prescriber NPI, organization/last name, and first name are tagged
`SENSITIVE` and protected by the `PRESCRIBER_IDENTITY_MASK` masking policy.
The policy reveals values only when `CURRENT_ROLE()` is `ACCOUNTADMIN` or
`FIELD_AGENT_ROLE`, and returns NULL for other roles. `sql\protect_prescriber_identity.sql` contains
the one-time setup for a table that is not yet protected; it deliberately
does not replace existing governance objects.

The analyst agent and human analyst roles read the same raw
`AGENT_OBSERVABILITY.PRESCRIBING.PRESCRIBER_DRUG` table, and the masking policy
returns NULL for its prescriber NPI, organization/last name, and first name. The
policy is the only control on those columns, so changes to it change what every
role sees. Other attributes such as city and specialty stay visible and can
still make individuals identifiable in some circumstances.

After loading and protecting the table, run `sql\grant_analyst_prescribing.sql`
as `ACCOUNTADMIN`. It grants both analyst roles access to the table and drops
the earlier `PRESCRIBER_DRUG_MASKED` secure view, which duplicated the policy.
Check a role's effective masking without logging in as it:

```sql
EXECUTE USING POLICY_CONTEXT(CURRENT_ROLE => 'ANALYST_AGENT_ROLE')
AS SELECT PRSCRBR_NPI, PRSCRBR_FIRST_NAME, PRSCRBR_LAST_ORG_NAME
FROM AGENT_OBSERVABILITY.PRESCRIBING.PRESCRIBER_DRUG LIMIT 10;
```

The field insights agent (`FIELD_AGENT_ROLE`) reads the same table with
identity columns unmasked. Run `sql\grant_field_insights.sql` as `ACCOUNTADMIN`
to grant it and to allow the role in the masking policy. Snowflake does not limit
that role further; the MCP server and agent require human approval before each
query that touches identity columns (see below).

The monitoring role has access to four secure views in the MONITORING schema:
`QUERY_HISTORY_REDACTED`, `ACCESS_HISTORY_REDACTED`,
`LOGIN_HISTORY_REDACTED`, and `WAREHOUSE_METERING_HISTORY_REDACTED`. They
expose selected account-usage metadata, not query text, bind values, or error
messages. Account-wide PUBLIC privileges still apply, and history metadata may
include object names and other identifiers.

The four users authenticate with separate RSA keys. Their private keys are
unencrypted files in the local Windows-user-restricted key directory; protect
them and do not commit them. The human user's key supports client authentication;
interactive sign-in needs a separately configured authentication method.

## MCP server

`backend\src\mcp_server` exposes three tools to agents over stdio:

- `list_tables`: tables and views the agent's role can access.
- `describe_table`: columns of `SCHEMA.TABLE`, with sensitive columns flagged.
- `run_query`: a governed, read-only query.

Run one server process per agent. `AGENT_NAME` (`market-analyst-agent` or
`field-insights-agent`) fixes the identity; agents cannot choose it per call:

```powershell
$env:PYTHONPATH = "backend\src"; $env:AGENT_NAME = "market-analyst-agent"
uv run python -m mcp_server.server
```

Each call connects as the agent's own service account (`SVC_ANALYST_AGENT` or
`SVC_FIELD_AGENT`) using the key in `AGENT_PRIVATE_KEY_FILE`, or otherwise
`<user>.p8` in `AGENT_KEY_DIR` (default `~\.snowflake\agent-audit-trail`), and
`SNOWFLAKE_ACCOUNT` from `.env`. The
Snowflake `QUERY_TAG` is set to the agent name, trace ID, tool, and approver
when there is one, and statements time out after 60 seconds.

`run_query` parses the SQL with sqlglot and rejects anything other than one
SELECT (including `SELECT ... INTO`). It records the tables and columns
touched; `SELECT *`, `t.*`, and positional references (`$1`) count as touching
every column. For queries touching the prescriber NPI or name columns:

- The market analyst gets `allow_masked`: the query runs and Snowflake returns
  the names as NULL.
- The field insights agent gets `deny_approval_required` unless `approved_by`
  names a reviewer. With one, it gets `allow_approved`: the query runs with real
  values, and the approver is recorded in the audit line, the result, and the
  query tag. `approved_by` is ignored when it does not change the decision.

The server trusts `approved_by` from its client. The agent runtime sets it only
after a human approves, and the model cannot set it (see Agents).
Results are capped by a `LIMIT` of `limit` rows (default 100, max 1000); an
existing smaller limit is kept.

Every call writes one JSON audit line to stderr with the agent, Snowflake user,
trace ID, status, decision, approver, tables, columns, row count, latency, and
Snowflake query ID. The SQL text is not logged, only its SHA-256 hash, because literals
may contain sensitive values.

## Agents

`backend\src\agents` contains LangGraph agents backed by Anthropic Claude.

- `profiles.py` defines `AgentProfile` (`name`, `snowflake_user`,
  `private_key_file`, `system_prompt`, `needs_approval`) and two profiles:
  `market-analyst-agent` (`SVC_ANALYST_AGENT`; the policy masks prescriber
  names) and `field-insights-agent` (`SVC_FIELD_AGENT`; real names after approval).
  Both query the same table. Key files default to
  `<user>.p8` in `AGENT_KEY_DIR`, which must be set in the environment rather than
  `.env`, because the profiles are built when the module is imported.
- `graph.py` turns a profile into a working agent: `build_agent(profile)` starts
  the MCP server as that profile (passing its name and key file), loads the three
  tools through the LangChain MCP adapter, and returns a compiled graph.
  `build_agent` fails if the profile disagrees with the server's user or
  approval policy.

The graph is a loop around the model: `START -> model -> tools -> model -> ...
-> END`. The model gets the profile's system prompt, the question, and the tool
list; when it calls a tool, the result returns to the model, and the loop
continues until it replies without a tool call. That reply is the answer.

The MCP client is `langchain.mcp.MCPAdapter`, the official replacement for
`MultiServerMCPClient` from the archived `langchain-mcp-adapters` package,
which does not support the MCP SDK v2 used by the server. One server process per
agent serves every tool call. It is still in beta and emits a
`LangChainBetaWarning` on import.

`ask(agent, question)` runs one question under one trace ID (generated or
passed). The tools node sets that ID on every tool call, overriding any value
from the model, so the audit log and Snowflake `QUERY_TAG` of every query in the
run share it. The model never sees the `trace_id` and `approved_by` arguments.

For a profile with `needs_approval`, the tools node checks each `run_query` with
the server's own SQL analysis. A query touching identity columns pauses the run
with a LangGraph interrupt that carries the agent, trace ID, SQL, and sensitive
columns. `ask` passes it to its `approve` callback. If approved, the run resumes
and the query runs with `approved_by` set to the reviewer. Otherwise, the model
receives a denial, and the query never runs. Without an `approve` callback,
`ask` denies these queries. The command-line tool asks at the terminal and
records your OS user name as the approver.

Set `ANTHROPIC_API_KEY` in `.env`; `AGENT_MODEL` optionally overrides the
default model (`claude-sonnet-5-5`):

```powershell
$env:PYTHONPATH = "backend\src"
uv run python -m agents.graph --profile market-analyst-agent "What are the top drugs by cost?"
uv run python -m agents.graph --profile field-insights-agent "Who are the top 3 prescribers of Lisinopril?"
```

The answer is printed to stdout. Approval prompts, the trace ID, and audit lines
go to stderr. Runs are checkpointed in memory so that they can pause and resume.

## Tests

```powershell
uv run python -m unittest discover -s tests -v
```

The Snowflake masking integration test is opt-in. As the `SNOWFLAKE_USER` in
`.env` with `ACCOUNTADMIN`, it uses `EXECUTE USING POLICY_CONTEXT` to check the
policy for each role. Identities must be visible to `ACCOUNTADMIN` and
`FIELD_AGENT_ROLE`, and NULL for `ANALYST_AGENT_ROLE`, `HUMAN_ANALYST_ROLE`, and
`PUBLIC`. It then logs in as each agent and checks that each gets what the
policy predicts for its role. These logins also check grants and other access
paths, which `POLICY_CONTEXT` cannot. The table must contain non-NULL data in
each identity column. Configure the agent keys and privileged user's
authentication before running:

```powershell
$env:RUN_SNOWFLAKE_INTEGRATION = "1"
uv run python -m unittest discover -s tests -p test_snowflake_masking_integration.py -v
```

The MCP Inspector query-history test is also opt-in. With Node.js 22.19 or later,
the analyst key, and the Snowflake account configured, run:

```powershell
npm install --prefix "$env:TEMP\mcp-inspector" --no-save --no-package-lock @modelcontextprotocol/inspector@2.13.0
$env:RUN_SNOWFLAKE_INTEGRATION = "1"
$env:MCP_INSPECTOR_JS = "$env:TEMP\mcp-inspector\node_modules\@modelcontextprotocol\inspector\clients\launcher\build\index.js"
uv run python -m unittest discover -s tests -p test_mcp_tools.py -v
```

The test calls all three tools using the Inspector CLI and checks their exact
query IDs and tags in the analyst user's Snowflake query history.

`tests\test_agent_graph.py` uses a scripted model to check the model-tools loop,
trace ID handling, approval pauses, and profile consistency with the server.
With `RUN_SNOWFLAKE_INTEGRATION=1`, it also runs both profiles against the real
MCP server with a scripted model (no Anthropic key needed). The market analyst
gets the run's trace ID from all three tools. The field insights agent's
identity query is denied without approval and returns real names with it.

`AgentAnswerTests` in the same file asks both agents real questions with Claude.
It costs API tokens, so it is opt-in and needs `ANTHROPIC_API_KEY` in `.env`:

```powershell
$env:RUN_LLM_INTEGRATION = "1"
uv run python -m unittest discover -s tests -p test_agent_graph.py -v
```

Expected answers are computed from Snowflake at run time:

1. Top 3 generic drugs by total cost: both agents name them, with no approval.
2. Top 3 specialties for Atorvastatin Calcium by claims: both agents name them,
   with no approval.
3. Top 3 prescribers of Atorvastatin Calcium: the analyst says the names are
   masked and returns none. The field insights agent pauses for approval, which
   the test grants, and then names all three.