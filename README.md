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
The policy reveals values only when `CURRENT_ROLE()` is `ACCOUNTADMIN`, and
returns NULL for other roles. `sql\protect_prescriber_identity.sql` contains
the one-time setup for a table that is not yet protected; it deliberately
does not replace existing governance objects.

The analyst agent and human analyst roles use
`AGENT_OBSERVABILITY.PRESCRIBING.PRESCRIBER_DRUG_MASKED`, a secure view that
returns NULL for the prescriber NPI, organization/last name, and first name.
It retains other attributes such as city and specialty, which can still make
individuals identifiable in some circumstances. Neither role should receive
SELECT on the raw table.

After loading the table, run `sql\grant_masked_prescribing.sql` as the table
owner if the view has not already been created. The script intentionally fails
if the view already exists; inspect existing grants and the view before changing
it. The field agent has no prescribing access until an approval mechanism is
implemented.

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

Run one server process per agent. `AGENT_NAME` (`analyst_agent` or
`field_agent`) fixes the identity; agents cannot choose it per call:

```powershell
$env:PYTHONPATH = "backend\src"; $env:AGENT_NAME = "analyst_agent"
uv run python -m mcp_server.server
```

Each call connects as the agent's own service account (`SVC_ANALYST_AGENT` or
`SVC_FIELD_AGENT`) using its key from `AGENT_KEY_DIR` (default
`~\.snowflake\agent-audit-trail`) and `SNOWFLAKE_ACCOUNT` from `.env`. The
Snowflake `QUERY_TAG` is set to the agent name, trace ID, and tool, and
statements time out after 60 seconds.

`run_query` parses the SQL with sqlglot and rejects anything other than one
SELECT (including `SELECT ... INTO`). It records the tables and columns
touched; `SELECT *`, `t.*`, and positional references (`$1`) count as touching
every column. Queries touching the prescriber NPI or name columns are recorded
as `allow_masked` for the analyst agent (Snowflake masks the values) and are
denied as `deny_approval_required` for the field agent until app approval exists.
Results are capped by a `LIMIT` of `limit` rows (default 100, max 1000); an
existing smaller limit is kept.

Every call writes one JSON audit line to stderr with the agent, Snowflake user,
trace ID, status, decision, tables, columns, row count, latency, and Snowflake
query ID. The SQL text is not logged, only its SHA-256 hash, because literals
may contain sensitive values.

## Tests

```powershell
uv run python -m unittest discover -s tests -v
```

The Snowflake masking integration test is opt-in. It connects as the analyst
agent and as the `SNOWFLAKE_USER` configured in `.env` with the `ACCOUNTADMIN`
role, and compares non-NULL identity-column counts in the masked view and raw
table. The table must contain non-NULL data in each identity column. Configure
the analyst key and privileged user's authentication before running:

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