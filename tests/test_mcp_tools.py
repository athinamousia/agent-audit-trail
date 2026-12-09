import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

from dotenv import load_dotenv
from mcp.server.mcpserver.exceptions import ToolError
from snowflake.connector.errors import ProgrammingError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from mcp_server import approvals, snowflake_client, tools  # noqa: E402
from mcp_server.snowflake_client import AGENTS  # noqa: E402
from mcp_server.tools import QueryRejected, plan_query  # noqa: E402

ANALYST = AGENTS["market-analyst-agent"]
FIELD = AGENTS["field-insights-agent"]
TABLE = "PRESCRIBING.PRESCRIBER_DRUG"
RAW_SQL = f"SELECT prscrbr_npi FROM {TABLE}"


class PlanQueryTests(unittest.TestCase):
    def test_rejects_anything_but_a_single_select(self):
        for sql in (
            "DELETE FROM t",
            "SELECT 1; DROP TABLE t",
            "INSERT INTO t SELECT 1",
            "SELECT a INTO x FROM t",
            "CREATE TABLE x AS SELECT 1",
            "SHOW TABLES",
            "CALL p()",
            "USE ROLE ACCOUNTADMIN",
            "",
            "SELECT 'unterminated",
        ):
            with self.subTest(sql=sql), self.assertRaises(QueryRejected):
                plan_query(sql, ANALYST, 100)

    def test_extracts_tables_and_columns_excluding_ctes(self):
        plan = plan_query(
            f"WITH c AS (SELECT gnrc_name, tot_clms FROM {TABLE}) "
            "SELECT gnrc_name, SUM(tot_clms) FROM c GROUP BY gnrc_name",
            ANALYST,
            100,
        )
        self.assertEqual(plan.tables, ("PRESCRIBING.PRESCRIBER_DRUG",))
        self.assertEqual(plan.columns, ("GNRC_NAME", "TOT_CLMS"))
        self.assertEqual(plan.sensitive_columns, ())
        self.assertEqual(plan.decision, tools.ALLOW)

    def test_wildcards_and_positional_references_count_as_sensitive(self):
        for sql in (
            f"SELECT * FROM {TABLE}",
            f"SELECT v.* FROM {TABLE} v",
            f"SELECT $1 FROM {TABLE}",
            f"SELECT gnrc_name FROM (SELECT * FROM {TABLE})",
        ):
            with self.subTest(sql=sql):
                plan = plan_query(sql, ANALYST, 100)
                self.assertEqual(set(plan.sensitive_columns), tools.SENSITIVE_COLUMNS)
        count = plan_query(f"SELECT COUNT(*) FROM {TABLE}", ANALYST, 100)
        self.assertEqual(count.sensitive_columns, ())

    def test_sensitive_decision_depends_on_agent(self):
        sql = f"SELECT prscrbr_npi, tot_clms FROM {TABLE}"
        self.assertEqual(plan_query(sql, ANALYST, 100).decision, tools.ALLOW_MASKED)
        self.assertEqual(
            plan_query(sql, FIELD, 100).decision, tools.DENY_APPROVAL_REQUIRED
        )
        self.assertEqual(
            plan_query(sql, ANALYST, 100).sensitive_columns, ("PRSCRBR_NPI",)
        )

    def test_row_limit_is_added_or_tightened_but_never_loosened(self):
        cases = {
            "SELECT a FROM t": "SELECT a FROM t LIMIT 100",
            "SELECT a FROM t LIMIT 5000 OFFSET 2": "SELECT a FROM t LIMIT 100 OFFSET 2",
            "SELECT a FROM t LIMIT 10": "SELECT a FROM t LIMIT 10",
            "SELECT a FROM t FETCH FIRST 5000 ROWS ONLY": "SELECT a FROM t LIMIT 100",
            "SELECT a FROM t UNION SELECT b FROM u": (
                "SELECT a FROM t UNION SELECT b FROM u LIMIT 100"
            ),
        }
        for sql, expected in cases.items():
            with self.subTest(sql=sql):
                self.assertEqual(plan_query(sql, ANALYST, 100).sql, expected)


class RunQueryTests(unittest.TestCase):
    def setUp(self):
        self.cursor = MagicMock()
        self.cursor.fetchmany.return_value = [("Aspirin", 3)]
        self.cursor.description = [MagicMock(), MagicMock()]
        self.cursor.description[0].name = "GNRC_NAME"
        self.cursor.description[1].name = "TOT_CLMS"
        self.cursor.sfqid = "query-1"
        connection = MagicMock()
        connection.__enter__.return_value.cursor.return_value = self.cursor
        self.connect = patch.object(tools, "connect", return_value=connection).start()
        self.addCleanup(patch.stopall)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.decisions_db = Path(directory.name) / "decisions.sqlite"
        patch.dict(os.environ, {"AGENT_DECISIONS_DB": str(self.decisions_db)}).start()

    def approve(self, agent, sql, trace_id, *, approved=True, limit=100):
        """Record a reviewer decision for `sql` as the approve command would."""
        request = approvals.new_request(
            id=str(uuid4()),
            interrupt_id="i1",
            tool_call_id="c1",
            agent=agent.name,
            trace_id=trace_id,
            sql=plan_query(sql, agent, limit).sql,
            sensitive_columns=["PRSCRBR_NPI"],
            tables=[TABLE],
            trace_context={},
            requested_by="alice",
        )
        writer = approvals.DecisionWriter(self.decisions_db)
        self.addCleanup(writer.close)
        writer.record(request, approved=approved, reviewer="Jane Doe")
        return request.id

    def run_as(self, agent, *args, **kwargs):
        with patch.object(tools, "current_agent", return_value=agent):
            with self.assertLogs("agent_audit", "INFO") as logs:
                try:
                    result = tools.run_query(*args, **kwargs)
                except QueryRejected:
                    result = None
        return result, json.loads(logs.records[-1].getMessage())

    def test_runs_limited_query_as_agent_and_logs_event(self):
        result, event = self.run_as(
            ANALYST, f"SELECT gnrc_name, tot_clms FROM {TABLE}", "trace-1", 50
        )
        self.connect.assert_called_once_with(
            ANALYST, "trace-1", "run_query", approved_by=None, approval_id=None
        )
        self.cursor.execute.assert_called_once_with(
            f"SELECT gnrc_name, tot_clms FROM {TABLE} LIMIT 50"
        )
        self.cursor.fetchmany.assert_called_once_with(50)
        self.assertEqual(result["rows"], [["Aspirin", 3]])
        self.assertEqual(result["decision"], tools.ALLOW)
        self.assertEqual(event["status"], "ok")
        self.assertEqual(event["agent"], "market-analyst-agent")
        self.assertEqual(event["snowflake_user"], "SVC_ANALYST_AGENT")
        self.assertEqual(event["trace_id"], "trace-1")
        self.assertEqual(event["row_count"], 1)
        self.assertEqual(event["query_id"], "query-1")
        self.assertIsInstance(event["latency_ms"], float)
        self.assertNotIn("sql", event)

    def test_metadata_tools_connect_as_calling_agent_with_trace(self):
        for tool, args, tool_name in (
            (tools.list_tables, (), "list_tables"),
            (tools.describe_table, (TABLE,), "describe_table"),
        ):
            with self.subTest(tool=tool_name):
                self.connect.reset_mock()
                self.cursor.fetchall.return_value = [("GNRC_NAME", "TEXT", "YES")]
                with patch.object(tools, "current_agent", return_value=FIELD):
                    with self.assertLogs("agent_audit", "INFO"):
                        result = tool(*args, trace_id="trace-2")
                self.connect.assert_called_once_with(FIELD, "trace-2", tool_name)
                self.assertEqual(result["trace_id"], "trace-2")

    def test_rejections_are_logged_and_never_reach_snowflake(self):
        for agent, sql, kwargs in (
            (FIELD, f"SELECT prscrbr_npi FROM {TABLE}", {}),
            (ANALYST, "DROP TABLE t", {}),
            (ANALYST, "SELECT 1", {"limit": 5000}),
        ):
            with self.subTest(sql=sql, kwargs=kwargs):
                result, event = self.run_as(agent, sql, **kwargs)
                self.assertIsNone(result)
                self.assertEqual(event["status"], "rejected")
        with patch.object(tools, "current_agent", return_value=ANALYST):
            with self.assertRaises(QueryRejected):
                tools.run_query("SELECT 1", trace_id="bad id'")
        self.connect.assert_not_called()

    def test_field_agent_denial_records_policy_decision(self):
        _, event = self.run_as(FIELD, f"SELECT prscrbr_npi, tot_clms FROM {TABLE}")
        self.assertEqual(event["decision"], tools.DENY_APPROVAL_REQUIRED)
        self.assertEqual(event["sensitive_columns"], ["PRSCRBR_NPI"])
        self.connect.assert_not_called()

    def test_approved_sensitive_query_runs_and_records_approver(self):
        approval_id = self.approve(FIELD, RAW_SQL, "trace-3")
        result, event = self.run_as(FIELD, RAW_SQL, "trace-3", approval_id=approval_id)
        self.assertEqual(result["decision"], tools.ALLOW_APPROVED)
        self.assertEqual(
            (result["approved_by"], result["approved_by_self_declared"], result["approval_id"]),
            ("Jane Doe", True, approval_id),
        )
        self.assertEqual((event["decision"], event["approved_by"]), (tools.ALLOW_APPROVED, "Jane Doe"))
        self.assertTrue(event["approved_by_self_declared"])
        self.connect.assert_called_once_with(
            FIELD, "trace-3", "run_query", approved_by="Jane Doe", approval_id=approval_id
        )

    def test_approval_must_match_the_query_run_and_time(self):
        approval_id = self.approve(FIELD, RAW_SQL, "trace-3")
        later = approvals.now() + approvals.APPROVAL_TTL
        cases = (
            ("different query", FIELD, f"SELECT prscrbr_first_name FROM {TABLE}", "trace-3", None),
            ("different limit", FIELD, RAW_SQL, "trace-3", None, 5),
            ("another run", FIELD, RAW_SQL, "trace-4", None),
            ("expired", FIELD, RAW_SQL, "trace-3", later),
            ("unknown approval", FIELD, RAW_SQL, "trace-3", None, 100, "no-such-approval"),
        )
        for name, agent, sql, trace_id, at, *rest in cases:
            limit = rest[0] if rest else 100
            approval = rest[1] if len(rest) > 1 else approval_id
            with self.subTest(name), patch.object(approvals, "now", return_value=at or approvals.now()):
                result, event = self.run_as(agent, sql, trace_id, limit, approval_id=approval)
                self.assertIsNone(result)
                self.assertEqual((event["status"], event["decision"]), ("rejected", tools.DENY_APPROVAL_INVALID))
        self.connect.assert_not_called()

    def test_denied_approval_does_not_run_the_query(self):
        approval_id = self.approve(FIELD, RAW_SQL, "trace-3", approved=False)
        result, event = self.run_as(FIELD, RAW_SQL, "trace-3", approval_id=approval_id)
        self.assertIsNone(result)
        self.assertIn("was denied", event["error"])
        self.connect.assert_not_called()

    def test_approval_is_ignored_when_it_does_not_change_the_decision(self):
        approval_id = self.approve(FIELD, RAW_SQL, "trace-3")
        for agent, sql in (
            (ANALYST, f"SELECT prscrbr_npi FROM {TABLE}"),
            (FIELD, f"SELECT gnrc_name FROM {TABLE}"),
        ):
            with self.subTest(agent=agent.name, sql=sql):
                self.connect.reset_mock()
                result, event = self.run_as(agent, sql, "trace-3", approval_id=approval_id)
                self.assertIsNone(result["approved_by"])
                self.assertNotIn("approved_by", event)
                self.assertIsNone(self.connect.call_args.kwargs["approved_by"])
        _, event = self.run_as(FIELD, RAW_SQL, approval_id="x'; --")
        self.assertEqual(event["status"], "rejected")

    def test_snowflake_errors_reach_agent_and_are_logged(self):
        self.cursor.execute.side_effect = ProgrammingError(msg="not authorized", errno=2003)
        with patch.object(tools, "current_agent", return_value=ANALYST):
            with self.assertLogs("agent_audit", "INFO") as logs:
                with self.assertRaisesRegex(ToolError, "Snowflake error: 002003: not authorized"):
                    tools.run_query("SELECT gnrc_name FROM PRESCRIBING.PRESCRIBER_DRUG")
        event = json.loads(logs.records[-1].getMessage())
        self.assertEqual((event["status"], event["error_code"]), ("error", 2003))


class SnowflakeClientTests(unittest.TestCase):
    def test_connects_as_agent_service_account_with_query_tag(self):
        with (
            patch.dict("os.environ", {"SNOWFLAKE_ACCOUNT": "acct", "AGENT_KEY_DIR": "keys"}),
            patch.object(Path, "is_file", return_value=True),
            patch.object(snowflake_client.snowflake.connector, "connect") as connect,
        ):
            for agent, user, role in (
                (ANALYST, "SVC_ANALYST_AGENT", "ANALYST_AGENT_ROLE"),
                (FIELD, "SVC_FIELD_AGENT", "FIELD_AGENT_ROLE"),
            ):
                with self.subTest(agent=agent.name):
                    snowflake_client.connect(agent, "trace-1", "run_query")
                    kwargs = connect.call_args.kwargs
                    self.assertEqual(kwargs["user"], user)
                    self.assertEqual(kwargs["role"], role)
                    self.assertEqual(
                        kwargs["private_key_file"],
                        str(Path("keys") / f"{user.lower()}.p8"),
                    )
                    tag = kwargs["session_parameters"]["QUERY_TAG"]
                    self.assertEqual(
                        json.loads(tag),
                        {"agent": agent.name, "trace_id": "trace-1", "tool": "run_query"},
                    )
                    self.assertNotIn(" ", tag)
        self.assertEqual(
            json.loads(snowflake_client.query_tag(FIELD, "trace-1", "run_query", "Jane Doe", "a1")),
            {
                "agent": FIELD.name,
                "trace_id": "trace-1",
                "tool": "run_query",
                "approved_by": "Jane Doe",
                "approver_verified": False,
                "approval_id": "a1",
            },
        )

    def test_missing_agent_key_does_not_fall_back_to_another_user(self):
        with (
            patch.dict("os.environ", {"SNOWFLAKE_ACCOUNT": "acct", "AGENT_KEY_DIR": "keys"}),
            patch.object(Path, "is_file", return_value=False),
            patch.object(snowflake_client.snowflake.connector, "connect") as connect,
        ):
            with self.assertRaisesRegex(ValueError, "Private key for SVC_FIELD_AGENT not found"):
                snowflake_client.connect(FIELD, "trace-1", "run_query")
            connect.assert_not_called()

    def test_uses_configured_private_key_file(self):
        with (
            patch.dict(
                "os.environ",
                {"SNOWFLAKE_ACCOUNT": "acct", "AGENT_PRIVATE_KEY_FILE": "elsewhere/field.p8"},
            ),
            patch.object(Path, "is_file", return_value=True),
            patch.object(snowflake_client.snowflake.connector, "connect") as connect,
        ):
            snowflake_client.connect(FIELD, "trace-1", "run_query")
        self.assertEqual(
            connect.call_args.kwargs["private_key_file"], str(Path("elsewhere/field.p8"))
        )


@unittest.skipUnless(
    os.environ.get("RUN_SNOWFLAKE_INTEGRATION") == "1",
    "Set RUN_SNOWFLAKE_INTEGRATION=1 to run live Snowflake tests",
)
class InspectorQueryHistoryTests(unittest.TestCase):
    def test_all_tools_have_tagged_queries_in_snowflake_history(self):
        root = Path(__file__).resolve().parents[1]
        load_dotenv(root / ".env")
        node = shutil.which("node")
        self.assertIsNotNone(node, "Install Node.js to run MCP Inspector")
        inspector = os.environ.get("MCP_INSPECTOR_JS")
        self.assertTrue(inspector, "Set MCP_INSPECTOR_JS to the Inspector launcher")
        self.assertTrue(Path(inspector).is_file(), "Inspector launcher not found")

        trace_id = str(uuid4())
        calls = {
            "list_tables": {},
            "describe_table": {"table": TABLE},
            "run_query": {"sql": "SELECT 1"},
        }
        query_ids = {}
        for tool, arguments in calls.items():
            arguments["trace_id"] = trace_id
            command = [
                node,
                inspector,
                "--cli",
                "--method",
                "tools/call",
                "--tool-name",
                tool,
                "--tool-args-json",
                json.dumps(arguments),
                "--format",
                "json",
                "-e",
                "AGENT_NAME=market-analyst-agent",
                "-e",
                f"PYTHONPATH={root / 'backend' / 'src'}",
            ]
            if os.environ.get("AGENT_KEY_DIR"):
                command.extend(["-e", f"AGENT_KEY_DIR={os.environ['AGENT_KEY_DIR']}"])
            command.extend(["--", sys.executable, "-m", "mcp_server.server"])
            completed = subprocess.run(
                command, cwd=root, capture_output=True, text=True, timeout=180
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(completed.stdout)["result"]
            self.assertFalse(result.get("isError"), f"{tool} returned an MCP error")
            self.assertEqual(result["structuredContent"]["trace_id"], trace_id)
            audit_events = [
                json.loads(line)
                for line in completed.stderr.splitlines()
                if '"event": "mcp_tool_call"' in line
            ]
            self.assertEqual(len(audit_events), 1, f"Missing audit event for {tool}")
            event = audit_events[0]
            self.assertEqual(
                (event["tool"], event["trace_id"], event["status"]),
                (tool, trace_id, "ok"),
            )
            self.assertTrue(event["query_id"])
            query_ids[tool] = event["query_id"]

        self.assertEqual(len(set(query_ids.values())), len(calls))
        with snowflake_client.connect(ANALYST, trace_id, "history_check") as connection:
            cursor = connection.cursor()
            deadline = time.monotonic() + 30
            while True:
                cursor.execute(
                    "SELECT QUERY_ID, QUERY_TAG, USER_NAME, ROLE_NAME, EXECUTION_STATUS "
                    "FROM TABLE(INFORMATION_SCHEMA.QUERY_HISTORY_BY_USER"
                    "(RESULT_LIMIT => 10000)) WHERE QUERY_ID IN (%s, %s, %s)",
                    tuple(query_ids.values()),
                )
                history = {row[0]: row[1:] for row in cursor.fetchall()}
                if len(history) == len(calls) or time.monotonic() >= deadline:
                    break
                time.sleep(2)

        self.assertEqual(set(history), set(query_ids.values()), "Missing queries in history")
        for tool, query_id in query_ids.items():
            tag, user, role, status = history[query_id]
            self.assertEqual(
                json.loads(tag),
                {"agent": ANALYST.name, "trace_id": trace_id, "tool": tool},
            )
            self.assertEqual((user, role, status), (ANALYST.user, ANALYST.role, "SUCCESS"))


if __name__ == "__main__":
    unittest.main()
