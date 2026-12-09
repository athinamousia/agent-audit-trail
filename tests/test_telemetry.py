import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool, ToolException
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from snowflake.connector.errors import ProgrammingError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents import graph  # noqa: E402
from agents.profiles import FIELD_INSIGHTS, MARKET_ANALYST  # noqa: E402
from mcp_server import approvals, tools  # noqa: E402
from mcp_server.snowflake_client import AGENTS  # noqa: E402
from mcp_server.tools import QueryRejected  # noqa: E402
from telemetry import tracing as otel  # noqa: E402
from test_agent_graph import ScriptedModel  # noqa: E402

TABLE = "PRESCRIBING.PRESCRIBER_DRUG"
EXPORTER = InMemorySpanExporter()


def setUpModule():
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(EXPORTER))


def usage(input_tokens: int, output_tokens: int) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def model_calling(sql: str) -> ScriptedModel:
    return ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    "",
                    tool_calls=[{"name": "run_query", "args": {"sql": sql}, "id": "call-1"}],
                    usage_metadata=usage(100, 20),
                ),
                AIMessage("done", usage_metadata=usage(150, 10)),
            ]
        )
    )


def run_query_tool() -> StructuredTool:
    """A run_query tool that answers like the MCP server's."""

    async def run_query(**arguments: Any):
        content = {
            "decision": "allow",
            "tables": [TABLE],
            "sensitive_columns": [],
            "row_count": 3,
            "approved_by": arguments.get("approved_by"),
        }
        return "rows", {"structured_content": content}

    return StructuredTool(
        name="run_query",
        description="Run SQL",
        args_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
        coroutine=run_query,
        response_format="content_and_artifact",
    )


def failing_run_query_tool() -> StructuredTool:
    """A run_query tool that fails the way an MCP tool error reaches the agent."""

    async def run_query(**arguments: Any):
        raise ToolException("Snowflake error")

    return StructuredTool(
        name="run_query",
        description="Run SQL",
        args_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
        coroutine=run_query,
        handle_tool_error=True,
    )


class SpanTestCase(unittest.TestCase):
    def setUp(self):
        EXPORTER.clear()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state_dir = Path(directory.name)
        patcher = patch.dict(os.environ, {"AGENT_STATE_DIR": str(self.state_dir)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def spans(self, name_prefix: str):
        return [s for s in EXPORTER.get_finished_spans() if s.name.startswith(name_prefix)]

    def only(self, name_prefix: str):
        spans = self.spans(name_prefix)
        self.assertEqual(len(spans), 1, [s.name for s in EXPORTER.get_finished_spans()])
        return spans[0]


class AgentSpanTests(SpanTestCase):
    def run_request(self, profile, model, tool, approve=graph._deny_all, user="alice"):
        agent = graph.build_graph(profile, model, [tool])

        async def build_agent(profile_arg, **kwargs):
            return agent

        with patch.object(graph, "build_agent", build_agent):
            return asyncio.run(
                graph.handle_request(profile.name, "q", user=user, approve=approve)
            )

    def test_spans_nest_request_agent_model_and_tool_calls(self):
        result = self.run_request(
            MARKET_ANALYST, model_calling(f"SELECT GNRC_NAME FROM {TABLE}"), run_query_tool()
        )
        request = self.only("request")
        agent = self.only("invoke_agent")
        chats = self.spans("chat ")
        tool = self.only("execute_tool")

        self.assertEqual(request.kind, SpanKind.SERVER)
        self.assertEqual(request.attributes[otel.END_USER], "alice")
        self.assertEqual(request.attributes[otel.AGENT], MARKET_ANALYST.name)
        self.assertEqual(agent.parent.span_id, request.context.span_id)
        self.assertEqual(len(chats), 2)
        for span in (*chats, tool):
            self.assertEqual(span.parent.span_id, agent.context.span_id)
            self.assertIn(otel.LATENCY_MS, span.attributes)

        self.assertEqual(
            [(c.attributes[otel.INPUT_TOKENS], c.attributes[otel.OUTPUT_TOKENS]) for c in chats],
            [(100, 20), (150, 10)],
        )
        self.assertEqual(chats[0].attributes[otel.REQUESTED_TOOLS], ("run_query",))
        self.assertEqual(
            (agent.attributes[otel.INPUT_TOKENS], agent.attributes[otel.OUTPUT_TOKENS]), (250, 30)
        )
        self.assertEqual(tool.attributes[otel.TOOL], "run_query")
        self.assertEqual(tool.attributes[otel.DECISION], "allow")
        self.assertEqual(tool.attributes[otel.TABLES], (TABLE,))
        self.assertEqual(tool.attributes[otel.ROWS_RETURNED], 3)
        # The audit trace ID is the OpenTelemetry trace ID.
        self.assertEqual(result.trace_id, format(request.context.trace_id, "032x"))
        self.assertEqual(tool.attributes[otel.TRACE_ID], result.trace_id)

    def test_approval_pause_is_not_an_error_and_the_approver_is_recorded(self):
        self.run_request(
            FIELD_INSIGHTS,
            model_calling(f"SELECT PRSCRBR_NPI FROM {TABLE}"),
            run_query_tool(),
            approve=lambda request: {"approved": True, "approver": "Jane Doe"},
        )
        paused_review, resumed_review = self.spans("review_tool_calls")
        self.assertEqual(paused_review.attributes[otel.APPROVAL], "pending")
        self.assertEqual(paused_review.status.status_code, StatusCode.UNSET)
        self.assertEqual(paused_review.attributes[otel.SENSITIVE_COLUMNS], ("PRSCRBR_NPI",))
        self.assertEqual(resumed_review.attributes[otel.APPROVAL], "decided")
        self.assertEqual(resumed_review.attributes["audit.approval.approved"], 1)
        # The query runs once, after approval, with the reviewer marked as self-declared.
        tool = self.only("execute_tool")
        self.assertEqual(tool.attributes[otel.APPROVAL], "approved")
        self.assertEqual(tool.attributes[otel.APPROVED_BY], "Jane Doe")
        self.assertIs(tool.attributes[otel.APPROVED_BY_SELF_DECLARED], True)

        # The resumed run continues the paused run's trace, under its span.
        first_run, resumed_run = self.spans("invoke_agent")
        self.assertEqual(first_run.attributes["audit.pending_approvals"], 1)
        self.assertEqual(resumed_run.parent.span_id, first_run.context.span_id)
        self.assertTrue(resumed_run.attributes["audit.resumed"])
        self.assertEqual(paused_review.parent.span_id, first_run.context.span_id)
        self.assertEqual(tool.parent.span_id, resumed_run.context.span_id)
        (event,) = resumed_run.events
        self.assertEqual(
            (
                event.name,
                event.attributes[otel.APPROVAL],
                event.attributes[otel.REVIEWER],
                event.attributes[otel.REVIEWER_SELF_DECLARED],
            ),
            ("approval", "approved", "Jane Doe", True),
        )

    def test_approve_command_records_the_self_declared_reviewer(self):
        model = model_calling(f"SELECT PRSCRBR_NPI FROM {TABLE}")
        agent = graph.build_graph(FIELD_INSIGHTS, model, [run_query_tool()])

        async def build_agent(profile_arg, **kwargs):
            return agent

        async def run():
            async with graph.persistent_state(self.state_dir) as state:
                paused = await graph.handle_request(
                    FIELD_INSIGHTS.name, "q", user="alice", approve=None, state=state
                )
                EXPORTER.clear()
                return await graph.handle_decision(
                    paused.pending[0].id, approved=True, reviewer="Jane Doe", state=state
                )

        with patch.object(graph, "build_agent", build_agent):
            asyncio.run(run())
        request = self.only("request")
        expected = {
            "audit.request": "approve",
            otel.END_USER: "Jane Doe",
            otel.REVIEWER: "Jane Doe",
            otel.REVIEWER_SELF_DECLARED: True,
            otel.REQUESTED_BY: "alice",
            otel.APPROVAL: "approved",
        }
        self.assertEqual({k: request.attributes[k] for k in expected}, expected)
        self.assertIn(otel.APPROVAL_EXPIRES_AT, request.attributes)

    def test_denials_and_tool_errors_mark_the_tool_span_failed(self):
        self.run_request(
            FIELD_INSIGHTS, model_calling(f"SELECT PRSCRBR_NPI FROM {TABLE}"), run_query_tool()
        )
        denied = self.spans("execute_tool")[-1]
        self.assertEqual(denied.attributes[otel.APPROVAL], "denied")
        self.assertEqual(denied.attributes[otel.ERROR_TYPE], "approval_denied")
        self.assertEqual(denied.status.status_code, StatusCode.ERROR)

        EXPORTER.clear()
        self.run_request(
            MARKET_ANALYST,
            model_calling(f"SELECT GNRC_NAME FROM {TABLE}"),
            failing_run_query_tool(),
        )
        failed = self.only("execute_tool")
        self.assertEqual(failed.attributes[otel.ERROR_TYPE], "tool_error")
        self.assertEqual(failed.status.status_code, StatusCode.ERROR)

    def test_model_errors_are_recorded_up_the_tree(self):
        class FailingModel(ScriptedModel):
            def _generate(self, *args, **kwargs):
                raise RuntimeError("model unavailable")

        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            self.run_request(MARKET_ANALYST, FailingModel(messages=iter([])), run_query_tool())
        for name in ("chat ", "invoke_agent", "request"):
            with self.subTest(span=name):
                span = self.only(name)
                self.assertEqual(span.status.status_code, StatusCode.ERROR)
                self.assertEqual(span.attributes[otel.ERROR_TYPE], "RuntimeError")


class SnowflakeSpanTests(SpanTestCase):
    def setUp(self):
        super().setUp()
        self.cursor = MagicMock()
        self.cursor.fetchmany.return_value = [(None, 3), (None, 5)]
        self.cursor.description = [MagicMock(), MagicMock()]
        self.cursor.description[0].name = "PRSCRBR_NPI"
        self.cursor.description[1].name = "TOT_CLMS"
        self.cursor.sfqid = "query-1"
        connection = MagicMock()
        connection.__enter__.return_value.cursor.return_value = self.cursor
        patch.object(tools, "connect", return_value=connection).start()
        self.addCleanup(patch.stopall)

    def run_as(self, agent_name, sql, **kwargs):
        with patch.object(tools, "current_agent", return_value=AGENTS[agent_name]):
            with self.assertLogs("agent_audit", "INFO"):
                try:
                    tools.run_query(sql, trace_id="trace-1", **kwargs)
                except tools.ToolError:
                    pass
        return self.only("snowflake.query run_query")

    def test_query_span_records_identity_policy_and_result(self):
        span = self.run_as("market-analyst-agent", f"SELECT prscrbr_npi, tot_clms FROM {TABLE}")
        self.assertEqual(span.kind, SpanKind.CLIENT)
        expected = {
            otel.DB_SYSTEM: "snowflake",
            otel.AGENT: "market-analyst-agent",
            otel.SNOWFLAKE_USER: "SVC_ANALYST_AGENT",
            otel.SNOWFLAKE_ROLE: "ANALYST_AGENT_ROLE",
            otel.TOOL: "run_query",
            otel.TRACE_ID: "trace-1",
            otel.TABLES: (TABLE,),
            otel.COLUMNS: ("PRSCRBR_NPI", "TOT_CLMS"),
            otel.SENSITIVE_COLUMNS: ("PRSCRBR_NPI",),
            otel.DECISION: "allow_masked",
            otel.ROWS_RETURNED: 2,
            otel.QUERY_ID: "query-1",
            otel.STATUS: "ok",
        }
        self.assertEqual({k: span.attributes[k] for k in expected}, expected)
        self.assertIn(otel.LATENCY_MS, span.attributes)
        self.assertEqual(span.status.status_code, StatusCode.UNSET)

    def test_approved_query_records_the_approver(self):
        sql = f"SELECT prscrbr_npi FROM {TABLE}"
        agent = AGENTS["field-insights-agent"]
        request = approvals.new_request(
            id="approval-1",
            interrupt_id="i1",
            tool_call_id="c1",
            agent=agent.name,
            trace_id="trace-1",
            sql=tools.plan_query(sql, agent, 100).sql,
            sensitive_columns=["PRSCRBR_NPI"],
            tables=[TABLE],
            trace_context={},
            requested_by="alice",
        )
        writer = approvals.DecisionWriter(self.state_dir / "decisions.sqlite")
        writer.record(request, approved=True, reviewer="Jane Doe")
        writer.close()
        with patch.dict(os.environ, {"AGENT_DECISIONS_DB": str(self.state_dir / "decisions.sqlite")}):
            span = self.run_as("field-insights-agent", sql, approval_id="approval-1")
        self.assertEqual(span.attributes[otel.DECISION], "allow_approved")
        self.assertEqual(span.attributes[otel.APPROVED_BY], "Jane Doe")
        self.assertIs(span.attributes[otel.APPROVED_BY_SELF_DECLARED], True)
        self.assertEqual(span.attributes[otel.APPROVAL_ID], "approval-1")

    def test_rejections_and_snowflake_errors_are_recorded(self):
        rejected = self.run_as("field-insights-agent", f"SELECT prscrbr_npi FROM {TABLE}")
        self.assertEqual(rejected.attributes[otel.DECISION], "deny_approval_required")
        self.assertEqual(rejected.attributes[otel.ERROR_TYPE], "rejected")
        self.assertEqual(rejected.status.status_code, StatusCode.ERROR)
        self.assertNotIn(otel.QUERY_ID, rejected.attributes)

        EXPORTER.clear()
        self.cursor.execute.side_effect = ProgrammingError(msg="not authorized", errno=2003)
        failed = self.run_as("market-analyst-agent", f"SELECT gnrc_name FROM {TABLE}")
        self.assertEqual(failed.attributes[otel.ERROR_TYPE], "ProgrammingError")
        self.assertEqual(failed.attributes["snowflake.error_code"], 2003)
        self.assertEqual(failed.status.status_code, StatusCode.ERROR)
        self.assertTrue(any(e.name == "exception" for e in failed.events))


class TracingConfigTests(unittest.TestCase):
    def test_server_process_inherits_tracing_settings(self):
        settings = {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318",
            "OTEL_SERVICE_NAME": "agent",
            otel.TRACES_FILE_ENV: "spans.jsonl",
        }
        with patch.dict(os.environ, settings):
            env = graph.mcp_client(MARKET_ANALYST).transport.env
        self.assertEqual(env["OTEL_EXPORTER_OTLP_ENDPOINT"], "http://collector:4318")
        self.assertEqual(env[otel.TRACES_FILE_ENV], "spans.jsonl")
        self.assertNotIn("OTEL_SERVICE_NAME", env)


@unittest.skipUnless(
    os.environ.get("RUN_SNOWFLAKE_INTEGRATION") == "1",
    "Set RUN_SNOWFLAKE_INTEGRATION=1 to run live Snowflake tests",
)
class CrossProcessTraceTests(SpanTestCase):
    def test_each_request_shares_one_trace_with_the_reused_server_process(self):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        tool_call = AIMessage(
            "",
            tool_calls=[
                {"name": "run_query", "args": {"sql": f"SELECT COUNT(*) FROM {TABLE}"}, "id": "c1"}
            ],
        )
        model = ScriptedModel(messages=iter([tool_call, AIMessage("done")] * 2))
        with tempfile.TemporaryDirectory() as directory:
            spans_file = Path(directory) / "server-spans.jsonl"
            with patch.dict(os.environ, {otel.TRACES_FILE_ENV: str(spans_file)}):

                async def run():
                    # Both requests use one agent, so one long-lived server process.
                    agent = await graph.build_agent(MARKET_ANALYST, model=model)
                    results = []
                    for _ in range(2):
                        with otel.traced("request", kind=SpanKind.SERVER):
                            results.append(await graph.ask(agent, "q"))
                    return results

                results = asyncio.run(run())
            server_spans = [json.loads(line) for line in spans_file.read_text().splitlines()]

        queries = [s for s in server_spans if s["name"] == "snowflake.query run_query"]
        self.assertEqual(len(queries), 2)
        self.assertNotEqual(results[0].trace_id, results[1].trace_id)
        agent_spans = {s.context.span_id: s for s in EXPORTER.get_finished_spans()}
        by_id = {int(s["context"]["span_id"], 16): s for s in server_spans}
        for result, query in zip(results, queries, strict=True):
            with self.subTest(trace_id=result.trace_id):
                # The server's span is in the agent's trace and carries the same audit trace ID.
                self.assertEqual(query["context"]["trace_id"], f"0x{result.trace_id}")
                self.assertEqual(query["attributes"][otel.TRACE_ID], result.trace_id)
                self.assertEqual(query["attributes"][otel.SNOWFLAKE_USER], "SVC_ANALYST_AGENT")
                self.assertEqual(query["attributes"][otel.ROWS_RETURNED], 1)

                # Walk up from the Snowflake span, across the process boundary, to the request.
                parent = int(query["parent_id"], 16)
                while parent in by_id:
                    parent = int(by_id[parent]["parent_id"], 16)
                names = []
                while parent in agent_spans:
                    span = agent_spans[parent]
                    self.assertEqual(format(span.context.trace_id, "032x"), result.trace_id)
                    names.append(span.name)
                    parent = span.parent.span_id if span.parent else None
                self.assertEqual(
                    [n for n in names if not n.startswith("MCP ")],
                    ["execute_tool run_query", f"invoke_agent {MARKET_ANALYST.name}", "request"],
                )


if __name__ == "__main__":
    unittest.main()
