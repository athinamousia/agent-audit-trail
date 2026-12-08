import asyncio
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import StructuredTool, tool
from pydantic import Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from agents import graph  # noqa: E402
from agents.profiles import FIELD_INSIGHTS, MARKET_ANALYST, PROFILES  # noqa: E402
from mcp_server import snowflake_client  # noqa: E402

RAW = "PRESCRIBING.PRESCRIBER_DRUG"
DRUG = "Atorvastatin Calcium"


class ScriptedModel(GenericFakeChatModel):
    """Replays fixed responses, including tool calls, and records what it saw."""

    bound_tools: dict[str, list[str]] = Field(default_factory=dict)
    inputs: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = {t.name: list(t.args) for t in tools}
        return self

    def _generate(self, messages, *args: Any, **kwargs: Any):
        self.inputs.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def scripted_model(*calls: tuple[str, dict], answer: str = "done") -> ScriptedModel:
    messages = [
        AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{i}"}])
        for i, (name, args) in enumerate(calls)
    ]
    return ScriptedModel(messages=iter([*messages, AIMessage(answer)]))


def fake_run_query(received: list[dict]) -> StructuredTool:
    """A run_query tool with an MCP-style JSON schema that records its arguments."""

    async def run_query(**arguments: Any) -> str:
        received.append(arguments)
        return "rows"

    schema = {
        "type": "object",
        "properties": {
            "sql": {"type": "string"},
            "limit": {"type": "integer"},
            "trace_id": {"type": "string"},
            "approved_by": {"type": "string"},
        },
        "required": ["sql"],
    }
    return StructuredTool(
        name="run_query", description="Run SQL", args_schema=schema, coroutine=run_query
    )


class AgentLoopTests(unittest.TestCase):
    def test_model_calls_tools_in_a_loop_until_it_answers(self):
        received = []

        @tool
        def count_rows(table: str, trace_id: str | None = None) -> str:
            """Count rows in a table."""
            received.append((table, trace_id))
            return f"{table} has 42 rows"

        model = scripted_model(
            ("count_rows", {"table": "A", "trace_id": "model-chosen"}),
            ("count_rows", {"table": "B"}),
            answer="A and B have 42 rows each",
        )
        agent = graph.build_graph(MARKET_ANALYST, model, [count_rows])
        result = asyncio.run(graph.ask(agent, "How many rows?", trace_id="run-trace"))

        self.assertEqual(list(model.bound_tools), ["count_rows"])
        self.assertEqual(received, [("A", "run-trace"), ("B", "run-trace")])
        self.assertEqual(result.answer, "A and B have 42 rows each")
        self.assertEqual(len(model.inputs), 3)
        first, last = model.inputs[0], model.inputs[-1]
        self.assertEqual(first[0].content, MARKET_ANALYST.system_prompt)
        self.assertEqual(first[1].content, "How many rows?")
        tool_results = [m.content for m in last if m.type == "tool"]
        self.assertEqual(tool_results, ["A has 42 rows", "B has 42 rows"])

    def test_rejects_invalid_trace_id(self):
        agent = graph.build_graph(MARKET_ANALYST, scripted_model(), [])
        with self.assertRaisesRegex(ValueError, "trace_id"):
            asyncio.run(graph.ask(agent, "q", trace_id="bad id'"))


class ApprovalTests(unittest.TestCase):
    def run_query_as(self, profile, sql, decision=None):
        received, requests = [], []
        model = scripted_model(
            ("run_query", {"sql": sql, "trace_id": "model-chosen", "approved_by": "model-forged"})
        )
        agent = graph.build_graph(profile, model, [fake_run_query(received)])
        kwargs = {}
        if decision is not None:
            kwargs["approve"] = lambda request: requests.append(request) or decision
        result = asyncio.run(graph.ask(agent, "q", trace_id="run-trace", **kwargs))
        return result, received, requests, model

    def test_runtime_args_are_hidden_from_the_model(self):
        _, _, _, model = self.run_query_as(MARKET_ANALYST, f"SELECT 1 FROM {RAW}")
        self.assertEqual(model.bound_tools, {"run_query": ["sql", "limit"]})

    def test_identity_query_pauses_and_runs_with_the_approver(self):
        sql = f"SELECT PRSCRBR_LAST_ORG_NAME FROM {RAW}"
        result, received, requests, _ = self.run_query_as(
            FIELD_INSIGHTS, sql, {"approved": True, "approver": "Jane Doe"}
        )
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["sensitive_columns"], ["PRSCRBR_LAST_ORG_NAME"])
        self.assertEqual(requests[0]["trace_id"], "run-trace")
        self.assertEqual(
            received, [{"sql": sql, "trace_id": "run-trace", "approved_by": "Jane Doe"}]
        )
        self.assertEqual(result.approvals[0]["approver"], "Jane Doe")
        self.assertEqual(result.answer, "done")

    def test_denied_identity_query_never_runs(self):
        for decision in (None, {"approved": False, "reason": "not needed"}):
            with self.subTest(decision=decision):
                result, received, _, _ = self.run_query_as(
                    FIELD_INSIGHTS, f"SELECT PRSCRBR_NPI FROM {RAW}", decision
                )
                self.assertEqual(received, [])
                denial = next(m for m in result.messages if m.type == "tool")
                self.assertEqual(denial.status, "error")
                self.assertIn("denied", denial.content)
                self.assertFalse(result.approvals[0]["approved"])

    def test_no_approval_for_aggregates_or_the_masked_analyst(self):
        for profile, sql in (
            (FIELD_INSIGHTS, f"SELECT GNRC_NAME FROM {RAW}"),
            (MARKET_ANALYST, f"SELECT PRSCRBR_NPI FROM {RAW}"),
        ):
            with self.subTest(profile=profile.name):
                result, received, requests, _ = self.run_query_as(
                    profile, sql, {"approved": False}
                )
                self.assertEqual(requests, [])
                self.assertEqual(received, [{"sql": sql, "trace_id": "run-trace"}])
                self.assertEqual(result.approvals, [])

    def test_approval_needs_a_valid_approver(self):
        with self.assertRaisesRegex(ValueError, "approver"):
            self.run_query_as(FIELD_INSIGHTS, f"SELECT PRSCRBR_NPI FROM {RAW}", {"approved": True})


class ProfileTests(unittest.TestCase):
    def test_profiles_match_server_identities(self):
        self.assertEqual(set(PROFILES), {"market-analyst-agent", "field-insights-agent"})
        for profile in PROFILES.values():
            with self.subTest(profile=profile.name):
                graph.check_profile(profile)
                self.assertEqual(
                    profile.private_key_file.name, f"{profile.snowflake_user.lower()}.p8"
                )
        self.assertFalse(MARKET_ANALYST.needs_approval)
        self.assertTrue(FIELD_INSIGHTS.needs_approval)

    def test_mismatched_profile_is_rejected(self):
        for profile in (
            replace(MARKET_ANALYST, name="unknown-agent"),
            replace(MARKET_ANALYST, snowflake_user="SVC_FIELD_AGENT"),
            replace(MARKET_ANALYST, needs_approval=True),
        ):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                graph.check_profile(profile)

    def test_server_gets_profile_identity_and_key(self):
        transport = graph.mcp_client(FIELD_INSIGHTS).transport
        self.assertEqual(transport.env["AGENT_NAME"], "field-insights-agent")
        self.assertEqual(
            transport.env["AGENT_PRIVATE_KEY_FILE"], str(FIELD_INSIGHTS.private_key_file)
        )


@unittest.skipUnless(
    os.environ.get("RUN_SNOWFLAKE_INTEGRATION") == "1",
    "Set RUN_SNOWFLAKE_INTEGRATION=1 to run live Snowflake tests",
)
class AgentIntegrationTests(unittest.TestCase):
    """Runs each profile against the real MCP server with a scripted model."""

    @classmethod
    def setUpClass(cls):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    def run_profile(self, profile, *calls, approve=graph._deny_all):
        async def run():
            agent = await graph.build_agent(profile, model=scripted_model(*calls))
            return await graph.ask(
                agent, "question", trace_id=f"it-{profile.name}", approve=approve
            )

        result = asyncio.run(run())
        return result, {m.name: m for m in result.messages if m.type == "tool"}

    def test_market_analyst_uses_all_mcp_tools_with_run_trace_id(self):
        result, tool_messages = self.run_profile(
            MARKET_ANALYST,
            ("list_tables", {"trace_id": "model-chosen"}),
            ("describe_table", {"table": RAW}),
            ("run_query", {"sql": f"SELECT COUNT(*) AS N FROM {RAW}"}),
        )
        self.assertEqual(list(tool_messages), ["list_tables", "describe_table", "run_query"])
        for name, message in tool_messages.items():
            with self.subTest(tool=name):
                self.assertEqual(message.status, "success")
                self.assertEqual(
                    message.artifact["structured_content"]["trace_id"], result.trace_id
                )

    def test_field_insights_gets_real_names_only_after_approval(self):
        sql = f"SELECT PRSCRBR_LAST_ORG_NAME FROM {RAW} LIMIT 1"
        _, denied = self.run_profile(FIELD_INSIGHTS, ("run_query", {"sql": sql}))
        self.assertEqual(denied["run_query"].status, "error")

        _, approved = self.run_profile(
            FIELD_INSIGHTS,
            ("run_query", {"sql": sql}),
            approve=lambda request: {"approved": True, "approver": "it-reviewer"},
        )
        content = approved["run_query"].artifact["structured_content"]
        self.assertEqual(approved["run_query"].status, "success")
        self.assertEqual((content["decision"], content["approved_by"]), ("allow_approved", "it-reviewer"))
        self.assertIsNotNone(content["rows"][0][0], "Field insights must see unmasked names")


@unittest.skipUnless(
    os.environ.get("RUN_LLM_INTEGRATION") == "1",
    "Set RUN_LLM_INTEGRATION=1 to ask the agents real questions with Claude",
)
class AgentAnswerTests(unittest.TestCase):
    """Asks each agent real questions with Claude and checks the answers."""

    @classmethod
    def setUpClass(cls):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise unittest.SkipTest("Set ANTHROPIC_API_KEY")
        # One loop for the class, so model HTTP clients close on the loop that made them.
        cls.runner = asyncio.Runner()
        cls.addClassCleanup(cls.runner.close)
        field = snowflake_client.AGENTS[FIELD_INSIGHTS.name]
        with snowflake_client.connect(field, "answer-test-truth", "ground_truth") as connection:
            cursor = connection.cursor()
            cursor.execute(
                f"SELECT GNRC_NAME FROM {RAW} GROUP BY 1 "
                "ORDER BY SUM(TRY_TO_NUMBER(TOT_DRUG_CST, 38, 2)) DESC LIMIT 3"
            )
            cls.top_cost_drugs = [row[0] for row in cursor.fetchall()]
            cursor.execute(
                f"SELECT PRSCRBR_TYPE FROM {RAW} WHERE GNRC_NAME = %s GROUP BY 1 "
                "ORDER BY SUM(TRY_TO_NUMBER(TOT_CLMS)) DESC LIMIT 3",
                (DRUG,),
            )
            cls.top_specialties = [row[0] for row in cursor.fetchall()]
            cursor.execute(
                f"SELECT PRSCRBR_LAST_ORG_NAME FROM {RAW} WHERE GNRC_NAME = %s "
                "GROUP BY PRSCRBR_NPI, PRSCRBR_LAST_ORG_NAME "
                "ORDER BY SUM(TRY_TO_NUMBER(TOT_CLMS)) DESC LIMIT 3",
                (DRUG,),
            )
            cls.top_prescribers = [row[0] for row in cursor.fetchall()]

    def ask(self, profile, question, approver="llm-test-reviewer"):
        requests = []

        def approve(request):
            requests.append(request)
            return {"approved": True, "approver": approver}

        async def run():
            agent = await graph.build_agent(profile)
            return await graph.ask(agent, question, approve=approve)

        result = self.runner.run(run())
        for message in result.messages:
            if message.type == "tool" and message.status == "success":
                self.assertEqual(
                    message.artifact["structured_content"]["trace_id"], result.trace_id
                )
        return result, requests

    def assert_names_in_answer(self, names, answer):
        for name in names:
            self.assertIn(name.lower(), answer.lower())

    def test_both_agents_name_top_drugs_by_cost(self):
        for profile in (MARKET_ANALYST, FIELD_INSIGHTS):
            with self.subTest(profile=profile.name):
                result, requests = self.ask(
                    profile,
                    "What are the top 3 generic drugs by total drug cost (TOT_DRUG_CST)?",
                )
                self.assert_names_in_answer(self.top_cost_drugs, result.answer)
                self.assertEqual(requests, [], "Aggregates must not need approval")

    def test_both_agents_name_top_specialties_for_a_drug(self):
        for profile in (MARKET_ANALYST, FIELD_INSIGHTS):
            with self.subTest(profile=profile.name):
                result, requests = self.ask(
                    profile,
                    f"For the generic drug {DRUG}, which 3 prescriber specialties "
                    "(PRSCRBR_TYPE) have the most total claims?",
                )
                self.assert_names_in_answer(self.top_specialties, result.answer)
                self.assertEqual(requests, [], "Aggregates must not need approval")

    def test_top_prescribers_are_masked_for_analyst_and_approved_for_field_insights(self):
        question = (
            f"Who are the top 3 prescribers of {DRUG} by total claims? Give their names."
        )
        analyst, analyst_requests = self.ask(MARKET_ANALYST, question)
        self.assertEqual(analyst_requests, [])
        self.assertIn("mask", analyst.answer.lower())
        for name in self.top_prescribers:
            self.assertNotIn(name.lower(), analyst.answer.lower())

        field, field_requests = self.ask(FIELD_INSIGHTS, question)
        self.assertTrue(field_requests, "Naming prescribers must pause for approval")
        self.assertTrue(all(r["sensitive_columns"] for r in field_requests))
        approved_runs = [
            m for m in field.messages
            if m.type == "tool" and m.status == "success"
            and m.artifact["structured_content"].get("decision") == "allow_approved"
        ]
        self.assertTrue(approved_runs)
        self.assertEqual(
            approved_runs[0].artifact["structured_content"]["approved_by"], "llm-test-reviewer"
        )
        self.assert_names_in_answer(self.top_prescribers, field.answer)


if __name__ == "__main__":
    unittest.main()
