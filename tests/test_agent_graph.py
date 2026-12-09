import asyncio
import gc
import os
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

from dotenv import load_dotenv
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import StructuredTool, tool
from pydantic import Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from agents import graph  # noqa: E402
from agents.profiles import FIELD_INSIGHTS, MARKET_ANALYST, PROFILES  # noqa: E402
from mcp_server import snowflake_client  # noqa: E402
from mcp_server.approvals import (  # noqa: E402
    APPROVAL_TTL,
    Decision,
    DecisionReader,
    DecisionWriter,
    RequestStore,
    check_approval,
    sql_hash,
    state_paths,
)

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
            "approval_id": {"type": "string"},
        },
        "required": ["sql"],
    }
    return StructuredTool(
        name="run_query", description="Run SQL", args_schema=schema, coroutine=run_query
    )


class IsolatedState(unittest.TestCase):
    """Gives each test its own approval state directory (AGENT_STATE_DIR)."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state_dir = Path(directory.name)
        patcher = patch.dict(os.environ, {"AGENT_STATE_DIR": str(self.state_dir)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.paths = state_paths(self.state_dir)


class AgentLoopTests(IsolatedState):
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


class ApprovalTests(IsolatedState):
    def run_query_as(self, profile, sql, decision=None, requested_by=None, trace_id="run-trace"):
        received, requests = [], []
        model = scripted_model(
            ("run_query", {"sql": sql, "trace_id": "model-chosen", "approval_id": "model-forged"})
        )
        agent = graph.build_graph(profile, model, [fake_run_query(received)])
        kwargs = {}
        if decision is not None:
            kwargs["approve"] = lambda request: requests.append(request) or decision
        result = asyncio.run(
            graph.ask(agent, "q", trace_id=trace_id, requested_by=requested_by, **kwargs)
        )
        return result, received, requests, model

    def test_runtime_args_are_hidden_from_the_model(self):
        _, _, _, model = self.run_query_as(MARKET_ANALYST, f"SELECT 1 FROM {RAW}")
        self.assertEqual(model.bound_tools, {"run_query": ["sql", "limit"]})

    def test_identity_query_pauses_and_runs_with_the_approval_id(self):
        sql = f"SELECT PRSCRBR_LAST_ORG_NAME FROM {RAW}"
        result, received, requests, _ = self.run_query_as(
            FIELD_INSIGHTS, sql, {"approved": True, "approver": "Jane Doe"}, requested_by="alice"
        )
        (request,) = requests
        self.assertEqual(request["sensitive_columns"], ["PRSCRBR_LAST_ORG_NAME"])
        self.assertEqual((request["trace_id"], request["requested_by"]), ("run-trace", "alice"))
        # The model's forged approval ID is replaced by the real one.
        self.assertEqual(
            received, [{"sql": sql, "trace_id": "run-trace", "approval_id": request["approval_id"]}]
        )
        decision = DecisionReader(self.paths.decisions_db).get(request["approval_id"])
        self.assertEqual((decision.reviewer, decision.reviewer_verified), ("Jane Doe", False))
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

    def test_approval_needs_a_reviewer_and_cannot_be_self_approval(self):
        sql = f"SELECT PRSCRBR_NPI FROM {RAW}"
        with self.assertRaisesRegex(ValueError, "reviewer name is required"):
            self.run_query_as(FIELD_INSIGHTS, sql, {"approved": True})
        with self.assertRaisesRegex(ValueError, "cannot approve"):
            self.run_query_as(
                FIELD_INSIGHTS,
                sql,
                {"approved": True, "approver": "Alice"},
                requested_by="alice",
                trace_id="run-trace-2",
            )


class PendingApprovalTests(IsolatedState):
    """The run pauses, the request is stored, the approver decides, and the run resumes."""

    SQL = f"SELECT PRSCRBR_LAST_ORG_NAME FROM {RAW}"

    def setUp(self):
        super().setUp()
        self.received: list[dict] = []
        # One event loop per test, as a long-running server would have.
        self.runner = asyncio.Runner()
        self.addCleanup(self.runner.close)
        self.requests = RequestStore(self.paths.requests_db)
        self.addCleanup(self.requests.close)
        self.decisions = DecisionReader(self.paths.decisions_db)

    def agent(self, model, checkpointer=None):
        return graph.build_graph(
            FIELD_INSIGHTS, model, [fake_run_query(self.received)], checkpointer=checkpointer
        )

    def paused_agent(self, *sql, requested_by="alice"):
        tool_calls = [
            {"name": "run_query", "args": {"sql": s}, "id": f"call-{i}"} for i, s in enumerate(sql)
        ]
        model = ScriptedModel(messages=iter([AIMessage("", tool_calls=tool_calls), AIMessage("done")]))
        agent = self.agent(model)
        result = self.runner.run(
            graph.start(
                agent, "q", requests=self.requests, trace_id="run-1", requested_by=requested_by
            )
        )
        return agent, result

    def decide(self, request, approved=True, reviewer="Jane Doe", **kwargs):
        """What the approve and deny commands do: record a decision with the writer."""
        writer = DecisionWriter(self.paths.decisions_db)
        try:
            return writer.record(request, approved=approved, reviewer=reviewer, **kwargs)
        finally:
            writer.close()

    def resume(self, agent):
        return self.runner.run(
            graph.resume(agent, "run-1", requests=self.requests, decisions=self.decisions)
        )

    def test_identity_query_pauses_and_stores_a_hashed_expiring_request(self):
        _, result = self.paused_agent(self.SQL)

        self.assertEqual((result.status, result.answer), (graph.PENDING_APPROVAL, ""))
        self.assertEqual(self.received, [], "The query must not run before approval")
        (pending,) = self.requests.list()
        self.assertEqual(result.pending, [pending])
        self.assertEqual(
            (pending.agent, pending.trace_id, pending.sensitive_columns, pending.tables, pending.requested_by),
            (FIELD_INSIGHTS.name, "run-1", ["PRSCRBR_LAST_ORG_NAME"], [RAW], "alice"),
        )
        self.assertEqual(pending.sql_hash, sql_hash(pending.sql))
        requested = datetime.fromisoformat(pending.requested_at)
        self.assertEqual(datetime.fromisoformat(pending.expires_at) - requested, APPROVAL_TTL)
        self.assertIsNone(self.decisions.get(pending.id))

    def test_approve_resumes_and_runs_the_query_with_its_approval(self):
        agent, result = self.paused_agent(self.SQL)
        request = result.pending[0]
        decision = self.decide(request)
        resumed = self.resume(agent)

        self.assertEqual((resumed.status, resumed.answer), (graph.COMPLETED, "done"))
        self.assertEqual(
            self.received, [{"sql": self.SQL, "trace_id": "run-1", "approval_id": request.id}]
        )
        self.assertEqual((decision.sql_hash, decision.reviewer_verified), (request.sql_hash, False))
        self.assertLessEqual(decision.expires_at, request.expires_at)
        self.assertIsNotNone(self.requests.get(request.id).resumed_at)

    def test_deny_resumes_without_running_the_query(self):
        agent, result = self.paused_agent(self.SQL)
        self.decide(result.pending[0], approved=False, reason="not needed")
        resumed = self.resume(agent)

        self.assertEqual(resumed.status, graph.COMPLETED)
        self.assertEqual(self.received, [])
        denial = next(m for m in resumed.messages if m.type == "tool")
        self.assertEqual(denial.status, "error")
        self.assertIn("not needed", denial.content)

    def test_run_resumes_after_a_restart_from_persistent_state(self):
        model = ScriptedModel(
            messages=iter(
                [AIMessage("", tool_calls=[{"name": "run_query", "args": {"sql": self.SQL}, "id": "c1"}])]
            )
        )

        async def first_process():
            async with graph.persistent_state(self.state_dir) as state:
                return await graph.start(
                    self.agent(model, state.checkpointer), "q", requests=state.requests, trace_id="run-1"
                )

        async def second_process(approval_id):
            # A new agent, model, store, and checkpointer, as after a restart.
            async with graph.persistent_state(self.state_dir) as state:
                self.decide(state.requests.get(approval_id))
                agent = self.agent(ScriptedModel(messages=iter([AIMessage("done")])), state.checkpointer)
                return await graph.resume(
                    agent, "run-1", requests=state.requests, decisions=state.decisions
                )

        paused = asyncio.run(first_process())
        self.assertEqual(paused.status, graph.PENDING_APPROVAL)
        resumed = asyncio.run(second_process(paused.pending[0].id))
        self.assertEqual((resumed.status, resumed.answer), (graph.COMPLETED, "done"))
        self.assertEqual(self.received[0]["approval_id"], paused.pending[0].id)

    def test_run_resumes_only_when_every_request_is_decided(self):
        other_sql = f"SELECT PRSCRBR_NPI FROM {RAW}"
        agent, result = self.paused_agent(self.SQL, other_sql)
        first, second = result.pending

        self.decide(first)
        waiting = self.resume(agent)
        self.assertEqual((waiting.status, waiting.pending), (graph.PENDING_APPROVAL, [second]))
        self.assertEqual(self.received, [])

        self.decide(second, approved=False)
        done = self.resume(agent)
        self.assertEqual(done.status, graph.COMPLETED)
        # Only the approved query ran, exactly once, with its own approval.
        self.assertEqual(
            self.received, [{"sql": self.SQL, "trace_id": "run-1", "approval_id": first.id}]
        )
        denial = next(m for m in done.messages if m.type == "tool" and m.status == "error")
        self.assertEqual(denial.tool_call_id, second.tool_call_id)

    def test_decisions_are_checked(self):
        agent, result = self.paused_agent(self.SQL)
        request = result.pending[0]
        with self.assertRaisesRegex(ValueError, "reviewer name is required"):
            self.decide(request, reviewer="")
        with self.assertRaisesRegex(ValueError, "cannot approve"):
            self.decide(request, reviewer="ALICE")
        with self.assertRaisesRegex(ValueError, "expired"):
            self.decide(request, at=datetime.fromisoformat(request.expires_at))
        with self.assertRaisesRegex(ValueError, "waiting for approval"):
            self.runner.run(graph.start(agent, "q2", requests=self.requests, trace_id="run-1"))
        analyst = graph.build_graph(MARKET_ANALYST, ScriptedModel(messages=iter([])), [])
        with self.assertRaisesRegex(ValueError, "belongs to"):
            self.runner.run(
                graph.resume(analyst, "run-1", requests=self.requests, decisions=self.decisions)
            )

        self.decide(request)
        with self.assertRaisesRegex(ValueError, "already been decided"):
            self.decide(request, approved=False)
        # A request whose SQL was changed after the hash was taken cannot be decided.
        tampered = replace(request, id="tampered", sql=request.sql.replace("LIMIT 100", "LIMIT 999"))
        with self.assertRaisesRegex(ValueError, "does not match its SQL"):
            self.decide(tampered)

    def test_agent_cannot_write_decisions(self):
        self.decide(self.paused_agent(self.SQL)[1].pending[0])
        db = self.decisions._connect()
        self.addCleanup(db.close)
        with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
            db.execute("UPDATE decisions SET approved = 1, reviewer = 'agent'")


class ApprovalCheckTests(unittest.TestCase):
    """`check_approval` is what the MCP server runs before an identity query."""

    def decision(self, **overrides):
        values = {
            "approval_id": "a1",
            "agent": FIELD_INSIGHTS.name,
            "trace_id": "t1",
            "sql_hash": sql_hash("SELECT 1"),
            "approved": True,
            "reviewer": "Jane Doe",
            "reviewer_verified": False,
            "requested_by": "alice",
            "reason": None,
            "decided_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:15:00+00:00",
        }
        return Decision(**{**values, **overrides})

    def check(self, decision, sql="SELECT 1", minute=5):
        return check_approval(
            decision,
            agent=FIELD_INSIGHTS.name,
            trace_id="t1",
            sql=sql,
            at=datetime(2026, 1, 1, 0, minute, tzinfo=UTC),
        )

    def test_only_a_matching_unexpired_approval_allows_the_query(self):
        self.assertIsNone(self.check(self.decision()))
        cases = {
            "was not found": self.check(None),
            "was denied": self.check(self.decision(approved=False)),
            "belongs to market-analyst-agent": self.check(self.decision(agent=MARKET_ANALYST.name)),
            "belongs to another run": self.check(self.decision(trace_id="t2")),
            "different query": self.check(self.decision(), sql="SELECT 2"),
            "expired": self.check(self.decision(), minute=15),
        }
        for expected, problem in cases.items():
            with self.subTest(expected=expected):
                self.assertIn(expected, problem)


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
class AgentIntegrationTests(IsolatedState):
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

    def test_stored_approval_is_resumed_by_a_later_request(self):
        sql = f"SELECT PRSCRBR_LAST_ORG_NAME FROM {RAW} LIMIT 1"
        models = iter(
            [
                scripted_model(("run_query", {"sql": sql})),
                ScriptedModel(messages=iter([AIMessage("done")])),
            ]
        )
        with patch.object(graph, "default_model", lambda: next(models)):

            async def ask_request():
                async with graph.persistent_state(self.state_dir) as state:
                    return await graph.handle_request(
                        FIELD_INSIGHTS.name, "q", user="alice", approve=None, state=state
                    )

            async def decide_request(approval_id, reviewer):
                async with graph.persistent_state(self.state_dir) as state:
                    return await graph.handle_decision(
                        approval_id, approved=True, reviewer=reviewer, state=state
                    )

            paused = asyncio.run(ask_request())
            self.assertEqual(paused.status, graph.PENDING_APPROVAL)
            request = paused.pending[0]
            self.assertEqual(
                (request.sensitive_columns, request.requested_by), (["PRSCRBR_LAST_ORG_NAME"], "alice")
            )
            with self.assertRaisesRegex(ValueError, "cannot approve"):
                asyncio.run(decide_request(request.id, "alice"))
            resumed = asyncio.run(decide_request(request.id, "it-reviewer"))

        self.assertEqual((resumed.status, resumed.trace_id), (graph.COMPLETED, paused.trace_id))
        (query,) = [m for m in resumed.messages if m.type == "tool"]
        content = query.artifact["structured_content"]
        self.assertEqual(
            (content["decision"], content["approved_by"], content["approved_by_self_declared"]),
            ("allow_approved", "it-reviewer", True),
        )
        self.assertEqual((content["approval_id"], content["trace_id"]), (request.id, paused.trace_id))
        self.assertIsNotNone(content["rows"][0][0])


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
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        patcher = patch.dict(os.environ, {"AGENT_STATE_DIR": directory.name})
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        # One loop for the class, so model HTTP clients close on the loop that made them.
        cls.runner = asyncio.Runner()
        cls.addClassCleanup(cls.runner.close)
        # Cleanups run last-in first-out: free the agents' HTTP clients while the loop is open.
        cls.addClassCleanup(gc.collect)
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
