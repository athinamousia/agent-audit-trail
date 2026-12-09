"""Build a LangGraph agent for a profile, using tools from the governed MCP server.

The agent is a loop around the language model:

    START -> model --(tool calls)--> tools --(results)--> model -> ... -> END

The model gets the question and the available tools, decides which tool to
call, gets the tool result back, and repeats until it has enough to answer.
For profiles that need approval, a query touching prescriber identity columns
pauses the run (a LangGraph interrupt). The pause is stored as a pending
approval, and the run resumes from its checkpoint when a reviewer approves or
denies it, from this process or another one.

    $env:PYTHONPATH = "backend\\src"
    uv run python -m agents.graph ask --profile field-insights-agent "Who prescribes the most Lisinopril?"
    uv run python -m agents.graph approvals
    uv run python -m agents.graph approve <approval id>
"""

import argparse
import asyncio
import getpass
import inspect
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, NotRequired, TypedDict

from dotenv import load_dotenv
from fastmcp.client import Client
from fastmcp.client.transports import StdioTransport
from langchain.mcp import MCPAdapter
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from opentelemetry.trace import Span, SpanKind

from agents.profiles import PROFILES, AgentProfile, get_profile
from mcp_server.approvals import (
    PENDING,
    Decision,
    DecisionReader,
    DecisionWriter,
    PendingRequest,
    RequestStore,
    StatePaths,
    new_request,
    request_status,
    state_paths,
)
from mcp_server.snowflake_client import AGENTS
from mcp_server.tools import (
    DEFAULT_ROW_LIMIT,
    TRACE_ID_PATTERN,
    QueryRejected,
    plan_query,
)
from telemetry import tracing as otel
from telemetry.tracing import configure_tracing, traced

DEFAULT_MODEL = "claude-sonnet-5-5"
RECURSION_LIMIT = 25
SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[3]
# Tool arguments the runtime sets; the model never sees or chooses them.
RUNTIME_ARGS = ("trace_id", "approval_id")
COMPLETED = "completed"
PENDING_APPROVAL = "pending_approval"
# Recorded as the decider when a denial has no named reviewer.
NO_REVIEWER = "no-reviewer"

ToolExecutor = Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]


class ApprovalRequest(TypedDict):
    agent: str
    trace_id: str
    sql: str
    sensitive_columns: list[str]
    tables: list[str]
    approval_id: NotRequired[str]
    requested_by: NotRequired[str | None]
    expires_at: NotRequired[str]


class ApprovalDecision(TypedDict):
    approved: bool
    # Self-declared reviewer name; required to approve.
    approver: NotRequired[str]
    reason: NotRequired[str]
    approval_id: NotRequired[str]


Approver = Callable[[ApprovalRequest], ApprovalDecision | Awaitable[ApprovalDecision]]


@dataclass(frozen=True)
class RunContext:
    trace_id: str


@dataclass(frozen=True)
class AgentResult:
    trace_id: str
    # Empty while the run is waiting for approval.
    answer: str
    messages: list[AnyMessage]
    status: str = COMPLETED
    pending: list[PendingRequest] = field(default_factory=list)
    # Requests and decisions settled by `ask`'s approve callback.
    approvals: list[dict[str, Any]] = field(default_factory=list)


def check_profile(profile: AgentProfile) -> None:
    """Fail fast if a profile disagrees with the identity the MCP server enforces."""
    identity = AGENTS.get(profile.name)
    if identity is None:
        raise ValueError(f"MCP server has no agent named {profile.name!r}")
    if identity.user != profile.snowflake_user:
        raise ValueError(f"{profile.name} runs as {identity.user}, not {profile.snowflake_user}")
    if (identity.sensitive_access == "approval_required") != profile.needs_approval:
        raise ValueError(f"{profile.name} needs_approval does not match the server policy")


def mcp_client(profile: AgentProfile, decisions_db: Path | None = None) -> Client:
    # The MCP client passes only a minimal environment to the server, so add
    # what the server needs. It reads SNOWFLAKE_ACCOUNT from .env itself.
    env = {
        "AGENT_NAME": profile.name,
        "AGENT_PRIVATE_KEY_FILE": str(profile.private_key_file),
        "PYTHONPATH": str(SRC_DIR),
        # The server checks approvals against this database, read-only.
        "AGENT_DECISIONS_DB": str(decisions_db or state_paths().decisions_db),
        # Tracing settings, so the server's spans join this agent's traces.
        **otel.tracing_env(),
    }
    if os.environ.get("SNOWFLAKE_ACCOUNT"):
        env["SNOWFLAKE_ACCOUNT"] = os.environ["SNOWFLAKE_ACCOUNT"]
    # keep_alive reuses one server process for every tool call this agent makes.
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env=env,
        cwd=str(ROOT_DIR),
        keep_alive=True,
    )
    return Client(transport)


def default_model() -> BaseChatModel:
    return ChatAnthropic(model=os.environ.get("AGENT_MODEL") or DEFAULT_MODEL)


def _hide_runtime_args(tool: BaseTool) -> BaseTool:
    schema = tool.args_schema
    if not isinstance(schema, dict):
        return tool
    properties = {k: v for k, v in schema.get("properties", {}).items() if k not in RUNTIME_ARGS}
    required = [k for k in schema.get("required", []) if k not in RUNTIME_ARGS]
    return tool.model_copy(
        update={"args_schema": {**schema, "properties": properties, "required": required}}
    )


def _approval_request(profile: AgentProfile, args: dict[str, Any]) -> ApprovalRequest | None:
    """Describe a run_query call that needs approval, or return None."""
    try:
        plan = plan_query(
            str(args.get("sql", "")),
            AGENTS[profile.name],
            int(args.get("limit", DEFAULT_ROW_LIMIT)),
        )
    except (QueryRejected, TypeError, ValueError):
        return None  # The server rejects it with a reason the model can act on.
    if not plan.sensitive_columns:
        return None
    return {
        "agent": profile.name,
        "trace_id": args["trace_id"],
        "sql": plan.sql,
        "sensitive_columns": list(plan.sensitive_columns),
        "tables": list(plan.tables),
    }


def _record_tool_result(span: Span, result: ToolMessage | Command) -> None:
    if not isinstance(result, ToolMessage):
        return
    if result.status == "error":
        otel.record_error(span, "tool_error")
    content = (result.artifact or {}).get("structured_content") if isinstance(result.artifact, dict) else None
    if isinstance(content, dict):
        tables = content.get("tables")
        if tables and isinstance(tables[0], dict):  # list_tables returns table records.
            tables = [f"{t.get('schema')}.{t.get('name')}" for t in tables]
        elif not tables and content.get("table"):
            tables = [content["table"]]
        otel.set_attributes(
            span,
            {
                otel.DECISION: content.get("decision"),
                otel.TABLES: tables,
                otel.SENSITIVE_COLUMNS: content.get("sensitive_columns"),
                otel.ROWS_RETURNED: content.get("row_count"),
                otel.APPROVED_BY: content.get("approved_by"),
                otel.APPROVED_BY_SELF_DECLARED: content.get("approved_by_self_declared"),
            },
        )


def _runtime_args(tool_call: dict[str, Any], trace_id: str) -> dict[str, Any]:
    args = {k: v for k, v in tool_call["args"].items() if k not in RUNTIME_ARGS}
    args["trace_id"] = trace_id
    return args


def _merge(current: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    return {**current, **update}


class AgentState(MessagesState):
    # Reviewer decisions by tool call ID, for queries that needed approval.
    decisions: Annotated[dict[str, ApprovalDecision], _merge]


def _review_node(profile: AgentProfile):
    async def review(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        """Pause once for every identity query in the model's turn, before any tool runs."""
        if not profile.needs_approval:
            return {}
        decided = state.get("decisions") or {}
        requests = []
        for call in state["messages"][-1].tool_calls:
            if call["name"] != "run_query" or call["id"] in decided:
                continue
            request = _approval_request(profile, _runtime_args(call, runtime.context.trace_id))
            if request is not None:
                requests.append({**request, "tool_call_id": call["id"]})
        if not requests:
            return {}
        with traced(
            "review_tool_calls",
            attributes={
                otel.AGENT: profile.name,
                otel.TRACE_ID: runtime.context.trace_id,
                otel.APPROVAL: "pending",
                otel.SENSITIVE_COLUMNS: sorted({c for r in requests for c in r["sensitive_columns"]}),
                otel.TABLES: sorted({t for r in requests for t in r["tables"]}),
                "audit.approval.requests": len(requests),
            },
            # A pause for approval is not a failure; the node runs again on resume.
            passthrough=(GraphBubbleUp,),
        ) as span:
            # Resumes with {tool call ID: decision} for every request.
            decisions: dict[str, ApprovalDecision] = interrupt(requests)
            approved = sum(1 for r in requests if decisions.get(r["tool_call_id"], {}).get("approved"))
            otel.set_attributes(
                span,
                {
                    otel.APPROVAL: "decided",
                    "audit.approval.approved": approved,
                    "audit.approval.denied": len(requests) - approved,
                },
            )
        return {"decisions": {r["tool_call_id"]: decisions.get(r["tool_call_id"]) for r in requests}}

    return review


def _tool_call_handler(profile: AgentProfile):
    async def handle(request: ToolCallRequest, execute: ToolExecutor) -> ToolMessage | Command:
        tool_call = request.tool_call
        with traced(
            f"execute_tool {tool_call['name']}",
            attributes={
                otel.OPERATION: "execute_tool",
                otel.AGENT: profile.name,
                otel.TOOL: tool_call["name"],
                otel.TOOL_CALL_ID: tool_call.get("id"),
            },
        ) as span:
            args = _runtime_args(tool_call, request.runtime.context.trace_id)
            span.set_attribute(otel.TRACE_ID, args["trace_id"])
            if profile.needs_approval and tool_call["name"] == "run_query":
                approval = _approval_request(profile, args)
                if approval is not None:
                    # The review node has already paused for this call and stored the decision.
                    decision = ((request.state or {}).get("decisions") or {}).get(tool_call["id"])
                    if not decision or not decision.get("approved"):
                        span.set_attribute(otel.APPROVAL, "denied")
                        otel.record_error(span, "approval_denied")
                        reason = (decision or {}).get("reason") or "it was not reviewed"
                        return ToolMessage(
                            content=f"A human reviewer denied this query ({reason}). It was not run.",
                            name=tool_call["name"],
                            tool_call_id=tool_call["id"],
                            status="error",
                        )
                    otel.set_attributes(
                        span,
                        {
                            otel.APPROVAL: "approved",
                            otel.APPROVED_BY: decision["approver"],
                            otel.APPROVED_BY_SELF_DECLARED: True,
                            otel.APPROVAL_ID: decision["approval_id"],
                        },
                    )
                    # The MCP server looks the approval up and checks it itself.
                    args["approval_id"] = decision["approval_id"]
            result = await execute(request.override(tool_call={**tool_call, "args": args}))
            _record_tool_result(span, result)
            return result

    return handle


def _model_name(model: BaseChatModel) -> str:
    return getattr(model, "model", None) or getattr(model, "model_name", None) or type(model).__name__


def build_graph(
    profile: AgentProfile,
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    tools = [_hide_runtime_args(tool) for tool in tools]
    model_with_tools = model.bind_tools(tools)
    model_name = _model_name(model)
    provider = "anthropic" if isinstance(model, ChatAnthropic) else model._llm_type

    async def call_model(state: AgentState) -> dict[str, list[AnyMessage]]:
        with traced(
            f"chat {model_name}",
            kind=SpanKind.CLIENT,
            attributes={
                otel.OPERATION: "chat",
                otel.AGENT: profile.name,
                otel.MODEL: model_name,
                otel.PROVIDER: provider,
            },
        ) as span:
            # The conversation holds the question and every earlier tool result.
            response = await model_with_tools.ainvoke(
                [SystemMessage(profile.system_prompt), *state["messages"]]
            )
            usage = getattr(response, "usage_metadata", None) or {}
            stop_reason = response.response_metadata.get("stop_reason")
            otel.set_attributes(
                span,
                {
                    otel.INPUT_TOKENS: usage.get("input_tokens"),
                    otel.OUTPUT_TOKENS: usage.get("output_tokens"),
                    otel.FINISH_REASONS: [stop_reason] if stop_reason else None,
                    otel.REQUESTED_TOOLS: [call["name"] for call in getattr(response, "tool_calls", [])],
                },
            )
        return {"messages": [response]}

    builder = StateGraph(AgentState, context_schema=RunContext)
    builder.add_node("model", call_model)
    builder.add_node("review", _review_node(profile))
    builder.add_node("tools", ToolNode(tools, awrap_tool_call=_tool_call_handler(profile)))
    builder.add_edge(START, "model")
    # Tool calls go through review to the tools node; a reply without tool calls ends the run.
    builder.add_conditional_edges("model", tools_condition, {"tools": "review", END: END})
    builder.add_edge("review", "tools")
    builder.add_edge("tools", "model")
    # A checkpointer lets a run pause for approval and resume where it stopped.
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), name=profile.name)


async def build_agent(
    profile: AgentProfile,
    *,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    decisions_db: Path | None = None,
) -> CompiledStateGraph:
    """Return a working agent for a profile, with its MCP tools loaded.

    Use the agent on the event loop that built it; its MCP server process
    stays up for reuse and exits with the program. Pass a persistent
    `checkpointer` so that runs paused for approval survive a restart, and the
    `decisions_db` its MCP server should check approvals against (default:
    from `AGENT_STATE_DIR`).
    """
    check_profile(profile)
    tools = await MCPAdapter(mcp_client(profile, decisions_db)).list_tools()
    return build_graph(profile, model or default_model(), tools, checkpointer=checkpointer)


def _deny_all(request: ApprovalRequest) -> ApprovalDecision:
    return {"approved": False, "reason": "no reviewer is available"}


def _run_config(trace_id: str) -> dict[str, Any]:
    return {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": trace_id}}


def approval_request(request: PendingRequest) -> ApprovalRequest:
    return {
        "approval_id": request.id,
        "agent": request.agent,
        "trace_id": request.trace_id,
        "sql": request.sql,
        "sensitive_columns": request.sensitive_columns,
        "tables": request.tables,
        "requested_by": request.requested_by,
        "expires_at": request.expires_at,
    }


async def _run(
    agent: CompiledStateGraph,
    payload: dict[str, Any] | Command,
    *,
    requests: RequestStore,
    trace_id: str | None,
    requested_by: str | None,
    resumed: Sequence[tuple[PendingRequest, Decision]] = (),
) -> AgentResult:
    """Run the graph until it answers or pauses, recording each pause as approval requests."""
    with traced(
        f"invoke_agent {agent.name}",
        attributes={otel.OPERATION: "invoke_agent", otel.AGENT: agent.name, "audit.resumed": bool(resumed)},
        # A resumed run continues the trace of the run that paused.
        parent=resumed[0][0].trace_context if resumed else None,
    ) as span:
        trace_id = trace_id or otel.current_trace_id() or str(uuid.uuid4())
        span.set_attribute(otel.TRACE_ID, trace_id)
        if not TRACE_ID_PATTERN.fullmatch(trace_id):
            raise ValueError("trace_id must be 1-128 characters of letters, digits, or ._:-")
        for request, decision in resumed:
            span.add_event(
                "approval",
                {
                    otel.APPROVAL_ID: request.id,
                    otel.APPROVAL: decision.status,
                    otel.REVIEWER: decision.reviewer,
                    otel.REVIEWER_SELF_DECLARED: not decision.reviewer_verified,
                    otel.SENSITIVE_COLUMNS: request.sensitive_columns,
                    otel.APPROVAL_EXPIRES_AT: decision.expires_at,
                },
            )
        config = _run_config(trace_id)
        earlier = len((await agent.aget_state(config)).values.get("messages", []))
        state = await agent.ainvoke(payload, config, context=RunContext(trace_id=trace_id))
        pending = [
            requests.add(
                new_request(
                    id=str(uuid.uuid4()),
                    interrupt_id=item.id,
                    tool_call_id=request["tool_call_id"],
                    agent=agent.name,
                    trace_id=trace_id,
                    sql=request["sql"],
                    sensitive_columns=request["sensitive_columns"],
                    tables=request["tables"],
                    trace_context=otel.trace_context(),
                    requested_by=requested_by,
                )
            )
            for item in state.get("__interrupt__") or ()
            for request in item.value
        ]
        messages = state["messages"]
        usage = [m.usage_metadata for m in messages[earlier:] if getattr(m, "usage_metadata", None)]
        otel.set_attributes(
            span,
            {
                otel.INPUT_TOKENS: sum(u.get("input_tokens", 0) for u in usage) if usage else None,
                otel.OUTPUT_TOKENS: sum(u.get("output_tokens", 0) for u in usage) if usage else None,
                "audit.tool_calls": sum(1 for m in messages[earlier:] if m.type == "tool"),
                "audit.pending_approvals": len(pending),
                otel.REQUESTED_BY: requested_by,
            },
        )
    return AgentResult(
        trace_id=trace_id,
        answer="" if pending else messages[-1].text,
        messages=messages,
        status=PENDING_APPROVAL if pending else COMPLETED,
        pending=pending,
    )


async def start(
    agent: CompiledStateGraph,
    question: str,
    *,
    requests: RequestStore,
    trace_id: str | None = None,
    requested_by: str | None = None,
) -> AgentResult:
    """Ask a question. The run either answers or pauses with approval requests.

    The trace ID defaults to the OpenTelemetry trace ID when tracing is on, so
    Snowflake query tags and audit lines match the exported trace. It also
    identifies the run's checkpoint, which `resume` continues. `requested_by`
    is the user asking; they cannot approve their own requests.
    """
    if trace_id and requests.waiting(trace_id):
        raise ValueError(f"Run {trace_id} is waiting for approval; decide it first")
    return await _run(
        agent,
        {"messages": [HumanMessage(question)]},
        requests=requests,
        trace_id=trace_id,
        requested_by=requested_by,
    )


async def resume(
    agent: CompiledStateGraph,
    trace_id: str,
    *,
    requests: RequestStore,
    decisions: DecisionReader,
) -> AgentResult:
    """Continue a paused run once a reviewer has decided all of its requests.

    Decisions are only read here; the approver records them with `DecisionWriter`.
    An approved query runs with its approval ID, which the MCP server checks; a
    denied one never runs, and the model is told it was denied.
    """
    waiting = requests.waiting(trace_id)
    if not waiting:
        raise ValueError(f"Run {trace_id} is not waiting for approval")
    if any(r.agent != agent.name for r in waiting):
        raise ValueError(f"Run {trace_id} belongs to {waiting[0].agent}, not {agent.name}")
    found = decisions.get_many([r.id for r in waiting])
    undecided = [r for r in waiting if r.id not in found]
    if undecided:
        messages = (await agent.aget_state(_run_config(trace_id))).values.get("messages", [])
        return AgentResult(
            trace_id=trace_id, answer="", messages=messages, status=PENDING_APPROVAL, pending=undecided
        )
    # Each pause resumes with the decisions for all of its requests, by tool call ID.
    payload: dict[str, dict[str, ApprovalDecision]] = {}
    for r in waiting:
        d = found[r.id]
        payload.setdefault(r.interrupt_id, {})[r.tool_call_id] = (
            {"approved": True, "approval_id": r.id, "approver": d.reviewer}
            if d.approved
            else {"approved": False, "approval_id": r.id, "reason": d.reason or "no reason given"}
        )
    result = await _run(
        agent,
        Command(resume=payload),
        requests=requests,
        trace_id=trace_id,
        requested_by=waiting[0].requested_by,
        resumed=[(r, found[r.id]) for r in waiting],
    )
    requests.mark_resumed([r.id for r in waiting])
    return result


async def ask(
    agent: CompiledStateGraph,
    question: str,
    *,
    trace_id: str | None = None,
    approve: Approver = _deny_all,
    requested_by: str | None = None,
    paths: StatePaths | None = None,
) -> AgentResult:
    """Ask a question and settle any approval requests right away with `approve`.

    `approve` plays the reviewer: it is called for each request and returns a
    decision, which is recorded like an `approve`/`deny` command would. By
    default requests are denied. State is kept in `paths` (default: from
    `AGENT_STATE_DIR`), which must be the state the agent's MCP server reads.
    """
    paths = paths or state_paths()
    requests = RequestStore(paths.requests_db)
    writer = DecisionWriter(paths.decisions_db)
    try:
        result = await start(
            agent, question, requests=requests, trace_id=trace_id, requested_by=requested_by
        )
        decided: list[dict[str, Any]] = []
        while result.status == PENDING_APPROVAL:
            for request in result.pending:
                summary = approval_request(request)
                decision = approve(summary)
                if inspect.isawaitable(decision):
                    decision = await decision
                approved = bool(decision.get("approved"))
                writer.record(
                    request,
                    approved=approved,
                    reviewer=decision.get("approver") or ("" if approved else NO_REVIEWER),
                    reason=decision.get("reason"),
                )
                decided.append({**summary, **decision})
            result = await resume(
                agent, result.trace_id, requests=requests, decisions=DecisionReader(paths.decisions_db)
            )
    finally:
        writer.close()
        requests.close()
    return replace(result, approvals=decided)


@dataclass
class RunState:
    """Persistent state for paused runs: the agent's requests and checkpoints, and decisions."""

    paths: StatePaths
    requests: RequestStore
    checkpointer: BaseCheckpointSaver

    @property
    def decisions(self) -> DecisionReader:
        return DecisionReader(self.paths.decisions_db)


@asynccontextmanager
async def persistent_state(root: Path | None = None):
    """Open the state kept under `root` (default `AGENT_STATE_DIR` or `.agent_state`)."""
    paths = state_paths(root)
    requests = RequestStore(paths.requests_db)
    try:
        async with AsyncSqliteSaver.from_conn_string(str(paths.checkpoints_db)) as saver:
            yield RunState(paths, requests, saver)
    finally:
        requests.close()


def _request_span(user: str | None, agent_name: str, operation: str):
    return traced(
        "request",
        kind=SpanKind.SERVER,
        attributes={otel.AGENT: agent_name, otel.END_USER: user, "audit.request": operation},
    )


async def handle_request(
    profile_name: str,
    question: str,
    *,
    user: str | None = None,
    trace_id: str | None = None,
    approve: Approver | None = _deny_all,
    state: RunState | None = None,
) -> AgentResult:
    """Serve one question end to end: build the profile's agent and ask it.

    With `approve=None` the run stops at the first approval and returns its
    pending requests; `state` must then be given, so the run can be resumed by
    `handle_decision`, from this process or another one.
    """
    if approve is None and state is None:
        raise ValueError("Pass approve, or a state for pending approvals")
    with _request_span(user, profile_name, "ask"):
        agent = await build_agent(
            get_profile(profile_name),
            checkpointer=state.checkpointer if state else None,
            decisions_db=state.paths.decisions_db if state else None,
        )
        if approve is None:
            return await start(
                agent, question, requests=state.requests, trace_id=trace_id, requested_by=user
            )
        return await ask(
            agent,
            question,
            trace_id=trace_id,
            approve=approve,
            requested_by=user,
            paths=state.paths if state else None,
        )


async def handle_decision(
    approval_id: str,
    *,
    approved: bool,
    reviewer: str,
    reason: str | None = None,
    state: RunState,
) -> AgentResult:
    """Serve one approve or deny request: record the decision, then resume the run.

    This is the approver's entry point and the only code that writes decisions.
    """
    request = state.requests.get(approval_id)
    with _request_span(reviewer, request.agent, "approve" if approved else "deny") as span:
        otel.set_attributes(
            span,
            {
                otel.APPROVAL_ID: approval_id,
                otel.TRACE_ID: request.trace_id,
                otel.REVIEWER: reviewer,
                otel.REVIEWER_SELF_DECLARED: True,
                otel.REQUESTED_BY: request.requested_by,
            },
        )
        writer = DecisionWriter(state.paths.decisions_db)
        try:
            decision = writer.record(request, approved=approved, reviewer=reviewer, reason=reason)
        finally:
            writer.close()
        otel.set_attributes(
            span, {otel.APPROVAL: decision.status, otel.APPROVAL_EXPIRES_AT: decision.expires_at}
        )
        agent = await build_agent(
            get_profile(request.agent),
            checkpointer=state.checkpointer,
            decisions_db=state.paths.decisions_db,
        )
        return await resume(
            agent, request.trace_id, requests=state.requests, decisions=state.decisions
        )


def console_approver(request: ApprovalRequest) -> ApprovalDecision:
    """Ask the person at the terminal to decide a sensitive query."""
    print(
        f"\n{request['agent']} wants to run a query touching "
        f"{', '.join(request['sensitive_columns'])} (trace {request['trace_id']}, "
        f"asked by {request['requested_by'] or 'unknown'}, expires {request['expires_at']}):\n"
        f"  {request['sql']}",
        file=sys.stderr,
    )
    answer = input("Approve? [y/N] ").strip().lower()
    reviewer = input("Reviewer name (self-declared): ").strip()
    if answer in ("y", "yes"):
        return {"approved": True, "approver": reviewer}
    return {"approved": False, "approver": reviewer or NO_REVIEWER, "reason": "denied at the console"}


def _print_result(result: AgentResult) -> None:
    if result.status == PENDING_APPROVAL:
        for request in result.pending:
            print(
                f"Waiting for approval {request.id} (expires {request.expires_at}): "
                f"{request.agent} wants to read {', '.join(request.sensitive_columns)}\n  {request.sql}"
            )
        print("Approve or deny with: python -m agents.graph approve|deny <id> --reviewer <name>")
    else:
        print(result.answer)
    print(f"trace_id: {result.trace_id}", file=sys.stderr)


async def _cli(args: argparse.Namespace) -> None:
    async with persistent_state() as state:
        if args.command == "approvals":
            all_requests = state.requests.list()
            decisions = state.decisions.get_many([r.id for r in all_requests])
            shown = 0
            for r in all_requests:
                decision = decisions.get(r.id)
                status = request_status(r, decision)
                if not args.all and status != PENDING:
                    continue
                shown += 1
                by = f" by {decision.reviewer} (self-declared)" if decision else ""
                print(
                    f"{r.id}  {status}{by}  {r.agent}  asked by {r.requested_by or 'unknown'}  "
                    f"trace {r.trace_id}  expires {r.expires_at}\n"
                    f"  columns: {', '.join(r.sensitive_columns)}\n  {r.sql}"
                )
            if not shown:
                print("No approvals." if args.all else "No pending approvals.")
            return
        if args.command == "ask":
            result = await handle_request(
                args.profile,
                args.question,
                user=getpass.getuser(),
                trace_id=args.trace_id,
                approve=console_approver if args.interactive else None,
                state=state,
            )
        else:
            result = await handle_decision(
                args.approval_id,
                approved=args.command == "approve",
                reviewer=args.reviewer,
                reason=getattr(args, "reason", None),
                state=state,
            )
        _print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Snowflake agents and review their approvals.")
    commands = parser.add_subparsers(dest="command", required=True)
    ask_cmd = commands.add_parser("ask", help="ask an agent a question")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--profile", choices=sorted(PROFILES), default="market-analyst-agent")
    ask_cmd.add_argument("--trace-id")
    ask_cmd.add_argument(
        "--interactive", action="store_true", help="approve or deny at the terminal instead of later"
    )
    list_cmd = commands.add_parser("approvals", help="list pending approvals")
    list_cmd.add_argument("--all", action="store_true", help="include decided approvals")
    for name in ("approve", "deny"):
        decide_cmd = commands.add_parser(name, help=f"{name} a pending approval and resume its run")
        decide_cmd.add_argument("approval_id")
        decide_cmd.add_argument(
            "--reviewer", required=True, help="your name; recorded as self-declared, not verified"
        )
        if name == "deny":
            decide_cmd.add_argument("--reason")
    args = parser.parse_args()
    load_dotenv(ROOT_DIR / ".env")
    configure_tracing("agent-audit-agent")
    try:
        asyncio.run(_cli(args))
    except (KeyError, ValueError) as exc:
        parser.exit(1, f"error: {exc.args[0] if exc.args else exc}\n")


if __name__ == "__main__":
    main()
