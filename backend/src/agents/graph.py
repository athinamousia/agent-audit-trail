"""Build a LangGraph agent for a profile, using tools from the governed MCP server.

The agent is a loop around the language model:

    START -> model --(tool calls)--> tools --(results)--> model -> ... -> END

The model gets the question and the available tools, decides which tool to
call, gets the tool result back, and repeats until it has enough to answer.
For profiles that need approval, a query touching prescriber identity columns
pauses the run (a LangGraph interrupt) until a human approves or denies it.

    $env:PYTHONPATH = "backend\\src"
    uv run python -m agents.graph --profile field-insights-agent "Who prescribes the most Lisinopril?"
"""

import argparse
import asyncio
import getpass
import inspect
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NotRequired, TypedDict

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
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt

from agents.profiles import PROFILES, AgentProfile, get_profile
from mcp_server.snowflake_client import AGENTS
from mcp_server.tools import (
    APPROVER_PATTERN,
    DEFAULT_ROW_LIMIT,
    TRACE_ID_PATTERN,
    QueryRejected,
    plan_query,
)

DEFAULT_MODEL = "claude-sonnet-5-5"
RECURSION_LIMIT = 25
SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[3]
# Tool arguments the runtime sets; the model never sees or chooses them.
RUNTIME_ARGS = ("trace_id", "approved_by")

ToolExecutor = Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]


class ApprovalRequest(TypedDict):
    agent: str
    trace_id: str
    sql: str
    sensitive_columns: list[str]
    tables: list[str]


class ApprovalDecision(TypedDict):
    approved: bool
    approver: NotRequired[str]
    reason: NotRequired[str]


Approver = Callable[[ApprovalRequest], ApprovalDecision | Awaitable[ApprovalDecision]]


@dataclass(frozen=True)
class RunContext:
    trace_id: str


@dataclass(frozen=True)
class AgentResult:
    trace_id: str
    answer: str
    messages: list[AnyMessage]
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


def mcp_client(profile: AgentProfile) -> Client:
    # The MCP client passes only a minimal environment to the server, so add
    # what the server needs. It reads SNOWFLAKE_ACCOUNT from .env itself.
    env = {
        "AGENT_NAME": profile.name,
        "AGENT_PRIVATE_KEY_FILE": str(profile.private_key_file),
        "PYTHONPATH": str(SRC_DIR),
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


def _tool_call_handler(profile: AgentProfile):
    async def handle(request: ToolCallRequest, execute: ToolExecutor) -> ToolMessage | Command:
        tool_call = request.tool_call
        args = {k: v for k, v in tool_call["args"].items() if k not in RUNTIME_ARGS}
        args["trace_id"] = request.runtime.context.trace_id
        if profile.needs_approval and tool_call["name"] == "run_query":
            approval = _approval_request(profile, args)
            if approval is not None:
                decision: ApprovalDecision = interrupt(approval)
                if not decision.get("approved"):
                    reason = decision.get("reason") or "no reason given"
                    return ToolMessage(
                        content=f"A human reviewer denied this query ({reason}). It was not run.",
                        name=tool_call["name"],
                        tool_call_id=tool_call["id"],
                        status="error",
                    )
                args["approved_by"] = decision["approver"]
        return await execute(request.override(tool_call={**tool_call, "args": args}))

    return handle


def build_graph(
    profile: AgentProfile,
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    tools = [_hide_runtime_args(tool) for tool in tools]
    model_with_tools = model.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict[str, list[AnyMessage]]:
        # The conversation holds the question and every earlier tool result.
        response = await model_with_tools.ainvoke(
            [SystemMessage(profile.system_prompt), *state["messages"]]
        )
        return {"messages": [response]}

    builder = StateGraph(MessagesState, context_schema=RunContext)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools, awrap_tool_call=_tool_call_handler(profile)))
    builder.add_edge(START, "model")
    # Tool calls go to the tools node; a reply without tool calls ends the run.
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    # A checkpointer lets a run pause for approval and resume where it stopped.
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), name=profile.name)


async def build_agent(
    profile: AgentProfile, *, model: BaseChatModel | None = None
) -> CompiledStateGraph:
    """Return a working agent for a profile, with its MCP tools loaded.

    Use the agent on the event loop that built it; its MCP server process
    stays up for reuse and exits with the program.
    """
    check_profile(profile)
    tools = await MCPAdapter(mcp_client(profile)).list_tools()
    return build_graph(profile, model or default_model(), tools)


def _deny_all(request: ApprovalRequest) -> ApprovalDecision:
    return {"approved": False, "reason": "no reviewer is available"}


async def _decide(approve: Approver, request: ApprovalRequest) -> ApprovalDecision:
    decision = approve(request)
    if inspect.isawaitable(decision):
        decision = await decision
    if decision.get("approved"):
        approver = decision.get("approver", "")
        if not APPROVER_PATTERN.fullmatch(approver):
            raise ValueError("An approval needs an approver of 1-64 letters, digits, spaces, or ._@-")
    return decision


async def ask(
    agent: CompiledStateGraph,
    question: str,
    *,
    trace_id: str | None = None,
    approve: Approver = _deny_all,
) -> AgentResult:
    """Run one question, with all Snowflake access tagged by one trace ID.

    `approve` is called for each query that needs human approval and returns
    the reviewer's decision. By default such queries are denied.
    """
    trace_id = trace_id or str(uuid.uuid4())
    if not TRACE_ID_PATTERN.fullmatch(trace_id):
        raise ValueError("trace_id must be 1-128 characters of letters, digits, or ._:-")
    config = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": trace_id}}
    context = RunContext(trace_id=trace_id)
    payload: dict[str, Any] | Command = {"messages": [HumanMessage(question)]}
    approvals: list[dict[str, Any]] = []
    while True:
        state = await agent.ainvoke(payload, config, context=context)
        pending = state.get("__interrupt__") or ()
        if not pending:
            break
        answers = {}
        for item in pending:
            decision = await _decide(approve, item.value)
            approvals.append({**item.value, **decision})
            answers[item.id] = decision
        payload = Command(resume=answers)
    messages = state["messages"]
    return AgentResult(
        trace_id=trace_id, answer=messages[-1].text, messages=messages, approvals=approvals
    )


def console_approver(request: ApprovalRequest) -> ApprovalDecision:
    """Ask the person at the terminal to approve a sensitive query."""
    print(
        f"\n{request['agent']} wants to run a query touching "
        f"{', '.join(request['sensitive_columns'])} (trace {request['trace_id']}):\n"
        f"  {request['sql']}",
        file=sys.stderr,
    )
    answer = input("Approve? [y/N] ").strip().lower()
    if answer in ("y", "yes"):
        return {"approved": True, "approver": getpass.getuser()}
    return {"approved": False, "reason": "denied at the console"}


async def _main(profile_name: str, question: str, trace_id: str | None) -> AgentResult:
    agent = await build_agent(get_profile(profile_name))
    return await ask(agent, question, trace_id=trace_id, approve=console_approver)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a Snowflake agent a question.")
    parser.add_argument("question")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="market-analyst-agent")
    parser.add_argument("--trace-id")
    args = parser.parse_args()
    load_dotenv(ROOT_DIR / ".env")
    result = asyncio.run(_main(args.profile, args.question, args.trace_id))
    print(result.answer)
    print(f"trace_id: {result.trace_id}", file=sys.stderr)


if __name__ == "__main__":
    main()
