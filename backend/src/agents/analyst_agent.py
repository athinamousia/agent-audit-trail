"""LangGraph analyst agent that uses the governed Snowflake MCP tools.

The tools are loaded from the MCP server through langchain-mcp-adapters. For
example:
    $env:PYTHONPATH = "backend\\src"
    uv run python -m agents.analyst_agent "Which drugs have the most claims?"
"""

import argparse
import asyncio
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from langchain_mcp_adapters.sessions import StdioConnection
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from mcp_server.tools import TRACE_ID_PATTERN

AGENT_NAME = "analyst_agent"
SERVER_NAME = "snowflake"
DEFAULT_MODEL = "claude-sonnet-5-5"
RECURSION_LIMIT = 25
SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[3]

SYSTEM_PROMPT = (
    "You are a data analyst answering questions about Medicare Part D "
    "prescribing data in Snowflake. Use list_tables and describe_table to "
    "find the right columns before writing SQL, then use run_query with a "
    "single read-only SELECT. Prefer aggregates over raw rows. Prescriber "
    "identity columns are masked for you; do not try to identify individual "
    "prescribers. The trace ID is added to tool calls automatically. If a "
    "query is rejected, explain why instead of trying to work around it."
)

ToolHandler = Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]]


@dataclass(frozen=True)
class AgentResult:
    trace_id: str
    answer: str
    messages: list[AnyMessage]


def trace_id_interceptor(trace_id: str):
    """Force every MCP tool call in a run to carry the run's trace ID."""

    async def intercept(request: MCPToolCallRequest, handler: ToolHandler) -> MCPToolCallResult:
        return await handler(request.override(args={**request.args, "trace_id": trace_id}))

    return intercept


def server_connection() -> StdioConnection:
    # The MCP client passes only a minimal environment to the server, so add
    # what the server needs. It reads SNOWFLAKE_ACCOUNT from .env itself.
    env = {"AGENT_NAME": AGENT_NAME, "PYTHONPATH": str(SRC_DIR)}
    for key in ("SNOWFLAKE_ACCOUNT", "AGENT_KEY_DIR"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "mcp_server.server"],
        "env": env,
        "cwd": str(ROOT_DIR),
    }


def default_model() -> BaseChatModel:
    return ChatAnthropic(model=os.environ.get("AGENT_MODEL") or DEFAULT_MODEL)


def build_graph(model: BaseChatModel, tools: Sequence[BaseTool]) -> CompiledStateGraph:
    model_with_tools = model.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict[str, list[AnyMessage]]:
        response = await model_with_tools.ainvoke(
            [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        )
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


async def ask(
    question: str, *, trace_id: str | None = None, model: BaseChatModel | None = None
) -> AgentResult:
    """Answer one question, with all Snowflake access tagged by one trace ID."""
    trace_id = trace_id or str(uuid.uuid4())
    if not TRACE_ID_PATTERN.fullmatch(trace_id):
        raise ValueError("trace_id must be 1-128 characters of letters, digits, or ._:-")
    model = model or default_model()
    client = MultiServerMCPClient({SERVER_NAME: server_connection()})
    # One session per run keeps a single server process for all tool calls.
    async with client.session(SERVER_NAME) as session:
        tools = await load_mcp_tools(
            session,
            server_name=SERVER_NAME,
            tool_interceptors=[trace_id_interceptor(trace_id)],
        )
        graph = build_graph(model, tools)
        state = await graph.ainvoke(
            {"messages": [HumanMessage(question)]},
            {"recursion_limit": RECURSION_LIMIT},
        )
    messages = state["messages"]
    return AgentResult(trace_id=trace_id, answer=messages[-1].text, messages=messages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--trace-id")
    args = parser.parse_args()
    load_dotenv(ROOT_DIR / ".env")
    result = asyncio.run(ask(args.question, trace_id=args.trace_id))
    print(result.answer)
    print(f"\ntrace_id: {result.trace_id}", file=sys.stderr)


if __name__ == "__main__":
    main()
