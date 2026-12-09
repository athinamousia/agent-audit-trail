"""Start the governed Snowflake MCP server for one agent identity.

Run one server process per agent, for example:
    $env:PYTHONPATH = "backend\\src"; $env:AGENT_NAME = "market-analyst-agent"
    uv run python -m mcp_server.server
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from mcp_server import tools
from mcp_server.snowflake_client import current_agent
from telemetry.tracing import configure_tracing


def build_server() -> MCPServer:
    agent = current_agent()
    server = MCPServer(
        name="agent-audit-trail",
        instructions=(
            f"Snowflake access for {agent.name}. Queries run as {agent.user}; only "
            "single SELECT statements are allowed, results are row-limited, and "
            "every call is audited. Pass a trace_id to link calls to your trace."
        ),
    )
    for tool in (tools.list_tables, tools.describe_table, tools.run_query):
        server.tool()(tool)
    return server


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    configure_tracing("agent-audit-mcp-server")
    # stdout carries the MCP protocol, so all logs go to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    logging.getLogger("snowflake").setLevel(logging.WARNING)
    build_server().run("stdio")


if __name__ == "__main__":
    main()
