"""Open Snowflake connections as the calling agent's own service account."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import snowflake.connector
from snowflake.connector import SnowflakeConnection

WAREHOUSE = "AGENT_WH"
DATABASE = "AGENT_OBSERVABILITY"
STATEMENT_TIMEOUT_SECONDS = 60
DEFAULT_KEY_DIR = Path.home() / ".snowflake" / "agent-audit-trail"


@dataclass(frozen=True)
class AgentIdentity:
    name: str
    user: str
    role: str
    # How this agent may see sensitive columns: Snowflake-masked values, or only
    # after a human approval (not yet implemented, so such queries are denied).
    sensitive_access: Literal["masked", "approval_required"]


AGENTS = {
    agent.name: agent
    for agent in (
        AgentIdentity(
            "market-analyst-agent", "SVC_ANALYST_AGENT", "ANALYST_AGENT_ROLE", "masked"
        ),
        AgentIdentity(
            "field-insights-agent", "SVC_FIELD_AGENT", "FIELD_AGENT_ROLE", "approval_required"
        ),
    )
}


@lru_cache(maxsize=1)
def current_agent() -> AgentIdentity:
    """Return the agent this server process was started for (AGENT_NAME)."""
    name = os.environ.get("AGENT_NAME", "")
    try:
        return AGENTS[name]
    except KeyError:
        raise ValueError(
            f"Set AGENT_NAME to one of: {', '.join(sorted(AGENTS))}"
        ) from None


def query_tag(
    agent: AgentIdentity,
    trace_id: str,
    tool: str,
    approved_by: str | None = None,
    approval_id: str | None = None,
) -> str:
    tag = {"agent": agent.name, "trace_id": trace_id, "tool": tool}
    if approved_by:
        tag["approved_by"] = approved_by
        # Reviewer names are self-declared, not authenticated.
        tag["approver_verified"] = False
    if approval_id:
        tag["approval_id"] = approval_id
    return json.dumps(tag, separators=(",", ":"))


def default_key_file(user: str) -> Path:
    key_dir = Path(os.environ.get("AGENT_KEY_DIR") or DEFAULT_KEY_DIR)
    return key_dir / f"{user.lower()}.p8"


def connect(
    agent: AgentIdentity,
    trace_id: str,
    tool: str,
    approved_by: str | None = None,
    approval_id: str | None = None,
) -> SnowflakeConnection:
    account = os.environ.get("SNOWFLAKE_ACCOUNT")
    if not account:
        raise ValueError("Set SNOWFLAKE_ACCOUNT")
    configured_key = os.environ.get("AGENT_PRIVATE_KEY_FILE")
    key_path = Path(configured_key) if configured_key else default_key_file(agent.user)
    if not key_path.is_file():
        raise ValueError(f"Private key for {agent.user} not found: {key_path}")
    return snowflake.connector.connect(
        account=account,
        user=agent.user,
        role=agent.role,
        warehouse=WAREHOUSE,
        database=DATABASE,
        authenticator="SNOWFLAKE_JWT",
        private_key_file=str(key_path),
        session_parameters={
            "QUERY_TAG": query_tag(agent, trace_id, tool, approved_by, approval_id),
            "STATEMENT_TIMEOUT_IN_SECONDS": STATEMENT_TIMEOUT_SECONDS,
        },
        login_timeout=30,
        network_timeout=120,
    )
