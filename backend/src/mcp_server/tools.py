"""MCP tools that query Snowflake under per-agent governance and auditing."""

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import sqlglot
from mcp.server.mcpserver.exceptions import ToolError
from opentelemetry.trace import SpanKind
from snowflake.connector.errors import Error as SnowflakeError
from sqlglot import exp
from sqlglot.errors import ParseError, SqlglotError

from mcp_server.approvals import (
    APPROVAL_ID_PATTERN,
    DecisionReader,
    check_approval,
    decisions_db,
)
from mcp_server.snowflake_client import DATABASE, AgentIdentity, connect, current_agent
from telemetry import tracing as otel
from telemetry.tracing import traced

SENSITIVE_COLUMNS = frozenset(
    {"PRSCRBR_NPI", "PRSCRBR_LAST_ORG_NAME", "PRSCRBR_FIRST_NAME"}
)
DEFAULT_ROW_LIMIT = 100
MAX_ROW_LIMIT = 1000
ALL_COLUMNS = "*"

ALLOW = "allow"
ALLOW_MASKED = "allow_masked"
ALLOW_APPROVED = "allow_approved"
DENY_APPROVAL_REQUIRED = "deny_approval_required"
DENY_APPROVAL_INVALID = "deny_approval_invalid"

AUDIT_LOGGER = logging.getLogger("agent_audit")
TRACE_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}")
IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
FORBIDDEN_NODES = (exp.DML, exp.DDL, exp.Command, exp.Drop, exp.Into)


class QueryRejected(ToolError):
    """The request was refused by governance before reaching Snowflake."""


@dataclass(frozen=True)
class QueryPlan:
    sql: str
    tables: tuple[str, ...]
    columns: tuple[str, ...]
    sensitive_columns: tuple[str, ...]
    decision: str
    row_limit: int


def plan_query(sql: str, agent: AgentIdentity, row_limit: int) -> QueryPlan:
    """Validate a query and work out what it touches, the decision, and the SQL to run."""
    try:
        statements = sqlglot.parse(sql, read="snowflake")
    except SqlglotError as exc:
        detail = exc.errors[0]["description"] if isinstance(exc, ParseError) and exc.errors else exc
        raise QueryRejected(f"SQL could not be parsed: {detail}") from None
    statements = [statement for statement in statements if statement is not None]
    if len(statements) != 1:
        raise QueryRejected("Submit exactly one SELECT statement")
    tree = statements[0]
    if not isinstance(tree, exp.Query) or any(tree.find_all(*FORBIDDEN_NODES)):
        raise QueryRejected("Only read-only SELECT queries are allowed")

    tables = _referenced_tables(tree)
    columns = _referenced_columns(tree)
    if ALL_COLUMNS in columns:
        sensitive = SENSITIVE_COLUMNS
    else:
        sensitive = SENSITIVE_COLUMNS.intersection(columns)
    return QueryPlan(
        sql=_apply_row_limit(tree, row_limit).sql(dialect="snowflake"),
        tables=tables,
        columns=tuple(sorted(columns)),
        sensitive_columns=tuple(sorted(sensitive)),
        decision=decide(agent, sensitive),
        row_limit=row_limit,
    )


def decide(agent: AgentIdentity, sensitive_columns: frozenset[str] | set[str]) -> str:
    """The decision before any approval; `run_query` upgrades it with a valid approval."""
    if not sensitive_columns:
        return ALLOW
    if agent.sensitive_access == "masked":
        return ALLOW_MASKED
    return DENY_APPROVAL_REQUIRED


def _referenced_tables(tree: exp.Expression) -> tuple[str, ...]:
    cte_names = {cte.alias_or_name.upper() for cte in tree.find_all(exp.CTE)}
    tables = set()
    for table in tree.find_all(exp.Table):
        if not table.name or (not table.db and table.name.upper() in cte_names):
            continue
        parts = (table.catalog, table.db, table.name)
        tables.add(".".join(part.upper() for part in parts if part))
    return tuple(sorted(tables))


def _referenced_columns(tree: exp.Expression) -> set[str]:
    columns = {
        column.name.upper()
        for column in tree.find_all(exp.Column)
        if not isinstance(column.this, exp.Star)
    }
    # SELECT *, t.*, and positional references ($1) can expose any column, so
    # treat them as touching every column. COUNT(*) reads no column values.
    if any(not isinstance(star.parent, exp.Count) for star in tree.find_all(exp.Star)):
        columns.add(ALL_COLUMNS)
    if any(tree.find_all(exp.Parameter, exp.Placeholder)):
        columns.add(ALL_COLUMNS)
    return columns


def _apply_row_limit(tree: exp.Query, row_limit: int) -> exp.Query:
    existing = tree.args.get("limit")
    if (
        isinstance(existing, exp.Limit)
        and isinstance(existing.expression, exp.Literal)
        and existing.expression.is_int
        and int(existing.expression.this) <= row_limit
    ):
        return tree
    return tree.limit(row_limit)


def _resolve_trace_id(trace_id: str | None) -> str:
    if trace_id is None:
        return str(uuid.uuid4())
    if not TRACE_ID_PATTERN.fullmatch(trace_id):
        raise QueryRejected("trace_id must be 1-128 characters of letters, digits, or ._:-")
    return trace_id


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@contextmanager
def _audited(tool: str, agent: AgentIdentity, trace_id: str) -> Iterator[dict[str, Any]]:
    """Audit one tool call: a JSON audit line plus a span with the same facts."""
    event: dict[str, Any] = {
        "event": "mcp_tool_call",
        "tool": tool,
        "agent": agent.name,
        "snowflake_user": agent.user,
        "trace_id": trace_id,
    }
    start = time.perf_counter()
    with traced(
        f"snowflake.query {tool}",
        kind=SpanKind.CLIENT,
        attributes={
            otel.DB_SYSTEM: "snowflake",
            otel.DB_NAMESPACE: DATABASE,
            otel.AGENT: agent.name,
            otel.SNOWFLAKE_USER: agent.user,
            otel.SNOWFLAKE_ROLE: agent.role,
            otel.TOOL: tool,
            otel.TRACE_ID: trace_id,
        },
        passthrough=(ToolError,),
    ) as span:
        try:
            yield event
        except QueryRejected as exc:
            event.update(status="rejected", error=str(exc))
            otel.record_error(span, "rejected")
            raise
        except SnowflakeError as exc:
            event.update(status="error", error=type(exc).__name__, error_code=exc.errno)
            otel.record_error(span, exc)
            raise ToolError(f"Snowflake error: {exc}") from exc
        except Exception as exc:
            event.update(status="error", error=type(exc).__name__)
            raise
        else:
            event["status"] = "ok"
        finally:
            event["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            event["timestamp"] = datetime.now(UTC).isoformat()
            AUDIT_LOGGER.info(json.dumps(event, default=str))
            otel.set_attributes(
                span,
                {
                    otel.TABLES: event.get("tables"),
                    otel.COLUMNS: event.get("columns"),
                    otel.SENSITIVE_COLUMNS: event.get("sensitive_columns"),
                    otel.DECISION: event.get("decision"),
                    otel.APPROVED_BY: event.get("approved_by"),
                    otel.APPROVED_BY_SELF_DECLARED: event.get("approved_by_self_declared"),
                    otel.APPROVAL_ID: event.get("approval_id"),
                    otel.APPROVAL_EXPIRES_AT: event.get("approval_expires_at"),
                    otel.ROWS_RETURNED: event.get("row_count"),
                    otel.QUERY_ID: event.get("query_id"),
                    otel.STATUS: event["status"],
                    "snowflake.error_code": event.get("error_code"),
                },
            )


def list_tables(trace_id: str | None = None) -> dict[str, Any]:
    """List the tables and views this agent can access in AGENT_OBSERVABILITY.

    Args:
        trace_id: Optional ID that links this call to an agent trace; generated if omitted.
    """
    agent = current_agent()
    trace_id = _resolve_trace_id(trace_id)
    with _audited("list_tables", agent, trace_id) as event:
        with connect(agent, trace_id, "list_tables") as connection:
            cursor = connection.cursor()
            cursor.execute(
                f"SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE "
                f"FROM {DATABASE}.INFORMATION_SCHEMA.TABLES "
                f"WHERE TABLE_SCHEMA <> 'INFORMATION_SCHEMA' ORDER BY 1, 2"
            )
            rows = cursor.fetchall()
            event["query_id"] = cursor.sfqid
        event["row_count"] = len(rows)
    return {
        "trace_id": trace_id,
        "tables": [
            {"schema": schema, "name": name, "type": table_type}
            for schema, name, table_type in rows
        ],
    }


def describe_table(table: str, trace_id: str | None = None) -> dict[str, Any]:
    """Describe a table's columns and flag the sensitive ones.

    Args:
        table: SCHEMA.TABLE or AGENT_OBSERVABILITY.SCHEMA.TABLE.
        trace_id: Optional ID that links this call to an agent trace; generated if omitted.
    """
    agent = current_agent()
    trace_id = _resolve_trace_id(trace_id)
    with _audited("describe_table", agent, trace_id) as event:
        parts = [part.upper() for part in table.split(".")]
        if len(parts) == 3 and parts[0] == DATABASE:
            parts = parts[1:]
        if len(parts) != 2 or not all(IDENTIFIER_PATTERN.fullmatch(p) for p in parts):
            raise QueryRejected(f"Name a table as SCHEMA.TABLE in {DATABASE}")
        schema, name = parts
        event["tables"] = [f"{DATABASE}.{schema}.{name}"]
        with connect(agent, trace_id, "describe_table") as connection:
            cursor = connection.cursor()
            cursor.execute(
                f"SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE "
                f"FROM {DATABASE}.INFORMATION_SCHEMA.COLUMNS "
                f"WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s ORDER BY ORDINAL_POSITION",
                (schema, name),
            )
            rows = cursor.fetchall()
            event["query_id"] = cursor.sfqid
        event["row_count"] = len(rows)
        if not rows:
            raise QueryRejected(f"{schema}.{name} does not exist or is not accessible")
    return {
        "trace_id": trace_id,
        "table": f"{DATABASE}.{schema}.{name}",
        "columns": [
            {
                "name": column,
                "type": data_type,
                "nullable": nullable == "YES",
                "sensitive": column in SENSITIVE_COLUMNS,
            }
            for column, data_type, nullable in rows
        ],
    }


def run_query(
    sql: str,
    trace_id: str | None = None,
    limit: int = DEFAULT_ROW_LIMIT,
    approval_id: str | None = None,
) -> dict[str, Any]:
    """Run one read-only SELECT as this agent's own Snowflake service account.

    The query is checked, its tables and columns are recorded, sensitive-column
    access is decided by policy, and results are capped at `limit` rows (max 1000).

    Args:
        sql: A single SELECT statement in Snowflake SQL.
        trace_id: Optional ID that links this call to an agent trace; generated if omitted.
        limit: Maximum rows to return (1-1000, default 100).
        approval_id: Approval for a sensitive query. Set by the agent runtime
            after a reviewer decides, never by the model.
    """
    agent = current_agent()
    trace_id = _resolve_trace_id(trace_id)
    with _audited("run_query", agent, trace_id) as event:
        event["sql_sha256"] = hashlib.sha256(sql.encode()).hexdigest()
        if not 1 <= limit <= MAX_ROW_LIMIT:
            raise QueryRejected(f"limit must be between 1 and {MAX_ROW_LIMIT}")
        if approval_id is not None and not APPROVAL_ID_PATTERN.fullmatch(approval_id):
            raise QueryRejected("approval_id must be 1-64 letters, digits, or -")
        plan = plan_query(sql, agent, limit)
        event.update(
            tables=list(plan.tables),
            columns=list(plan.columns),
            sensitive_columns=list(plan.sensitive_columns),
            decision=plan.decision,
            row_limit=plan.row_limit,
        )
        approval = None
        if plan.decision == DENY_APPROVAL_REQUIRED and approval_id is not None:
            # Check the reviewer's decision ourselves (read-only); the client only names it.
            event["approval_id"] = approval_id
            approval = DecisionReader(decisions_db()).get(approval_id)
            problem = check_approval(approval, agent=agent.name, trace_id=trace_id, sql=plan.sql)
            if problem:
                event["decision"] = DENY_APPROVAL_INVALID
                raise QueryRejected(f"Approval {approval_id} {problem}; the query was not run")
            plan = replace(plan, decision=ALLOW_APPROVED)
            event.update(
                decision=ALLOW_APPROVED,
                approved_by=approval.reviewer,
                approved_by_self_declared=not approval.reviewer_verified,
                approval_expires_at=approval.expires_at,
            )
        if plan.decision == DENY_APPROVAL_REQUIRED:
            raise QueryRejected(
                "Query touches sensitive columns "
                f"({', '.join(plan.sensitive_columns)}) and requires human approval"
            )
        approver = approval.reviewer if approval else None
        with connect(
            agent,
            trace_id,
            "run_query",
            approved_by=approver,
            approval_id=approval_id if approval else None,
        ) as connection:
            cursor = connection.cursor()
            cursor.execute(plan.sql)
            rows = cursor.fetchmany(plan.row_limit)
            columns = [column.name for column in cursor.description]
            event["query_id"] = cursor.sfqid
        event["row_count"] = len(rows)
    return {
        "trace_id": trace_id,
        "decision": plan.decision,
        "approved_by": approver,
        "approved_by_self_declared": (not approval.reviewer_verified) if approval else None,
        "approval_id": approval_id if approval else None,
        "tables": list(plan.tables),
        "sensitive_columns": list(plan.sensitive_columns),
        "columns": columns,
        "rows": [[_json_safe(value) for value in row] for row in rows],
        "row_count": len(rows),
        "row_limit": plan.row_limit,
    }
