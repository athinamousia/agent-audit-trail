"""Approval requests and decisions for queries that touch prescriber identity columns.

Two SQLite stores, each with one writer:

- Requests (`runs/requests.sqlite`): the agent records each query it pauses on,
  with a SHA-256 hash of the exact SQL and an expiry time.
- Decisions (`decisions/decisions.sqlite`): only the approver (the `approve` and
  `deny` commands, or an approval API) writes them, using `DecisionWriter`. The
  agent and the MCP server open this database read-only, using `DecisionReader`.

The MCP server runs an identity query only with an approved decision for the
same agent and trace, whose SQL hash matches the query it is about to run, and
which has not expired. Reviewer names are self-declared and stored as unverified.
"""

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

APPROVAL_TTL = timedelta(minutes=15)
PENDING = "pending"
APPROVED = "approved"
DENIED = "denied"
EXPIRED = "expired"
REVIEWER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._@-]{0,63}")
APPROVAL_ID_PATTERN = re.compile(r"[A-Za-z0-9-]{1,64}")
ROOT_DIR = Path(__file__).resolve().parents[3]

_REQUESTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    interrupt_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    sql TEXT NOT NULL,
    sql_hash TEXT NOT NULL,
    sensitive_columns TEXT NOT NULL,
    tables TEXT NOT NULL,
    trace_context TEXT NOT NULL,
    requested_by TEXT,
    requested_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    resumed_at TEXT
)
"""

_DECISIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    approval_id TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    sql_hash TEXT NOT NULL,
    approved INTEGER NOT NULL,
    reviewer TEXT NOT NULL,
    reviewer_verified INTEGER NOT NULL,
    requested_by TEXT,
    reason TEXT,
    decided_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
)
"""


def now() -> datetime:
    return datetime.now(UTC)


def sql_hash(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()


def check_reviewer(reviewer: str | None) -> str:
    if not reviewer or not REVIEWER_PATTERN.fullmatch(reviewer):
        raise ValueError("A reviewer name is required: 1-64 letters, digits, spaces, or ._@-")
    return reviewer


@dataclass(frozen=True)
class StatePaths:
    root: Path

    @property
    def requests_db(self) -> Path:
        return self.root / "runs" / "requests.sqlite"

    @property
    def checkpoints_db(self) -> Path:
        return self.root / "runs" / "checkpoints.sqlite"

    @property
    def decisions_db(self) -> Path:
        return self.root / "decisions" / "decisions.sqlite"


def state_paths(root: Path | None = None) -> StatePaths:
    return StatePaths(root or Path(os.environ.get("AGENT_STATE_DIR") or ROOT_DIR / ".agent_state"))


def decisions_db() -> Path:
    """The decisions database the MCP server checks approvals against."""
    configured = os.environ.get("AGENT_DECISIONS_DB")
    return Path(configured) if configured else state_paths().decisions_db


@dataclass(frozen=True)
class PendingRequest:
    id: str
    # The graph pause this request belongs to; one pause can hold several.
    interrupt_id: str
    # The model's run_query call that needs approval.
    tool_call_id: str
    agent: str
    trace_id: str
    sql: str
    sql_hash: str
    sensitive_columns: list[str]
    tables: list[str]
    # W3C trace context of the paused run, so the resumed run joins its trace.
    trace_context: dict[str, str]
    requested_by: str | None
    requested_at: str
    expires_at: str
    resumed_at: str | None = None

    def expired(self, at: datetime | None = None) -> bool:
        return (at or now()) >= datetime.fromisoformat(self.expires_at)


@dataclass(frozen=True)
class Decision:
    approval_id: str
    agent: str
    trace_id: str
    sql_hash: str
    approved: bool
    reviewer: str
    # Always False until reviewers authenticate; the name is self-declared.
    reviewer_verified: bool
    requested_by: str | None
    reason: str | None
    decided_at: str
    expires_at: str

    @property
    def status(self) -> str:
        return APPROVED if self.approved else DENIED


def new_request(
    *,
    id: str,
    interrupt_id: str,
    tool_call_id: str,
    agent: str,
    trace_id: str,
    sql: str,
    sensitive_columns: list[str],
    tables: list[str],
    trace_context: dict[str, str],
    requested_by: str | None,
) -> PendingRequest:
    requested_at = now()
    return PendingRequest(
        id=id,
        interrupt_id=interrupt_id,
        tool_call_id=tool_call_id,
        agent=agent,
        trace_id=trace_id,
        sql=sql,
        sql_hash=sql_hash(sql),
        sensitive_columns=sensitive_columns,
        tables=tables,
        trace_context=trace_context,
        requested_by=requested_by,
        requested_at=requested_at.isoformat(),
        expires_at=(requested_at + APPROVAL_TTL).isoformat(),
    )


class RequestStore:
    """Requests the agent paused on. The agent writes them; approvers only read them."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._db:
            self._db.execute(_REQUESTS_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def add(self, request: PendingRequest) -> PendingRequest:
        values = request.__dict__ | {
            key: json.dumps(getattr(request, key))
            for key in ("sensitive_columns", "tables", "trace_context")
        }
        columns = ", ".join(values)
        with self._db:
            self._db.execute(
                f"INSERT INTO requests ({columns}) VALUES ({', '.join('?' * len(values))})",
                list(values.values()),
            )
        return self.get(request.id)

    def get(self, request_id: str) -> PendingRequest:
        row = self._db.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        if row is None:
            raise KeyError(f"No approval request {request_id!r}")
        return self._from_row(row)

    def list(self, *, trace_id: str | None = None) -> list[PendingRequest]:
        query, params = "SELECT * FROM requests", []
        if trace_id is not None:
            query, params = query + " WHERE trace_id = ?", [trace_id]
        rows = self._db.execute(query + " ORDER BY requested_at, id", params).fetchall()
        return [self._from_row(row) for row in rows]

    def waiting(self, trace_id: str) -> list[PendingRequest]:
        """Requests of a run that has not been resumed with their decisions yet."""
        return [r for r in self.list(trace_id=trace_id) if r.resumed_at is None]

    def mark_resumed(self, request_ids: list[str]) -> None:
        with self._db:
            self._db.executemany(
                "UPDATE requests SET resumed_at = ? WHERE id = ?",
                [(now().isoformat(), request_id) for request_id in request_ids],
            )

    @staticmethod
    def _from_row(row: sqlite3.Row) -> PendingRequest:
        values = dict(row)
        for key in ("sensitive_columns", "tables", "trace_context"):
            values[key] = json.loads(values[key])
        return PendingRequest(**values)


def _decision_from_row(row: sqlite3.Row) -> Decision:
    values = dict(row)
    values["approved"] = bool(values["approved"])
    values["reviewer_verified"] = bool(values["reviewer_verified"])
    return Decision(**values)


class DecisionReader:
    """Read-only access to decisions, for the agent and the MCP server."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection | None:
        if not self.path.is_file():
            return None
        # mode=ro: SQLite refuses any write through this connection.
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def get_many(self, approval_ids: list[str]) -> dict[str, Decision]:
        db = self._connect()
        if db is None or not approval_ids:
            return {}
        try:
            rows = db.execute(
                f"SELECT * FROM decisions WHERE approval_id IN ({', '.join('?' * len(approval_ids))})",
                approval_ids,
            ).fetchall()
        finally:
            db.close()
        return {row["approval_id"]: _decision_from_row(row) for row in rows}

    def get(self, approval_id: str) -> Decision | None:
        return self.get_many([approval_id]).get(approval_id)


class DecisionWriter:
    """Records reviewer decisions. Only the approve and deny commands (or an API) use it."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        with self._db:
            self._db.execute(_DECISIONS_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def record(
        self,
        request: PendingRequest,
        *,
        approved: bool,
        reviewer: str,
        reason: str | None = None,
        at: datetime | None = None,
    ) -> Decision:
        reviewer = check_reviewer(reviewer)
        at = at or now()
        # Bind the decision to the SQL the reviewer was shown, not to a stored hash.
        if sql_hash(request.sql) != request.sql_hash:
            raise ValueError(f"Approval {request.id} does not match its SQL; ask again")
        if approved:
            if request.requested_by and reviewer.casefold() == request.requested_by.casefold():
                raise ValueError(f"{reviewer} asked the question and cannot approve it")
            if request.expired(at):
                raise ValueError(f"Approval {request.id} expired at {request.expires_at}; ask again")
        decision = Decision(
            approval_id=request.id,
            agent=request.agent,
            trace_id=request.trace_id,
            sql_hash=request.sql_hash,
            approved=approved,
            reviewer=reviewer,
            reviewer_verified=False,
            requested_by=request.requested_by,
            reason=reason,
            decided_at=at.isoformat(),
            # An approval is usable until the request expires, and never for more than the TTL.
            expires_at=min(datetime.fromisoformat(request.expires_at), at + APPROVAL_TTL).isoformat(),
        )
        try:
            with self._db:
                self._db.execute(
                    f"INSERT INTO decisions ({', '.join(decision.__dict__)}) "
                    f"VALUES ({', '.join('?' * len(decision.__dict__))})",
                    list(decision.__dict__.values()),
                )
        except sqlite3.IntegrityError:
            raise ValueError(f"Approval {request.id} has already been decided") from None
        return decision


def check_approval(
    decision: Decision | None, *, agent: str, trace_id: str, sql: str, at: datetime | None = None
) -> str | None:
    """Return why `decision` does not allow running `sql`, or None if it does."""
    if decision is None:
        return "was not found"
    if not decision.approved:
        return "was denied"
    if decision.agent != agent:
        return f"belongs to {decision.agent}"
    if decision.trace_id != trace_id:
        return "belongs to another run"
    if decision.sql_hash != sql_hash(sql):
        return "was given for a different query"
    if (at or now()) >= datetime.fromisoformat(decision.expires_at):
        return f"expired at {decision.expires_at}"
    return None


def request_status(request: PendingRequest, decision: Decision | None) -> str:
    if decision is not None:
        return decision.status
    return EXPIRED if request.expired() else PENDING
