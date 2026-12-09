"""OpenTelemetry setup and span helpers shared by the agents and the MCP server.

Tracing is off unless an exporter is configured:

- `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`):
  export spans over OTLP/HTTP, for example to Jaeger or an OpenTelemetry Collector.
- `AGENT_AUDIT_TRACES_FILE`: append finished spans to this file, one JSON object
  per line.
- `OTEL_TRACES_EXPORTER=console`: print spans to stderr. The MCP server uses
  stdout for the protocol, so spans never go there.

The agent passes these settings to the MCP server process, and trace context
travels in each MCP request's `_meta`, so server spans join the agent's trace.
"""

import os
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import Span, SpanKind, StatusCode

TRACER_NAME = "agent-audit-trail"
TRACES_FILE_ENV = "AGENT_AUDIT_TRACES_FILE"

# Span attribute names. GenAI and database names follow OpenTelemetry semantic
# conventions; `audit.*` and `snowflake.*` are specific to this project.
AGENT = "gen_ai.agent.name"
END_USER = "enduser.id"
TOOL = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
OPERATION = "gen_ai.operation.name"
MODEL = "gen_ai.request.model"
PROVIDER = "gen_ai.provider.name"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
FINISH_REASONS = "gen_ai.response.finish_reasons"
REQUESTED_TOOLS = "audit.requested_tools"
DB_SYSTEM = "db.system.name"
DB_NAMESPACE = "db.namespace"
ROWS_RETURNED = "db.response.returned_rows"
SNOWFLAKE_USER = "snowflake.user"
SNOWFLAKE_ROLE = "snowflake.role"
QUERY_ID = "snowflake.query_id"
TRACE_ID = "audit.trace_id"
TABLES = "audit.tables"
COLUMNS = "audit.columns"
SENSITIVE_COLUMNS = "audit.sensitive_columns"
DECISION = "audit.policy.decision"
APPROVAL = "audit.approval.status"
APPROVAL_ID = "audit.approval.id"
APPROVAL_EXPIRES_AT = "audit.approval.expires_at"
REQUESTED_BY = "audit.approval.requested_by"
APPROVED_BY = "audit.approved_by"
# Reviewer names are typed in, not authenticated; these mark them as such.
APPROVED_BY_SELF_DECLARED = "audit.approved_by.self_declared"
REVIEWER = "audit.reviewer"
REVIEWER_SELF_DECLARED = "audit.reviewer.self_declared"
STATUS = "audit.status"
LATENCY_MS = "audit.latency_ms"
ERROR_TYPE = "error.type"


def _json_line(span: ReadableSpan) -> str:
    return span.to_json(indent=None) + "\n"


def configure_tracing(service_name: str) -> TracerProvider | None:
    """Install a tracer provider with the exporters named in the environment."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current
    processors = []
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or os.environ.get(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
    ):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        processors.append(BatchSpanProcessor(OTLPSpanExporter()))
    if os.environ.get(TRACES_FILE_ENV):
        # Line-buffered so spans survive the MCP server being stopped.
        out = open(os.environ[TRACES_FILE_ENV], "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        processors.append(SimpleSpanProcessor(ConsoleSpanExporter(out=out, formatter=_json_line)))
    if "console" in os.environ.get("OTEL_TRACES_EXPORTER", "").split(","):
        processors.append(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
    if not processors:
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    for processor in processors:
        provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    return provider


def tracing_env() -> dict[str, str]:
    """The tracing settings a child process (the MCP server) should inherit."""
    return {
        key: value
        for key, value in os.environ.items()
        if (key.startswith("OTEL_") and key != "OTEL_SERVICE_NAME") or key == TRACES_FILE_ENV
    }


def record_error(span: Span, error: BaseException | str) -> None:
    if isinstance(error, BaseException):
        span.record_exception(error)
        span.set_attribute(ERROR_TYPE, type(error).__qualname__)
        span.set_status(StatusCode.ERROR, str(error))
    else:
        span.set_attribute(ERROR_TYPE, error)
        span.set_status(StatusCode.ERROR)


def set_attributes(span: Span, attributes: dict[str, Any]) -> None:
    """Set attributes, skipping missing values and converting sequences to lists."""
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            value = [str(item) for item in value]
        span.set_attribute(key, value)


@contextmanager
def traced(
    name: str,
    *,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: dict[str, Any] | None = None,
    passthrough: tuple[type[BaseException], ...] = (),
    parent: dict[str, str] | None = None,
) -> Generator[Span]:
    """Run a block in a span that records its latency and any error.

    Exceptions in `passthrough` (such as a LangGraph pause for approval) are
    re-raised without marking the span as failed. `parent` is a W3C trace
    context from `trace_context()`, to continue a trace started elsewhere.
    """
    tracer = trace.get_tracer(TRACER_NAME)
    start = time.perf_counter()
    with tracer.start_as_current_span(
        name,
        kind=kind,
        context=propagate.extract(parent) if parent else None,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        set_attributes(span, attributes or {})
        try:
            yield span
        except passthrough:
            raise
        except BaseException as exc:
            record_error(span, exc)
            raise
        finally:
            span.set_attribute(LATENCY_MS, round((time.perf_counter() - start) * 1000, 1))


def current_trace_id() -> str | None:
    """The current OpenTelemetry trace ID in hex, or None when not tracing."""
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def trace_context() -> dict[str, str]:
    """The current span's W3C trace context, for continuing the trace later."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier
