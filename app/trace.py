import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, Field


class SpanKind(str, Enum):
    SESSION = "session"
    TOPIC = "topic"
    NODE = "node"
    LLM = "llm"
    TOOL = "tool"
    INTERRUPT = "interrupt"
    RETRY = "retry"


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    DEGRADED = "degraded"


class Span(BaseModel):
    session_id: str
    span_id: str
    parent_span_id: str | None = None
    seq: int
    ts_start: datetime
    ts_end: datetime | None = None
    kind: SpanKind
    name: str
    attributes: dict[str, Any] = Field(default_factory=dict)
    status: SpanStatus = SpanStatus.OK
    error: str | None = None


class SpanSink(Protocol):
    def write(self, span: Span) -> None: ...


class MemorySink:
    def __init__(self) -> None:
        self.spans: list[Span] = []

    def write(self, span: Span) -> None:
        self.spans.append(span)


class NullSink:
    def write(self, span: Span) -> None:
        return None


class JsonlSink:
    """Append-only JSONL. Never raises — a trace-write failure must not
    kill a session."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Same contract as write(): a read-only runs/ dir, a full volume,
            # or a plain file sitting where a directory should be must not
            # kill the session before it even starts over a telemetry reason.
            # write() will independently no-op on every call after this.
            pass

    def write(self, span: Span) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(span.model_dump_json() + "\n")
        except Exception:
            # Never raise: serialization failures (pydantic), encoding errors (surrogates),
            # and I/O failures must not kill the session. Observability is important but
            # not more important than the application staying up.
            pass


class Tracer:
    def __init__(
        self,
        session_id: str,
        sink: SpanSink,
        id_factory: Callable[[], str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_id = session_id
        self.sink = sink
        self._id_factory = id_factory or (lambda: uuid4().hex)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._stack: list[str] = []
        self._seq = 0

    @property
    def current_span_id(self) -> str | None:
        return self._stack[-1] if self._stack else None

    def next_seq(self) -> int:
        """Public: the callback handler builds spans of its own and needs
        to draw from the same monotonic sequence."""
        self._seq += 1
        return self._seq

    @contextmanager
    def span(self, kind: SpanKind, name: str, **attributes: Any) -> Iterator[Span]:
        span = Span(
            session_id=self.session_id,
            span_id=self._id_factory(),
            parent_span_id=self.current_span_id,
            seq=self.next_seq(),
            ts_start=self._clock(),
            kind=kind,
            name=name,
            attributes=dict(attributes),
        )
        self._stack.append(span.span_id)
        try:
            yield span
        except GraphBubbleUp:
            # GraphInterrupt (raised by `interrupt()`) and friends are
            # LangGraph control flow, not application errors: every
            # interrupting node raises one to pause, then gets replayed on
            # resume. Marking these `status=error` produced a false error on
            # every single interrupt (and interrupting nodes were recorded
            # twice: once as this phantom error, once as the real replayed
            # `ok`) — which dominates the error-rate metric that exists to
            # catch actual silent degradation. Let it propagate untouched.
            raise
        except Exception as exc:
            span.status = SpanStatus.ERROR
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._stack.pop()
            span.ts_end = self._clock()
            self.sink.write(span)

    def event(self, name: str, **attributes: Any) -> None:
        """A zero-duration span under the current parent. Used for semantic
        moments (decision_recorded, fallback_taken) rather than timing."""
        now = self._clock()
        self.sink.write(
            Span(
                session_id=self.session_id,
                span_id=self._id_factory(),
                parent_span_id=self.current_span_id,
                seq=self.next_seq(),
                ts_start=now,
                ts_end=now,
                kind=SpanKind.NODE,
                name=name,
                attributes=dict(attributes),
            )
        )


_NULL_TRACER = Tracer("null", NullSink())


def get_tracer(config: Any) -> Tracer:
    """Pull the tracer out of a RunnableConfig, falling back to a no-op.

    The tracer cannot live in DesignState: state is serialized by the
    checkpointer and a Tracer is not JSON.
    """
    if not isinstance(config, dict):
        return _NULL_TRACER
    tracer = (config.get("configurable") or {}).get("tracer")
    return tracer if isinstance(tracer, Tracer) else _NULL_TRACER


def traced_node(name: str) -> Callable:
    """Wrap a `(state, config) -> dict` node in a NODE span.

    Records which state keys the node changed — not the values, which
    would bloat the trace.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(state: Any, config: Any = None) -> dict:
            tracer = get_tracer(config)
            with tracer.span(SpanKind.NODE, name) as span:
                result = func(state, config)
                span.attributes["state_keys_changed"] = sorted(result or {})
                return result

        return wrapper

    return decorator


class SpanNode(BaseModel):
    span: Span
    children: list["SpanNode"] = Field(default_factory=list)


def build_tree(spans: list[Span]) -> list[SpanNode]:
    """Reconstruct the span tree. Spans whose parent is missing become
    roots rather than being dropped."""
    nodes = {s.span_id: SpanNode(span=s) for s in sorted(spans, key=lambda s: s.seq)}
    roots: list[SpanNode] = []
    for node in nodes.values():
        parent = nodes.get(node.span.parent_span_id or "")
        if parent is None:
            roots.append(node)
        else:
            parent.children.append(node)
    return roots
