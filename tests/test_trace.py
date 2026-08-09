import json
from datetime import UTC, datetime

import pytest

from app.trace import (
    JsonlSink,
    MemorySink,
    Span,
    SpanKind,
    SpanStatus,
    Tracer,
    build_tree,
    get_tracer,
    traced_node,
)


def make_tracer() -> tuple[Tracer, MemorySink]:
    sink = MemorySink()
    counter = iter(f"span{i}" for i in range(1, 1000))
    clock = iter(datetime(2026, 1, 1, tzinfo=UTC) for _ in range(1000))
    return Tracer("sess", sink, id_factory=lambda: next(counter), clock=lambda: next(clock)), sink


def test_nested_spans_record_parent_links():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.TOPIC, "topic:datastore"):
        with tracer.span(SpanKind.NODE, "advisor"):
            pass
    topic, node = sorted(sink.spans, key=lambda s: s.seq)
    assert topic.parent_span_id is None
    assert node.parent_span_id == topic.span_id
    assert node.name == "advisor"


def test_span_records_attributes_and_closes_with_ok():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.TOOL, "tavily.search", query="rate limiting"):
        pass
    span = sink.spans[0]
    assert span.attributes["query"] == "rate limiting"
    assert span.status is SpanStatus.OK
    assert span.ts_end is not None


def test_span_marks_error_and_reraises():
    tracer, sink = make_tracer()
    with pytest.raises(ValueError):
        with tracer.span(SpanKind.NODE, "advisor"):
            raise ValueError("boom")
    assert len(sink.spans) == 1
    span = sink.spans[0]
    assert span.status is SpanStatus.ERROR
    assert "boom" in (span.error or "")


def test_span_attributes_can_be_set_from_inside_the_block():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.LLM, "anthropic") as span:
        span.attributes["output_tokens"] = 42
    assert sink.spans[0].attributes["output_tokens"] == 42


def test_event_emits_a_zero_duration_span_under_the_current_parent():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.NODE, "recorder") as parent:
        tracer.event("decision_recorded", topic_id="datastore")
    event = next(s for s in sink.spans if s.name == "decision_recorded")
    assert event.parent_span_id == parent.span_id
    assert event.ts_end == event.ts_start


def test_seq_is_monotonic():
    tracer, sink = make_tracer()
    for _ in range(3):
        with tracer.span(SpanKind.NODE, "n"):
            pass
    assert [s.seq for s in sink.spans] == [1, 2, 3]


def test_jsonl_sink_appends_one_json_object_per_line(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer("sess", JsonlSink(path))
    with tracer.span(SpanKind.NODE, "advisor"):
        pass
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["name"] == "advisor"


def test_jsonl_sink_swallows_write_failures(tmp_path, monkeypatch):
    """Regression: JsonlSink.write() must never raise on I/O failures."""
    from pathlib import Path as PathLib

    path = tmp_path / "trace.jsonl"
    sink = JsonlSink(path)
    span = Span(
        session_id="s",
        span_id="x",
        seq=1,
        ts_start=datetime(2026, 1, 1, tzinfo=UTC),
        kind=SpanKind.NODE,
        name="test",
    )
    # Monkeypatch Path.open to raise OSError (simulates permission error, disk full, etc.)
    original_open = PathLib.open

    def failing_open(self, *args, **kwargs):
        raise OSError("Disk full")

    monkeypatch.setattr(PathLib, "open", failing_open)
    # Must not raise; the call should return normally.
    sink.write(span)


def test_jsonl_sink_swallows_non_oserror_failures(tmp_path, monkeypatch):
    """The handler must catch non-OSError failures — this is what `except Exception`
    buys over `except OSError`. Monkeypatch model_dump_json to raise ValueError."""
    def boom(self, *args, **kwargs):
        raise ValueError("cannot serialize this span")

    monkeypatch.setattr(Span, "model_dump_json", boom)
    span = Span(
        session_id="s",
        span_id="x",
        seq=1,
        ts_start=datetime(2026, 1, 1, tzinfo=UTC),
        kind=SpanKind.NODE,
        name="test",
    )
    # Must not raise; the handler must catch ValueError (not just OSError).
    JsonlSink(tmp_path / "trace.jsonl").write(span)


def test_build_tree_reconstructs_nesting_from_flat_spans():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.TOPIC, "topic:a"):
        with tracer.span(SpanKind.NODE, "researcher"):
            pass
        with tracer.span(SpanKind.NODE, "advisor"):
            pass
    roots = build_tree(sink.spans)
    assert len(roots) == 1
    assert [c.span.name for c in roots[0].children] == ["researcher", "advisor"]


def test_build_tree_promotes_orphans_to_roots():
    orphan = Span(
        session_id="s",
        span_id="x",
        parent_span_id="missing",
        seq=1,
        ts_start=datetime(2026, 1, 1, tzinfo=UTC),
        kind=SpanKind.NODE,
        name="orphan",
    )
    roots = build_tree([orphan])
    assert [r.span.name for r in roots] == ["orphan"]


def test_get_tracer_returns_a_noop_tracer_when_config_has_none():
    tracer = get_tracer({})
    with tracer.span(SpanKind.NODE, "advisor"):
        pass  # must not raise


def test_traced_node_wraps_the_function_in_a_node_span():
    tracer, sink = make_tracer()

    @traced_node("advisor")
    def advisor(state, config):
        return {"current_recommendation": "Postgres"}

    result = advisor({"objective": "x"}, {"configurable": {"tracer": tracer}})
    assert result == {"current_recommendation": "Postgres"}
    span = sink.spans[0]
    assert span.name == "advisor"
    assert span.kind is SpanKind.NODE
    assert span.attributes["state_keys_changed"] == ["current_recommendation"]


def test_traced_node_records_errors_without_swallowing_them():
    tracer, sink = make_tracer()

    @traced_node("advisor")
    def advisor(state, config):
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError):
        advisor({}, {"configurable": {"tracer": tracer}})
    assert len(sink.spans) == 1
    assert sink.spans[0].status is SpanStatus.ERROR


def test_graph_interrupt_bubbling_through_a_span_is_not_marked_error():
    """Finding 3 regression. `interrupt()` raises GraphInterrupt to pause the
    graph — that is control flow, not an application error. Before this fix
    every single interrupt in a session produced a phantom `status=error`
    span whose `error` field was the entire serialized interrupt payload,
    which dominated the error-rate metric that exists to catch real silent
    degradation."""
    from langgraph.errors import GraphInterrupt

    tracer, sink = make_tracer()
    payload = {"awaiting": "agenda_approval", "agenda": [{"id": "constraints"}]}
    with pytest.raises(GraphInterrupt):
        with tracer.span(SpanKind.NODE, "agenda_review"):
            raise GraphInterrupt([payload])

    assert len(sink.spans) == 1
    span = sink.spans[0]
    assert span.status is SpanStatus.OK
    assert span.error is None


def test_a_plain_exception_through_a_span_is_still_marked_error():
    """The GraphBubbleUp carve-out must not swallow real errors — only
    LangGraph's own control-flow exceptions are exempt."""
    tracer, sink = make_tracer()
    with pytest.raises(ValueError):
        with tracer.span(SpanKind.NODE, "advisor"):
            raise ValueError("boom")
    assert sink.spans[0].status is SpanStatus.ERROR
    assert "boom" in (sink.spans[0].error or "")


def test_jsonl_sink_init_swallows_a_failing_mkdir(tmp_path, monkeypatch):
    """Finding 4 regression. JsonlSink promises 'Never raises' but only
    write() was guarded; __init__'s mkdir was not, and SessionService.start()
    constructs the sink before a session does anything else. A read-only
    runs/ dir must not kill the session for a telemetry reason."""
    from pathlib import Path as PathLib

    def failing_mkdir(self, *args, **kwargs):
        raise OSError("Read-only file system")

    monkeypatch.setattr(PathLib, "mkdir", failing_mkdir)

    sink = JsonlSink(tmp_path / "runs" / "sess" / "trace.jsonl")  # must not raise

    span = Span(
        session_id="s",
        span_id="x",
        seq=1,
        ts_start=datetime(2026, 1, 1, tzinfo=UTC),
        kind=SpanKind.NODE,
        name="test",
    )
    sink.write(span)  # must not raise either, and the directory still won't exist
