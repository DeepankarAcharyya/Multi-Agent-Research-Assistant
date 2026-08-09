from datetime import UTC, datetime, timedelta

from app.trace import Span, SpanKind, SpanStatus
from scripts.trace_view import load_spans, render_tree

START = datetime(2026, 1, 1, tzinfo=UTC)


def span(name, seq, kind=SpanKind.NODE, parent=None, seconds=1.0, **attributes):
    return Span(
        session_id="s",
        span_id=f"id{seq}",
        parent_span_id=parent,
        seq=seq,
        ts_start=START,
        ts_end=START + timedelta(seconds=seconds),
        kind=kind,
        name=name,
        attributes=attributes,
    )


def test_render_tree_indents_children_under_parents():
    spans = [
        span("topic:datastore", 1, SpanKind.TOPIC),
        span("researcher", 2, parent="id1"),
        span("tavily.search", 3, SpanKind.TOOL, parent="id2"),
    ]
    output = render_tree(spans)
    lines = output.splitlines()
    assert lines[0].startswith("topic:datastore")
    assert lines[1].index("researcher") > 0
    assert lines[2].index("tavily.search") > lines[1].index("researcher")


def test_render_tree_shows_durations():
    assert "2.0s" in render_tree([span("advisor", 1, seconds=2.0)])


def test_render_tree_shows_token_counts_and_cost_for_llm_spans():
    llm = span("anthropic", 1, SpanKind.LLM, input_tokens=1200, output_tokens=340, cost_usd=0.0145)
    output = render_tree([llm])
    assert "1200" in output and "340" in output
    assert "$0.01" in output


def test_render_tree_marks_errors():
    bad = span("advisor", 1)
    bad.status = SpanStatus.ERROR
    bad.error = "model down"
    assert "ERROR" in render_tree([bad])


def test_render_tree_marks_retries():
    output = render_tree([span("AdvisorOutput.retry", 1, SpanKind.RETRY, attempt=1)])
    assert "retry" in output.lower()


def test_render_tree_flags_a_divergence():
    output = render_tree([span("challenge_issued", 1, component="worker pool")])
    assert "divergence" in output.lower()


def test_load_spans_skips_malformed_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    good = span("advisor", 1)
    path.write_text(good.model_dump_json() + "\nnot json at all\n{}\n")
    loaded = load_spans(path)
    assert [s.name for s in loaded] == ["advisor"]


def test_load_spans_on_a_missing_file_returns_empty(tmp_path):
    assert load_spans(tmp_path / "nope.jsonl") == []


def test_render_tree_on_no_spans_says_so():
    assert "no spans" in render_tree([]).lower()
