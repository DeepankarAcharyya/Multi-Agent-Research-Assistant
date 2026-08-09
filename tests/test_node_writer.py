from app.nodes.writer import Closing, make_doc_writer, make_finalize
from app.state import DecisionRecord, Topic, TopicStatus, new_state
from app.trace import MemorySink, Tracer


def state_at(tmp_path, **overrides):
    state = new_state("s", "Build a URL shortener", str(tmp_path / "design.md"))
    state["topics"] = [Topic(id="a", title="A", why_it_matters="w")]
    state["decisions"] = [
        DecisionRecord(topic_id="a", topic_title="A", decision="Postgres", rationale="r",
                       agent_recommended="Postgres", user_chose="Postgres")
    ]
    state.update(overrides)
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def test_doc_writer_writes_the_document_to_disk(tmp_path):
    state = state_at(tmp_path)
    make_doc_writer()(state, config())
    written = (tmp_path / "design.md").read_text()
    assert "# Build a URL shortener" in written
    assert "Postgres" in written


def test_doc_writer_creates_missing_parent_directories(tmp_path):
    state = state_at(tmp_path, doc_path=str(tmp_path / "deep" / "nested" / "design.md"))
    make_doc_writer()(state, config())
    assert (tmp_path / "deep" / "nested" / "design.md").exists()


def test_doc_writer_is_idempotent(tmp_path):
    state = state_at(tmp_path)
    writer = make_doc_writer()
    writer(state, config())
    first = (tmp_path / "design.md").read_text()
    writer(state, config())
    assert (tmp_path / "design.md").read_text() == first


def test_doc_writer_failure_is_not_fatal(tmp_path):
    sink = MemorySink()
    # A directory where the file should be makes the write fail.
    (tmp_path / "design.md").mkdir()
    result = make_doc_writer()(state_at(tmp_path), config(sink))
    assert result == {}
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_doc_writer_handles_render_document_failure(tmp_path, monkeypatch):
    """Regression test: catches exceptions from render_document, not just OSError.

    render_document accesses many TypedDict keys that could raise KeyError.
    The broad except Exception catches these non-OSError failures.
    """
    sink = MemorySink()

    def boom(state):
        raise ValueError("render_document failed")

    monkeypatch.setattr("app.nodes.writer.render_document", boom)
    result = make_doc_writer()(state_at(tmp_path), config(sink))
    assert result == {}
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_finalize_defers_remaining_open_topics(tmp_path, monkeypatch):
    monkeypatch.setattr("app.nodes.writer.call_structured",
                        lambda *a, **k: Closing(summary="s", build_steps=["one"]))
    result = make_finalize(model=object())(state_at(tmp_path), config())
    assert result["topics"][0].status is TopicStatus.DEFERRED
    assert result["topics"][0].deferral_reason


def test_finalize_sets_summary_build_steps_and_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr("app.nodes.writer.call_structured",
                        lambda *a, **k: Closing(summary="A shortener.", build_steps=["Create schema"]))
    result = make_finalize(model=object())(state_at(tmp_path), config())
    assert result["summary"] == "A shortener."
    assert result["build_steps"] == ["Create schema"]
    assert result["finalized"] is True


def test_finalize_writes_the_final_document_with_prose_sections(tmp_path, monkeypatch):
    monkeypatch.setattr("app.nodes.writer.call_structured",
                        lambda *a, **k: Closing(summary="A shortener.", build_steps=["Create schema"]))
    make_finalize(model=object())(state_at(tmp_path), config())
    written = (tmp_path / "design.md").read_text()
    assert "A shortener." in written
    assert "1. Create schema" in written
    assert "_Generated when the session is finalized._" not in written


def test_finalize_still_finalizes_when_the_prose_call_fails(tmp_path, monkeypatch):
    sink = MemorySink()

    def boom(*a, **k):
        raise RuntimeError("model down")

    monkeypatch.setattr("app.nodes.writer.call_structured", boom)
    result = make_finalize(model=object())(state_at(tmp_path), config(sink))
    assert result["finalized"] is True
    assert result["summary"] is None
    assert any(s.name == "fallback_taken" for s in sink.spans)
