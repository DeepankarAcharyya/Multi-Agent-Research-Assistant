from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.nodes.advisor import AdvisorOutput
from app.nodes.agenda import ProposedAgenda
from app.nodes.challenger import Challenge
from app.nodes.selector import TopicChoice
from app.nodes.writer import Closing
from app.session import SessionService, TurnResult, slugify
from app.state import Citation, Option
from app.tools.tavily import SearchOutcome


class ScriptedSearch:
    def search(self, query, max_results=5):
        return SearchOutcome(degraded=True, error="offline in tests")


def scripted_call_structured(monkeypatch):
    """Route every structured call by schema so no model is needed."""
    cite = Citation(kind="kb", ref="sync-vs-async", title="Sync vs async")

    def fake(model, schema, messages, **kwargs):
        if schema is ProposedAgenda:
            return ProposedAgenda(topics=[])
        if schema is TopicChoice:
            return TopicChoice(topic_id="constraints", why_now="first")
        if schema is AdvisorOutput:
            return AdvisorOutput(
                options=[
                    Option(name="Postgres", pros=["p"], cons=["c"], when_to_pick="w", sources=[cite]),
                    Option(name="SQLite", pros=["p"], cons=["c"], when_to_pick="w", sources=[cite]),
                ],
                recommendation="Postgres",
                consequence_user_may_have_missed="writer lock contention at 8 workers",
            )
        if schema is Challenge:
            return Challenge(consequence="8 workers contend on the writer lock", component="workers")
        if schema is Closing:
            return Closing(summary="A design.", build_steps=["Step one"])
        raise AssertionError(f"unscripted schema {schema}")

    for module in ("agenda", "selector", "advisor", "challenger", "writer"):
        monkeypatch.setattr(f"app.nodes.{module}.call_structured", fake)


def make_service(tmp_path, monkeypatch) -> SessionService:
    scripted_call_structured(monkeypatch)
    # The advisor's validator only accepts refs in the evidence bundle; the
    # researcher gets its card from the real KB directory.
    settings = Settings(
        anthropic_api_key="k",
        docs_dir=tmp_path / "designs",
        runs_dir=tmp_path / "runs",
        checkpoint_db=tmp_path / "cp.sqlite",
    )
    return SessionService(
        settings, checkpointer=MemorySaver(), model=object(), search=ScriptedSearch()
    )


def test_slugify_produces_a_safe_filename():
    assert slugify("Build a URL shortener!") == "build-a-url-shortener"
    assert slugify("   ") == "session"


def test_start_runs_to_the_agenda_approval_interrupt(tmp_path, monkeypatch):
    result = make_service(tmp_path, monkeypatch).start("Build a job runner")
    assert isinstance(result, TurnResult)
    assert result.awaiting == "agenda_approval"
    assert len(result.agenda) >= 6
    assert result.finalized is False


def test_resume_after_agenda_approval_reaches_a_topic_decision(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    result = service.resume(started.session_id, "looks good")
    assert result.awaiting == "topic_decision"
    assert [o.name for o in result.options] == ["Postgres", "SQLite"]
    assert result.prompt


def test_agreement_path_advances_to_the_next_topic(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    service.resume(started.session_id, "looks good")
    result = service.resume(started.session_id, "Postgres because the team runs it")
    assert result.awaiting == "topic_decision"
    assert service.state(started.session_id)["decisions"][0].decision == "Postgres"


def test_divergence_path_surfaces_the_challenge(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    service.resume(started.session_id, "looks good")
    result = service.resume(started.session_id, "SQLite because one box is simpler")
    assert result.awaiting == "challenge_response"
    assert "writer lock" in (result.challenge or "")


def test_finish_command_finalizes_and_writes_the_document(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    service.resume(started.session_id, "looks good")
    result = service.resume(started.session_id, "/finish")
    assert result.awaiting == "none"
    assert result.finalized is True
    assert "A design." in open(result.doc_path).read()


def test_state_returns_the_persisted_design_state(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    state = service.state(started.session_id)
    assert state["objective"] == "Build a job runner"


def test_each_session_gets_its_own_trace_file(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    trace = tmp_path / "runs" / started.session_id / "trace.jsonl"
    assert trace.exists() and trace.stat().st_size > 0


def test_resume_on_an_unknown_session_raises_keyerror(tmp_path, monkeypatch):
    import pytest

    service = make_service(tmp_path, monkeypatch)
    with pytest.raises(KeyError):
        service.resume("nope", "hi")
