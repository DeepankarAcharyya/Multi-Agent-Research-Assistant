import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.session import SessionService
from tests.test_session import ScriptedSearch, scripted_call_structured


def service(tmp_path, monkeypatch) -> SessionService:
    scripted_call_structured(monkeypatch)
    settings = Settings(
        anthropic_api_key="k",
        docs_dir=tmp_path / "designs",
        runs_dir=tmp_path / "runs",
        checkpoint_db=tmp_path / "cp.sqlite",
    )
    return SessionService(settings, checkpointer=MemorySaver(), model=object(), search=ScriptedSearch())


def drive(svc, objective, replies):
    result = svc.start(objective)
    for reply in replies:
        if result.finalized or result.awaiting == "none":
            break
        result = svc.resume(result.session_id, reply)
    return result


def test_scenario_1_clean_run_has_no_accepted_risks(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        ["looks good"] + ["Postgres because the team already runs it"] * 10 + ["/finish"],
    )
    document = open(result.doc_path).read()
    assert "## Accepted Risks" not in document
    state = svc.state(result.session_id)
    assert state["decisions"], "the clean run recorded no decisions at all"
    assert all(d.risk_accepted is None for d in state["decisions"])


def test_scenario_2_one_override_produces_exactly_one_accepted_risk(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        [
            "looks good",
            "SQLite because one box is simpler",   # diverges -> challenger
            "sticking with SQLite",                # confirm after pushback
        ]
        + ["Postgres because the team already runs it"] * 10
        + ["/finish"],
    )
    document = open(result.doc_path).read()
    assert "## Accepted Risks" in document
    assert "writer lock" in document

    risks = [d for d in svc.state(result.session_id)["decisions"] if d.risk_accepted]
    assert len(risks) == 1
    assert risks[0].user_chose == "SQLite"
    assert risks[0].agent_recommended == "Postgres"


def test_scenario_2b_switching_after_the_pushback_records_no_risk(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        ["looks good", "SQLite because one box is simpler", "fine, Postgres then", "/finish"],
    )
    decisions = svc.state(result.session_id)["decisions"]
    assert decisions[0].user_chose == "Postgres"
    assert decisions[0].risk_accepted is None


def test_scenario_3_early_finish_preserves_open_questions(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(svc, "Build a job runner", ["looks good", "/finish"])
    document = open(result.doc_path).read()
    assert "## Open Questions" in document
    assert "session ended before this was decided" in document
    assert result.finalized is True
    from app.state import TopicStatus

    assert all(t.status != TopicStatus.OPEN for t in svc.state(result.session_id)["topics"])


def test_the_challenge_rate_metric_is_computable_from_the_trace(tmp_path, monkeypatch):
    """If this cannot be measured, the project's health metric does not exist."""
    from scripts.trace_view import load_spans

    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        ["looks good", "SQLite because one box is simpler", "sticking with it", "/finish"],
    )
    spans = load_spans(tmp_path / "runs" / result.session_id / "trace.jsonl")
    challenges = [s for s in spans if s.name == "challenge_issued"]
    decisions = [s for s in spans if s.name == "decision_recorded"]
    assert len(challenges) == 1
    assert len(decisions) >= 1


@pytest.mark.live
def test_live_smoke_one_real_turn():
    """Excluded from CI. Run with: pytest -m live"""
    svc = SessionService(Settings())
    result = svc.start("Design a rate limiter for a public API")
    assert result.awaiting == "agenda_approval"
    assert len(result.agenda) >= 6
