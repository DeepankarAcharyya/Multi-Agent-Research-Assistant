import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.nodes.advisor import AdvisorOutput
from app.nodes.agenda import ProposedAgenda
from app.nodes.challenger import Challenge
from app.nodes.selector import TopicChoice
from app.nodes.writer import Closing
from app.session import SessionService
from app.state import Citation, Option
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


def test_scenario_2c_switching_to_a_third_option_after_pushback_does_not_borrow_the_abandoned_risk(
    tmp_path, monkeypatch
):
    """Finding 2 regression, end to end. The challenger's push-back text is
    about the option the user chose BEFORE the push-back (SQLite). If the
    user then switches to a third option (DynamoDB — neither the
    recommendation nor the challenged choice), the document must not read
    'chose DynamoDB ... Flagged: SQLite serializes writes ...'."""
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
                    Option(name="DynamoDB", pros=["p"], cons=["c"], when_to_pick="w", sources=[cite]),
                ],
                recommendation="Postgres",
                consequence_user_may_have_missed="workers contend on the shared connection pool",
            )
        if schema is Challenge:
            return Challenge(
                consequence="SQLite serializes writes across your 8 workers", component="workers"
            )
        if schema is Closing:
            return Closing(summary="A design.", build_steps=["Step one"])
        raise AssertionError(f"unscripted schema {schema}")

    for module in ("agenda", "selector", "advisor", "challenger", "writer"):
        monkeypatch.setattr(f"app.nodes.{module}.call_structured", fake)

    settings = Settings(
        anthropic_api_key="k",
        docs_dir=tmp_path / "designs",
        runs_dir=tmp_path / "runs",
        checkpoint_db=tmp_path / "cp.sqlite",
    )
    svc = SessionService(settings, checkpointer=MemorySaver(), model=object(), search=ScriptedSearch())
    result = drive(
        svc,
        "Build a job runner",
        [
            "looks good",
            "SQLite because one box is simpler",  # diverges from Postgres -> challenger
            "let's go with DynamoDB instead",  # switch to a third option after the pushback
        ]
        + ["Postgres because the team already runs it"] * 10
        + ["/finish"],
    )

    record = svc.state(result.session_id)["decisions"][0]
    assert record.user_chose == "DynamoDB"
    assert record.risk_accepted is not None
    assert "SQLite serializes" not in record.risk_accepted
    assert "workers contend on the shared connection pool" in record.risk_accepted

    document = open(result.doc_path).read()
    assert "chose *DynamoDB*" in document
    assert "SQLite serializes" not in document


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
