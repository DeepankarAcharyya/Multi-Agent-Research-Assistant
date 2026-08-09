import pytest

from app.llm import StructuredOutputError
from app.nodes.advisor import AdvisorOutput, make_advisor, validate_advice
from app.nodes.researcher import Evidence
from app.state import Citation, Option, Topic, new_state
from app.trace import MemorySink, Tracer

CITE = Citation(kind="kb", ref="sync-vs-async", title="Sync vs async")


def options(**overrides):
    base = [
        Option(name="Postgres", pros=["p"], cons=["c"], when_to_pick="w", sources=[CITE]),
        Option(name="SQLite", pros=["p"], cons=["c"], when_to_pick="w", sources=[CITE]),
    ]
    return overrides.get("options", base)


def advice(**overrides):
    return AdvisorOutput(
        options=overrides.get("options", options()),
        recommendation=overrides.get("recommendation", "Postgres"),
        consequence_user_may_have_missed=overrides.get(
            "consequence", "SQLite serializes writes across your 8 workers."
        ),
    )


ALLOWED = {"sync-vs-async"}


def test_valid_advice_passes():
    assert validate_advice(advice(), ALLOWED) is None


def test_fewer_than_two_options_is_rejected():
    single = [Option(name="Postgres", pros=[], cons=[], when_to_pick="w", sources=[CITE])]
    assert "at least two" in validate_advice(advice(options=single), ALLOWED)


def test_recommendation_must_name_one_of_the_options():
    assert "recommendation" in validate_advice(advice(recommendation="MySQL"), ALLOWED)


def test_uncited_option_is_rejected():
    bad = options()
    bad[1] = Option(name="SQLite", pros=[], cons=[], when_to_pick="w", sources=[])
    assert "cite" in validate_advice(advice(options=bad), ALLOWED)


def test_source_outside_the_evidence_bundle_is_rejected():
    bad = options()
    bad[0] = Option(name="Postgres", pros=[], cons=[], when_to_pick="w",
                    sources=[Citation(kind="web", ref="https://invented", title="Made up")])
    assert "not in the evidence bundle" in validate_advice(advice(options=bad), ALLOWED)


def test_empty_consequence_is_rejected():
    assert "consequence" in validate_advice(advice(consequence="  "), ALLOWED)


def base_state():
    state = new_state("s", "Build a job runner", "x.md")
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")]
    state["current_topic_id"] = "a"
    state["current_evidence"] = Evidence(citations=[CITE], bundle_text="card body", card_ids=["sync-vs-async"])
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def test_advisor_writes_options_and_recommendation(monkeypatch):
    monkeypatch.setattr("app.nodes.advisor.call_structured", lambda *a, **k: advice())
    result = make_advisor(model=object())(base_state(), config())
    assert result["current_recommendation"] == "Postgres"
    assert [o.name for o in result["current_options"]] == ["Postgres", "SQLite"]
    assert "8 workers" in result["current_consequence"]


def test_advisor_passes_the_validator_through_to_call_structured(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["validate"] = kwargs.get("validate")
        return advice()

    monkeypatch.setattr("app.nodes.advisor.call_structured", fake)
    make_advisor(model=object())(base_state(), config())
    # The validator must reject an uncited option, or generic advice gets through.
    bad = advice(options=[Option(name="X", pros=[], cons=[], when_to_pick="w"),
                          Option(name="Y", pros=[], cons=[], when_to_pick="w")])
    assert seen["validate"](bad) is not None


def test_advisor_degrades_when_structured_output_never_validates(monkeypatch):
    sink = MemorySink()

    def fake(*a, **k):
        raise StructuredOutputError("no valid citations after 2 attempts")

    monkeypatch.setattr("app.nodes.advisor.call_structured", fake)
    result = make_advisor(model=object())(base_state(), config(sink))
    assert result["current_options"] == []
    assert "could not produce" in (result["current_consequence"] or "")
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_advisor_gives_the_model_only_the_evidence_bundle(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["messages"] = str(messages)
        return advice()

    monkeypatch.setattr("app.nodes.advisor.call_structured", fake)
    make_advisor(model=object())(base_state(), config())
    assert "card body" in seen["messages"]
    assert "sync-vs-async" in seen["messages"]
