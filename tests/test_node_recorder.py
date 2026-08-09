from app.config import Settings
from app.kb.loader import KBCard
from app.nodes.recorder import make_recorder
from app.nodes.researcher import Evidence
from app.state import (
    MAX_TOPICS,
    Citation,
    Option,
    Topic,
    TopicSource,
    TopicStatus,
    new_state,
)
from app.trace import MemorySink, Tracer

CARD = KBCard(id="sync-vs-async", triggers=[], spawns_topics=["retry-semantics", "idempotency"],
              title="Sync vs async", body="", path="x")


def base_state(**overrides):
    state = new_state("s", "obj", "x.md")
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")]
    state["current_topic_id"] = "a"
    state["current_options"] = [Option(name="Postgres", pros=[], cons=[], when_to_pick="w")]
    state["current_recommendation"] = "Postgres"
    state["current_consequence"] = "writer lock contention"
    state["current_evidence"] = Evidence(
        citations=[Citation(kind="kb", ref="sync-vs-async", title="Sync vs async")],
        card_ids=["sync-vs-async"],
    )
    state["user_choice"] = "Postgres"
    state["user_rationale"] = "team already runs it"
    state.update(overrides)
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def build(monkeypatch, cards=(CARD,)):
    monkeypatch.setattr("app.nodes.recorder.load_cards", lambda _dir: list(cards))
    return make_recorder(Settings(anthropic_api_key="k"))


def test_recorder_appends_a_decision_and_resolves_the_topic(monkeypatch):
    result = build(monkeypatch)(base_state(), config())
    record = result["decisions"][0]
    assert record.decision == "Postgres"
    assert record.rationale == "team already runs it"
    assert record.topic_title == "Datastore"
    assert result["topics"][0].status is TopicStatus.RESOLVED


def test_agreement_leaves_risk_accepted_empty(monkeypatch):
    result = build(monkeypatch)(base_state(), config())
    assert result["decisions"][0].risk_accepted is None


def test_divergence_records_the_challenge_as_the_accepted_risk(monkeypatch):
    state = base_state(user_choice="SQLite", challenge_text="8 workers contend on the writer lock")
    record = build(monkeypatch)(state, config())["decisions"][0]
    assert record.agent_recommended == "Postgres"
    assert record.user_chose == "SQLite"
    # Assert on text unique to challenge_text. Both fixture strings contain
    # "writer lock", so matching that would pass even if the fallback order
    # were reversed.
    assert "8 workers" in record.risk_accepted


def test_divergence_without_challenge_text_falls_back_to_the_consequence(monkeypatch):
    state = base_state(user_choice="SQLite", challenge_text=None)
    record = build(monkeypatch)(state, config())["decisions"][0]
    assert record.risk_accepted == "writer lock contention"


def test_cited_cards_spawn_follow_up_topics(monkeypatch):
    result = build(monkeypatch)(base_state(), config())
    spawned = [t for t in result["topics"] if t.source is TopicSource.SPAWNED]
    assert {t.id for t in spawned} == {"retry-semantics", "idempotency"}
    assert all(t.parent_id == "a" for t in spawned)


def test_spawned_topics_beyond_depth_are_created_deferred(monkeypatch):
    state = base_state()
    state["topics"] = [
        Topic(id="root", title="R", why_it_matters="w"),
        Topic(id="mid", title="M", why_it_matters="w", parent_id="root", source=TopicSource.SPAWNED),
        Topic(id="a", title="Datastore", why_it_matters="w", parent_id="mid", source=TopicSource.SPAWNED),
    ]
    result = build(monkeypatch)(state, config())
    spawned = next(t for t in result["topics"] if t.id == "retry-semantics")
    assert spawned.status is TopicStatus.DEFERRED
    assert "depth" in (spawned.deferral_reason or "")


def test_spawning_stops_at_the_total_topic_cap(monkeypatch):
    sink = MemorySink()
    state = base_state()
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")] + [
        Topic(id=f"filler{i}", title="F", why_it_matters="w") for i in range(MAX_TOPICS)
    ]
    result = build(monkeypatch)(state, config(sink))
    # Both spawns should be absent (none added).
    assert "retry-semantics" not in {t.id for t in result["topics"]}
    assert "idempotency" not in {t.id for t in result["topics"]}
    # Each dropped spawn must be named in a spawn_capped event (no silent losses).
    spawn_capped = [s for s in sink.spans if s.name == "spawn_capped"]
    dropped_ids = {s.attributes.get("dropped") for s in spawn_capped}
    assert "retry-semantics" in dropped_ids
    assert "idempotency" in dropped_ids


def test_duplicate_spawns_are_not_re_added(monkeypatch):
    state = base_state()
    state["topics"].append(Topic(id="retry-semantics", title="Retry", why_it_matters="w"))
    result = build(monkeypatch)(state, config())
    assert [t.id for t in result["topics"]].count("retry-semantics") == 1


def test_recorder_emits_decision_and_spawn_events(monkeypatch):
    sink = MemorySink()
    build(monkeypatch)(base_state(), config(sink))
    names = {s.name for s in sink.spans}
    assert "decision_recorded" in names
    assert "topic_spawned" in names


def test_recorder_carries_the_citations_onto_the_record(monkeypatch):
    record = build(monkeypatch)(base_state(), config())["decisions"][0]
    assert [c.ref for c in record.citations] == ["sync-vs-async"]
