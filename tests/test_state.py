from app.state import (
    MAX_SPAWN_DEPTH,
    SPINE_TOPICS,
    DecisionRecord,
    Option,
    Topic,
    TopicSource,
    TopicStatus,
    is_complete,
    new_state,
    open_topics,
    spawn_depth,
    topic_by_id,
)


def _topic(topic_id: str, **kw) -> Topic:
    defaults = dict(
        title=f"Topic {topic_id}",
        why_it_matters="because",
        priority=50,
        source=TopicSource.SPINE,
    )
    return Topic(id=topic_id, **{**defaults, **kw})


def test_new_state_starts_with_no_topics_or_decisions():
    state = new_state("s1", "Build a rate limiter", "docs/designs/x.md")
    assert state["session_id"] == "s1"
    assert state["objective"] == "Build a rate limiter"
    assert state["topics"] == []
    assert state["decisions"] == []
    assert state["challenge_issued"] is False
    assert state["finalized"] is False


def test_open_topics_excludes_resolved_and_deferred():
    topics = [
        _topic("a"),
        _topic("b", status=TopicStatus.RESOLVED),
        _topic("c", status=TopicStatus.DEFERRED),
    ]
    assert [t.id for t in open_topics(topics)] == ["a"]


def test_topic_by_id_returns_none_when_missing():
    assert topic_by_id([_topic("a")], "zzz") is None


def test_spawn_depth_counts_lineage():
    topics = [
        _topic("root"),
        _topic("child", parent_id="root", source=TopicSource.SPAWNED),
        _topic("grand", parent_id="child", source=TopicSource.SPAWNED),
    ]
    assert spawn_depth(topics, None) == 0
    assert spawn_depth(topics, "root") == 1
    assert spawn_depth(topics, "child") == 2
    assert spawn_depth(topics, "grand") == 3
    assert spawn_depth(topics, "grand") > MAX_SPAWN_DEPTH


def test_spawn_depth_survives_a_broken_parent_link():
    topics = [_topic("orphan", parent_id="ghost", source=TopicSource.SPAWNED)]
    assert spawn_depth(topics, "orphan") == 1


def test_is_complete_only_when_no_topic_is_open():
    state = new_state("s1", "obj", "p.md")
    state["topics"] = [_topic("a")]
    assert is_complete(state) is False
    state["topics"] = [_topic("a", status=TopicStatus.DEFERRED)]
    assert is_complete(state) is True


def test_decision_record_defaults_risk_accepted_to_none():
    record = DecisionRecord(
        topic_id="a",
        topic_title="Datastore",
        decision="Postgres",
        rationale="team knows it",
        alternatives_considered=[],
        agent_recommended="Postgres",
        user_chose="Postgres",
    )
    assert record.risk_accepted is None


def test_option_requires_sources_field_even_when_empty():
    option = Option(name="X", pros=["p"], cons=["c"], when_to_pick="always")
    assert option.sources == []


def test_spine_topics_are_unique_and_cover_failure_modes():
    ids = [t.id for t in SPINE_TOPICS]
    assert len(ids) == len(set(ids))
    assert "failure-modes" in ids
