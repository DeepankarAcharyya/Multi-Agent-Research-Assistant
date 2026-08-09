from app.nodes.selector import TopicChoice, make_topic_selector
from app.state import DecisionRecord, Topic, TopicStatus, new_state
from app.trace import MemorySink, SpanKind, Tracer


def state_with(topics):
    state = new_state("s", "obj", "x.md")
    state["topics"] = topics
    state["challenge_issued"] = True
    state["user_choice"] = "stale"
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def make(monkeypatch, outcome):
    def fake(model, schema, messages, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("app.nodes.selector.call_structured", fake)
    return make_topic_selector(model=object())


def test_selector_uses_the_model_choice_when_it_is_valid(monkeypatch):
    node = make(monkeypatch, TopicChoice(topic_id="b", why_now="depends on the datastore"))
    topics = [Topic(id="a", title="A", why_it_matters="w", priority=10),
              Topic(id="b", title="B", why_it_matters="w", priority=90)]
    assert node(state_with(topics), config())["current_topic_id"] == "b"


def test_selector_falls_back_to_priority_on_an_unknown_id(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, TopicChoice(topic_id="ghost", why_now="nope"))
    topics = [Topic(id="a", title="A", why_it_matters="w", priority=10),
              Topic(id="b", title="B", why_it_matters="w", priority=90)]
    assert node(state_with(topics), config(sink))["current_topic_id"] == "a"
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_selector_falls_back_when_the_model_picks_a_resolved_topic(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, TopicChoice(topic_id="done", why_now="already decided"))
    topics = [Topic(id="done", title="D", why_it_matters="w", priority=1, status=TopicStatus.RESOLVED),
              Topic(id="a", title="A", why_it_matters="w", priority=10)]
    assert node(state_with(topics), config(sink))["current_topic_id"] == "a"
    # All three fallback causes must stay measurable, not just the other two.
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_selector_falls_back_when_the_model_call_raises(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, RuntimeError("model down"))
    topics = [Topic(id="a", title="A", why_it_matters="w", priority=10)]
    assert node(state_with(topics), config(sink))["current_topic_id"] == "a"
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_selector_returns_none_when_nothing_is_open(monkeypatch):
    node = make(monkeypatch, TopicChoice(topic_id="a", why_now="x"))
    topics = [Topic(id="a", title="A", why_it_matters="w", status=TopicStatus.RESOLVED)]
    assert node(state_with(topics), config())["current_topic_id"] is None


def test_selector_clears_per_topic_state(monkeypatch):
    node = make(monkeypatch, TopicChoice(topic_id="a", why_now="x"))
    result = node(state_with([Topic(id="a", title="A", why_it_matters="w")]), config())
    assert result["challenge_issued"] is False
    assert result["user_choice"] is None
    assert result["current_options"] == []
    assert result["current_recommendation"] is None


def test_selector_opens_a_topic_span(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, TopicChoice(topic_id="a", why_now="x"))
    node(state_with([Topic(id="a", title="A", why_it_matters="w")]), config(sink))
    assert any(s.kind is SpanKind.TOPIC for s in sink.spans)


def test_selector_gives_the_model_the_decisions_so_far(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["messages"] = messages
        return TopicChoice(topic_id="a", why_now="x")

    monkeypatch.setattr("app.nodes.selector.call_structured", fake)
    node = make_topic_selector(model=object())
    state = state_with([Topic(id="a", title="A", why_it_matters="w")])
    state["decisions"] = [
        DecisionRecord(topic_id="d", topic_title="Datastore", decision="Postgres",
                       rationale="r", agent_recommended="Postgres", user_chose="Postgres")
    ]
    node(state, config())
    assert "Postgres" in str(seen["messages"])
