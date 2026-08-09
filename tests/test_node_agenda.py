from app.kb.loader import KBCard
from app.nodes.agenda import (
    ProposedAgenda,
    ProposedTopic,
    apply_agenda_edits,
    make_agenda_builder,
)
from app.state import MAX_TOPICS, SPINE_TOPICS, Topic, TopicSource, new_state
from app.trace import MemorySink, Tracer


class FakeCallStructured:
    def __init__(self, agenda):
        self.agenda = agenda

    def __call__(self, model, schema, messages, **kwargs):
        return self.agenda


def build(monkeypatch, agenda, cards=()):
    monkeypatch.setattr("app.nodes.agenda.call_structured", FakeCallStructured(agenda))
    monkeypatch.setattr("app.nodes.agenda.load_cards", lambda _dir: list(cards))
    from app.config import Settings

    return make_agenda_builder(model=object(), settings=Settings(anthropic_api_key="k"))


def config():
    return {"configurable": {"tracer": Tracer("s", MemorySink())}}


def test_agenda_always_contains_the_full_spine(monkeypatch):
    node = build(monkeypatch, ProposedAgenda(topics=[]))
    result = node(new_state("s", "Build a URL shortener", "x.md"), config())
    spine_ids = {t.id for t in SPINE_TOPICS}
    assert spine_ids <= {t.id for t in result["topics"]}


def test_llm_proposed_topics_are_added_and_marked_llm_source(monkeypatch):
    agenda = ProposedAgenda(
        topics=[ProposedTopic(id="short-code-collisions", title="Short code collisions",
                              why_it_matters="determines the id scheme", priority=35)]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "Build a URL shortener", "x.md"), config())
    extra = next(t for t in result["topics"] if t.id == "short-code-collisions")
    assert extra.source is TopicSource.LLM


def test_kb_trigger_topics_are_added_with_kb_source(monkeypatch):
    card = KBCard(id="sync-vs-async", triggers=["background job"], spawns_topics=["retry-semantics"],
                  title="Sync vs async", body="", path="x")
    node = build(monkeypatch, ProposedAgenda(topics=[]), cards=[card])
    result = node(new_state("s", "We need a background job runner", "x.md"), config())
    triggered = next(t for t in result["topics"] if t.id == "retry-semantics")
    assert triggered.source is TopicSource.KB_TRIGGER


def test_duplicate_ids_across_sources_are_collapsed(monkeypatch):
    agenda = ProposedAgenda(
        topics=[ProposedTopic(id="failure-modes", title="Dupe", why_it_matters="dupe", priority=99)]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "obj", "x.md"), config())
    assert [t.id for t in result["topics"]].count("failure-modes") == 1


def test_agenda_is_capped_at_max_topics(monkeypatch):
    agenda = ProposedAgenda(
        topics=[ProposedTopic(id=f"t{i}", title=f"T{i}", why_it_matters="w", priority=i)
                for i in range(1, 51)]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "obj", "x.md"), config())
    assert len(result["topics"]) == MAX_TOPICS


def test_topics_come_out_sorted_by_priority(monkeypatch):
    node = build(monkeypatch, ProposedAgenda(topics=[]))
    result = node(new_state("s", "obj", "x.md"), config())
    priorities = [t.priority for t in result["topics"]]
    assert priorities == sorted(priorities)


def test_topics_with_equal_priority_sorted_by_id(monkeypatch):
    agenda = ProposedAgenda(
        topics=[
            ProposedTopic(id="zebra", title="Z", why_it_matters="w", priority=50),
            ProposedTopic(id="alpha", title="A", why_it_matters="w", priority=50),
            ProposedTopic(id="beta", title="B", why_it_matters="w", priority=50),
        ]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "obj", "x.md"), config())
    # Find the three topics we added
    three_topics = [t for t in result["topics"] if t.id in ("alpha", "beta", "zebra")]
    assert [t.id for t in three_topics] == ["alpha", "beta", "zebra"]


def test_apply_agenda_edits_drops_a_topic():
    topics = [Topic(id="a", title="A", why_it_matters="w"), Topic(id="b", title="B", why_it_matters="w")]
    assert [t.id for t in apply_agenda_edits(topics, "drop b")] == ["a"]


def test_apply_agenda_edits_adds_a_topic():
    topics = [Topic(id="a", title="A", why_it_matters="w")]
    edited = apply_agenda_edits(topics, "add auth: Authentication model")
    assert edited[-1].id == "auth"
    assert edited[-1].title == "Authentication model"


def test_apply_agenda_edits_ignores_noise_and_blank_approval():
    topics = [Topic(id="a", title="A", why_it_matters="w")]
    assert apply_agenda_edits(topics, "looks good, go ahead") == topics
    assert apply_agenda_edits(topics, "") == topics


def test_apply_agenda_edits_handles_several_commands_in_one_reply():
    topics = [Topic(id="a", title="A", why_it_matters="w"), Topic(id="b", title="B", why_it_matters="w")]
    edited = apply_agenda_edits(topics, "drop a\nadd c: C topic")
    assert [t.id for t in edited] == ["b", "c"]
