from app.config import Settings
from app.kb.loader import KBCard
from app.nodes.researcher import make_researcher
from app.state import Topic, new_state
from app.tools.tavily import SearchOutcome, SearchResult
from app.trace import MemorySink, SpanKind, Tracer


class FakeSearch:
    def __init__(self, outcome):
        self.outcome = outcome
        self.queries = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        return self.outcome


def state_with_topic():
    state = new_state("s", "Build a webhook receiver", "x.md")
    state["topics"] = [Topic(id="a", title="Delivery guarantees", why_it_matters="w")]
    state["current_topic_id"] = "a"
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def build(monkeypatch, outcome, cards=()):
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: list(cards))
    return make_researcher(FakeSearch(outcome), Settings(anthropic_api_key="k"))


def test_web_results_become_citations(monkeypatch):
    outcome = SearchOutcome(results=[SearchResult(title="T", url="https://e/1", content="body")])
    node = build(monkeypatch, outcome)
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert evidence.citations[0].kind == "web"
    assert evidence.citations[0].ref == "https://e/1"
    assert evidence.degraded is False


def test_kb_cards_become_citations_and_enter_the_bundle(monkeypatch):
    card = KBCard(id="polling-vs-push", triggers=["webhook"], spawns_topics=[],
                  title="Polling versus push", body="## Axes\nfreshness", path="x")
    node = build(monkeypatch, SearchOutcome(), cards=[card])
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert any(c.kind == "kb" and c.ref == "polling-vs-push" for c in evidence.citations)
    assert "freshness" in evidence.bundle_text
    assert evidence.card_ids == ["polling-vs-push"]


def test_search_query_combines_objective_and_topic(monkeypatch):
    search = FakeSearch(SearchOutcome())
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: [])
    node = make_researcher(search, Settings(anthropic_api_key="k"))
    node(state_with_topic(), config())
    assert "webhook receiver" in search.queries[0]
    assert "Delivery guarantees" in search.queries[0]


def test_degraded_search_still_produces_evidence(monkeypatch):
    node = build(monkeypatch, SearchOutcome(degraded=True, error="rate limited"))
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert evidence.degraded is True
    assert evidence.citations == []


def test_degradation_emits_a_trace_event(monkeypatch):
    sink = MemorySink()
    node = build(monkeypatch, SearchOutcome(degraded=True, error="rate limited"))
    node(state_with_topic(), config(sink))
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_evidence_is_capped_at_max_sources(monkeypatch):
    results = [SearchResult(title=f"t{i}", url=f"https://e/{i}", content="c") for i in range(20)]
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: [])
    node = make_researcher(FakeSearch(SearchOutcome(results=results)),
                           Settings(anthropic_api_key="k"), max_sources=3)
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert len(evidence.citations) == 3


def test_researcher_runs_inside_a_node_span(monkeypatch):
    sink = MemorySink()
    node = build(monkeypatch, SearchOutcome())
    node(state_with_topic(), config(sink))
    assert any(s.kind is SpanKind.NODE and s.name == "researcher" for s in sink.spans)


def test_card_ids_only_contains_ids_from_capped_citations(monkeypatch):
    # Create 6 KB cards that will all match the topic
    cards = [
        KBCard(id=f"card-{i}", triggers=["webhook"], spawns_topics=[],
               title=f"Card {i}", body=f"Content {i}", path="x")
        for i in range(6)
    ]
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: cards)
    # With max_sources=3, KB limit becomes max(1, 3-2) = 1, so only 1 card is used
    node = make_researcher(FakeSearch(SearchOutcome()),
                           Settings(anthropic_api_key="k"), max_sources=3)
    evidence = node(state_with_topic(), config())["current_evidence"]
    # card_ids should only contain the one card that made it into citations
    assert len(evidence.card_ids) == 1
    assert evidence.card_ids[0] in [c.ref for c in evidence.citations if c.kind == "kb"]
    # Verify card_ids is shorter than the full match list
    assert len(evidence.card_ids) < len(cards)


def test_web_results_included_even_with_many_matched_cards(monkeypatch):
    # Create many KB cards that match the topic
    cards = [
        KBCard(id=f"card-{i}", triggers=["webhook"], spawns_topics=[],
               title=f"Card {i}", body=f"Content {i}", path="x")
        for i in range(10)
    ]
    # Also provide web results
    web_results = [SearchResult(title=f"Web {i}", url=f"https://e/{i}", content="body")
                   for i in range(3)]
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: cards)
    node = make_researcher(FakeSearch(SearchOutcome(results=web_results)),
                           Settings(anthropic_api_key="k"), max_sources=5)
    evidence = node(state_with_topic(), config())["current_evidence"]
    # Should have at least one web result in the returned citations
    web_citations = [c for c in evidence.citations if c.kind == "web"]
    assert len(web_citations) > 0
