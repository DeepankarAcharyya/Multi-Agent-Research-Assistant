from pathlib import Path

from app.render import render_document
from app.state import (
    Citation,
    DecisionRecord,
    Option,
    Topic,
    TopicSource,
    TopicStatus,
    new_state,
)

GOLDEN = Path(__file__).parent / "golden"


def sample_state():
    state = new_state("s1", "Build a URL shortener", "docs/designs/x.md")
    state["topics"] = [
        Topic(id="data-model", title="Data model and storage", why_it_matters="hard to reverse",
              status=TopicStatus.RESOLVED, priority=30, source=TopicSource.SPINE),
        Topic(id="failure-modes", title="Failure modes", why_it_matters="what breaks first",
              status=TopicStatus.RESOLVED, priority=40, source=TopicSource.SPINE),
        Topic(id="rollout", title="Rollout and migration", why_it_matters="how it ships",
              status=TopicStatus.DEFERRED, priority=60, source=TopicSource.SPINE,
              deferral_reason="user ended the session early"),
    ]
    state["decisions"] = [
        DecisionRecord(
            topic_id="data-model",
            topic_title="Data model and storage",
            decision="Postgres with a unique index on the short code",
            rationale="The team already runs Postgres and needs transactional writes.",
            alternatives_considered=[
                Option(name="Redis", pros=["fast reads"], cons=["durability config is subtle"],
                       when_to_pick="read-dominated with tolerable loss",
                       sources=[Citation(kind="kb", ref="cache-vs-store", title="Cache vs store of record")]),
            ],
            agent_recommended="Postgres with a unique index on the short code",
            user_chose="Postgres with a unique index on the short code",
            citations=[Citation(kind="web", ref="https://example.com/pg", title="Postgres docs")],
        ),
        DecisionRecord(
            topic_id="failure-modes",
            topic_title="Failure modes",
            decision="SQLite instead, single writer",
            rationale="Keeping the deployment to one box for now.",
            alternatives_considered=[],
            agent_recommended="Postgres",
            user_chose="SQLite instead, single writer",
            risk_accepted="SQLite serializes writes; with 8 workers this becomes writer lock contention before 200 writes/sec.",
        ),
    ]
    return state


def test_full_session_matches_golden_file():
    state = sample_state()
    state["finalized"] = True
    state["summary"] = "A URL shortener backed by Postgres."
    state["build_steps"] = ["Create the schema", "Add the redirect handler"]
    assert render_document(state) == (GOLDEN / "full_session.md").read_text()


def test_mid_session_matches_golden_file():
    state = sample_state()
    assert render_document(state) == (GOLDEN / "mid_session.md").read_text()


def test_accepted_risks_section_is_omitted_when_no_decision_diverged():
    state = sample_state()
    state["decisions"] = [state["decisions"][0]]
    assert "Accepted Risks" not in render_document(state)


def test_accepted_risks_section_appears_on_divergence():
    document = render_document(sample_state())
    assert "## Accepted Risks" in document
    assert "writer lock contention" in document


def test_open_questions_lists_deferred_topics_with_reason():
    document = render_document(sample_state())
    assert "Rollout and migration" in document
    assert "user ended the session early" in document


def test_build_steps_are_a_placeholder_until_finalized():
    document = render_document(sample_state())
    assert "_Generated when the session is finalized._" in document


def test_render_is_deterministic():
    # Two independently-constructed states built from equal data (not the
    # same object reused) must render identically — render_document is a
    # pure function of state's *values*, with no dependence on object
    # identity, insertion order side effects, or hidden mutable state.
    assert render_document(sample_state()) == render_document(sample_state())
