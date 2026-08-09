from collections.abc import Callable

from langchain_core.runnables import RunnableConfig

from app.config import Settings
from app.kb.loader import load_cards
from app.state import (
    MAX_SPAWN_DEPTH,
    MAX_TOPICS,
    DecisionRecord,
    DesignState,
    Topic,
    TopicSource,
    TopicStatus,
    spawn_depth,
    topic_by_id,
)
from app.trace import get_tracer, traced_node


def make_recorder(settings: Settings) -> Callable:
    @traced_node("recorder")
    def recorder(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        topic_id = state["current_topic_id"] or ""
        topic = topic_by_id(state["topics"], topic_id)
        if topic is None or not state.get("user_choice"):
            # A no-op here silently discards whatever research/advisor work was
            # already spent on this topic and re-runs the same interrupt with no
            # message. Emit the loss as a trace event so it is measurable instead
            # of invisible.
            tracer.event(
                "fallback_taken",
                node="recorder",
                reason="empty user_choice" if topic is not None else "unknown topic_id",
                topic_id=topic_id,
            )
            return {}

        recommended = state.get("current_recommendation") or ""
        chose = state["user_choice"]
        diverged = bool(recommended) and chose != recommended
        evidence = state.get("current_evidence")

        # On divergence, fallback to current_consequence is safe: route_after_decision
        # only reaches the recorder when advisor succeeds, which guarantees a non-empty
        # consequence (validated by validate_advice). A future change to the advisor
        # or challenger contract must preserve this invariant to avoid silent loss.
        record = DecisionRecord(
            topic_id=topic_id,
            topic_title=topic.title,
            decision=chose,
            rationale=state.get("user_rationale") or "",
            alternatives_considered=list(state["current_options"]),
            agent_recommended=recommended,
            user_chose=chose,
            risk_accepted=(
                (state.get("challenge_text") or state.get("current_consequence"))
                if diverged
                else None
            ),
            citations=list(evidence.citations) if evidence else [],
        )
        tracer.event("decision_recorded", topic_id=topic_id, diverged=diverged)

        topics = [
            t.model_copy(update={"status": TopicStatus.RESOLVED}) if t.id == topic_id else t
            for t in state["topics"]
        ]

        # Spawn follow-ups from the cards this decision actually rested on.
        cards_by_id = {c.id: c for c in load_cards(settings.kb_dir)}
        cited_ids = evidence.card_ids if evidence else []
        depth = spawn_depth(topics, topic_id)
        existing = {t.id for t in topics}

        for card_id in cited_ids:
            card = cards_by_id.get(card_id)
            if card is None:
                continue
            for spawned_id in card.spawns_topics:
                if spawned_id in existing:
                    continue
                if len(topics) >= MAX_TOPICS:
                    # `continue`, not `break`: every dropped id must be named.
                    # Breaking would leave the rest of this card's spawns
                    # dropped with no event at all — a silent loss.
                    tracer.event(
                        "spawn_capped", reason=f"topic cap of {MAX_TOPICS} reached", dropped=spawned_id
                    )
                    continue
                beyond = depth > MAX_SPAWN_DEPTH
                topics.append(
                    Topic(
                        id=spawned_id,
                        title=spawned_id.replace("-", " ").capitalize(),
                        why_it_matters=f"Opened by deciding {topic.title.lower()}.",
                        status=TopicStatus.DEFERRED if beyond else TopicStatus.OPEN,
                        deferral_reason="beyond session spawn depth" if beyond else None,
                        priority=75,
                        source=TopicSource.SPAWNED,
                        parent_id=topic_id,
                    )
                )
                existing.add(spawned_id)
                tracer.event("topic_spawned", topic_id=spawned_id, parent_id=topic_id, deferred=beyond)

        return {"decisions": [*state["decisions"], record], "topics": topics}

    return recorder
