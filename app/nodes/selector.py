from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app.llm import call_structured
from app.state import DesignState, open_topics
from app.trace import SpanKind, get_tracer, traced_node

SELECTOR_PROMPT = """You are sequencing an architecture design session.

Objective: {objective}

Decisions already made:
{decisions}

Open topics, any of which could be raised next:
{topics}

Pick the ONE topic to raise next — the one whose answer most constrains the
remaining open topics given what has already been decided. Return its exact
id and a one-line reason."""


class TopicChoice(BaseModel):
    topic_id: str
    why_now: str


_RESET = {
    "challenge_issued": False,
    "current_options": [],
    "current_recommendation": None,
    "current_consequence": None,
    "user_choice": None,
    "user_rationale": None,
    "challenge_text": None,
}


def make_topic_selector(model: Any, handler: Any | None = None) -> Callable:
    """The one place an LLM makes a routing decision — with a deterministic
    priority-ordered fallback behind it."""

    @traced_node("topic_selector")
    def topic_selector(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        candidates = open_topics(state["topics"])
        if not candidates:
            return {"current_topic_id": None, **_RESET}

        by_priority = sorted(candidates, key=lambda t: (t.priority, t.id))
        chosen_id = by_priority[0].id
        valid_ids = {t.id for t in candidates}

        prompt = SELECTOR_PROMPT.format(
            objective=state["objective"],
            decisions="\n".join(
                f"- {d.topic_title}: {d.decision}" for d in state["decisions"]
            )
            or "- (none yet)",
            topics="\n".join(f"- {t.id}: {t.title} — {t.why_it_matters}" for t in candidates),
        )
        try:
            choice = call_structured(
                model, TopicChoice, [("human", prompt)], tracer=tracer, handler=handler
            )
            if choice.topic_id in valid_ids:
                chosen_id = choice.topic_id
            else:
                tracer.event(
                    "fallback_taken",
                    node="topic_selector",
                    reason=f"model returned unknown or closed topic id {choice.topic_id!r}",
                )
        except Exception as exc:
            tracer.event("fallback_taken", node="topic_selector", reason=str(exc)[:200])

        with tracer.span(SpanKind.TOPIC, f"topic:{chosen_id}"):
            pass

        return {"current_topic_id": chosen_id, **_RESET}

    return topic_selector
