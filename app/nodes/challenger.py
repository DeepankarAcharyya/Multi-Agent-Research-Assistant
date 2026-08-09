from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app.llm import call_structured
from app.state import DesignState, topic_by_id
from app.trace import get_tracer, traced_node

CHALLENGER_PROMPT = """The user has chosen against your recommendation. Push back
exactly once, then the decision is theirs.

Objective: {objective}
Topic: {topic_title}
You recommended: {recommendation}
The user chose: {choice}
Their reasoning: {rationale}

State the single most important consequence of their choice that their
reasoning does not account for. Name a specific component from the objective
and give a concrete mechanism, threshold, or number.

Do not ask "are you sure". Do not restate the tradeoff generically. If you
cannot name something specific, say what would need to be true for their
choice to be safe."""


class Challenge(BaseModel):
    consequence: str
    component: str


def make_challenger(model: Any, handler: Any | None = None) -> Callable:
    """Fires at most once per topic — bounded push-back keeps termination
    provable and keeps the agent from arguing in a loop."""

    @traced_node("challenger")
    def challenger(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        topic = topic_by_id(state["topics"], state["current_topic_id"] or "")
        prompt = CHALLENGER_PROMPT.format(
            objective=state["objective"],
            topic_title=topic.title if topic else "unknown",
            recommendation=state.get("current_recommendation"),
            choice=state.get("user_choice"),
            rationale=state.get("user_rationale") or "(none given)",
        )
        try:
            challenge = call_structured(
                model, Challenge, [("human", prompt)], tracer=tracer, handler=handler
            )
        except Exception as exc:
            tracer.event("fallback_taken", node="challenger", reason=str(exc)[:200])
            return {"challenge_issued": True, "challenge_text": None}

        tracer.event(
            "challenge_issued",
            topic_id=state.get("current_topic_id"),
            component=challenge.component,
        )
        return {"challenge_issued": True, "challenge_text": challenge.consequence}

    return challenger
