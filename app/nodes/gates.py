from typing import Any

from langgraph.types import interrupt

from app.state import DesignState, TopicStatus, topic_by_id
from app.trace import traced_node

MIN_RATIONALE_CHARS = 10
FINISH_COMMAND = "/finish"
DEFER_COMMAND = "/defer"


def parse_decision(response: Any) -> tuple[str, str]:
    """Normalize a user reply into (choice, rationale).

    Accepts a structured dict from an API caller, or the natural
    "<choice> because <rationale>" a CLI user types.
    """
    if isinstance(response, dict):
        return (
            str(response.get("choice", "")).strip(),
            str(response.get("rationale", "")).strip(),
        )
    text = str(response or "").strip()
    if not text:
        return "", ""
    lowered = text.lower()
    marker = " because "
    index = lowered.find(marker)
    if index == -1:
        return text, ""
    return text[:index].strip(), text[index + len(marker) :].strip()


def _payload(state: DesignState, awaiting: str, prompt: str) -> dict:
    topic = topic_by_id(state["topics"], state["current_topic_id"] or "")
    return {
        "awaiting": awaiting,
        "prompt": prompt,
        "topic": topic.model_dump() if topic else None,
        "options": [o.model_dump() for o in state["current_options"]],
        "recommendation": state.get("current_recommendation"),
        "consequence": state.get("current_consequence"),
    }


@traced_node("decision_gate")
def decision_gate(state: DesignState, config: Any) -> dict:
    """Interrupt 2 of 3. Collects the choice and the user's own reasoning.

    The rationale is the user's, not the agent's — that is what makes the
    output a decision record rather than a transcript. Re-interrupt until
    there is one.
    """
    response = interrupt(
        _payload(state, "topic_decision", "Which option, and why? (/defer, /finish)")
    )
    choice, rationale = parse_decision(response)

    if choice.lower().startswith(FINISH_COMMAND):
        return {"finalized": True, "user_choice": None}

    if choice.lower().startswith(DEFER_COMMAND):
        topics = [
            t.model_copy(
                update={
                    "status": TopicStatus.DEFERRED,
                    "deferral_reason": rationale or "deferred by the user",
                }
            )
            if t.id == state["current_topic_id"]
            else t
            for t in state["topics"]
        ]
        return {"topics": topics, "user_choice": None, "user_rationale": None}

    while len(rationale) < MIN_RATIONALE_CHARS:
        follow_up = interrupt(
            _payload(
                state,
                "rationale",
                f"Recorded '{choice}'. What is the reasoning behind it? "
                "This goes in the design document as your rationale.",
            )
        )
        _, rationale = parse_decision(follow_up)
        if not rationale:
            rationale = str(follow_up or "").strip()

    return {"user_choice": choice, "user_rationale": rationale}
