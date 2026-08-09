from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.state import DesignState, Option, TopicStatus, topic_by_id
from app.trace import traced_node, get_tracer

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


def _command(choice: str) -> str | None:
    """Match a slash command on a whole-token boundary.

    `startswith` would read a legitimate choice like "/finished-migration" as
    `/finish` and silently end the session, discarding what the user actually
    chose.
    """
    stripped = (choice or "").strip()
    if not stripped:
        return None
    token = stripped.split(maxsplit=1)[0].lower()
    return token if token in (FINISH_COMMAND, DEFER_COMMAND) else None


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
def decision_gate(state: DesignState, config: RunnableConfig | None = None) -> dict:
    """Interrupt 2 of 3. Collects the choice and the user's own reasoning.

    The rationale is the user's, not the agent's — that is what makes the
    output a decision record rather than a transcript. Re-interrupt until
    there is one.
    """
    response = interrupt(
        _payload(state, "topic_decision", "Which option, and why? (/defer, /finish)")
    )
    choice, rationale = parse_decision(response)

    # An empty choice must not fall through: parse_decision("") -> ("", "") passes
    # _command's empty check, the rationale loop below can still be satisfied on
    # its own, and the node would return user_choice="" — which the recorder's
    # `not state.get("user_choice")` guard silently no-ops on. That throws away a
    # completed research/advisor cycle with no message and no trace event. Keep
    # re-interrupting until there is an actual choice, exactly as the rationale
    # loop already does for the rationale.
    while not choice:
        response = interrupt(
            _payload(
                state,
                "topic_decision",
                "I didn't catch an option. Which one are you choosing? (/defer, /finish)",
            )
        )
        choice, rationale = parse_decision(response)

    command = _command(choice)

    if command == FINISH_COMMAND:
        # Keep the user's parting words in the trace rather than dropping them;
        # there is no state field for "why I stopped".
        get_tracer(config).event("session_finished_by_user", note=rationale or "")
        return {"finalized": True, "user_choice": None}

    if command == DEFER_COMMAND:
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


NEGATIONS = ("not", "but", "except", "besides", "anything but", "rather than", "instead of")


def _preceded_by_negation(text: str, match_start: int) -> bool:
    """True when the words immediately before the matched option name negate
    it, e.g. 'anything but SQLite' or 'not Postgres'. A bare substring match
    would otherwise read that as switching TO the named option."""
    prefix = text[:match_start]
    return any(prefix.rstrip().endswith(negation) for negation in NEGATIONS)


def switch_choice_from_reply(reply: str, options: list[Option]) -> str | None:
    """Return the option the user switched to, or None if they confirmed.

    Longest name first so 'Postgres read replica' wins over 'Postgres'. A
    match immediately preceded by a negation ('not', 'anything but', ...)
    is treated as a confirmation of the current choice, not a switch.
    """
    text = (reply or "").lower()
    if not text:
        return None
    for option in sorted(options, key=lambda o: -len(o.name)):
        name = option.name.lower()
        index = text.find(name)
        if index != -1 and not _preceded_by_negation(text, index):
            return option.name
    return None


@traced_node("challenge_gate")
def challenge_gate(state: DesignState, config: RunnableConfig | None = None) -> dict:
    """Interrupt 3 of 3. The user confirms or switches after the push-back."""
    reply = interrupt(
        {
            "awaiting": "challenge_response",
            "prompt": "Confirm, or name a different option.",
            "challenge": state.get("challenge_text"),
            "options": [o.model_dump() for o in state["current_options"]],
            "current_choice": state.get("user_choice"),
        }
    )
    switched = switch_choice_from_reply(str(reply or ""), state["current_options"])
    if switched and switched != state.get("user_choice"):
        # challenge_text was written about the PREVIOUS choice; leaving it
        # intact would attach the abandoned option's risk to the new one in
        # the Accepted Risks section. Clear it so the recorder falls back to
        # current_consequence, which is about the topic rather than an option.
        return {"user_choice": switched, "challenge_text": None}
    return {}
