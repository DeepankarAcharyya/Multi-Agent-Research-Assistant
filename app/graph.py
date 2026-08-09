from collections.abc import Callable
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from app.state import DesignState, open_topics

NODE_NAMES: tuple[str, ...] = (
    "agenda_builder",
    "agenda_review",
    "topic_selector",
    "researcher",
    "advisor",
    "decision_gate",
    "challenger",
    "challenge_gate",
    "recorder",
    "doc_writer",
    "finalize",
)


def route_after_selector(state: DesignState) -> Literal["researcher", "finalize"]:
    """Termination is a length check, not a model's opinion."""
    if state.get("finalized"):
        return "finalize"
    return "researcher" if open_topics(state["topics"]) else "finalize"


def route_after_decision(state: DesignState) -> Literal["challenger", "recorder"]:
    """Push back exactly once, then defer to the user."""
    if state.get("challenge_issued"):
        return "recorder"
    chose = (state.get("user_choice") or "").strip()
    recommended = (state.get("current_recommendation") or "").strip()
    if chose and recommended and chose != recommended:
        return "challenger"
    return "recorder"


def build_graph(nodes: dict[str, Callable], checkpointer: Any | None = None):
    """Wire the state machine from a name -> callable mapping.

    Injecting nodes rather than importing them lets the routing tests run
    with stubs and no model calls.
    """
    missing = [name for name in NODE_NAMES if name not in nodes]
    if missing:
        raise ValueError(f"missing node(s): {', '.join(missing)}")

    builder = StateGraph(DesignState)
    for name in NODE_NAMES:
        builder.add_node(name, nodes[name])

    builder.add_edge(START, "agenda_builder")
    builder.add_edge("agenda_builder", "agenda_review")
    builder.add_edge("agenda_review", "topic_selector")
    builder.add_conditional_edges(
        "topic_selector",
        route_after_selector,
        {"researcher": "researcher", "finalize": "finalize"},
    )
    builder.add_edge("researcher", "advisor")
    builder.add_edge("advisor", "decision_gate")
    builder.add_conditional_edges(
        "decision_gate",
        route_after_decision,
        {"challenger": "challenger", "recorder": "recorder"},
    )
    builder.add_edge("challenger", "challenge_gate")
    builder.add_edge("challenge_gate", "recorder")
    builder.add_edge("recorder", "doc_writer")
    builder.add_edge("doc_writer", "topic_selector")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
