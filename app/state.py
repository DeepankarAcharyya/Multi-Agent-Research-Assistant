from enum import Enum
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

MAX_SPAWN_DEPTH = 2
MAX_TOPICS = 25


class TopicStatus(str, Enum):
    OPEN = "open"
    RESOLVED = "resolved"
    DEFERRED = "deferred"


class TopicSource(str, Enum):
    SPINE = "spine"
    LLM = "llm"
    KB_TRIGGER = "kb_trigger"
    SPAWNED = "spawned"


class Topic(BaseModel):
    id: str
    title: str
    why_it_matters: str
    status: TopicStatus = TopicStatus.OPEN
    priority: int = 50
    source: TopicSource = TopicSource.LLM
    parent_id: str | None = None
    deferral_reason: str | None = None


class Citation(BaseModel):
    kind: Literal["web", "kb"]
    ref: str  # URL for web, card id for kb
    title: str


class Option(BaseModel):
    name: str
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    when_to_pick: str = ""
    sources: list[Citation] = Field(default_factory=list)


class DecisionRecord(BaseModel):
    topic_id: str
    topic_title: str
    decision: str
    rationale: str
    alternatives_considered: list[Option] = Field(default_factory=list)
    agent_recommended: str
    user_chose: str
    risk_accepted: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class DesignState(TypedDict):
    session_id: str
    objective: str
    topics: list[Topic]
    decisions: list[DecisionRecord]
    current_topic_id: str | None
    current_options: list[Option]
    current_recommendation: str | None
    current_consequence: str | None
    current_evidence: Any | None
    transcript: Annotated[list[AnyMessage], add_messages]
    challenge_issued: bool
    doc_path: str
    finalized: bool
    summary: str | None
    build_steps: list[str]
    user_choice: str | None
    user_rationale: str | None
    challenge_text: str | None


SPINE_TOPICS: list[Topic] = [
    Topic(
        id="constraints",
        title="Constraints and scale",
        why_it_matters="Every later decision is only correct relative to the load, latency budget, team size, and deadline.",
        priority=10,
        source=TopicSource.SPINE,
    ),
    Topic(
        id="component-boundaries",
        title="Component boundaries",
        why_it_matters="Where the seams go determines what can be changed independently later.",
        priority=20,
        source=TopicSource.SPINE,
    ),
    Topic(
        id="data-model",
        title="Data model and storage",
        why_it_matters="Storage choices are the hardest decisions to reverse once data exists.",
        priority=30,
        source=TopicSource.SPINE,
    ),
    Topic(
        id="failure-modes",
        title="Failure modes",
        why_it_matters="What breaks first, how it is detected, and what the system does about it.",
        priority=40,
        source=TopicSource.SPINE,
    ),
    Topic(
        id="ops-and-cost",
        title="Operations and cost",
        why_it_matters="Who runs this, what it costs at ten times the load, and what has to be monitored.",
        priority=50,
        source=TopicSource.SPINE,
    ),
    Topic(
        id="rollout",
        title="Rollout and migration",
        why_it_matters="How this reaches production from where the system is today, and how to back out.",
        priority=60,
        source=TopicSource.SPINE,
    ),
]


def new_state(session_id: str, objective: str, doc_path: str) -> DesignState:
    return DesignState(
        session_id=session_id,
        objective=objective,
        topics=[],
        decisions=[],
        current_topic_id=None,
        current_options=[],
        current_recommendation=None,
        current_consequence=None,
        current_evidence=None,
        transcript=[],
        challenge_issued=False,
        doc_path=doc_path,
        finalized=False,
        summary=None,
        build_steps=[],
        user_choice=None,
        user_rationale=None,
        challenge_text=None,
    )


def open_topics(topics: list[Topic]) -> list[Topic]:
    return [t for t in topics if t.status == TopicStatus.OPEN]


def topic_by_id(topics: list[Topic], topic_id: str) -> Topic | None:
    return next((t for t in topics if t.id == topic_id), None)


def spawn_depth(topics: list[Topic], parent_id: str | None) -> int:
    """Depth of a topic that would be spawned under `parent_id`.

    A top-level topic is depth 0. Walks the lineage, stopping on a broken
    link or a cycle rather than raising — a malformed parent chain must
    never crash a session.
    """
    depth = 0
    seen: set[str] = set()
    cursor = parent_id
    while cursor is not None and cursor not in seen:
        parent = topic_by_id(topics, cursor)
        if parent is None:
            break
        seen.add(cursor)
        depth += 1
        cursor = parent.parent_id
    return depth


def is_complete(state: DesignState) -> bool:
    return not open_topics(state["topics"])
