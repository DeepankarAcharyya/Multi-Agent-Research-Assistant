from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.config import Settings
from app.kb.loader import load_cards, match_cards
from app.llm import call_structured
from app.state import (
    MAX_TOPICS,
    SPINE_TOPICS,
    DesignState,
    Topic,
    TopicSource,
)
from app.trace import get_tracer, traced_node

AGENDA_PROMPT = """You are helping plan the agenda for an architecture design session.

The objective is:
{objective}

A fixed spine of topics is already on the agenda and must not be repeated:
{spine}

Propose up to 6 ADDITIONAL topics specific to this objective — the decisions
that will actually be contentious or consequential here. Each needs a short
kebab-case id, a title, one sentence on why it matters for THIS objective,
and a priority between 1 and 100 (lower is raised earlier).

Do not propose generic topics that apply to any system. If nothing specific
is warranted, return an empty list."""


class ProposedTopic(BaseModel):
    id: str
    title: str
    why_it_matters: str
    priority: int = Field(default=50, ge=1, le=100)


class ProposedAgenda(BaseModel):
    topics: list[ProposedTopic] = Field(default_factory=list)


def _dedupe_and_cap(topics: list[Topic]) -> list[Topic]:
    seen: set[str] = set()
    unique: list[Topic] = []
    for topic in topics:
        if topic.id in seen:
            continue
        seen.add(topic.id)
        unique.append(topic)
    unique.sort(key=lambda t: (t.priority, t.id))
    return unique[:MAX_TOPICS]


def make_agenda_builder(model: Any, settings: Settings, handler: Any | None = None) -> Callable:
    @traced_node("agenda_builder")
    def agenda_builder(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        objective = state["objective"]

        topics: list[Topic] = list(SPINE_TOPICS)

        cards = load_cards(settings.kb_dir)
        for card in match_cards(cards, objective):
            for spawned_id in card.spawns_topics:
                topics.append(
                    Topic(
                        id=spawned_id,
                        title=spawned_id.replace("-", " ").capitalize(),
                        why_it_matters=f"Raised by the '{card.title}' tradeoff.",
                        priority=70,
                        source=TopicSource.KB_TRIGGER,
                    )
                )

        prompt = AGENDA_PROMPT.format(
            objective=objective,
            spine="\n".join(f"- {t.id}: {t.title}" for t in SPINE_TOPICS),
        )
        try:
            proposed = call_structured(
                model, ProposedAgenda, [("human", prompt)], tracer=tracer, handler=handler
            )
        except Exception:
            tracer.event("fallback_taken", node="agenda_builder", reason="agenda proposal failed")
            proposed = ProposedAgenda()

        for item in proposed.topics:
            topics.append(
                Topic(
                    id=item.id,
                    title=item.title,
                    why_it_matters=item.why_it_matters,
                    priority=item.priority,
                    source=TopicSource.LLM,
                )
            )

        return {"topics": _dedupe_and_cap(topics)}

    return agenda_builder


def apply_agenda_edits(topics: list[Topic], response: str) -> list[Topic]:
    """Parse `drop <id>` / `add <id>: <title>` lines. Anything else — including
    plain approval — leaves the agenda untouched."""
    edited = list(topics)
    for raw in (response or "").splitlines():
        line = raw.strip()
        lowered = line.lower()
        if lowered.startswith("drop "):
            target = line[5:].strip()
            edited = [t for t in edited if t.id != target]
        elif lowered.startswith("add ") and ":" in line:
            identifier, _, title = line[4:].partition(":")
            identifier, title = identifier.strip(), title.strip()
            if identifier and title:
                edited.append(
                    Topic(
                        id=identifier,
                        title=title,
                        why_it_matters="Added by the user during agenda review.",
                        priority=80,
                        source=TopicSource.LLM,
                    )
                )
    return edited


@traced_node("agenda_review")
def agenda_review(state: DesignState, config: RunnableConfig | None = None) -> dict:
    """Interrupt 1 of 3. The user edits or approves the agenda before any
    design work begins."""
    response = interrupt(
        {
            "awaiting": "agenda_approval",
            "agenda": [t.model_dump() for t in state["topics"]],
        }
    )
    return {"topics": apply_agenda_edits(state["topics"], str(response or ""))}
