from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.config import Settings
from app.kb.loader import load_cards, match_cards
from app.state import Citation, DesignState, topic_by_id
from app.trace import get_tracer, traced_node


class Evidence(BaseModel):
    citations: list[Citation] = Field(default_factory=list)
    bundle_text: str = ""
    degraded: bool = False
    card_ids: list[str] = Field(default_factory=list)


def make_researcher(search: Any, settings: Settings, max_sources: int = 5) -> Callable:
    @traced_node("researcher")
    def researcher(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        topic = topic_by_id(state["topics"], state["current_topic_id"] or "")
        topic_title = topic.title if topic else "the current topic"
        objective = state["objective"]

        citations: list[Citation] = []
        sections: list[str] = []

        # Curated cards are the stronger evidence, but the bundle must always
        # keep room for current web sources. Without an explicit KB limit, a
        # topic matching many cards silently crowds search out of the bundle.
        kb_limit = max(1, max_sources - 2)
        cards = match_cards(
            load_cards(settings.kb_dir), f"{objective}\n{topic_title}", limit=kb_limit
        )
        for card in cards:
            citations.append(Citation(kind="kb", ref=card.id, title=card.title))
            sections.append(f"### Knowledge card: {card.title} (`{card.id}`)\n{card.body}")

        outcome = search.search(f"{objective} — {topic_title}", max_results=max_sources)
        if outcome.degraded:
            tracer.event(
                "fallback_taken", node="researcher", reason=outcome.error or "search degraded"
            )
        for result in outcome.results:
            citations.append(Citation(kind="web", ref=result.url, title=result.title))
            sections.append(f"### Web source: {result.title} (`{result.url}`)\n{result.content}")

        capped = citations[:max_sources]
        return {
            "current_evidence": Evidence(
                citations=capped,
                bundle_text="\n\n".join(sections[:max_sources]),
                degraded=outcome.degraded,
                # Derived from the capped citations, not from every match: only
                # cards that actually reached the advisor informed the decision,
                # and only those may spawn follow-up topics in the recorder.
                card_ids=[c.ref for c in capped if c.kind == "kb"],
            )
        }

    return researcher
