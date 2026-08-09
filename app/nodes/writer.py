from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.llm import call_structured
from app.render import render_document
from app.state import DesignState, TopicStatus
from app.trace import get_tracer, traced_node

CLOSING_PROMPT = """This design session is finished. Write its two prose sections.

Objective: {objective}

Decisions:
{decisions}

Accepted risks:
{risks}

Still open:
{open_topics}

Write:
1. `summary` — one paragraph describing the resulting design. Describe what
   was decided, not that a session happened.
2. `build_steps` — an ordered list of concrete implementation steps that
   follow from these decisions. Each step must be an action, not a topic."""


class Closing(BaseModel):
    summary: str = ""
    build_steps: list[str] = Field(default_factory=list)


def _write(state: DesignState, tracer: Any) -> bool:
    # Catches Exception, not OSError: render_document() runs inside this block
    # and reads many keys off a plain TypedDict, so a KeyError is reachable and
    # is not an OSError. Losing a write is fine — the next turn regenerates the
    # file from state. Losing the session is not.
    try:
        path = Path(state["doc_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_document(state), encoding="utf-8")
        return True
    except Exception as exc:
        tracer.event("fallback_taken", node="doc_writer", reason=f"{type(exc).__name__}: {exc}")
        return False


def make_doc_writer() -> Callable:
    """Rewrites the document from state after every decision.

    Non-fatal by design: state is the source of truth, and the next turn
    regenerates the file.
    """

    @traced_node("doc_writer")
    def doc_writer(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        if _write(state, tracer):
            tracer.event("doc_written", path=state["doc_path"])
        return {}

    return doc_writer


def make_finalize(model: Any, handler: Any | None = None) -> Callable:
    @traced_node("finalize")
    def finalize(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        topics = [
            t.model_copy(
                update={
                    "status": TopicStatus.DEFERRED,
                    "deferral_reason": t.deferral_reason or "session ended before this was decided",
                }
            )
            if t.status == TopicStatus.OPEN
            else t
            for t in state["topics"]
        ]

        risks = [d for d in state["decisions"] if d.risk_accepted]
        prompt = CLOSING_PROMPT.format(
            objective=state["objective"],
            decisions="\n".join(
                f"- {d.topic_title}: {d.decision} (because {d.rationale})" for d in state["decisions"]
            )
            or "- (none)",
            risks="\n".join(f"- {d.topic_title}: {d.risk_accepted}" for d in risks) or "- (none)",
            open_topics="\n".join(
                f"- {t.title}" for t in topics if t.status == TopicStatus.DEFERRED
            )
            or "- (none)",
        )

        summary: str | None = None
        build_steps: list[str] = []
        try:
            closing = call_structured(
                model, Closing, [("human", prompt)], tracer=tracer, handler=handler
            )
            summary = closing.summary or None
            build_steps = closing.build_steps
        except Exception as exc:
            tracer.event("fallback_taken", node="finalize", reason=str(exc)[:200])

        updates = {
            "topics": topics,
            "summary": summary,
            "build_steps": build_steps,
            "finalized": True,
        }
        _write({**state, **updates}, tracer)
        return updates

    return finalize
