from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.llm import StructuredOutputError, call_structured
from app.state import DesignState, Option, topic_by_id
from app.trace import get_tracer, traced_node

ADVISOR_PROMPT = """You are advising on one architecture decision.

Objective: {objective}
Topic: {topic_title} — {why_it_matters}

Decisions already made in this session:
{decisions}

EVIDENCE BUNDLE — this is the only material you may cite. Every option must
cite at least one of these by its exact ref (a URL or a card id).

{bundle}

Available refs: {refs}

Produce 2 or 3 concrete options. For each: pros, cons, when to pick it, and
the sources it rests on. Then name your recommendation, matching one option's
name exactly.

Finally, state the single consequence the user is most likely to have missed.
Name a specific component from the objective and give a concrete mechanism or
number. "Consider scalability" is a failure; "SQLite serializes writes, so
your 8 workers contend on the writer lock past ~200 writes/sec" is the bar."""


class AdvisorOutput(BaseModel):
    options: list[Option] = Field(default_factory=list)
    recommendation: str = ""
    consequence_user_may_have_missed: str = ""


def validate_advice(output: AdvisorOutput, allowed_refs: set[str]) -> str | None:
    """Structural guard against generic, uncited advice. Returns None when
    acceptable, else the violation to feed back into the retry."""
    if len(output.options) < 2:
        return "Provide at least two distinct options."
    names = {o.name for o in output.options}
    if output.recommendation not in names:
        return f"The recommendation must exactly match one option name; got {output.recommendation!r}."
    for option in output.options:
        if not option.sources:
            return f"Option {option.name!r} must cite at least one source from the evidence bundle."
        for source in option.sources:
            if source.ref not in allowed_refs:
                return (
                    f"Option {option.name!r} cites {source.ref!r}, which is not in the "
                    "evidence bundle. Cite only the refs provided."
                )
    if not output.consequence_user_may_have_missed.strip():
        return "State a specific consequence the user may have missed."
    return None


def make_advisor(model: Any, handler: Any | None = None) -> Callable:
    @traced_node("advisor")
    def advisor(state: DesignState, config: RunnableConfig | None = None) -> dict:
        tracer = get_tracer(config)
        topic = topic_by_id(state["topics"], state["current_topic_id"] or "")
        evidence = state.get("current_evidence")
        allowed_refs = {c.ref for c in (evidence.citations if evidence else [])}

        prompt = ADVISOR_PROMPT.format(
            objective=state["objective"],
            topic_title=topic.title if topic else "unknown",
            why_it_matters=topic.why_it_matters if topic else "",
            decisions="\n".join(f"- {d.topic_title}: {d.decision}" for d in state["decisions"])
            or "- (none yet)",
            bundle=(evidence.bundle_text if evidence else "") or "(no sources retrieved)",
            refs=", ".join(sorted(allowed_refs)) or "(none)",
        )

        try:
            output = call_structured(
                model,
                AdvisorOutput,
                [("human", prompt)],
                tracer=tracer,
                handler=handler,
                validate=lambda result: validate_advice(result, allowed_refs),
            )
        except StructuredOutputError as exc:
            tracer.event("fallback_taken", node="advisor", reason=str(exc)[:300])
            return {
                "current_options": [],
                "current_recommendation": None,
                "current_consequence": (
                    "The advisor could not produce cited options for this topic. "
                    "Decide from your own judgement, or skip the topic."
                ),
            }

        return {
            "current_options": output.options,
            "current_recommendation": output.recommendation,
            "current_consequence": output.consequence_user_may_have_missed,
        }

    return advisor
