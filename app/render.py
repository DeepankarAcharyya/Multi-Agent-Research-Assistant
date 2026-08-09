from app.state import Citation, DecisionRecord, DesignState, Option, Topic, TopicStatus

PLACEHOLDER = "_Generated when the session is finalized._"


def _citations(citations: list[Citation]) -> str:
    if not citations:
        return "_No sources retrieved for this topic._"
    return "\n".join(
        f"- {'[web] ' if c.kind == 'web' else '[kb] '}{c.title} — `{c.ref}`" for c in citations
    )


def _option(option: Option) -> str:
    lines = [f"- **{option.name}**"]
    for pro in option.pros:
        lines.append(f"  - Pro: {pro}")
    for con in option.cons:
        lines.append(f"  - Con: {con}")
    if option.when_to_pick:
        lines.append(f"  - Pick when: {option.when_to_pick}")
    return "\n".join(lines)


def _decision(record: DecisionRecord) -> str:
    parts = [
        f"### {record.topic_title}",
        "",
        f"**Decision:** {record.decision}",
        "",
        f"**Rationale:** {record.rationale}",
        "",
        "**Alternatives considered:**",
    ]
    if record.alternatives_considered:
        parts.extend(_option(o) for o in record.alternatives_considered)
    else:
        parts.append("_None recorded._")
    parts.extend(["", "**Sources:**", _citations(record.citations)])
    return "\n".join(parts)


def _open_questions(topics: list[Topic]) -> str:
    pending = [t for t in topics if t.status != TopicStatus.RESOLVED]
    if not pending:
        return "_None — every topic was resolved._"
    lines = []
    for topic in sorted(pending, key=lambda t: t.priority):
        suffix = f" (deferred: {topic.deferral_reason})" if topic.deferral_reason else ""
        lines.append(f"- **{topic.title}** — {topic.why_it_matters}{suffix}")
    return "\n".join(lines)


def _accepted_risks(decisions: list[DecisionRecord]) -> str | None:
    diverged = [d for d in decisions if d.risk_accepted]
    if not diverged:
        return None
    lines = []
    for record in diverged:
        lines.append(
            f"- **{record.topic_title}** — chose *{record.user_chose}* over the "
            f"recommended *{record.agent_recommended}*. Flagged: {record.risk_accepted} "
            f"— Accepted because: {record.rationale}"
        )
    return "\n".join(lines)


def render_document(state: DesignState) -> str:
    """DesignState -> markdown. Pure and deterministic: this is the artifact,
    and it can never drift from what the session actually recorded."""
    topics = state["topics"]
    decisions = state["decisions"]
    resolved = sum(1 for t in topics if t.status == TopicStatus.RESOLVED)
    deferred = sum(1 for t in topics if t.status == TopicStatus.DEFERRED)
    sources = sum(len(d.citations) for d in decisions)

    sections: list[str] = [
        f"# {state['objective']}",
        "",
        "## Summary",
        "",
        state["summary"] or PLACEHOLDER,
        "",
        "## Open Questions",
        "",
        _open_questions(topics),
        "",
        "## Decisions",
        "",
    ]
    if decisions:
        sections.append("\n\n".join(_decision(d) for d in decisions))
    else:
        sections.append("_No decisions recorded yet._")

    risks = _accepted_risks(decisions)
    if risks is not None:
        sections.extend(["", "## Accepted Risks", "", risks])

    sections.extend(["", "## Build Steps", ""])
    if state["build_steps"]:
        sections.append(
            "\n".join(f"{i}. {step}" for i, step in enumerate(state["build_steps"], start=1))
        )
    else:
        sections.append(PLACEHOLDER)

    sections.extend(
        [
            "",
            "## Session Metadata",
            "",
            f"- Topics resolved: {resolved}",
            f"- Topics deferred: {deferred}",
            f"- Sources consulted: {sources}",
            f"- Finalized: {'yes' if state['finalized'] else 'no'}",
            "",
        ]
    )
    return "\n".join(sections)
