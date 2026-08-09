# Architecture Co-Design Agent

An interactive design partner for technical architecture planning. It opens with "What are we building today?", then co-designs with you one decision at a time — researching each topic, laying out the options, recommending one, and pushing back when you choose against it. Every decision and the reasoning behind it is recorded. The session produces a markdown design document containing the decisions, the alternatives considered, the sources, and the risks you knowingly accepted.

Built on LangGraph, with human-in-the-loop as the spine rather than a stretch goal.

> **Status:** design complete, implementation not started.
> Full spec: [`docs/superpowers/specs/2026-08-09-architecture-co-design-agent-design.md`](docs/superpowers/specs/2026-08-09-architecture-co-design-agent-design.md)

---

## The problem

Design decisions get made faster than their consequences get considered. You pick SQLite on Saturday and discover writer-lock contention in production three months later. A rubber duck that knows the tradeoffs — and that says them out loud at the moment of the decision — is worth more than a document written after the fact.

## What it does

1. You state an objective.
2. The agent builds an agenda: a fixed spine of topics that always matter (constraints, component boundaries, failure modes, ops and cost, rollout), plus topics specific to your objective, plus topics triggered by its knowledge base. You edit and approve it.
3. For each topic, in an order the agent chooses based on what has already been decided: it researches (web search + curated tradeoff cards), presents two or three options with cited pros and cons, and recommends one — along with a consequence you may not have considered.
4. You decide. If you go against the recommendation, the agent pushes back **exactly once** with a specific named consequence, then defers to you and records the divergence.
5. Deciding one thing opens others. Choosing async processing spawns retry semantics, dead-letter handling, and idempotency as new topics.
6. The session ends when every topic is resolved or explicitly deferred — or when you call `/finish`. Deferred topics survive into the document as open questions.

The output document is regenerated from state after every decision. Not summarized at the end — projected from typed records, so it cannot drift from what actually happened. If the process dies mid-session, the file on disk is still correct.

## What's interesting about the build

These are the design decisions worth discussing, and the reasoning behind each is in the spec.

**Flow control is deterministic; the LLM is used only where judgment is required.** Graph edges are code. Conditional branches are field checks. Exactly one routing decision uses an LLM — which topic to raise next, given everything decided so far — and it has a deterministic priority-ordered fallback behind it. LLM routing is the primary reliability sink in agent systems; spending it only where it earns its cost is the point.

**Termination is provable.** The session ends when the open-topic list is empty. That's a length check, not a model's opinion about whether it's done. Spawning is capped by lineage depth and total topic count, and anything cut off lands visibly in the document's Open Questions rather than disappearing.

**Disagreement is bounded and recorded.** The agent challenges a divergent choice once, then defers — the user owns the design. When the recommendation and the choice differ, the document grows an **Accepted Risks** section: what was chosen, what was flagged, and why it was accepted anyway. That section is the artifact a real architect produces and a summarizing chatbot never does.

**Generic advice is structurally prevented, not prompted against.** The advisor sees only a bounded evidence bundle and must cite from it. An uncited option fails validation and the node retries. Its structured output has a required field for the consequence the user may have missed. "Have you considered scalability?" is the failure mode that would kill this project, so the constraints against it are in the schema, not the prompt.

**Observability is self-hosted and owned.** No LangSmith, no hosted tracer. A custom LangChain callback handler writes OpenTelemetry-shaped spans — full prompts, completions, token counts, latency, retries — to a local `trace.jsonl` per session, nested `session → topic → node → llm → retry`. `scripts/trace_view.py` renders the tree in the terminal. The headline health metric is the **challenge rate**: if the agent almost never disagrees, the advisor has become a yes-man and the premise is broken.

## Architecture

```
                    START
                      │
              ┌───────▼────────┐
              │ agenda_builder │
              └───────┬────────┘
                 ⟨interrupt⟩  approve agenda
                      │
        ┌─────────────▼──────────────┐
        │      topic_selector        │◄──────────────┐
        └─────────────┬──────────────┘               │
                      │ unresolved == 0 → finalize   │
              ┌───────▼────────┐                     │
              │   researcher   │                     │
              └───────┬────────┘                     │
              ┌───────▼────────┐                     │
              │    advisor     │                     │
              └───────┬────────┘                     │
                 ⟨interrupt⟩  decide                 │
                      │                              │
              chose != recommended?                  │
                 ├── yes ──► challenger ──⟨interrupt⟩┤
                 └── no ───────────┐                 │
              ┌───────▼────────┐   │                 │
              │    recorder    │◄──┘                 │
              └───────┬────────┘                     │
              ┌───────▼────────┐                     │
              │   doc_writer   │─────────────────────┘
              └───────┬────────┘
                     END
```

Three interrupt points: agenda approval, topic decision, challenge response. Everything else is code.

CLI and HTTP both drive the graph through one `SessionService` seam, so the graph never knows which is calling it. `SqliteSaver` checkpointing means a 30-minute session survives a restart.

## Stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph (Python) |
| LLM | Model-agnostic via LangChain; Claude by default |
| Web search | Tavily |
| Knowledge base | ~20 local markdown tradeoff cards, keyword-matched (no vector DB) |
| Backend | FastAPI + SSE |
| Frontend | Single page: chat, live agenda checklist, trace tab |
| Persistence | `SqliteSaver` checkpointer |
| Tracing | Self-hosted JSONL spans via a custom LangChain callback handler |

## Repository

```
app/          state, tracing, graph, nodes, KB, tools, session seam, API, CLI
frontend/     chat + live agenda panel + trace tab
scripts/      trace_view.py, session_report.py
tests/
docs/
  designs/    generated design documents
  superpowers/specs/   this project's own spec
runs/         per-session traces (gitignored)
```

## Project history

This repo began as a batch multi-agent research assistant — supervisor routing to researcher, summarizer, and critic, with a critic-driven refinement loop. That's the canonical LangGraph tutorial shape. The pivot to interactive co-design keeps the graph, state, and termination work but changes what the system is for, and makes human-in-the-loop load-bearing instead of decorative.

See [`docs/scope-doc.md`](docs/scope-doc.md) for the current scope and [`docs/superpowers/specs/`](docs/superpowers/specs/) for the full design spec.
