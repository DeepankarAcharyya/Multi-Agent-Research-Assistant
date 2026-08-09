# Architecture Co-Design Agent — Project Scope

**Last updated:** 2026-08-09

Scope, build plan, and demo strategy. For the architecture itself — graph, state schema, node contracts, tracing model — see [`superpowers/specs/2026-08-09-architecture-co-design-agent-design.md`](superpowers/specs/2026-08-09-architecture-co-design-agent-design.md). This document deliberately does not repeat it.

> **Supersedes** the original scope of this repo: a batch multi-agent research assistant (supervisor → researcher / summarizer / critic, with a critic-driven refinement loop). See §7 for what changed and why.

---

## 1. What is being built

An interactive design partner for technical architecture planning. It asks what you're building, then co-designs with you one decision at a time, surfacing tradeoffs and consequences at the moment each decision is made, and recording every decision with its rationale. Output is a markdown design document.

One sentence for a reviewer: **a LangGraph agent where the human is inside the loop at every decision point, and the deliverable is a decision record rather than a chat log.**

## 2. In scope

- Multi-turn co-design session, CLI first, web second
- Topic agenda: fixed spine + objective-specific + knowledge-base-triggered, user-approved
- Per-topic research: Tavily web search + curated local tradeoff cards
- Options with cited pros/cons, an explicit recommendation, and a named consequence the user may have missed
- One bounded push-back when the user diverges from the recommendation
- Decision records with rationale, alternatives, sources, and accepted risks
- Mid-session topic spawning, with depth and total caps
- Markdown design document, regenerated from state after every decision
- Self-hosted span tracing to JSONL, plus a terminal trace viewer
- FastAPI + SSE + single-page frontend with a live agenda checklist

## 3. Out of scope

| Excluded | Why |
|---|---|
| Codebase ingestion | The strongest version of the product, but not the first build. Would dominate the schedule. |
| Vector DB / embeddings for the KB | ~20 cards. Keyword matching is correct here; a vector store would be unjustified complexity a reviewer would call out. |
| Hosted observability (LangSmith etc.) | Tracing is self-hosted by design. Owning the telemetry is a better story than enabling a SaaS. |
| OpenTelemetry exporter | The span model is OTel-shaped, so this stays additive. Not now. |
| Multi-user auth or collaboration | Single-user tool. |

## 4. Build order

Cut from the bottom. Steps 1–4 alone are a working, demoable product.

| # | Step | Notes |
|---|---|---|
| 1 | `state.py`, `trace.py` span model, `render.py`, golden tests | No LLM involved. The document renderer is the artifact — build it first. |
| 2 | Graph with stub nodes, routing tests, JSONL sink | Prove the divergence path, the deferral path, and termination before any model is called. |
| 3 | Real nodes, `TraceCallbackHandler`, CLI driver, structlog | First end-to-end session happens here. |
| 4 | KB (6 cards), Tavily, fallback events | Degradation paths tested, not assumed. |
| 5 | FastAPI + SSE | Reuses the event bus from step 1, so nearly free. |
| 6 | Frontend: chat, live agenda panel, trace tab | The live agenda panel is the single best demo asset. |
| 7 | `session_report.py`, more KB cards, deploy | Card authoring carries no engineering risk — safe to defer indefinitely. |

Two ordering choices worth stating explicitly, because both invert the obvious sequence:

- **Renderer before graph.** The design document is the product. Building it first, as a pure function with golden tests, means every later step has a testable target.
- **Tracing before nodes.** Node behaviour is LLM-driven and hard to debug blind. Spans exist before the first model call, so the first end-to-end session is observable on day one.

## 5. Demo scenarios

Three scripted sessions. Each proves something different, and the contrast between them is the pitch.

1. **Clean run.** User agrees with every recommendation. Produces a design document with zero accepted risks. Proves the happy path and shows what the artifact looks like.
2. **Divergence.** User overrides one recommendation. Agent pushes back once with a specific consequence; user accepts the risk anyway. Document grows an Accepted Risks section naming the tradeoff. **This is the money shot** — it is the behaviour no summarizing chatbot produces.
3. **Early finish.** User calls `/finish` with topics still open. Document finalizes with four solid decisions and six honest open questions. Proves that deferral is first-class and that an incomplete session is a valid outcome rather than a failure.

Also worth recording: `scripts/trace_view.py` output for one session, showing the nested span tree with a retry and a divergence visible.

## 6. Success criteria

Not "does it run." These are the checks that distinguish a working system from a demo that happens to produce text.

- **Challenge rate is non-trivial.** If the agent almost never disagrees, the advisor has become a yes-man and the project's premise has failed. Tracked in `session_report.py`.
- **Push-back is specific.** "Have you considered scalability?" is a failure. "SQLite with your eight workers means writer-lock contention" is a pass. If output reads generic during testing, the fix is knowledge-base card quality, not prompt tuning.
- **Document never drifts from state.** Kill the process mid-session; the file on disk is still correct.
- **Nothing kills a session.** Tavily down, model API error, parse failure — all degrade rather than crash. Thirty minutes of user decisions is the expensive thing in this system.
- **Termination is provable.** No iteration cap needed for correctness; the open-topic list empties.

## 7. What changed from the original scope

The repo began as the canonical LangGraph demo: submit a research question, a supervisor routes to researcher / summarizer / critic, the critic loops work back if the answer is thin, return the answer.

Kept: the `StateGraph`, typed cumulative state, careful termination logic, the checkpointer, FastAPI + minimal frontend.

Changed:

| Original | Now |
|---|---|
| Batch — submit, wait, receive | Multi-turn — the graph pauses for a human at every decision |
| Critic loop refines an answer | Human decides; agent challenges once and records the divergence |
| Output is prose the LLM wrote | Output is a projection of typed decision records |
| LLM supervisor routes every hop | Deterministic edges; LLM judgment only for topic selection |
| HITL and tracing were stretch goals | Both are load-bearing |

The reason for the pivot: the original is the shape every reviewer has already seen, and its critic has nothing concrete to critique. Critiquing an architecture decision has a real rubric — failure modes, scaling behaviour, migration path, cost — and disagreement between agent and human produces an artifact worth keeping.

## 8. Later, if the project continues

- **Codebase ingestion.** Ground the advice in the actual repo. Turns generic recommendations into ones that reference real components. The single highest-value extension.
- **Replay-based prompt regression testing.** Checkpointer state plus `trace.jsonl` already make sessions reconstructible; replaying recorded user turns against changed prompts and diffing the resulting document is nearly free from here.
- **Deploy** backend and frontend so the portfolio link is a live demo rather than a repo.
- **OpenTelemetry exporter** for the existing span model, if the traces ever need to leave the laptop.
