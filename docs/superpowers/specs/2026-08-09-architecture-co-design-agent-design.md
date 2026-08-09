# Architecture Co-Design Agent — Design Spec

**Date:** 2026-08-09
**Status:** Approved, ready for implementation planning
**Supersedes:** `docs/scope-doc.md` (batch research assistant)

---

## 1. What it is

An interactive, multi-turn design partner for technical architecture planning.

The session opens with "What are we building today?". The user states an objective. The agent then co-designs with the user — one decision at a time — researching each topic, presenting options with tradeoffs, recommending one, and pushing back once when the user chooses against the recommendation. Every decision and its rationale is recorded. The output is a markdown design document containing the decisions, the alternatives considered, the sources, and the risks the user knowingly accepted.

The premise: users under-consider consequences. The agent's job is to surface them at the moment the decision is being made, then get out of the way. The user owns the design; the agent advises and records.

### Why this over the original scope

The original scope (`docs/scope-doc.md`) was a batch research pipeline: submit a question, a supervisor routes to researcher/summarizer/critic, a critic loop refines the answer, return it. That is the canonical LangGraph tutorial shape.

This pivot keeps the graph, state, and termination work but changes what the system does. Two things make it a stronger build:

- **Human-in-the-loop is the spine, not a stretch goal.** The graph pauses at every decision point and waits for a human. `interrupt` + checkpointer become load-bearing rather than decorative.
- **The artifact is a projection of typed state, not LLM prose.** The design document is generated deterministically from recorded decisions. It cannot drift from what actually happened in the session.

---

## 2. Confirmed decisions

| # | Decision | Choice | Rationale |
|---|---|---|---|
| 1 | Knowledge sources | LLM priors + Tavily web search + curated local KB | Web gives citable grounding; the KB gives the agent a rubric so it does not free-associate. Codebase ingestion explicitly out of scope. |
| 2 | Conversation control | Topic list as a coverage checklist with flexible order | Real design conversations are not linear. Holding topics as state (not a queue) makes progress visible and termination provable. |
| 3 | Topic sourcing | Static spine + LLM-proposed extras + KB-triggered, user-approved up front | The spine guarantees failure modes are never skipped; LLM extras keep it from being a form. Agenda approval is a natural interrupt point and a strong demo beat. |
| 4 | Disagreement posture | Challenge once, then defer, record the divergence | Bounded push-back keeps termination real. The recorded divergence becomes the Accepted Risks section — the part a tutorial LLM never produces. |
| 5 | Interface | CLI first behind a session service, FastAPI + web UI second | Turn-based HITL graphs are painful to debug through a browser. The seam makes the HTTP layer ~60 lines. |
| 6 | Flow control | Deterministic edges; LLM used only for topic selection | LLM routing is the primary reliability sink in agent systems. Using judgment only where judgment is required is the correct tradeoff, and worth stating in the README. |
| 7 | Observability | Self-hosted span tracing to JSONL. No LangSmith, no external service. | Own the telemetry. A custom LangChain callback handler captures everything LangSmith would, on local disk, with no account and no network dependency. |

---

## 3. Architecture

### 3.1 Graph

```
                    START
                      │
              ┌───────▼────────┐
              │ agenda_builder │  objective → spine + LLM extras + KB-triggered topics
              └───────┬────────┘
                      │
                 ⟨interrupt⟩  user edits / approves agenda
                      │
        ┌─────────────▼──────────────┐
        │      topic_selector        │◄──────────────┐  LLM judgment + deterministic fallback
        └─────────────┬──────────────┘               │
                      │ unresolved == 0 → finalize   │
              ┌───────▼────────┐                     │
              │   researcher   │  Tavily + KB cards  │
              └───────┬────────┘                     │
              ┌───────▼────────┐                     │
              │    advisor     │  options + tradeoffs + recommendation
              └───────┬────────┘                     │
                      │                              │
                 ⟨interrupt⟩  user picks / asks follow-up / defers
                      │                              │
              chose != recommended?                  │
                 ├── yes ──► challenger ──⟨interrupt⟩┤  exactly once per topic
                 └── no ───────────┐                 │
              ┌───────▼────────┐   │                 │
              │    recorder    │◄──┘  DecisionRecord + spawn follow-up topics
              └───────┬────────┘                     │
              ┌───────▼────────┐                     │
              │   doc_writer   │  rewrite .md from state (idempotent)
              └───────┬────────┘─────────────────────┘
                      │ (when finalized)
                     END
```

Three interrupt points: agenda approval, topic decision, challenge response. Every other edge is code.

A user follow-up question at the decision interrupt loops back to `advisor` without resolving the topic.

### 3.2 State

```python
class TopicStatus(str, Enum):
    OPEN = "open"
    RESOLVED = "resolved"
    DEFERRED = "deferred"

class Topic(BaseModel):
    id: str
    title: str
    why_it_matters: str
    status: TopicStatus = TopicStatus.OPEN
    priority: int                    # selector fallback ordering
    source: Literal["spine", "llm", "kb_trigger", "spawned"]
    parent_id: str | None = None     # spawn lineage, for depth capping

class Citation(BaseModel):
    kind: Literal["web", "kb"]
    ref: str                         # URL, or KB card id
    title: str

class Option(BaseModel):
    name: str
    pros: list[str]
    cons: list[str]
    when_to_pick: str
    sources: list[Citation]

class DecisionRecord(BaseModel):
    topic_id: str
    decision: str
    rationale: str                   # the user's reasoning, not the agent's
    alternatives_considered: list[Option]
    agent_recommended: str
    user_chose: str
    risk_accepted: str | None        # set only when the two diverge
    citations: list[Citation]

class DesignState(TypedDict):
    session_id: str
    objective: str
    topics: list[Topic]
    decisions: list[DecisionRecord]
    current_topic_id: str | None
    current_options: list[Option]
    transcript: Annotated[list[AnyMessage], add_messages]
    challenge_issued: bool           # caps push-back at one per topic
    doc_path: str
    finalized: bool
```

Two load-bearing properties:

1. **`decisions` is append-only and is the document.** `doc_writer` renders deterministically from state after every resolution — no LLM call on the per-resolution path. A crash mid-session leaves a correct file on disk. The two prose sections (Summary, Build Steps) are generated once at finalize, so mid-session writes stay free and the document can never drift from recorded state.
2. **`rationale` holds the user's reasoning.** If the user answers with a bare choice, `recorder` asks for the why before resolving. This is what makes the output an ADR rather than a transcript.

### 3.3 Nodes

| Node | Responsibility | LLM? |
|---|---|---|
| `agenda_builder` | Objective → topic list: spine + LLM-proposed extras + KB-trigger matches | Yes |
| `topic_selector` | Pick the highest-value open topic given decisions so far; returns id + one-line why | Yes (fallback: highest `priority`) |
| `researcher` | KB card lookup + Tavily search → bounded evidence bundle (cap ~5 sources) | No |
| `advisor` | 2–3 `Option`s + recommendation + `consequence_user_may_have_missed`, cited from the bundle | Yes |
| `challenger` | One specific named consequence of the divergence, referencing a real component of the objective | Yes |
| `recorder` | Build `DecisionRecord`, prompt for thin rationale, set `risk_accepted`, resolve topic, spawn follow-ups | Partial |
| `doc_writer` | Regenerate markdown from state | No (except Summary / Build Steps) |

---

## 4. Knowledge base

15–20 markdown cards, one tradeoff each. Front matter drives retrieval.

```markdown
---
id: sync-vs-async-processing
triggers: [background job, webhook, long-running, batch, worker]
spawns_topics: [retry-semantics, dead-letter-handling, idempotency]
---
# Synchronous vs async processing
## Axes: latency budget / failure isolation / operational surface
## Pick sync when: ...
## Pick async when: ...
## Consequences people miss: ...
```

- **`triggers`** — keyword match against objective + transcript. Plain keyword/BM25 matching. **No vector database.** Twenty cards do not need embeddings; adding a vector store here is unjustified complexity.
- **`spawns_topics`** — the mechanism for mid-session topic spawning. Choosing async pulls in retry semantics, dead-letter handling, and idempotency deterministically rather than hoping the LLM remembers.
- Cards are cited by id in `DecisionRecord.citations`, alongside web URLs.

Ship ~6 cards initially and grow the set. Card authoring carries no engineering risk, so it is the safe thing to cut under time pressure.

### Evidence discipline

`advisor` sees only the evidence bundle and must cite from it. **An uncited option is a validation failure**; the node retries once with the violation named. Second failure presents the option with `sources: []` and a warning. This is a structural constraint on generic advice, not a prompt request.

---

## 5. Output document

Written to `docs/designs/<slug>-<date>.md`, regenerated after every resolution.

```
# <Objective>
## Summary            — one paragraph, LLM-generated at finalize only
                       (placeholder line while the session is in progress)
## Open Questions     — remaining and deferred topics; visible mid-session
## Decisions          — one section per DecisionRecord, in resolution order
   ### <Topic title>
   **Decision:** … **Rationale:** …
   **Alternatives considered:** … **Sources:** …
## Accepted Risks     — divergences only; section omitted when empty
## Build Steps        — ordered, derived from decisions, generated at finalize
## Session Metadata   — topics resolved/deferred, sources consulted, duration, token cost
```

Every section except Summary and Build Steps is a deterministic projection of state. Two LLM-generated sections in the entire artifact.

---

## 6. Session seam

```python
class TurnResult(BaseModel):
    """What the caller gets back when the graph pauses. Distinct from Span —
    Span is telemetry, TurnResult is the user-facing contract."""
    session_id: str
    awaiting: Literal["agenda_approval", "topic_decision",
                      "challenge_response", "rationale", "none"]
    prompt: str                      # what to show the user
    options: list[Option]            # populated at topic_decision
    agenda: list[Topic]              # always, for the live checklist
    finalized: bool
    doc_path: str

class SessionService:
    def start(objective: str) -> TurnResult            # runs to first interrupt
    def resume(session_id: str, user_input: str) -> TurnResult
    def state(session_id: str) -> DesignState
```

CLI and FastAPI both consume this; the graph never knows which is driving it. `awaiting` tells the caller what kind of input is expected, so neither driver has to infer intent from state.

`SqliteSaver` checkpointer — sessions survive process restart, which matters when a design session runs 30+ minutes.

---

## 7. Termination

A session ends when every topic is `RESOLVED` or `DEFERRED` — a length check, not an LLM opinion.

Spawning means resolving a topic can add topics, so the set can grow faster than it shrinks. Guards:

- **Spawn depth cap.** Depth derived from `parent_id` lineage. Beyond depth 2, spawned topics are created as `DEFERRED` with reason "beyond session depth" and appear in Open Questions. Nothing is silently dropped.
- **Total topic cap** (~25). Past it, spawning stops and overflow lands in Open Questions.
- **User ends anytime.** `/finish` marks all open topics `DEFERRED` and finalizes the document.

Deferral is first-class. A session that ends with four solid decisions and six honest open questions is a correct output, not a failure.

---

## 8. Failure handling

| Failure | Response |
|---|---|
| Tavily down or rate-limited | Degrade to KB + priors; mark topic sources-less; note it in the document |
| Advisor returns an uncited option | Retry once naming the violation; second failure presents with `sources: []` and a warning |
| Structured-output parse failure | Pydantic retry ×2, then surface raw output rather than crash the session |
| `topic_selector` returns an invalid id | Deterministic priority fallback; emit a `fallback_taken` span |
| LLM API error mid-turn | Checkpointer holds pre-node state; `resume` retries the node with no lost session |
| `doc_writer` failure | Non-fatal, never blocks the session; state is the source of truth and the document regenerates next turn |

Governing principle: **nothing kills a session.** Thirty minutes of user decisions is the expensive thing in this system, and all of it lives in the checkpointer.

---

## 9. Observability

No external observability service. Tracing is self-hosted and owned.

### 9.1 Span model

```python
class Span(BaseModel):
    session_id: str
    span_id: str
    parent_span_id: str | None
    seq: int                   # monotonic per session
    ts_start: datetime
    ts_end: datetime | None
    kind: Literal["session","topic","node","llm","tool","interrupt","retry"]
    name: str                  # "advisor", "tavily.search", "anthropic.messages"
    attributes: dict           # kind-specific
    status: Literal["ok","error","degraded"]
    error: str | None
```

Natural nesting: `session → topic → node → llm|tool → retry`. One append-only `trace.jsonl` per session; the tree reconstructs from `parent_span_id`.

The shape is deliberately OpenTelemetry-compatible (span / parent / attributes / status) without taking the dependency. An exporter to Jaeger or Tempo later is additive, not a rewrite. **Do not build the exporter now.**

### 9.2 Capturing LLM internals

LangChain's callback system is the hook — the same mechanism LangSmith itself uses. Implement `TraceCallbackHandler(BaseCallbackHandler)`:

| Callback | Records |
|---|---|
| `on_chat_model_start` | Open `llm` span: model, temperature, rendered messages, tool schemas |
| `on_llm_end` | Close span: completion, finish reason, input/output/cache tokens, computed cost |
| `on_llm_error` | `status=error`, exception, attempt number |
| `on_tool_start` / `on_tool_end` / `on_tool_error` | Tool spans — Tavily args, result count, latency |
| `on_retry` | Retry span, child of the failed call |

Attached per node via `config={"callbacks": [handler]}`. This yields everything a hosted tracer would show — full prompts, full completions, tokens, latency, retries — on local disk with no account and no network call. Roughly 100 lines.

### 9.3 Node spans

Nodes are wrapped by a decorator so tracing does not scatter through node bodies:

```python
@traced_node("advisor")
def advisor(state: DesignState) -> dict: ...
```

The decorator opens and closes the node span, binds it as parent for anything the node does, records which state keys changed (deltas only — full state bloats the trace), and converts exceptions into `status=error` without swallowing them.

Nodes still emit four events explicitly, because they are semantic rather than mechanical: `decision_recorded`, `challenge_issued`, `topic_spawned`, `fallback_taken`.

### 9.4 Sinks

| Sink | Purpose |
|---|---|
| `runs/<session_id>/trace.jsonl` | Canonical, append-only, gitignored |
| SSE | Frontend — filtered to user-facing spans only; raw prompt text never goes to the browser |
| structlog stdout | Pretty in dev, JSON in prod; `session_id` bound to a contextvar so every line correlates |

**The event bus is defined in step 1, before any node exists.** SSE and tracing consume the same stream; defining them separately produces two divergent vocabularies.

### 9.5 Viewing

**`scripts/trace_view.py`** — reads one `trace.jsonl`, prints an indented tree with durations and token counts:

```
session 4m12s  $0.31  28.4k tok
├─ topic:datastore-choice 1m03s
│  ├─ researcher 8.2s
│  │  ├─ tool:tavily.search 6.1s (5 results)
│  │  └─ llm:claude 2.1s  1.2k→340 tok
│  ├─ advisor 11.4s  ⚠ retry×1 (uncited option)
│  └─ challenger 4.1s  ← divergence
```

**Trace tab in the frontend** — the same tree rendered from the same JSONL, reusing the UI already being built.

### 9.6 Metrics

`scripts/session_report.py` aggregates trace files:

- **Challenge rate** — how often the agent disagreed. Near zero means the advisor is a yes-man and the project's premise is broken. This is the health metric.
- Accepted-risk count per session.
- Fallback rate — invalid selector output, Tavily degradations, uncited-option retries. Silent degradation is the failure mode that fakes success.
- Tokens and cost per session and per node.
- Topics spawned vs resolved — does the session converge or inflate.

Cost is computed locally from a `MODEL_PRICING` dict in config. No pricing API.

### 9.7 Redaction

Objectives may contain internal architecture detail. `trace.jsonl` is local-only and gitignored. `--no-trace` disables span capture entirely. Stated in the README.

---

## 10. Testing

Most of this system is not an LLM, which is what makes it testable.

**Pure functions, no LLM:**
- `render.py` — state → markdown, golden-file tests
- Termination logic, spawn-depth capping, total-topic capping
- Challenge fires exactly once per topic
- KB trigger matching, priority fallback ordering
- Span tree reconstruction from JSONL

**Graph tests with stubbed nodes:**
- Divergence path reaches `challenger`; agreement path skips it
- Deferral resolves the loop
- Invalid `topic_selector` output takes the deterministic fallback

**Scripted HITL sessions** — fixtures of scripted user turns replayed through `SessionService`:
1. User agrees throughout → zero Accepted Risks
2. User overrides once → exactly one Accepted Risk, correctly worded
3. User `/finish` early → open questions preserved, document valid

**Live smoke test**, excluded from CI — one real end-to-end session against real Tavily and a real model.

**Replay as regression testing.** Checkpointer state plus `trace.jsonl` makes a session fully reconstructible. Two payoffs: debugging reruns from the checkpoint before a bad turn instead of redoing twenty minutes of conversation by hand; and recorded real sessions become fixtures — replay the user turns against changed prompts and diff the resulting document.

---

## 11. Repository structure

```
app/
  state.py            DesignState, Topic, Option, DecisionRecord
  trace.py            Span model, tracer, traced_node decorator
  callbacks.py        TraceCallbackHandler
  graph.py            StateGraph wiring
  nodes/
    agenda_builder.py
    topic_selector.py
    researcher.py
    advisor.py
    challenger.py
    recorder.py
    doc_writer.py
  kb/
    loader.py         front-matter parsing + keyword matching
    cards/*.md        curated tradeoff cards
  tools/tavily.py
  render.py           DesignState → markdown (pure)
  session.py          SessionService (the seam)
  api.py              FastAPI over SessionService
  cli.py              REPL over SessionService
  config.py           model selection, MODEL_PRICING, env vars
frontend/
  index.html          chat pane + live agenda panel + trace tab
scripts/
  trace_view.py
  session_report.py
tests/
docs/designs/         generated output
runs/                 per-session traces (gitignored)
```

---

## 12. Build order

Cut from the bottom. Steps 1–4 alone are a working, demoable product.

1. `state.py` + `trace.py` span model + `render.py` + golden tests — no LLM involved; this is the artifact
2. Graph with stub nodes + routing tests + JSONL sink
3. Real nodes, `TraceCallbackHandler`, CLI driver, structlog
4. KB (6 cards), Tavily, fallback events
5. FastAPI + SSE — reuses the event bus, so nearly free
6. Frontend: chat, live agenda panel, trace tab
7. `session_report.py`, more KB cards, deploy

---

## 13. Primary risk

The demo hinges on the agent's push-back being **specific**. "Have you considered scalability?" kills the project. "SQLite with your eight workers means writer lock contention — here is the throughput math" sells it.

Three forcing functions:
- Cited-evidence-only validation on `advisor` output
- A required `consequence_user_may_have_missed` field in the structured output schema
- A `challenger` prompt that must name a component drawn from the actual objective

If that field reads generic during testing, the fix is KB card quality, not prompt tuning.

---

## 14. Explicitly out of scope

- Codebase ingestion (the strongest version of this product, but not the first build)
- Vector database / embeddings for KB retrieval
- OpenTelemetry exporter
- Any hosted observability service
- Multi-user auth or collaboration
