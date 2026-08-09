# Architecture Co-Design Agent — Core Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the core co-design engine — typed state, self-hosted span tracing, the document renderer, the LangGraph state machine with human-in-the-loop interrupts, the knowledge base, and a CLI driver — producing a working, demoable product.

**Architecture:** A LangGraph `StateGraph` walks a user-approved agenda of design topics. Per topic it researches (Tavily + local markdown knowledge cards), presents options with citations, pauses for a human decision, pushes back exactly once on divergence, then records a typed `DecisionRecord`. The output markdown document is a deterministic projection of accumulated state, rewritten after every decision. All flow control is code; the only LLM routing decision is which topic to raise next, with a deterministic priority fallback behind it. Every node, LLM call, and tool call emits a nested span to a local JSONL trace.

**Tech Stack:** Python 3.12, LangGraph, LangChain (`langchain-anthropic`), Pydantic v2, `pydantic-settings`, `tavily-python`, `python-frontmatter`, `structlog`, `pytest`.

**Scope:** This plan covers the core engine and CLI (spec build-order steps 1–4, plus the trace viewer and scenario tests). Steps 1–4 alone are a working, demoable product.

Explicitly **not** in this plan, each deferred to a later one:
- FastAPI + SSE and the single-page frontend (spec steps 5–6).
- `scripts/session_report.py`, the aggregate metrics report over many traces (spec §9.6). Task 21 proves the challenge-rate metric is *computable* from a trace; the aggregation script itself comes later.
- Replay-based prompt regression testing (spec §10) — the checkpointer and trace format built here make it possible, but no harness is written.

**Spec:** [`docs/superpowers/specs/2026-08-09-architecture-co-design-agent-design.md`](../specs/2026-08-09-architecture-co-design-agent-design.md)

## Global Constraints

- **Python ≥ 3.12.** Use `X | None`, `list[X]`, `Literal`, `Enum`, `match` freely.
- **Model default is `claude-opus-5`.** Exact string, no date suffix.
- **Never pass `temperature`, `top_p`, or `top_k`** to the model. They are rejected with HTTP 400 on `claude-opus-5`. Steer behavior with prompts only.
- **Never pass `thinking={"type": "enabled", "budget_tokens": N}`.** Removed on this model — control depth with `output_config={"effort": ...}` instead. Thinking is on by default on `claude-opus-5`; `max_tokens` caps thinking *plus* response text, so keep `max_tokens` at 16000 or higher.
- **No assistant-turn prefills.** They return 400. Structured output is done with `.with_structured_output(Model)`.
- **All Pydantic models are Pydantic v2** (`model_validate`, `model_dump`, `field_validator`).
- **Node signature is `(state: DesignState, config: RunnableConfig | None = None) -> dict`.** Nodes return partial state updates, never the whole state.
  **The annotation is load-bearing, not decoration.** LangGraph injects the runtime config only into a parameter it can positively identify as `RunnableConfig | None` (or one left unannotated). Typing it `config: Any` compiles, passes every direct-call unit test, and then silently receives `None` for every node once the graph runs — which means `get_tracer(config)` returns the null tracer and no spans are ever written end to end. This was found the hard way in Task 18; import `RunnableConfig` from `langchain_core.runnables` in every node module.
- **The tracer is never stored in state.** It is passed through `RunnableConfig["configurable"]["tracer"]` because `DesignState` must stay JSON-serializable for the checkpointer.
- **Constants:** `MAX_SPAWN_DEPTH = 2`, `MAX_TOPICS = 25`, `MAX_EVIDENCE_SOURCES = 5`.
- **Tests run with `pytest`.** No test may make a network call or a real LLM call except the ones explicitly marked `@pytest.mark.live`, which are deselected by default.

---

## File Structure

| File | Responsibility |
|---|---|
| `app/config.py` | `Settings` (env-backed), `MODEL_PRICING`, `cost_usd()` |
| `app/state.py` | `Topic`, `Citation`, `Option`, `DecisionRecord`, `DesignState`, pure state helpers, spine topic definitions |
| `app/trace.py` | `Span`, sinks, `Tracer`, `traced_node`, `get_tracer`, `build_tree` |
| `app/callbacks.py` | `TraceCallbackHandler` — LangChain callbacks → spans |
| `app/render.py` | `render_document(state, ...) -> str` (pure) |
| `app/kb/loader.py` | `KBCard`, `load_cards`, `match_cards` |
| `app/kb/cards/*.md` | Curated tradeoff cards with front matter |
| `app/tools/tavily.py` | `SearchResult`, `SearchOutcome`, `TavilySearch` with degradation |
| `app/llm.py` | `get_model()`, `call_structured()` with retry |
| `app/nodes/*.py` | One node per file |
| `app/graph.py` | `build_graph()` — nodes, edges, routers |
| `app/session.py` | `TurnResult`, `SessionService` — the seam |
| `app/cli.py` | REPL over `SessionService` |
| `scripts/trace_view.py` | Render one `trace.jsonl` as an indented tree |
| `tests/` | Mirrors `app/` |

---

## Task 1: Project scaffold and config

**Files:**
- Create: `pyproject.toml`, `.env.example`, `.gitignore`, `app/__init__.py`, `app/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Settings` (pydantic-settings `BaseSettings` with fields `anthropic_api_key: str`, `tavily_api_key: str | None`, `model: str`, `effort: str`, `max_tokens: int`, `docs_dir: Path`, `runs_dir: Path`, `kb_dir: Path`, `checkpoint_db: Path`, `trace_enabled: bool`); `MODEL_PRICING: dict[str, ModelPrice]`; `cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float`.

- [ ] **Step 1: Create the project files**

`pyproject.toml`:

```toml
[project]
name = "co-design-agent"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "langgraph>=0.2.60",
    "langgraph-checkpoint-sqlite>=2.0.0",
    "langchain-core>=0.3.0",
    "langchain-anthropic>=0.3.0",
    "pydantic>=2.9",
    "pydantic-settings>=2.5",
    "tavily-python>=0.5",
    "python-frontmatter>=1.1",
    "structlog>=24.4",
]

[project.optional-dependencies]
dev = ["pytest>=8.3", "pytest-cov>=5.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["live: hits real network/LLM; deselected by default"]
addopts = "-m 'not live'"
```

`.env.example`:

```
ANTHROPIC_API_KEY=sk-ant-...
TAVILY_API_KEY=tvly-...
MODEL=claude-opus-5
EFFORT=high
```

`.gitignore`:

```
__pycache__/
*.pyc
.env
.venv/
runs/
docs/designs/
.pytest_cache/
```

`app/__init__.py`: empty file.

- [ ] **Step 2: Write the failing test**

`tests/test_config.py`:

```python
from app.config import MODEL_PRICING, Settings, cost_usd


def test_default_model_is_opus_5(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    settings = Settings()
    assert settings.model == "claude-opus-5"
    assert settings.max_tokens >= 16000


def test_cost_usd_uses_per_mtok_rates():
    # claude-opus-5: $5 per MTok input, $25 per MTok output
    assert cost_usd("claude-opus-5", 1_000_000, 0) == 5.0
    assert cost_usd("claude-opus-5", 0, 1_000_000) == 25.0


def test_cost_usd_prices_cache_reads_at_one_tenth():
    assert cost_usd("claude-opus-5", 0, 0, cache_read_tokens=1_000_000) == 0.5


def test_cost_usd_prices_cache_writes_at_1_25x():
    assert cost_usd("claude-opus-5", 0, 0, cache_write_tokens=1_000_000) == 6.25


def test_cost_usd_unknown_model_is_zero_not_an_error():
    assert cost_usd("some-future-model", 1_000_000, 1_000_000) == 0.0


def test_pricing_table_covers_the_models_we_offer():
    for model_id in ("claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"):
        assert model_id in MODEL_PRICING
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.config'`

- [ ] **Step 4: Write the implementation**

`app/config.py`:

```python
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ModelPrice(NamedTuple):
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float


# Anthropic first-party list prices, USD per million tokens.
MODEL_PRICING: dict[str, ModelPrice] = {
    "claude-opus-5": ModelPrice(5.00, 25.00),
    "claude-opus-4-8": ModelPrice(5.00, 25.00),
    "claude-sonnet-5": ModelPrice(3.00, 15.00),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00),
}

# Cache reads bill at ~0.1x the input rate; 5-minute cache writes at ~1.25x.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Local cost estimate. Unknown models cost 0.0 rather than raising —
    a pricing gap must never break a session."""
    price = MODEL_PRICING.get(model)
    if price is None:
        return 0.0
    per_token_in = price.input_per_mtok / 1_000_000
    per_token_out = price.output_per_mtok / 1_000_000
    return (
        input_tokens * per_token_in
        + output_tokens * per_token_out
        + cache_read_tokens * per_token_in * CACHE_READ_MULTIPLIER
        + cache_write_tokens * per_token_in * CACHE_WRITE_MULTIPLIER
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    tavily_api_key: str | None = None

    model: str = "claude-opus-5"
    effort: Effort = "high"
    # max_tokens caps thinking + response text together on claude-opus-5,
    # where thinking is on by default. Do not lower this without measuring.
    max_tokens: int = 16000

    docs_dir: Path = Path("docs/designs")
    runs_dir: Path = Path("runs")
    kb_dir: Path = Path("app/kb/cards")
    checkpoint_db: Path = Path("runs/checkpoints.sqlite")
    trace_enabled: bool = True
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: PASS (6 tests)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .env.example .gitignore app/__init__.py app/config.py tests/test_config.py
git commit -m "feat: project scaffold, settings, and local model pricing"
```

---

## Task 2: Domain models and state helpers

**Files:**
- Create: `app/state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `TopicStatus` (`OPEN`/`RESOLVED`/`DEFERRED`), `TopicSource` (`SPINE`/`LLM`/`KB_TRIGGER`/`SPAWNED`)
  - `Topic(id, title, why_it_matters, status, priority, source, parent_id, deferral_reason)`
  - `Citation(kind: Literal["web","kb"], ref: str, title: str)`
  - `Option(name, pros, cons, when_to_pick, sources: list[Citation])`
  - `DecisionRecord(topic_id, topic_title, decision, rationale, alternatives_considered, agent_recommended, user_chose, risk_accepted, citations)`
  - `DesignState` TypedDict
  - `SPINE_TOPICS: list[Topic]`, `MAX_SPAWN_DEPTH`, `MAX_TOPICS`
  - `new_state(session_id, objective, doc_path) -> DesignState`
  - `open_topics(topics) -> list[Topic]`, `topic_by_id(topics, topic_id) -> Topic | None`
  - `spawn_depth(topics, parent_id) -> int`, `is_complete(state) -> bool`

- [ ] **Step 1: Write the failing test**

`tests/test_state.py`:

```python
from app.state import (
    MAX_SPAWN_DEPTH,
    SPINE_TOPICS,
    DecisionRecord,
    Option,
    Topic,
    TopicSource,
    TopicStatus,
    is_complete,
    new_state,
    open_topics,
    spawn_depth,
    topic_by_id,
)


def _topic(topic_id: str, **kw) -> Topic:
    defaults = dict(
        title=f"Topic {topic_id}",
        why_it_matters="because",
        priority=50,
        source=TopicSource.SPINE,
    )
    return Topic(id=topic_id, **{**defaults, **kw})


def test_new_state_starts_with_no_topics_or_decisions():
    state = new_state("s1", "Build a rate limiter", "docs/designs/x.md")
    assert state["session_id"] == "s1"
    assert state["objective"] == "Build a rate limiter"
    assert state["topics"] == []
    assert state["decisions"] == []
    assert state["challenge_issued"] is False
    assert state["finalized"] is False


def test_open_topics_excludes_resolved_and_deferred():
    topics = [
        _topic("a"),
        _topic("b", status=TopicStatus.RESOLVED),
        _topic("c", status=TopicStatus.DEFERRED),
    ]
    assert [t.id for t in open_topics(topics)] == ["a"]


def test_topic_by_id_returns_none_when_missing():
    assert topic_by_id([_topic("a")], "zzz") is None


def test_spawn_depth_counts_lineage():
    topics = [
        _topic("root"),
        _topic("child", parent_id="root", source=TopicSource.SPAWNED),
        _topic("grand", parent_id="child", source=TopicSource.SPAWNED),
    ]
    assert spawn_depth(topics, None) == 0
    assert spawn_depth(topics, "root") == 1
    assert spawn_depth(topics, "child") == 2
    assert spawn_depth(topics, "grand") == 3
    assert spawn_depth(topics, "grand") > MAX_SPAWN_DEPTH


def test_spawn_depth_survives_a_broken_parent_link():
    topics = [_topic("orphan", parent_id="ghost", source=TopicSource.SPAWNED)]
    assert spawn_depth(topics, "orphan") == 1


def test_is_complete_only_when_no_topic_is_open():
    state = new_state("s1", "obj", "p.md")
    state["topics"] = [_topic("a")]
    assert is_complete(state) is False
    state["topics"] = [_topic("a", status=TopicStatus.DEFERRED)]
    assert is_complete(state) is True


def test_decision_record_defaults_risk_accepted_to_none():
    record = DecisionRecord(
        topic_id="a",
        topic_title="Datastore",
        decision="Postgres",
        rationale="team knows it",
        alternatives_considered=[],
        agent_recommended="Postgres",
        user_chose="Postgres",
    )
    assert record.risk_accepted is None


def test_option_requires_sources_field_even_when_empty():
    option = Option(name="X", pros=["p"], cons=["c"], when_to_pick="always")
    assert option.sources == []


def test_spine_topics_are_unique_and_cover_failure_modes():
    ids = [t.id for t in SPINE_TOPICS]
    assert len(ids) == len(set(ids))
    assert "failure-modes" in ids
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_state.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.state'`

- [ ] **Step 3: Write the implementation**

`app/state.py`:

```python
from enum import Enum
from typing import Annotated, Literal, TypedDict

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
    transcript: Annotated[list[AnyMessage], add_messages]
    challenge_issued: bool
    doc_path: str
    finalized: bool
    summary: str | None
    build_steps: list[str]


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
        transcript=[],
        challenge_issued=False,
        doc_path=doc_path,
        finalized=False,
        summary=None,
        build_steps=[],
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
            break  # broken link: do not count an id that resolves to nothing
        seen.add(cursor)
        depth += 1
        cursor = parent.parent_id
    return depth


def is_complete(state: DesignState) -> bool:
    return not open_topics(state["topics"])
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_state.py -v`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add app/state.py tests/test_state.py
git commit -m "feat: typed design state, domain models, and pure state helpers"
```

---

## Task 3: Tracing core

**Files:**
- Create: `app/trace.py`
- Test: `tests/test_trace.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `SpanKind` (`SESSION`/`TOPIC`/`NODE`/`LLM`/`TOOL`/`INTERRUPT`/`RETRY`), `SpanStatus` (`OK`/`ERROR`/`DEGRADED`)
  - `Span(session_id, span_id, parent_span_id, seq, ts_start, ts_end, kind, name, attributes, status, error)`
  - `SpanSink` protocol with `write(span: Span) -> None`; `MemorySink` (has `.spans`), `JsonlSink(path)`, `NullSink`
  - `Tracer(session_id, sink, id_factory=None, clock=None)` with `.span(kind, name, **attributes)` context manager, `.event(name, **attributes)`, `.current_span_id` property
  - `get_tracer(config: RunnableConfig) -> Tracer` — returns a no-op tracer when absent
  - `traced_node(name: str)` decorator for `(state, config) -> dict` functions
  - `SpanNode(span, children)`, `build_tree(spans) -> list[SpanNode]`

- [ ] **Step 1: Write the failing test**

`tests/test_trace.py`:

```python
import json
from datetime import UTC, datetime

import pytest

from app.trace import (
    JsonlSink,
    MemorySink,
    Span,
    SpanKind,
    SpanStatus,
    Tracer,
    build_tree,
    get_tracer,
    traced_node,
)


def make_tracer() -> tuple[Tracer, MemorySink]:
    sink = MemorySink()
    counter = iter(f"span{i}" for i in range(1, 1000))
    clock = iter(datetime(2026, 1, 1, tzinfo=UTC) for _ in range(1000))
    return Tracer("sess", sink, id_factory=lambda: next(counter), clock=lambda: next(clock)), sink


def test_nested_spans_record_parent_links():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.TOPIC, "topic:datastore"):
        with tracer.span(SpanKind.NODE, "advisor"):
            pass
    topic, node = sorted(sink.spans, key=lambda s: s.seq)
    assert topic.parent_span_id is None
    assert node.parent_span_id == topic.span_id
    assert node.name == "advisor"


def test_span_records_attributes_and_closes_with_ok():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.TOOL, "tavily.search", query="rate limiting"):
        pass
    span = sink.spans[0]
    assert span.attributes["query"] == "rate limiting"
    assert span.status is SpanStatus.OK
    assert span.ts_end is not None


def test_span_marks_error_and_reraises():
    tracer, sink = make_tracer()
    with pytest.raises(ValueError):
        with tracer.span(SpanKind.NODE, "advisor"):
            raise ValueError("boom")
    span = sink.spans[0]
    assert span.status is SpanStatus.ERROR
    assert "boom" in (span.error or "")


def test_span_attributes_can_be_set_from_inside_the_block():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.LLM, "anthropic") as span:
        span.attributes["output_tokens"] = 42
    assert sink.spans[0].attributes["output_tokens"] == 42


def test_event_emits_a_zero_duration_span_under_the_current_parent():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.NODE, "recorder") as parent:
        tracer.event("decision_recorded", topic_id="datastore")
    event = next(s for s in sink.spans if s.name == "decision_recorded")
    assert event.parent_span_id == parent.span_id
    assert event.ts_end == event.ts_start


def test_seq_is_monotonic():
    tracer, sink = make_tracer()
    for _ in range(3):
        with tracer.span(SpanKind.NODE, "n"):
            pass
    assert [s.seq for s in sink.spans] == [1, 2, 3]


def test_jsonl_sink_appends_one_json_object_per_line(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer("sess", JsonlSink(path))
    with tracer.span(SpanKind.NODE, "advisor"):
        pass
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["name"] == "advisor"


def test_build_tree_reconstructs_nesting_from_flat_spans():
    tracer, sink = make_tracer()
    with tracer.span(SpanKind.TOPIC, "topic:a"):
        with tracer.span(SpanKind.NODE, "researcher"):
            pass
        with tracer.span(SpanKind.NODE, "advisor"):
            pass
    roots = build_tree(sink.spans)
    assert len(roots) == 1
    assert [c.span.name for c in roots[0].children] == ["researcher", "advisor"]


def test_build_tree_promotes_orphans_to_roots():
    orphan = Span(
        session_id="s",
        span_id="x",
        parent_span_id="missing",
        seq=1,
        ts_start=datetime(2026, 1, 1, tzinfo=UTC),
        kind=SpanKind.NODE,
        name="orphan",
    )
    roots = build_tree([orphan])
    assert [r.span.name for r in roots] == ["orphan"]


def test_get_tracer_returns_a_noop_tracer_when_config_has_none():
    tracer = get_tracer({})
    with tracer.span(SpanKind.NODE, "advisor"):
        pass  # must not raise


def test_traced_node_wraps_the_function_in_a_node_span():
    tracer, sink = make_tracer()

    @traced_node("advisor")
    def advisor(state, config):
        return {"current_recommendation": "Postgres"}

    result = advisor({"objective": "x"}, {"configurable": {"tracer": tracer}})
    assert result == {"current_recommendation": "Postgres"}
    span = sink.spans[0]
    assert span.name == "advisor"
    assert span.kind is SpanKind.NODE
    assert span.attributes["state_keys_changed"] == ["current_recommendation"]


def test_traced_node_records_errors_without_swallowing_them():
    tracer, sink = make_tracer()

    @traced_node("advisor")
    def advisor(state, config):
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError):
        advisor({}, {"configurable": {"tracer": tracer}})
    assert sink.spans[0].status is SpanStatus.ERROR
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_trace.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.trace'`

- [ ] **Step 3: Write the implementation**

`app/trace.py`:

```python
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field


class SpanKind(str, Enum):
    SESSION = "session"
    TOPIC = "topic"
    NODE = "node"
    LLM = "llm"
    TOOL = "tool"
    INTERRUPT = "interrupt"
    RETRY = "retry"


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    DEGRADED = "degraded"


class Span(BaseModel):
    session_id: str
    span_id: str
    parent_span_id: str | None = None
    seq: int
    ts_start: datetime
    ts_end: datetime | None = None
    kind: SpanKind
    name: str
    attributes: dict[str, Any] = Field(default_factory=dict)
    status: SpanStatus = SpanStatus.OK
    error: str | None = None


class SpanSink(Protocol):
    def write(self, span: Span) -> None: ...


class MemorySink:
    def __init__(self) -> None:
        self.spans: list[Span] = []

    def write(self, span: Span) -> None:
        self.spans.append(span)


class NullSink:
    def write(self, span: Span) -> None:
        return None


class JsonlSink:
    """Append-only JSONL. Never raises — a trace-write failure must not
    kill a session."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, span: Span) -> None:
        # Deliberately swallows everything. `attributes` holds arbitrary
        # values and `error` holds str() of arbitrary exceptions, so both
        # serialization and the write itself can fail in ways that are not
        # OSError. Losing a span is acceptable; losing the session is not.
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(span.model_dump_json() + "\n")
        except Exception:
            pass


class Tracer:
    def __init__(
        self,
        session_id: str,
        sink: SpanSink,
        id_factory: Callable[[], str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_id = session_id
        self.sink = sink
        self._id_factory = id_factory or (lambda: uuid4().hex)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._stack: list[str] = []
        self._seq = 0

    @property
    def current_span_id(self) -> str | None:
        return self._stack[-1] if self._stack else None

    def next_seq(self) -> int:
        """Public: the callback handler builds spans of its own and needs
        to draw from the same monotonic sequence."""
        self._seq += 1
        return self._seq

    @contextmanager
    def span(self, kind: SpanKind, name: str, **attributes: Any) -> Iterator[Span]:
        span = Span(
            session_id=self.session_id,
            span_id=self._id_factory(),
            parent_span_id=self.current_span_id,
            seq=self.next_seq(),
            ts_start=self._clock(),
            kind=kind,
            name=name,
            attributes=dict(attributes),
        )
        self._stack.append(span.span_id)
        try:
            yield span
        except Exception as exc:
            span.status = SpanStatus.ERROR
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._stack.pop()
            span.ts_end = self._clock()
            self.sink.write(span)

    def event(self, name: str, **attributes: Any) -> None:
        """A zero-duration span under the current parent. Used for semantic
        moments (decision_recorded, fallback_taken) rather than timing."""
        now = self._clock()
        self.sink.write(
            Span(
                session_id=self.session_id,
                span_id=self._id_factory(),
                parent_span_id=self.current_span_id,
                seq=self.next_seq(),
                ts_start=now,
                ts_end=now,
                kind=SpanKind.NODE,
                name=name,
                attributes=dict(attributes),
            )
        )


_NULL_TRACER = Tracer("null", NullSink())


def get_tracer(config: Any) -> Tracer:
    """Pull the tracer out of a RunnableConfig, falling back to a no-op.

    The tracer cannot live in DesignState: state is serialized by the
    checkpointer and a Tracer is not JSON.
    """
    if not isinstance(config, dict):
        return _NULL_TRACER
    tracer = (config.get("configurable") or {}).get("tracer")
    return tracer if isinstance(tracer, Tracer) else _NULL_TRACER


def traced_node(name: str) -> Callable:
    """Wrap a `(state, config) -> dict` node in a NODE span.

    Records which state keys the node changed — not the values, which
    would bloat the trace.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(state: Any, config: Any = None) -> dict:
            tracer = get_tracer(config)
            with tracer.span(SpanKind.NODE, name) as span:
                result = func(state, config)
                span.attributes["state_keys_changed"] = sorted(result or {})
                return result

        return wrapper

    return decorator


class SpanNode(BaseModel):
    span: Span
    children: list["SpanNode"] = Field(default_factory=list)


def build_tree(spans: list[Span]) -> list[SpanNode]:
    """Reconstruct the span tree. Spans whose parent is missing become
    roots rather than being dropped."""
    nodes = {s.span_id: SpanNode(span=s) for s in sorted(spans, key=lambda s: s.seq)}
    roots: list[SpanNode] = []
    for node in nodes.values():
        parent = nodes.get(node.span.parent_span_id or "")
        if parent is None:
            roots.append(node)
        else:
            parent.children.append(node)
    return roots
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_trace.py -v`
Expected: PASS (12 tests)

- [ ] **Step 5: Commit**

```bash
git add app/trace.py tests/test_trace.py
git commit -m "feat: self-hosted span tracing with JSONL sink and node decorator"
```

---

## Task 4: LangChain callback handler for LLM spans

**Files:**
- Create: `app/callbacks.py`
- Test: `tests/test_callbacks.py`

**Interfaces:**
- Consumes: `app.trace.Tracer`, `SpanKind`, `SpanStatus`, `Span`; `app.config.cost_usd`.
- Produces: `TraceCallbackHandler(tracer: Tracer, model: str)` — a `langchain_core.callbacks.BaseCallbackHandler` subclass. Attach via `config={"callbacks": [handler]}`.

- [ ] **Step 1: Write the failing test**

`tests/test_callbacks.py`:

```python
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.callbacks import TraceCallbackHandler
from app.trace import MemorySink, SpanKind, SpanStatus, Tracer


def make_handler() -> tuple[TraceCallbackHandler, MemorySink]:
    sink = MemorySink()
    tracer = Tracer("sess", sink)
    return TraceCallbackHandler(tracer, model="claude-opus-5"), sink


def test_chat_model_start_and_end_produce_one_llm_span_with_tokens():
    handler, sink = make_handler()
    run_id = uuid4()
    handler.on_chat_model_start(
        {"name": "ChatAnthropic"},
        [[HumanMessage(content="hello")]],
        run_id=run_id,
    )
    result = LLMResult(
        generations=[[ChatGeneration(message=HumanMessage(content="hi"))]],
        llm_output={"usage": {"input_tokens": 1000, "output_tokens": 500}},
    )
    handler.on_llm_end(result, run_id=run_id)

    span = next(s for s in sink.spans if s.kind is SpanKind.LLM)
    assert span.attributes["model"] == "claude-opus-5"
    assert span.attributes["input_tokens"] == 1000
    assert span.attributes["output_tokens"] == 500
    assert span.attributes["cost_usd"] > 0
    assert span.ts_end is not None


def test_llm_error_closes_the_span_with_error_status():
    handler, sink = make_handler()
    run_id = uuid4()
    handler.on_chat_model_start({"name": "ChatAnthropic"}, [[HumanMessage(content="x")]], run_id=run_id)
    handler.on_llm_error(RuntimeError("overloaded"), run_id=run_id)
    span = next(s for s in sink.spans if s.kind is SpanKind.LLM)
    assert span.status is SpanStatus.ERROR
    assert "overloaded" in (span.error or "")


def test_tool_start_and_end_produce_a_tool_span():
    handler, sink = make_handler()
    run_id = uuid4()
    handler.on_tool_start({"name": "tavily_search"}, "rate limiting", run_id=run_id)
    handler.on_tool_end("5 results", run_id=run_id)
    span = next(s for s in sink.spans if s.kind is SpanKind.TOOL)
    assert span.name == "tavily_search"
    assert span.status is SpanStatus.OK


def test_unknown_run_id_on_end_is_ignored_not_raised():
    handler, _ = make_handler()
    handler.on_llm_end(
        LLMResult(generations=[[]], llm_output={}), run_id=uuid4()
    )  # must not raise


def test_prompts_are_captured_so_the_trace_is_debuggable():
    handler, sink = make_handler()
    run_id = uuid4()
    handler.on_chat_model_start(
        {"name": "ChatAnthropic"}, [[HumanMessage(content="the prompt")]], run_id=run_id
    )
    handler.on_llm_end(LLMResult(generations=[[]], llm_output={}), run_id=run_id)
    span = next(s for s in sink.spans if s.kind is SpanKind.LLM)
    assert "the prompt" in span.attributes["messages"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_callbacks.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.callbacks'`

- [ ] **Step 3: Write the implementation**

`app/callbacks.py`:

```python
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from app.config import cost_usd
from app.trace import Span, SpanKind, SpanStatus, Tracer


def _usage_from(llm_output: dict | None) -> dict[str, int]:
    """Token usage lives under different keys depending on SDK version.
    Normalize, and default to zeros rather than raising."""
    raw = (llm_output or {}).get("usage") or (llm_output or {}).get("token_usage") or {}
    return {
        "input_tokens": int(raw.get("input_tokens", raw.get("prompt_tokens", 0)) or 0),
        "output_tokens": int(raw.get("output_tokens", raw.get("completion_tokens", 0)) or 0),
        "cache_read_tokens": int(raw.get("cache_read_input_tokens", 0) or 0),
        "cache_write_tokens": int(raw.get("cache_creation_input_tokens", 0) or 0),
    }


class TraceCallbackHandler(BaseCallbackHandler):
    """Writes LLM and tool spans into our own tracer.

    This is the mechanism a hosted tracer would use; we keep the data local.
    """

    def __init__(self, tracer: Tracer, model: str) -> None:
        self.tracer = tracer
        self.model = model
        self._open: dict[UUID, Span] = {}

    def _open_span(self, kind: SpanKind, name: str, run_id: UUID, **attributes: Any) -> None:
        span = Span(
            session_id=self.tracer.session_id,
            span_id=uuid4().hex,
            parent_span_id=self.tracer.current_span_id,
            seq=self.tracer.next_seq(),
            ts_start=datetime.now(UTC),
            kind=kind,
            name=name,
            attributes=dict(attributes),
        )
        self._open[run_id] = span

    def _close_span(self, run_id: UUID, status: SpanStatus, error: str | None = None, **attributes: Any) -> None:
        span = self._open.pop(run_id, None)
        if span is None:
            return
        span.attributes.update(attributes)
        span.status = status
        span.error = error
        span.ts_end = datetime.now(UTC)
        self.tracer.sink.write(span)

    # --- LLM ---

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, **kwargs: Any) -> None:
        flattened = "\n\n".join(
            str(getattr(message, "content", message))
            for batch in messages
            for message in batch
        )
        self._open_span(
            SpanKind.LLM,
            serialized.get("name", "chat_model"),
            run_id,
            model=self.model,
            messages=flattened,
        )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        usage = _usage_from(response.llm_output)
        completion = ""
        if response.generations and response.generations[0]:
            completion = str(getattr(response.generations[0][0], "text", ""))
        self._close_span(
            run_id,
            SpanStatus.OK,
            completion=completion,
            cost_usd=cost_usd(self.model, **usage),
            **usage,
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._close_span(run_id, SpanStatus.ERROR, error=f"{type(error).__name__}: {error}")

    # --- Tools ---

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID, **kwargs: Any) -> None:
        self._open_span(
            SpanKind.TOOL, serialized.get("name", "tool"), run_id, input=input_str[:500]
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._close_span(run_id, SpanStatus.OK, output_preview=str(output)[:500])

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._close_span(run_id, SpanStatus.ERROR, error=f"{type(error).__name__}: {error}")

    # --- Retries ---

    def on_retry(self, retry_state: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.tracer.event(
            "llm_retry", attempt=getattr(retry_state, "attempt_number", None)
        )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_callbacks.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add app/callbacks.py tests/test_callbacks.py
git commit -m "feat: LangChain callback handler writing LLM and tool spans"
```

---

## Task 5: Document renderer

**Files:**
- Create: `app/render.py`
- Test: `tests/test_render.py`, `tests/golden/full_session.md`, `tests/golden/mid_session.md`

**Interfaces:**
- Consumes: `app.state` models and `DesignState`.
- Produces: `render_document(state: DesignState) -> str`. Reads `state["summary"]` and `state["build_steps"]` when set; emits placeholders otherwise. Pure — no I/O, no LLM.

- [ ] **Step 1: Write the failing test**

`tests/test_render.py`:

```python
from pathlib import Path

from app.render import render_document
from app.state import (
    Citation,
    DecisionRecord,
    Option,
    Topic,
    TopicSource,
    TopicStatus,
    new_state,
)

GOLDEN = Path(__file__).parent / "golden"


def sample_state():
    state = new_state("s1", "Build a URL shortener", "docs/designs/x.md")
    state["topics"] = [
        Topic(id="data-model", title="Data model and storage", why_it_matters="hard to reverse",
              status=TopicStatus.RESOLVED, priority=30, source=TopicSource.SPINE),
        Topic(id="failure-modes", title="Failure modes", why_it_matters="what breaks first",
              status=TopicStatus.RESOLVED, priority=40, source=TopicSource.SPINE),
        Topic(id="rollout", title="Rollout and migration", why_it_matters="how it ships",
              status=TopicStatus.DEFERRED, priority=60, source=TopicSource.SPINE,
              deferral_reason="user ended the session early"),
    ]
    state["decisions"] = [
        DecisionRecord(
            topic_id="data-model",
            topic_title="Data model and storage",
            decision="Postgres with a unique index on the short code",
            rationale="The team already runs Postgres and needs transactional writes.",
            alternatives_considered=[
                Option(name="Redis", pros=["fast reads"], cons=["durability config is subtle"],
                       when_to_pick="read-dominated with tolerable loss",
                       sources=[Citation(kind="kb", ref="cache-vs-store", title="Cache vs store of record")]),
            ],
            agent_recommended="Postgres with a unique index on the short code",
            user_chose="Postgres with a unique index on the short code",
            citations=[Citation(kind="web", ref="https://example.com/pg", title="Postgres docs")],
        ),
        DecisionRecord(
            topic_id="failure-modes",
            topic_title="Failure modes",
            decision="SQLite instead, single writer",
            rationale="Keeping the deployment to one box for now.",
            alternatives_considered=[],
            agent_recommended="Postgres",
            user_chose="SQLite instead, single writer",
            risk_accepted="SQLite serializes writes; with 8 workers this becomes writer lock contention before 200 writes/sec.",
        ),
    ]
    return state


def test_full_session_matches_golden_file():
    state = sample_state()
    state["finalized"] = True
    state["summary"] = "A URL shortener backed by Postgres."
    state["build_steps"] = ["Create the schema", "Add the redirect handler"]
    assert render_document(state) == (GOLDEN / "full_session.md").read_text()


def test_mid_session_matches_golden_file():
    state = sample_state()
    assert render_document(state) == (GOLDEN / "mid_session.md").read_text()


def test_accepted_risks_section_is_omitted_when_no_decision_diverged():
    state = sample_state()
    state["decisions"] = [state["decisions"][0]]
    assert "Accepted Risks" not in render_document(state)


def test_accepted_risks_section_appears_on_divergence():
    document = render_document(sample_state())
    assert "## Accepted Risks" in document
    assert "writer lock contention" in document


def test_open_questions_lists_deferred_topics_with_reason():
    document = render_document(sample_state())
    assert "Rollout and migration" in document
    assert "user ended the session early" in document


def test_build_steps_are_a_placeholder_until_finalized():
    document = render_document(sample_state())
    assert "_Generated when the session is finalized._" in document


def test_render_is_deterministic():
    state = sample_state()
    assert render_document(state) == render_document(state)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_render.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.render'`

- [ ] **Step 3: Write the implementation**

`app/render.py`:

```python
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
            f"Accepted because: {record.rationale}"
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
```

- [ ] **Step 4: Generate the golden files and eyeball them**

```bash
mkdir -p tests/golden
python - <<'PY'
from pathlib import Path
import sys; sys.path.insert(0, ".")
from tests.test_render import sample_state
from app.render import render_document

state = sample_state()
Path("tests/golden/mid_session.md").write_text(render_document(state))

state["finalized"] = True
state["summary"] = "A URL shortener backed by Postgres."
state["build_steps"] = ["Create the schema", "Add the redirect handler"]
Path("tests/golden/full_session.md").write_text(render_document(state))
PY
cat tests/golden/full_session.md
```

Read both files. They are the product — if a section reads wrong, fix `render.py` and regenerate before moving on.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `pytest tests/test_render.py -v`
Expected: PASS (7 tests)

- [ ] **Step 6: Commit**

```bash
git add app/render.py tests/test_render.py tests/golden/
git commit -m "feat: deterministic markdown renderer with golden-file tests"
```

---

## Task 6: Knowledge base loader and cards

**Files:**
- Create: `app/kb/__init__.py`, `app/kb/loader.py`, `app/kb/cards/*.md` (6 cards)
- Test: `tests/test_kb.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `KBCard(id, triggers: list[str], spawns_topics: list[str], title: str, body: str, path: Path)`
  - `load_cards(directory: Path) -> list[KBCard]`
  - `match_cards(cards: list[KBCard], text: str, limit: int = 5) -> list[KBCard]` — case-insensitive substring scoring on `triggers`, ties broken by card id for determinism.

- [ ] **Step 1: Write the failing test**

`tests/test_kb.py`:

```python
from pathlib import Path

import pytest

from app.kb.loader import KBCard, load_cards, match_cards

CARDS_DIR = Path(__file__).parent.parent / "app" / "kb" / "cards"


def write_card(directory: Path, card_id: str, triggers: list[str], spawns: list[str] = []) -> None:
    (directory / f"{card_id}.md").write_text(
        "---\n"
        f"id: {card_id}\n"
        f"triggers: [{', '.join(triggers)}]\n"
        f"spawns_topics: [{', '.join(spawns)}]\n"
        "---\n"
        f"# {card_id.replace('-', ' ').title()}\n\nBody text.\n"
    )


def test_load_cards_parses_front_matter(tmp_path):
    write_card(tmp_path, "sync-vs-async", ["background job", "webhook"], ["retry-semantics"])
    card = load_cards(tmp_path)[0]
    assert card.id == "sync-vs-async"
    assert card.triggers == ["background job", "webhook"]
    assert card.spawns_topics == ["retry-semantics"]
    assert card.title == "Sync Vs Async"
    assert "Body text." in card.body


def test_load_cards_skips_a_malformed_card_without_raising(tmp_path):
    write_card(tmp_path, "good", ["queue"])
    (tmp_path / "broken.md").write_text("no front matter here")
    assert [c.id for c in load_cards(tmp_path)] == ["good"]


def test_load_cards_on_a_missing_directory_returns_empty(tmp_path):
    assert load_cards(tmp_path / "nope") == []


def test_match_cards_scores_by_trigger_hits(tmp_path):
    write_card(tmp_path, "async", ["background job", "worker"])
    write_card(tmp_path, "cache", ["cache", "invalidation"])
    cards = load_cards(tmp_path)
    matched = match_cards(cards, "We need a background job run by a worker pool")
    assert [c.id for c in matched] == ["async"]


def test_match_cards_is_case_insensitive(tmp_path):
    write_card(tmp_path, "async", ["Background Job"])
    assert match_cards(load_cards(tmp_path), "a BACKGROUND JOB") != []


def test_match_cards_respects_the_limit_and_orders_by_score(tmp_path):
    write_card(tmp_path, "two-hits", ["queue", "worker"])
    write_card(tmp_path, "one-hit", ["queue"])
    cards = load_cards(tmp_path)
    matched = match_cards(cards, "queue and worker", limit=1)
    assert [c.id for c in matched] == ["two-hits"]


def test_match_cards_is_deterministic_on_ties(tmp_path):
    write_card(tmp_path, "b-card", ["queue"])
    write_card(tmp_path, "a-card", ["queue"])
    cards = load_cards(tmp_path)
    assert [c.id for c in match_cards(cards, "queue")] == ["a-card", "b-card"]


def test_shipped_cards_load_and_have_unique_ids():
    cards = load_cards(CARDS_DIR)
    assert len(cards) >= 6
    ids = [c.id for c in cards]
    assert len(ids) == len(set(ids))
    for card in cards:
        assert card.triggers, f"{card.id} has no triggers and can never fire"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_kb.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.kb'`

- [ ] **Step 3: Write the loader**

`app/kb/__init__.py`: empty file.

`app/kb/loader.py`:

```python
from pathlib import Path

import frontmatter
from pydantic import BaseModel, Field


class KBCard(BaseModel):
    id: str
    triggers: list[str] = Field(default_factory=list)
    spawns_topics: list[str] = Field(default_factory=list)
    title: str
    body: str
    path: Path


def _title_from(body: str, card_id: str) -> str:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return card_id.replace("-", " ").title()


def load_cards(directory: Path) -> list[KBCard]:
    """Load every card in `directory`. A malformed card is skipped, never
    fatal — a bad card must not take down a session."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    cards: list[KBCard] = []
    for path in sorted(directory.glob("*.md")):
        try:
            post = frontmatter.load(path)
            card_id = post.get("id")
            if not card_id:
                continue
            body = post.content
            cards.append(
                KBCard(
                    id=str(card_id),
                    triggers=[str(t) for t in (post.get("triggers") or [])],
                    spawns_topics=[str(t) for t in (post.get("spawns_topics") or [])],
                    title=_title_from(body, str(card_id)),
                    body=body,
                    path=path,
                )
            )
        except Exception:
            continue
    return cards


def match_cards(cards: list[KBCard], text: str, limit: int = 5) -> list[KBCard]:
    """Keyword match on triggers. Deliberately not embeddings: twenty cards
    do not justify a vector store."""
    haystack = text.lower()
    scored = [
        (sum(1 for trigger in card.triggers if trigger.lower() in haystack), card)
        for card in cards
    ]
    hits = [(score, card) for score, card in scored if score > 0]
    hits.sort(key=lambda pair: (-pair[0], pair[1].id))
    return [card for _, card in hits[:limit]]
```

- [ ] **Step 4: Write the six starter cards**

Create each file under `app/kb/cards/`. Same shape throughout — front matter, an axes line, both "pick when" cases, and the consequences section that gives the advisor something specific to say.

`sync-vs-async-processing.md`:

```markdown
---
id: sync-vs-async-processing
triggers: [background job, webhook, long-running, batch, worker, queue]
spawns_topics: [retry-semantics, dead-letter-handling, idempotency]
---
# Synchronous vs asynchronous processing

## Axes
Latency budget, failure isolation, operational surface.

## Pick synchronous when
The caller needs the result to proceed, the work finishes well inside the
request timeout, and a failure is best surfaced directly to the caller.

## Pick asynchronous when
The work can outlive the request, the caller only needs an acknowledgement,
or the work must survive the caller going away.

## Consequences people miss
Async turns one failure mode into four: the job never starts, starts twice,
starts but never finishes, or finishes after its result stopped mattering.
Each needs an answer before the first job runs. Async also means every
consumer must be idempotent, because at-least-once delivery is the norm.
```

`cache-vs-store-of-record.md`:

```markdown
---
id: cache-vs-store-of-record
triggers: [cache, redis, memcached, read heavy, hot path, invalidation]
spawns_topics: [cache-invalidation, cold-start-behavior]
---
# Cache versus store of record

## Axes
Durability, staleness tolerance, failure behavior when the cache is empty.

## Pick a cache when
The data can be recomputed or refetched, and serving a slightly stale value
is better than serving slowly.

## Pick a store of record when
Losing the value loses information, or the value is the answer rather than a
copy of the answer.

## Consequences people miss
A cache that the system cannot run without is a database with no backups.
Ask what happens on a cold start with a full traffic load: if the origin
cannot survive that, the cache is load-bearing and needs the durability
guarantees of a store.
```

`sql-vs-document-store.md`:

```markdown
---
id: sql-vs-document-store
triggers: [database, postgres, mysql, mongodb, schema, relational, document]
spawns_topics: [migration-strategy, connection-pooling, indexing-strategy]
---
# Relational versus document storage

## Axes
Query shape, schema volatility, transactional scope.

## Pick relational when
Queries cross entities, invariants span rows, or the data will be reported on
by people who did not write the application.

## Pick a document store when
The access pattern is fetch-by-key of a self-contained aggregate and the
shape genuinely varies between records.

## Consequences people miss
Schema-less does not mean schema-free — it means the schema moves into every
reader, undocumented and unenforced. The question is not whether there is a
schema but whether it is checked in one place or many.
```

`single-node-vs-distributed.md`:

```markdown
---
id: single-node-vs-distributed
triggers: [sqlite, single box, scale out, horizontal, replica, cluster]
spawns_topics: [failover-behavior, data-migration-path]
---
# Single node versus distributed

## Axes
Peak throughput, tolerable downtime, operational headcount.

## Pick a single node when
Peak load fits comfortably on one machine with room to spare, and minutes of
downtime during a restart are acceptable.

## Pick distributed when
The load will not fit on one machine, or the availability target is stricter
than a single machine can meet.

## Consequences people miss
Single-writer stores serialize writes: SQLite with a pool of concurrent
workers hits writer lock contention long before it hits a CPU or disk limit.
Compute the write rate per worker before assuming one box is enough. Going
distributed later is a data migration, not a config change — decide where the
partition key would come from now, even if partitioning is deferred.
```

`polling-vs-push.md`:

```markdown
---
id: polling-vs-push
triggers: [webhook, poll, notification, real time, subscribe, websocket]
spawns_topics: [delivery-guarantees, backpressure]
---
# Polling versus push

## Axes
Freshness requirement, load predictability, who owns the failure.

## Pick polling when
Consumers are numerous or untrusted, load must stay predictable, and seconds
or minutes of staleness are fine.

## Pick push when
Freshness is the product, or the polling rate needed to achieve it would cost
more than maintaining a delivery path.

## Consequences people miss
Push moves retry responsibility to the producer: a consumer that is down now
owns a queue on your side, with the growth and expiry policy that implies.
Polling degrades gracefully under partial failure; push degrades into a
backlog nobody is watching.
```

`build-vs-buy-infrastructure.md`:

```markdown
---
id: build-vs-buy-infrastructure
triggers: [managed service, self host, vendor, saas, cost, third party]
spawns_topics: [vendor-lock-in, cost-at-scale, data-residency]
---
# Building versus buying infrastructure

## Axes
Team capacity, cost curve, exit cost.

## Pick managed when
The component is not the product, the team is small, and the failure modes
are well understood by the vendor and poorly understood by the team.

## Pick self-hosted when
Cost at the expected scale dominates, the requirements are unusual enough
that no managed option fits, or the data cannot leave the environment.

## Consequences people miss
Managed pricing curves rarely match load curves. Compute the bill at ten
times current volume before committing, and note what a migration away would
cost — the exit price is part of the purchase price.
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `pytest tests/test_kb.py -v`
Expected: PASS (8 tests)

- [ ] **Step 6: Commit**

```bash
git add app/kb/ tests/test_kb.py
git commit -m "feat: knowledge base loader with six curated tradeoff cards"
```

---

## Task 7: Tavily search tool with degradation

**Files:**
- Create: `app/tools/__init__.py`, `app/tools/tavily.py`
- Test: `tests/test_tavily.py`

**Interfaces:**
- Consumes: `app.config.Settings`.
- Produces:
  - `SearchResult(title, url, content)`
  - `SearchOutcome(results: list[SearchResult], degraded: bool, error: str | None)`
  - `TavilySearch(api_key: str | None, client: Any | None = None)` with `search(query: str, max_results: int = 5) -> SearchOutcome`. Never raises: a missing key or a failing client yields `SearchOutcome(results=[], degraded=True, error=...)`.

- [ ] **Step 1: Write the failing test**

`tests/test_tavily.py`:

```python
from app.tools.tavily import SearchOutcome, TavilySearch


class FakeClient:
    def __init__(self, payload=None, raises=None):
        self.payload = payload or {"results": []}
        self.raises = raises
        self.calls = []

    def search(self, query, max_results, **kwargs):
        self.calls.append((query, max_results))
        if self.raises:
            raise self.raises
        return self.payload


def test_search_maps_results():
    client = FakeClient({"results": [
        {"title": "Rate limiting", "url": "https://example.com/a", "content": "token bucket"},
    ]})
    outcome = TavilySearch(api_key="k", client=client).search("rate limiting")
    assert outcome.degraded is False
    assert outcome.results[0].url == "https://example.com/a"


def test_search_caps_results_at_max_results():
    client = FakeClient({"results": [
        {"title": f"t{i}", "url": f"https://e/{i}", "content": "c"} for i in range(10)
    ]})
    outcome = TavilySearch(api_key="k", client=client).search("q", max_results=3)
    assert len(outcome.results) == 3
    assert client.calls == [("q", 3)]


def test_missing_api_key_degrades_rather_than_raising():
    outcome = TavilySearch(api_key=None).search("q")
    assert outcome == SearchOutcome(results=[], degraded=True, error="no TAVILY_API_KEY configured")


def test_client_exception_degrades_rather_than_raising():
    client = FakeClient(raises=RuntimeError("rate limited"))
    outcome = TavilySearch(api_key="k", client=client).search("q")
    assert outcome.degraded is True
    assert "rate limited" in (outcome.error or "")
    assert outcome.results == []


def test_malformed_result_entries_are_skipped_not_fatal():
    client = FakeClient({"results": [{"no": "url"}, {"title": "ok", "url": "https://e", "content": "c"}]})
    outcome = TavilySearch(api_key="k", client=client).search("q")
    assert [r.url for r in outcome.results] == ["https://e"]
    assert outcome.degraded is False
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_tavily.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.tools'`

- [ ] **Step 3: Write the implementation**

`app/tools/__init__.py`: empty file.

`app/tools/tavily.py`:

```python
from typing import Any

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    title: str
    url: str
    content: str


class SearchOutcome(BaseModel):
    results: list[SearchResult] = Field(default_factory=list)
    degraded: bool = False
    error: str | None = None


class TavilySearch:
    """Web search with graceful degradation.

    Search is evidence, not infrastructure: a search failure must downgrade
    the advice, never end the session.
    """

    def __init__(self, api_key: str | None, client: Any | None = None) -> None:
        self.api_key = api_key
        self._client = client

    def _get_client(self) -> Any | None:
        """May raise: the import and the constructor are both fallible.
        `search` owns the guard so every failure becomes a degraded outcome."""
        if self._client is not None:
            return self._client
        if not self.api_key:
            return None
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=self.api_key)
        return self._client

    def search(self, query: str, max_results: int = 5) -> SearchOutcome:
        try:
            client = self._get_client()
        except Exception as exc:
            # ImportError from the lazy import, or a constructor failure.
            return SearchOutcome(degraded=True, error=f"{type(exc).__name__}: {exc}")
        if client is None:
            return SearchOutcome(degraded=True, error="no TAVILY_API_KEY configured")
        try:
            payload = client.search(query, max_results=max_results)
        except Exception as exc:
            return SearchOutcome(degraded=True, error=f"{type(exc).__name__}: {exc}")

        results: list[SearchResult] = []
        for entry in (payload or {}).get("results", [])[:max_results]:
            try:
                results.append(
                    SearchResult(
                        title=str(entry["title"]),
                        url=str(entry["url"]),
                        content=str(entry.get("content", "")),
                    )
                )
            except (KeyError, TypeError):
                continue
        return SearchOutcome(results=results)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_tavily.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add app/tools/ tests/test_tavily.py
git commit -m "feat: Tavily search wrapper that degrades instead of failing"
```

---

## Task 8: Graph wiring with stub nodes and routing tests

**Files:**
- Create: `app/nodes/__init__.py`, `app/graph.py`
- Test: `tests/test_graph_routing.py`

**Interfaces:**
- Consumes: `app.state` (`DesignState`, `TopicStatus`, `open_topics`, `is_complete`).
- Produces:
  - `NODE_NAMES: tuple[str, ...]` — the canonical node list, in graph order.
  - `route_after_selector(state) -> Literal["researcher", "finalize"]`
  - `route_after_decision(state) -> Literal["challenger", "recorder"]`
  - `build_graph(nodes: dict[str, Callable], checkpointer=None)` — wires a `StateGraph` from a name → callable mapping so tests can inject stubs and production can inject real nodes.

**Graph shape** (this is the wiring every later task plugs into):

```
START → agenda_builder → agenda_review → topic_selector
topic_selector → (unresolved==0) → finalize → END
topic_selector → researcher → advisor → decision_gate
decision_gate → (chose != recommended and not challenge_issued) → challenger → challenge_gate → recorder
decision_gate → (otherwise) → recorder
recorder → doc_writer → topic_selector
```

- [ ] **Step 1: Write the failing test**

`tests/test_graph_routing.py`:

```python
from app.graph import NODE_NAMES, build_graph, route_after_decision, route_after_selector
from app.state import Topic, TopicStatus, new_state


def base_state():
    state = new_state("s1", "Build X", "docs/designs/x.md")
    state["topics"] = [Topic(id="a", title="A", why_it_matters="w")]
    return state


def test_route_after_selector_goes_to_researcher_while_topics_are_open():
    assert route_after_selector(base_state()) == "researcher"


def test_route_after_selector_finalizes_when_nothing_is_open():
    state = base_state()
    state["topics"][0].status = TopicStatus.RESOLVED
    assert route_after_selector(state) == "finalize"


def test_route_after_selector_finalizes_when_the_user_ended_early():
    state = base_state()
    state["finalized"] = True
    assert route_after_selector(state) == "finalize"


def test_route_after_decision_challenges_on_divergence():
    state = base_state()
    state["current_recommendation"] = "Postgres"
    state["transcript"] = []
    state["current_options"] = []
    state["challenge_issued"] = False
    state["user_choice"] = "SQLite"
    assert route_after_decision(state) == "challenger"


def test_route_after_decision_skips_the_challenger_on_agreement():
    state = base_state()
    state["current_recommendation"] = "Postgres"
    state["user_choice"] = "Postgres"
    state["challenge_issued"] = False
    assert route_after_decision(state) == "recorder"


def test_route_after_decision_challenges_at_most_once_per_topic():
    state = base_state()
    state["current_recommendation"] = "Postgres"
    state["user_choice"] = "SQLite"
    state["challenge_issued"] = True
    assert route_after_decision(state) == "recorder"


def test_agreement_path_visits_every_node_except_the_challenger():
    visited: list[str] = []

    def stub(name, updates=None):
        def node(state, config):
            visited.append(name)
            return dict(updates or {})

        return node

    nodes = {
        "agenda_builder": stub("agenda_builder", {"topics": [Topic(id="a", title="A", why_it_matters="w")]}),
        "agenda_review": stub("agenda_review"),
        "topic_selector": stub("topic_selector", {"current_topic_id": "a"}),
        "researcher": stub("researcher"),
        "advisor": stub("advisor", {"current_recommendation": "Postgres"}),
        "decision_gate": stub("decision_gate", {"user_choice": "Postgres"}),
        "challenger": stub("challenger"),
        "challenge_gate": stub("challenge_gate"),
        "recorder": stub(
            "recorder",
            {"topics": [Topic(id="a", title="A", why_it_matters="w", status=TopicStatus.RESOLVED)]},
        ),
        "doc_writer": stub("doc_writer"),
        "finalize": stub("finalize", {"finalized": True}),
    }
    graph = build_graph(nodes)
    graph.invoke(new_state("s1", "Build X", "docs/designs/x.md"), {"configurable": {"thread_id": "t1"}})

    assert "challenger" not in visited
    assert visited[:3] == ["agenda_builder", "agenda_review", "topic_selector"]
    assert "recorder" in visited and "doc_writer" in visited and "finalize" in visited


def test_divergence_path_visits_the_challenger_once():
    visited: list[str] = []

    def stub(name, updates=None):
        def node(state, config):
            visited.append(name)
            return dict(updates or {})

        return node

    nodes = {
        "agenda_builder": stub("agenda_builder", {"topics": [Topic(id="a", title="A", why_it_matters="w")]}),
        "agenda_review": stub("agenda_review"),
        "topic_selector": stub("topic_selector", {"current_topic_id": "a"}),
        "researcher": stub("researcher"),
        "advisor": stub("advisor", {"current_recommendation": "Postgres"}),
        "decision_gate": stub("decision_gate", {"user_choice": "SQLite"}),
        "challenger": stub("challenger", {"challenge_issued": True}),
        "challenge_gate": stub("challenge_gate"),
        "recorder": stub(
            "recorder",
            {"topics": [Topic(id="a", title="A", why_it_matters="w", status=TopicStatus.RESOLVED)]},
        ),
        "doc_writer": stub("doc_writer"),
        "finalize": stub("finalize", {"finalized": True}),
    }
    graph = build_graph(nodes)
    graph.invoke(new_state("s1", "Build X", "docs/designs/x.md"), {"configurable": {"thread_id": "t1"}})

    assert visited.count("challenger") == 1
    assert "challenge_gate" in visited


def test_node_names_are_the_full_set_the_builder_expects():
    assert set(NODE_NAMES) == {
        "agenda_builder", "agenda_review", "topic_selector", "researcher",
        "advisor", "decision_gate", "challenger", "challenge_gate",
        "recorder", "doc_writer", "finalize",
    }


def test_build_graph_rejects_a_missing_node_loudly():
    import pytest

    with pytest.raises(ValueError, match="missing node"):
        build_graph({"agenda_builder": lambda s, c: {}})
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_graph_routing.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.graph'`

- [ ] **Step 3: Write the implementation**

`app/nodes/__init__.py`: empty file.

`app/graph.py`:

```python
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
```

`DesignState` also needs a `user_choice` field so the router can read it. Add these three keys to the `DesignState` TypedDict in `app/state.py`, and to the dict `new_state()` returns:

```python
    user_choice: str | None
    user_rationale: str | None
    challenge_text: str | None
```

with `user_choice=None, user_rationale=None, challenge_text=None` in `new_state()`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_graph_routing.py tests/test_state.py -v`
Expected: PASS (10 routing tests, 9 state tests)

- [ ] **Step 5: Commit**

```bash
git add app/graph.py app/nodes/__init__.py app/state.py tests/test_graph_routing.py
git commit -m "feat: graph wiring with injectable nodes and deterministic routers"
```

---

## Task 9: LLM factory and structured-output helper

**Files:**
- Create: `app/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `app.config.Settings`, `app.trace` (`Tracer`, `SpanKind`), `app.callbacks.TraceCallbackHandler`.
- Produces:
  - `get_model(settings: Settings)` → a `ChatAnthropic` instance.
  - `call_structured(model, schema: type[BaseModel], messages: list, *, tracer, handler=None, attempts: int = 2, validate=None) -> BaseModel` — invokes `model.with_structured_output(schema)`, retrying on parse or validation failure and emitting a `RETRY` span per retry. Raises `StructuredOutputError` after the final attempt.
  - `StructuredOutputError(Exception)`

- [ ] **Step 1: Write the failing test**

`tests/test_llm.py`:

```python
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.llm import StructuredOutputError, call_structured, get_model
from app.trace import MemorySink, SpanKind, Tracer


class Answer(BaseModel):
    value: str


class FakeStructuredModel:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, messages, config=None):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeModel:
    def __init__(self, structured):
        self.structured = structured
        self.schema_seen = None

    def with_structured_output(self, schema):
        self.schema_seen = schema
        return self.structured


def test_get_model_never_sends_sampling_parameters(monkeypatch):
    captured = {}

    class FakeChatAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("app.llm.ChatAnthropic", FakeChatAnthropic)
    get_model(Settings(anthropic_api_key="k"))

    # claude-opus-5 rejects these with a 400.
    assert "temperature" not in captured
    assert "top_p" not in captured
    assert "top_k" not in captured
    assert captured["model"] == "claude-opus-5"
    assert captured["max_tokens"] >= 16000


def test_get_model_passes_effort_not_a_thinking_budget(monkeypatch):
    captured = {}

    class FakeChatAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("app.llm.ChatAnthropic", FakeChatAnthropic)
    get_model(Settings(anthropic_api_key="k", effort="xhigh"))

    assert captured["model_kwargs"]["output_config"] == {"effort": "xhigh"}
    assert "budget_tokens" not in str(captured)


def test_call_structured_returns_the_parsed_model():
    tracer = Tracer("s", MemorySink())
    model = FakeModel(FakeStructuredModel([Answer(value="ok")]))
    result = call_structured(model, Answer, [], tracer=tracer)
    assert result.value == "ok"
    assert model.schema_seen is Answer


def test_call_structured_retries_once_on_parse_failure():
    sink = MemorySink()
    tracer = Tracer("s", sink)
    structured = FakeStructuredModel([ValueError("bad json"), Answer(value="ok")])
    result = call_structured(FakeModel(structured), Answer, [], tracer=tracer)
    assert result.value == "ok"
    assert structured.calls == 2
    assert any(s.kind is SpanKind.RETRY for s in sink.spans)


def test_call_structured_raises_after_the_final_attempt():
    tracer = Tracer("s", MemorySink())
    structured = FakeStructuredModel([ValueError("bad"), ValueError("still bad")])
    with pytest.raises(StructuredOutputError):
        call_structured(FakeModel(structured), Answer, [], tracer=tracer, attempts=2)


def test_call_structured_retries_when_the_validator_rejects_the_result():
    tracer = Tracer("s", MemorySink())
    structured = FakeStructuredModel([Answer(value="bad"), Answer(value="good")])

    def validate(answer: Answer) -> str | None:
        return None if answer.value == "good" else "value must be 'good'"

    result = call_structured(FakeModel(structured), Answer, [], tracer=tracer, validate=validate)
    assert result.value == "good"
    assert structured.calls == 2


def test_validator_failure_message_is_fed_back_into_the_retry_messages():
    tracer = Tracer("s", MemorySink())
    seen: list[list] = []

    class RecordingStructured(FakeStructuredModel):
        def invoke(self, messages, config=None):
            seen.append(list(messages))
            return super().invoke(messages, config)

    structured = RecordingStructured([Answer(value="bad"), Answer(value="good")])
    call_structured(
        FakeModel(structured),
        Answer,
        [("human", "go")],
        tracer=tracer,
        validate=lambda a: None if a.value == "good" else "value must be 'good'",
    )
    assert "value must be 'good'" in str(seen[1])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_llm.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.llm'`

- [ ] **Step 3: Write the implementation**

`app/llm.py`:

```python
from collections.abc import Callable
from typing import Any, TypeVar

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from app.config import Settings
from app.trace import SpanKind, Tracer

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    """Raised when the model could not produce a valid structured result
    within the allowed attempts."""


def get_model(settings: Settings) -> Any:
    """Build the chat model.

    Deliberately does NOT set temperature / top_p / top_k: claude-opus-5
    rejects sampling parameters with a 400. Behaviour is steered by prompts
    and by output_config.effort.
    """
    return ChatAnthropic(
        model=settings.model,
        api_key=settings.anthropic_api_key,
        max_tokens=settings.max_tokens,
        model_kwargs={"output_config": {"effort": settings.effort}},
    )


def call_structured(
    model: Any,
    schema: type[T],
    messages: list,
    *,
    tracer: Tracer,
    handler: Any | None = None,
    attempts: int = 2,
    validate: Callable[[T], str | None] | None = None,
) -> T:
    """Invoke the model for a structured result, retrying on parse or
    validation failure.

    `validate` returns None when the result is acceptable, or a message
    describing the violation — which is fed back into the retry so the model
    is told what it got wrong rather than simply asked again.
    """
    structured = model.with_structured_output(schema)
    config = {"callbacks": [handler]} if handler else {}
    conversation = list(messages)
    last_error = "unknown"

    for attempt in range(1, attempts + 1):
        try:
            result = structured.invoke(conversation, config=config)
            if validate is not None:
                violation = validate(result)
                if violation:
                    last_error = violation
                    conversation = list(messages) + [
                        (
                            "human",
                            f"Your previous answer was rejected: {violation}. "
                            "Produce a corrected answer that satisfies it.",
                        )
                    ]
                    raise ValueError(violation)
            return result
        except Exception as exc:
            last_error = str(exc)
            if attempt >= attempts:
                break
            with tracer.span(
                SpanKind.RETRY,
                f"{schema.__name__}.retry",
                attempt=attempt,
                reason=last_error[:300],
            ):
                pass

    raise StructuredOutputError(
        f"{schema.__name__} failed after {attempts} attempts: {last_error}"
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_llm.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add app/llm.py tests/test_llm.py
git commit -m "feat: model factory without sampling params, structured-output retry helper"
```

---

## Task 10: agenda_builder and agenda_review nodes

**Files:**
- Create: `app/nodes/agenda.py`
- Test: `tests/test_node_agenda.py`

**Interfaces:**
- Consumes: `app.state` (`SPINE_TOPICS`, `Topic`, `TopicSource`, `MAX_TOPICS`), `app.kb.loader` (`load_cards`, `match_cards`), `app.llm.call_structured`, `app.trace.traced_node`.
- Produces:
  - `ProposedTopic(id, title, why_it_matters, priority)` and `ProposedAgenda(topics: list[ProposedTopic])` — the structured-output schemas.
  - `make_agenda_builder(model, settings, handler=None) -> Callable[[state, config], dict]`
  - `agenda_review(state, config) -> dict` — raises `interrupt()` with the proposed agenda, applies the user's edits.
  - `apply_agenda_edits(topics: list[Topic], response: str) -> list[Topic]` — pure; parses `drop <id>` / `add <id>: <title>` lines, ignores unparseable lines.

- [ ] **Step 1: Write the failing test**

`tests/test_node_agenda.py`:

```python
from app.kb.loader import KBCard
from app.nodes.agenda import (
    ProposedAgenda,
    ProposedTopic,
    apply_agenda_edits,
    make_agenda_builder,
)
from app.state import MAX_TOPICS, SPINE_TOPICS, Topic, TopicSource, new_state
from app.trace import MemorySink, Tracer


class FakeCallStructured:
    def __init__(self, agenda):
        self.agenda = agenda

    def __call__(self, model, schema, messages, **kwargs):
        return self.agenda


def build(monkeypatch, agenda, cards=()):
    monkeypatch.setattr("app.nodes.agenda.call_structured", FakeCallStructured(agenda))
    monkeypatch.setattr("app.nodes.agenda.load_cards", lambda _dir: list(cards))
    from app.config import Settings

    return make_agenda_builder(model=object(), settings=Settings(anthropic_api_key="k"))


def config():
    return {"configurable": {"tracer": Tracer("s", MemorySink())}}


def test_agenda_always_contains_the_full_spine(monkeypatch):
    node = build(monkeypatch, ProposedAgenda(topics=[]))
    result = node(new_state("s", "Build a URL shortener", "x.md"), config())
    spine_ids = {t.id for t in SPINE_TOPICS}
    assert spine_ids <= {t.id for t in result["topics"]}


def test_llm_proposed_topics_are_added_and_marked_llm_source(monkeypatch):
    agenda = ProposedAgenda(
        topics=[ProposedTopic(id="short-code-collisions", title="Short code collisions",
                              why_it_matters="determines the id scheme", priority=35)]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "Build a URL shortener", "x.md"), config())
    extra = next(t for t in result["topics"] if t.id == "short-code-collisions")
    assert extra.source is TopicSource.LLM


def test_kb_trigger_topics_are_added_with_kb_source(monkeypatch):
    card = KBCard(id="sync-vs-async", triggers=["background job"], spawns_topics=["retry-semantics"],
                  title="Sync vs async", body="", path="x")
    node = build(monkeypatch, ProposedAgenda(topics=[]), cards=[card])
    result = node(new_state("s", "We need a background job runner", "x.md"), config())
    triggered = next(t for t in result["topics"] if t.id == "retry-semantics")
    assert triggered.source is TopicSource.KB_TRIGGER


def test_duplicate_ids_across_sources_are_collapsed(monkeypatch):
    agenda = ProposedAgenda(
        topics=[ProposedTopic(id="failure-modes", title="Dupe", why_it_matters="dupe", priority=99)]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "obj", "x.md"), config())
    assert [t.id for t in result["topics"]].count("failure-modes") == 1


def test_agenda_is_capped_at_max_topics(monkeypatch):
    # Priorities start at 1: the model's contract is 1..100, and the cap is
    # what this test is about, not the bounds.
    agenda = ProposedAgenda(
        topics=[ProposedTopic(id=f"t{i}", title=f"T{i}", why_it_matters="w", priority=i)
                for i in range(1, 51)]
    )
    node = build(monkeypatch, agenda)
    result = node(new_state("s", "obj", "x.md"), config())
    assert len(result["topics"]) == MAX_TOPICS


def test_topics_come_out_sorted_by_priority(monkeypatch):
    node = build(monkeypatch, ProposedAgenda(topics=[]))
    result = node(new_state("s", "obj", "x.md"), config())
    priorities = [t.priority for t in result["topics"]]
    assert priorities == sorted(priorities)


def test_apply_agenda_edits_drops_a_topic():
    topics = [Topic(id="a", title="A", why_it_matters="w"), Topic(id="b", title="B", why_it_matters="w")]
    assert [t.id for t in apply_agenda_edits(topics, "drop b")] == ["a"]


def test_apply_agenda_edits_adds_a_topic():
    topics = [Topic(id="a", title="A", why_it_matters="w")]
    edited = apply_agenda_edits(topics, "add auth: Authentication model")
    assert edited[-1].id == "auth"
    assert edited[-1].title == "Authentication model"


def test_apply_agenda_edits_ignores_noise_and_blank_approval():
    topics = [Topic(id="a", title="A", why_it_matters="w")]
    assert apply_agenda_edits(topics, "looks good, go ahead") == topics
    assert apply_agenda_edits(topics, "") == topics


def test_apply_agenda_edits_handles_several_commands_in_one_reply():
    topics = [Topic(id="a", title="A", why_it_matters="w"), Topic(id="b", title="B", why_it_matters="w")]
    edited = apply_agenda_edits(topics, "drop a\nadd c: C topic")
    assert [t.id for t in edited] == ["b", "c"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_agenda.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.agenda'`

- [ ] **Step 3: Write the implementation**

`app/nodes/agenda.py`:

```python
from collections.abc import Callable
from typing import Any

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
    def agenda_builder(state: DesignState, config: Any) -> dict:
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
def agenda_review(state: DesignState, config: Any) -> dict:
    """Interrupt 1 of 3. The user edits or approves the agenda before any
    design work begins."""
    response = interrupt(
        {
            "awaiting": "agenda_approval",
            "agenda": [t.model_dump() for t in state["topics"]],
        }
    )
    return {"topics": apply_agenda_edits(state["topics"], str(response or ""))}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_agenda.py -v`
Expected: PASS (10 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/agenda.py tests/test_node_agenda.py
git commit -m "feat: agenda builder with spine, KB triggers, and user review interrupt"
```

---

## Task 11: topic_selector node with deterministic fallback

**Files:**
- Create: `app/nodes/selector.py`
- Test: `tests/test_node_selector.py`

**Interfaces:**
- Consumes: `app.state` (`open_topics`, `topic_by_id`), `app.llm.call_structured`, `app.trace`.
- Produces: `TopicChoice(topic_id: str, why_now: str)`; `make_topic_selector(model, handler=None) -> Callable`. Sets `current_topic_id`, and resets `challenge_issued`, `current_options`, `current_recommendation`, `current_consequence`, `user_choice`, `user_rationale`, `challenge_text` for the new topic.

- [ ] **Step 1: Write the failing test**

`tests/test_node_selector.py`:

```python
from app.nodes.selector import TopicChoice, make_topic_selector
from app.state import DecisionRecord, Topic, TopicStatus, new_state
from app.trace import MemorySink, SpanKind, Tracer


def state_with(topics):
    state = new_state("s", "obj", "x.md")
    state["topics"] = topics
    state["challenge_issued"] = True
    state["user_choice"] = "stale"
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def make(monkeypatch, outcome):
    def fake(model, schema, messages, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("app.nodes.selector.call_structured", fake)
    return make_topic_selector(model=object())


def test_selector_uses_the_model_choice_when_it_is_valid(monkeypatch):
    node = make(monkeypatch, TopicChoice(topic_id="b", why_now="depends on the datastore"))
    topics = [Topic(id="a", title="A", why_it_matters="w", priority=10),
              Topic(id="b", title="B", why_it_matters="w", priority=90)]
    assert node(state_with(topics), config())["current_topic_id"] == "b"


def test_selector_falls_back_to_priority_on_an_unknown_id(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, TopicChoice(topic_id="ghost", why_now="nope"))
    topics = [Topic(id="a", title="A", why_it_matters="w", priority=10),
              Topic(id="b", title="B", why_it_matters="w", priority=90)]
    assert node(state_with(topics), config(sink))["current_topic_id"] == "a"
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_selector_falls_back_when_the_model_picks_a_resolved_topic(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, TopicChoice(topic_id="done", why_now="already decided"))
    topics = [Topic(id="done", title="D", why_it_matters="w", priority=1, status=TopicStatus.RESOLVED),
              Topic(id="a", title="A", why_it_matters="w", priority=10)]
    assert node(state_with(topics), config(sink))["current_topic_id"] == "a"
    # All three fallback causes must stay measurable, not just the other two.
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_selector_falls_back_when_the_model_call_raises(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, RuntimeError("model down"))
    topics = [Topic(id="a", title="A", why_it_matters="w", priority=10)]
    assert node(state_with(topics), config(sink))["current_topic_id"] == "a"
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_selector_returns_none_when_nothing_is_open(monkeypatch):
    node = make(monkeypatch, TopicChoice(topic_id="a", why_now="x"))
    topics = [Topic(id="a", title="A", why_it_matters="w", status=TopicStatus.RESOLVED)]
    assert node(state_with(topics), config())["current_topic_id"] is None


def test_selector_clears_per_topic_state(monkeypatch):
    node = make(monkeypatch, TopicChoice(topic_id="a", why_now="x"))
    result = node(state_with([Topic(id="a", title="A", why_it_matters="w")]), config())
    assert result["challenge_issued"] is False
    assert result["user_choice"] is None
    assert result["current_options"] == []
    assert result["current_recommendation"] is None


def test_selector_opens_a_topic_span(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, TopicChoice(topic_id="a", why_now="x"))
    node(state_with([Topic(id="a", title="A", why_it_matters="w")]), config(sink))
    assert any(s.kind is SpanKind.TOPIC for s in sink.spans)


def test_selector_gives_the_model_the_decisions_so_far(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["messages"] = messages
        return TopicChoice(topic_id="a", why_now="x")

    monkeypatch.setattr("app.nodes.selector.call_structured", fake)
    node = make_topic_selector(model=object())
    state = state_with([Topic(id="a", title="A", why_it_matters="w")])
    state["decisions"] = [
        DecisionRecord(topic_id="d", topic_title="Datastore", decision="Postgres",
                       rationale="r", agent_recommended="Postgres", user_chose="Postgres")
    ]
    node(state, config())
    assert "Postgres" in str(seen["messages"])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_selector.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.selector'`

- [ ] **Step 3: Write the implementation**

`app/nodes/selector.py`:

```python
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from app.llm import call_structured
from app.state import DesignState, open_topics
from app.trace import SpanKind, get_tracer, traced_node

SELECTOR_PROMPT = """You are sequencing an architecture design session.

Objective: {objective}

Decisions already made:
{decisions}

Open topics, any of which could be raised next:
{topics}

Pick the ONE topic to raise next — the one whose answer most constrains the
remaining open topics given what has already been decided. Return its exact
id and a one-line reason."""


class TopicChoice(BaseModel):
    topic_id: str
    why_now: str


_RESET = {
    "challenge_issued": False,
    "current_options": [],
    "current_recommendation": None,
    "current_consequence": None,
    "user_choice": None,
    "user_rationale": None,
    "challenge_text": None,
}


def make_topic_selector(model: Any, handler: Any | None = None) -> Callable:
    """The one place an LLM makes a routing decision — with a deterministic
    priority-ordered fallback behind it."""

    @traced_node("topic_selector")
    def topic_selector(state: DesignState, config: Any) -> dict:
        tracer = get_tracer(config)
        candidates = open_topics(state["topics"])
        if not candidates:
            return {"current_topic_id": None, **_RESET}

        by_priority = sorted(candidates, key=lambda t: (t.priority, t.id))
        chosen_id = by_priority[0].id
        valid_ids = {t.id for t in candidates}

        prompt = SELECTOR_PROMPT.format(
            objective=state["objective"],
            decisions="\n".join(
                f"- {d.topic_title}: {d.decision}" for d in state["decisions"]
            )
            or "- (none yet)",
            topics="\n".join(f"- {t.id}: {t.title} — {t.why_it_matters}" for t in candidates),
        )
        try:
            choice = call_structured(
                model, TopicChoice, [("human", prompt)], tracer=tracer, handler=handler
            )
            if choice.topic_id in valid_ids:
                chosen_id = choice.topic_id
            else:
                tracer.event(
                    "fallback_taken",
                    node="topic_selector",
                    reason=f"model returned unknown or closed topic id {choice.topic_id!r}",
                )
        except Exception as exc:
            tracer.event("fallback_taken", node="topic_selector", reason=str(exc)[:200])

        with tracer.span(SpanKind.TOPIC, f"topic:{chosen_id}"):
            pass

        return {"current_topic_id": chosen_id, **_RESET}

    return topic_selector
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_selector.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/selector.py tests/test_node_selector.py
git commit -m "feat: LLM topic selector with deterministic priority fallback"
```

---

## Task 12: researcher node

**Files:**
- Create: `app/nodes/researcher.py`
- Test: `tests/test_node_researcher.py`

**Interfaces:**
- Consumes: `app.kb.loader` (`load_cards`, `match_cards`), `app.tools.tavily.TavilySearch`, `app.state` (`topic_by_id`, `Citation`), `app.trace`.
- Produces:
  - `Evidence(citations: list[Citation], bundle_text: str, degraded: bool, card_ids: list[str])`
  - `make_researcher(search: TavilySearch, settings, max_sources: int = 5) -> Callable`. Writes `current_evidence: Evidence` into state (add `current_evidence: Any | None` to `DesignState` and `None` in `new_state()`).

- [ ] **Step 1: Write the failing test**

`tests/test_node_researcher.py`:

```python
from app.config import Settings
from app.kb.loader import KBCard
from app.nodes.researcher import make_researcher
from app.state import Topic, new_state
from app.tools.tavily import SearchOutcome, SearchResult
from app.trace import MemorySink, SpanKind, Tracer


class FakeSearch:
    def __init__(self, outcome):
        self.outcome = outcome
        self.queries = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        return self.outcome


def state_with_topic():
    state = new_state("s", "Build a webhook receiver", "x.md")
    state["topics"] = [Topic(id="a", title="Delivery guarantees", why_it_matters="w")]
    state["current_topic_id"] = "a"
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def build(monkeypatch, outcome, cards=()):
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: list(cards))
    return make_researcher(FakeSearch(outcome), Settings(anthropic_api_key="k"))


def test_web_results_become_citations(monkeypatch):
    outcome = SearchOutcome(results=[SearchResult(title="T", url="https://e/1", content="body")])
    node = build(monkeypatch, outcome)
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert evidence.citations[0].kind == "web"
    assert evidence.citations[0].ref == "https://e/1"
    assert evidence.degraded is False


def test_kb_cards_become_citations_and_enter_the_bundle(monkeypatch):
    card = KBCard(id="polling-vs-push", triggers=["webhook"], spawns_topics=[],
                  title="Polling versus push", body="## Axes\nfreshness", path="x")
    node = build(monkeypatch, SearchOutcome(), cards=[card])
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert any(c.kind == "kb" and c.ref == "polling-vs-push" for c in evidence.citations)
    assert "freshness" in evidence.bundle_text
    assert evidence.card_ids == ["polling-vs-push"]


def test_search_query_combines_objective_and_topic(monkeypatch):
    search = FakeSearch(SearchOutcome())
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: [])
    node = make_researcher(search, Settings(anthropic_api_key="k"))
    node(state_with_topic(), config())
    assert "webhook receiver" in search.queries[0]
    assert "Delivery guarantees" in search.queries[0]


def test_degraded_search_still_produces_evidence(monkeypatch):
    node = build(monkeypatch, SearchOutcome(degraded=True, error="rate limited"))
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert evidence.degraded is True
    assert evidence.citations == []


def test_degradation_emits_a_trace_event(monkeypatch):
    sink = MemorySink()
    node = build(monkeypatch, SearchOutcome(degraded=True, error="rate limited"))
    node(state_with_topic(), config(sink))
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_evidence_is_capped_at_max_sources(monkeypatch):
    results = [SearchResult(title=f"t{i}", url=f"https://e/{i}", content="c") for i in range(20)]
    monkeypatch.setattr("app.nodes.researcher.load_cards", lambda _dir: [])
    node = make_researcher(FakeSearch(SearchOutcome(results=results)),
                           Settings(anthropic_api_key="k"), max_sources=3)
    evidence = node(state_with_topic(), config())["current_evidence"]
    assert len(evidence.citations) == 3


def test_researcher_runs_inside_a_node_span(monkeypatch):
    sink = MemorySink()
    node = build(monkeypatch, SearchOutcome())
    node(state_with_topic(), config(sink))
    assert any(s.kind is SpanKind.NODE and s.name == "researcher" for s in sink.spans)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_researcher.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.researcher'`

- [ ] **Step 3: Write the implementation**

`app/nodes/researcher.py`:

```python
from collections.abc import Callable
from typing import Any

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
    def researcher(state: DesignState, config: Any) -> dict:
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
```

Add `current_evidence: Any | None` to the `DesignState` TypedDict and `current_evidence=None` to `new_state()`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_researcher.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/researcher.py app/state.py tests/test_node_researcher.py
git commit -m "feat: researcher node combining KB cards and web search with degradation"
```

---

## Task 13: advisor node with cited-evidence validation

**Files:**
- Create: `app/nodes/advisor.py`
- Test: `tests/test_node_advisor.py`

**Interfaces:**
- Consumes: `app.llm.call_structured`, `app.state` (`Option`, `Citation`, `topic_by_id`), `app.nodes.researcher.Evidence`, `app.trace`.
- Produces:
  - `AdvisorOutput(options: list[Option], recommendation: str, consequence_user_may_have_missed: str)`
  - `validate_advice(output, allowed_refs: set[str]) -> str | None` — pure. Rejects: fewer than two options; a recommendation not matching an option name; any option with no `sources`; any source whose `ref` is not in `allowed_refs`; an empty consequence.
  - `make_advisor(model, handler=None) -> Callable`. On `StructuredOutputError`, degrades to presenting the last attempt's options with a warning rather than crashing — records `fallback_taken`.

- [ ] **Step 1: Write the failing test**

`tests/test_node_advisor.py`:

```python
import pytest

from app.llm import StructuredOutputError
from app.nodes.advisor import AdvisorOutput, make_advisor, validate_advice
from app.nodes.researcher import Evidence
from app.state import Citation, Option, Topic, new_state
from app.trace import MemorySink, Tracer

CITE = Citation(kind="kb", ref="sync-vs-async", title="Sync vs async")


def options(**overrides):
    base = [
        Option(name="Postgres", pros=["p"], cons=["c"], when_to_pick="w", sources=[CITE]),
        Option(name="SQLite", pros=["p"], cons=["c"], when_to_pick="w", sources=[CITE]),
    ]
    return overrides.get("options", base)


def advice(**overrides):
    return AdvisorOutput(
        options=overrides.get("options", options()),
        recommendation=overrides.get("recommendation", "Postgres"),
        consequence_user_may_have_missed=overrides.get(
            "consequence", "SQLite serializes writes across your 8 workers."
        ),
    )


ALLOWED = {"sync-vs-async"}


def test_valid_advice_passes():
    assert validate_advice(advice(), ALLOWED) is None


def test_fewer_than_two_options_is_rejected():
    single = [Option(name="Postgres", pros=[], cons=[], when_to_pick="w", sources=[CITE])]
    assert "at least two" in validate_advice(advice(options=single), ALLOWED)


def test_recommendation_must_name_one_of_the_options():
    assert "recommendation" in validate_advice(advice(recommendation="MySQL"), ALLOWED)


def test_uncited_option_is_rejected():
    bad = options()
    bad[1] = Option(name="SQLite", pros=[], cons=[], when_to_pick="w", sources=[])
    assert "cite" in validate_advice(advice(options=bad), ALLOWED)


def test_source_outside_the_evidence_bundle_is_rejected():
    bad = options()
    bad[0] = Option(name="Postgres", pros=[], cons=[], when_to_pick="w",
                    sources=[Citation(kind="web", ref="https://invented", title="Made up")])
    assert "not in the evidence bundle" in validate_advice(advice(options=bad), ALLOWED)


def test_empty_consequence_is_rejected():
    assert "consequence" in validate_advice(advice(consequence="  "), ALLOWED)


def base_state():
    state = new_state("s", "Build a job runner", "x.md")
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")]
    state["current_topic_id"] = "a"
    state["current_evidence"] = Evidence(citations=[CITE], bundle_text="card body", card_ids=["sync-vs-async"])
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def test_advisor_writes_options_and_recommendation(monkeypatch):
    monkeypatch.setattr("app.nodes.advisor.call_structured", lambda *a, **k: advice())
    result = make_advisor(model=object())(base_state(), config())
    assert result["current_recommendation"] == "Postgres"
    assert [o.name for o in result["current_options"]] == ["Postgres", "SQLite"]
    assert "8 workers" in result["current_consequence"]


def test_advisor_passes_the_validator_through_to_call_structured(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["validate"] = kwargs.get("validate")
        return advice()

    monkeypatch.setattr("app.nodes.advisor.call_structured", fake)
    make_advisor(model=object())(base_state(), config())
    # The validator must reject an uncited option, or generic advice gets through.
    bad = advice(options=[Option(name="X", pros=[], cons=[], when_to_pick="w"),
                          Option(name="Y", pros=[], cons=[], when_to_pick="w")])
    assert seen["validate"](bad) is not None


def test_advisor_degrades_when_structured_output_never_validates(monkeypatch):
    sink = MemorySink()

    def fake(*a, **k):
        raise StructuredOutputError("no valid citations after 2 attempts")

    monkeypatch.setattr("app.nodes.advisor.call_structured", fake)
    result = make_advisor(model=object())(base_state(), config(sink))
    assert result["current_options"] == []
    assert "could not produce" in (result["current_consequence"] or "")
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_advisor_gives_the_model_only_the_evidence_bundle(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["messages"] = str(messages)
        return advice()

    monkeypatch.setattr("app.nodes.advisor.call_structured", fake)
    make_advisor(model=object())(base_state(), config())
    assert "card body" in seen["messages"]
    assert "sync-vs-async" in seen["messages"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_advisor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.advisor'`

- [ ] **Step 3: Write the implementation**

`app/nodes/advisor.py`:

```python
from collections.abc import Callable
from typing import Any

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
    def advisor(state: DesignState, config: Any) -> dict:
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_advisor.py -v`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/advisor.py tests/test_node_advisor.py
git commit -m "feat: advisor node with structural cited-evidence validation"
```

---

## Task 14: decision_gate node

**Files:**
- Create: `app/nodes/gates.py`
- Test: `tests/test_node_gates.py`

**Interfaces:**
- Consumes: `app.state.DesignState`, `app.trace.traced_node`, `langgraph.types.interrupt`.
- Produces:
  - `parse_decision(response: Any) -> tuple[str, str]` — pure. Accepts a dict with `choice`/`rationale` keys, or a plain string of the form `<choice> because <rationale>`; returns `(choice, rationale)` with either possibly empty.
  - `decision_gate(state, config) -> dict` — interrupt 2 of 3. Re-interrupts with `awaiting="rationale"` while the rationale is under 10 characters. Handles the `/finish` and `/defer` commands.

- [ ] **Step 1: Write the failing test**

`tests/test_node_gates.py`:

```python
from app.nodes.gates import parse_decision


def test_parse_decision_from_a_dict():
    assert parse_decision({"choice": "Postgres", "rationale": "team knows it"}) == (
        "Postgres",
        "team knows it",
    )


def test_parse_decision_from_a_because_sentence():
    choice, rationale = parse_decision("SQLite because we deploy to one box")
    assert choice == "SQLite"
    assert rationale == "we deploy to one box"


def test_parse_decision_from_a_bare_choice_leaves_rationale_empty():
    assert parse_decision("Postgres") == ("Postgres", "")


def test_parse_decision_is_case_insensitive_on_because():
    assert parse_decision("SQLite BECAUSE one box")[1] == "one box"


def test_parse_decision_only_splits_on_the_first_because():
    _, rationale = parse_decision("A because b because c")
    assert rationale == "b because c"


def test_parse_decision_handles_none_and_empty():
    assert parse_decision(None) == ("", "")
    assert parse_decision("") == ("", "")


def test_parse_decision_strips_whitespace():
    assert parse_decision("  Postgres  because  it is there  ") == ("Postgres", "it is there")


def test_parse_decision_from_a_dict_missing_rationale():
    assert parse_decision({"choice": "Postgres"}) == ("Postgres", "")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_gates.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.gates'`

- [ ] **Step 3: Write the implementation**

`app/nodes/gates.py`:

```python
from typing import Any

from langgraph.types import interrupt

from app.state import DesignState, TopicStatus, topic_by_id
from app.trace import traced_node

MIN_RATIONALE_CHARS = 10
FINISH_COMMAND = "/finish"
DEFER_COMMAND = "/defer"


def parse_decision(response: Any) -> tuple[str, str]:
    """Normalize a user reply into (choice, rationale).

    Accepts a structured dict from an API caller, or the natural
    "<choice> because <rationale>" a CLI user types.
    """
    if isinstance(response, dict):
        return (
            str(response.get("choice", "")).strip(),
            str(response.get("rationale", "")).strip(),
        )
    text = str(response or "").strip()
    if not text:
        return "", ""
    lowered = text.lower()
    marker = " because "
    index = lowered.find(marker)
    if index == -1:
        return text, ""
    return text[:index].strip(), text[index + len(marker) :].strip()


def _command(choice: str) -> str | None:
    """Match a slash command on a whole-token boundary.

    `startswith` would read a legitimate choice like "/finished-migration" as
    `/finish` and silently end the session, discarding what the user actually
    chose.
    """
    stripped = (choice or "").strip()
    if not stripped:
        return None
    token = stripped.split(maxsplit=1)[0].lower()
    return token if token in (FINISH_COMMAND, DEFER_COMMAND) else None


def _payload(state: DesignState, awaiting: str, prompt: str) -> dict:
    topic = topic_by_id(state["topics"], state["current_topic_id"] or "")
    return {
        "awaiting": awaiting,
        "prompt": prompt,
        "topic": topic.model_dump() if topic else None,
        "options": [o.model_dump() for o in state["current_options"]],
        "recommendation": state.get("current_recommendation"),
        "consequence": state.get("current_consequence"),
    }


@traced_node("decision_gate")
def decision_gate(state: DesignState, config: Any) -> dict:
    """Interrupt 2 of 3. Collects the choice and the user's own reasoning.

    The rationale is the user's, not the agent's — that is what makes the
    output a decision record rather than a transcript. Re-interrupt until
    there is one.
    """
    response = interrupt(
        _payload(state, "topic_decision", "Which option, and why? (/defer, /finish)")
    )
    choice, rationale = parse_decision(response)
    command = _command(choice)

    if command == FINISH_COMMAND:
        # Keep the user's parting words in the trace rather than dropping them;
        # there is no state field for "why I stopped".
        get_tracer(config).event("session_finished_by_user", note=rationale or "")
        return {"finalized": True, "user_choice": None}

    if command == DEFER_COMMAND:
        topics = [
            t.model_copy(
                update={
                    "status": TopicStatus.DEFERRED,
                    "deferral_reason": rationale or "deferred by the user",
                }
            )
            if t.id == state["current_topic_id"]
            else t
            for t in state["topics"]
        ]
        return {"topics": topics, "user_choice": None, "user_rationale": None}

    while len(rationale) < MIN_RATIONALE_CHARS:
        follow_up = interrupt(
            _payload(
                state,
                "rationale",
                f"Recorded '{choice}'. What is the reasoning behind it? "
                "This goes in the design document as your rationale.",
            )
        )
        _, rationale = parse_decision(follow_up)
        if not rationale:
            rationale = str(follow_up or "").strip()

    return {"user_choice": choice, "user_rationale": rationale}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_gates.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/gates.py tests/test_node_gates.py
git commit -m "feat: decision gate interrupt with rationale enforcement and /finish, /defer"
```

---

## Task 15: challenger node and challenge_gate

**Files:**
- Create: `app/nodes/challenger.py`
- Modify: `app/nodes/gates.py` (append `challenge_gate`)
- Test: `tests/test_node_challenger.py`

**Interfaces:**
- Consumes: `app.llm.call_structured`, `app.state`, `app.trace`.
- Produces:
  - `Challenge(consequence: str, component: str)` — the structured output.
  - `make_challenger(model, handler=None) -> Callable` — sets `challenge_issued=True` and `challenge_text`. Emits a `challenge_issued` trace event (the project's headline health metric). On failure, sets `challenge_issued=True` with a `None` `challenge_text` so the session moves on.
  - `challenge_gate(state, config) -> dict` in `gates.py` — interrupt 3 of 3. A reply that names a different option switches `user_choice`; anything else confirms.

- [ ] **Step 1: Write the failing test**

`tests/test_node_challenger.py`:

```python
from app.nodes.challenger import Challenge, make_challenger
from app.nodes.gates import switch_choice_from_reply
from app.state import Option, Topic, new_state
from app.trace import MemorySink, Tracer


def base_state():
    state = new_state("s", "Build a job runner with 8 workers", "x.md")
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")]
    state["current_topic_id"] = "a"
    state["current_options"] = [
        Option(name="Postgres", pros=[], cons=[], when_to_pick="w"),
        Option(name="SQLite", pros=[], cons=[], when_to_pick="w"),
    ]
    state["current_recommendation"] = "Postgres"
    state["user_choice"] = "SQLite"
    state["user_rationale"] = "one box is simpler"
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def make(monkeypatch, outcome):
    def fake(model, schema, messages, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("app.nodes.challenger.call_structured", fake)
    return make_challenger(model=object())


def test_challenger_sets_the_flag_and_text(monkeypatch):
    node = make(monkeypatch, Challenge(consequence="8 workers contend on the writer lock", component="worker pool"))
    result = node(base_state(), config())
    assert result["challenge_issued"] is True
    assert "writer lock" in result["challenge_text"]


def test_challenger_emits_the_health_metric_event(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, Challenge(consequence="c", component="worker pool"))
    node(base_state(), config(sink))
    assert any(s.name == "challenge_issued" for s in sink.spans)


def test_challenger_prompt_carries_both_choices_and_the_objective(monkeypatch):
    seen = {}

    def fake(model, schema, messages, **kwargs):
        seen["messages"] = str(messages)
        return Challenge(consequence="c", component="x")

    monkeypatch.setattr("app.nodes.challenger.call_structured", fake)
    make_challenger(model=object())(base_state(), config())
    assert "SQLite" in seen["messages"] and "Postgres" in seen["messages"]
    assert "8 workers" in seen["messages"]


def test_challenger_failure_still_advances_the_session(monkeypatch):
    sink = MemorySink()
    node = make(monkeypatch, RuntimeError("model down"))
    result = node(base_state(), config(sink))
    assert result["challenge_issued"] is True
    assert result["challenge_text"] is None
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_switch_choice_returns_the_named_option():
    options = [Option(name="Postgres", pros=[], cons=[], when_to_pick=""),
               Option(name="SQLite", pros=[], cons=[], when_to_pick="")]
    assert switch_choice_from_reply("actually let's go with Postgres", options) == "Postgres"


def test_switch_choice_is_case_insensitive():
    options = [Option(name="Postgres", pros=[], cons=[], when_to_pick="")]
    assert switch_choice_from_reply("fine, POSTGRES then", options) == "Postgres"


def test_switch_choice_returns_none_on_plain_confirmation():
    options = [Option(name="Postgres", pros=[], cons=[], when_to_pick=""),
               Option(name="SQLite", pros=[], cons=[], when_to_pick="")]
    assert switch_choice_from_reply("understood, sticking with it", options) is None


def test_switch_choice_returns_none_on_empty_reply():
    assert switch_choice_from_reply("", [Option(name="X", pros=[], cons=[], when_to_pick="")]) is None
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_challenger.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.challenger'`

- [ ] **Step 3: Write the challenger**

`app/nodes/challenger.py`:

```python
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from app.llm import call_structured
from app.state import DesignState, topic_by_id
from app.trace import get_tracer, traced_node

CHALLENGER_PROMPT = """The user has chosen against your recommendation. Push back
exactly once, then the decision is theirs.

Objective: {objective}
Topic: {topic_title}
You recommended: {recommendation}
The user chose: {choice}
Their reasoning: {rationale}

State the single most important consequence of their choice that their
reasoning does not account for. Name a specific component from the objective
and give a concrete mechanism, threshold, or number.

Do not ask "are you sure". Do not restate the tradeoff generically. If you
cannot name something specific, say what would need to be true for their
choice to be safe."""


class Challenge(BaseModel):
    consequence: str
    component: str


def make_challenger(model: Any, handler: Any | None = None) -> Callable:
    """Fires at most once per topic — bounded push-back keeps termination
    provable and keeps the agent from arguing in a loop."""

    @traced_node("challenger")
    def challenger(state: DesignState, config: Any) -> dict:
        tracer = get_tracer(config)
        topic = topic_by_id(state["topics"], state["current_topic_id"] or "")
        prompt = CHALLENGER_PROMPT.format(
            objective=state["objective"],
            topic_title=topic.title if topic else "unknown",
            recommendation=state.get("current_recommendation"),
            choice=state.get("user_choice"),
            rationale=state.get("user_rationale") or "(none given)",
        )
        try:
            challenge = call_structured(
                model, Challenge, [("human", prompt)], tracer=tracer, handler=handler
            )
        except Exception as exc:
            tracer.event("fallback_taken", node="challenger", reason=str(exc)[:200])
            return {"challenge_issued": True, "challenge_text": None}

        tracer.event(
            "challenge_issued",
            topic_id=state.get("current_topic_id"),
            component=challenge.component,
        )
        return {"challenge_issued": True, "challenge_text": challenge.consequence}

    return challenger
```

- [ ] **Step 4: Append the challenge gate to `app/nodes/gates.py`**

```python
from app.state import Option


def switch_choice_from_reply(reply: str, options: list[Option]) -> str | None:
    """Return the option the user switched to, or None if they confirmed.

    Longest name first so 'Postgres read replica' wins over 'Postgres'.
    """
    text = (reply or "").lower()
    if not text:
        return None
    for option in sorted(options, key=lambda o: -len(o.name)):
        if option.name.lower() in text:
            return option.name
    return None


@traced_node("challenge_gate")
def challenge_gate(state: DesignState, config: Any) -> dict:
    """Interrupt 3 of 3. The user confirms or switches after the push-back."""
    reply = interrupt(
        {
            "awaiting": "challenge_response",
            "prompt": "Confirm, or name a different option.",
            "challenge": state.get("challenge_text"),
            "options": [o.model_dump() for o in state["current_options"]],
            "current_choice": state.get("user_choice"),
        }
    )
    switched = switch_choice_from_reply(str(reply or ""), state["current_options"])
    if switched and switched != state.get("user_choice"):
        return {"user_choice": switched}
    return {}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `pytest tests/test_node_challenger.py tests/test_node_gates.py -v`
Expected: PASS (8 challenger tests, 8 gate tests)

- [ ] **Step 6: Commit**

```bash
git add app/nodes/challenger.py app/nodes/gates.py tests/test_node_challenger.py
git commit -m "feat: bounded challenger with specificity prompt and confirmation gate"
```

---

## Task 16: recorder node with topic spawning and caps

**Files:**
- Create: `app/nodes/recorder.py`
- Test: `tests/test_node_recorder.py`

**Interfaces:**
- Consumes: `app.state` (`DecisionRecord`, `Topic`, `TopicStatus`, `TopicSource`, `spawn_depth`, `topic_by_id`, `MAX_SPAWN_DEPTH`, `MAX_TOPICS`), `app.kb.loader.load_cards`, `app.trace`.
- Produces: `make_recorder(settings) -> Callable`. Appends one `DecisionRecord`, resolves the topic, spawns follow-up topics from cited card `spawns_topics`, and applies both caps.

- [ ] **Step 1: Write the failing test**

`tests/test_node_recorder.py`:

```python
from app.config import Settings
from app.kb.loader import KBCard
from app.nodes.recorder import make_recorder
from app.nodes.researcher import Evidence
from app.state import (
    MAX_TOPICS,
    Citation,
    Option,
    Topic,
    TopicSource,
    TopicStatus,
    new_state,
)
from app.trace import MemorySink, Tracer

CARD = KBCard(id="sync-vs-async", triggers=[], spawns_topics=["retry-semantics", "idempotency"],
              title="Sync vs async", body="", path="x")


def base_state(**overrides):
    state = new_state("s", "obj", "x.md")
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")]
    state["current_topic_id"] = "a"
    state["current_options"] = [Option(name="Postgres", pros=[], cons=[], when_to_pick="w")]
    state["current_recommendation"] = "Postgres"
    state["current_consequence"] = "writer lock contention"
    state["current_evidence"] = Evidence(
        citations=[Citation(kind="kb", ref="sync-vs-async", title="Sync vs async")],
        card_ids=["sync-vs-async"],
    )
    state["user_choice"] = "Postgres"
    state["user_rationale"] = "team already runs it"
    state.update(overrides)
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def build(monkeypatch, cards=(CARD,)):
    monkeypatch.setattr("app.nodes.recorder.load_cards", lambda _dir: list(cards))
    return make_recorder(Settings(anthropic_api_key="k"))


def test_recorder_appends_a_decision_and_resolves_the_topic(monkeypatch):
    result = build(monkeypatch)(base_state(), config())
    record = result["decisions"][0]
    assert record.decision == "Postgres"
    assert record.rationale == "team already runs it"
    assert record.topic_title == "Datastore"
    assert result["topics"][0].status is TopicStatus.RESOLVED


def test_agreement_leaves_risk_accepted_empty(monkeypatch):
    result = build(monkeypatch)(base_state(), config())
    assert result["decisions"][0].risk_accepted is None


def test_divergence_records_the_challenge_as_the_accepted_risk(monkeypatch):
    state = base_state(user_choice="SQLite", challenge_text="8 workers contend on the writer lock")
    record = build(monkeypatch)(state, config())["decisions"][0]
    assert record.agent_recommended == "Postgres"
    assert record.user_chose == "SQLite"
    # Assert on text unique to challenge_text. Both fixture strings contain
    # "writer lock", so matching that would pass even if the fallback order
    # were reversed.
    assert "8 workers" in record.risk_accepted


def test_divergence_without_challenge_text_falls_back_to_the_consequence(monkeypatch):
    state = base_state(user_choice="SQLite", challenge_text=None)
    record = build(monkeypatch)(state, config())["decisions"][0]
    assert record.risk_accepted == "writer lock contention"


def test_cited_cards_spawn_follow_up_topics(monkeypatch):
    result = build(monkeypatch)(base_state(), config())
    spawned = [t for t in result["topics"] if t.source is TopicSource.SPAWNED]
    assert {t.id for t in spawned} == {"retry-semantics", "idempotency"}
    assert all(t.parent_id == "a" for t in spawned)


def test_spawned_topics_beyond_depth_are_created_deferred(monkeypatch):
    state = base_state()
    state["topics"] = [
        Topic(id="root", title="R", why_it_matters="w"),
        Topic(id="mid", title="M", why_it_matters="w", parent_id="root", source=TopicSource.SPAWNED),
        Topic(id="a", title="Datastore", why_it_matters="w", parent_id="mid", source=TopicSource.SPAWNED),
    ]
    result = build(monkeypatch)(state, config())
    spawned = next(t for t in result["topics"] if t.id == "retry-semantics")
    assert spawned.status is TopicStatus.DEFERRED
    assert "depth" in (spawned.deferral_reason or "")


def test_spawning_stops_at_the_total_topic_cap(monkeypatch):
    state = base_state()
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")] + [
        Topic(id=f"filler{i}", title="F", why_it_matters="w") for i in range(MAX_TOPICS)
    ]
    result = build(monkeypatch)(state, config())
    assert "retry-semantics" not in {t.id for t in result["topics"]}


def test_duplicate_spawns_are_not_re_added(monkeypatch):
    state = base_state()
    state["topics"].append(Topic(id="retry-semantics", title="Retry", why_it_matters="w"))
    result = build(monkeypatch)(state, config())
    assert [t.id for t in result["topics"]].count("retry-semantics") == 1


def test_recorder_emits_decision_and_spawn_events(monkeypatch):
    sink = MemorySink()
    build(monkeypatch)(base_state(), config(sink))
    names = {s.name for s in sink.spans}
    assert "decision_recorded" in names
    assert "topic_spawned" in names


def test_recorder_carries_the_citations_onto_the_record(monkeypatch):
    record = build(monkeypatch)(base_state(), config())["decisions"][0]
    assert [c.ref for c in record.citations] == ["sync-vs-async"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_recorder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.recorder'`

- [ ] **Step 3: Write the implementation**

`app/nodes/recorder.py`:

```python
from collections.abc import Callable
from typing import Any

from app.config import Settings
from app.kb.loader import load_cards
from app.state import (
    MAX_SPAWN_DEPTH,
    MAX_TOPICS,
    DecisionRecord,
    DesignState,
    Topic,
    TopicSource,
    TopicStatus,
    spawn_depth,
    topic_by_id,
)
from app.trace import get_tracer, traced_node


def make_recorder(settings: Settings) -> Callable:
    @traced_node("recorder")
    def recorder(state: DesignState, config: Any) -> dict:
        tracer = get_tracer(config)
        topic_id = state["current_topic_id"] or ""
        topic = topic_by_id(state["topics"], topic_id)
        if topic is None or not state.get("user_choice"):
            return {}

        recommended = state.get("current_recommendation") or ""
        chose = state["user_choice"]
        diverged = bool(recommended) and chose != recommended
        evidence = state.get("current_evidence")

        record = DecisionRecord(
            topic_id=topic_id,
            topic_title=topic.title,
            decision=chose,
            rationale=state.get("user_rationale") or "",
            alternatives_considered=list(state["current_options"]),
            agent_recommended=recommended,
            user_chose=chose,
            risk_accepted=(
                (state.get("challenge_text") or state.get("current_consequence"))
                if diverged
                else None
            ),
            citations=list(evidence.citations) if evidence else [],
        )
        tracer.event("decision_recorded", topic_id=topic_id, diverged=diverged)

        topics = [
            t.model_copy(update={"status": TopicStatus.RESOLVED}) if t.id == topic_id else t
            for t in state["topics"]
        ]

        # Spawn follow-ups from the cards this decision actually rested on.
        cards_by_id = {c.id: c for c in load_cards(settings.kb_dir)}
        cited_ids = evidence.card_ids if evidence else []
        depth = spawn_depth(topics, topic_id)
        existing = {t.id for t in topics}

        for card_id in cited_ids:
            card = cards_by_id.get(card_id)
            if card is None:
                continue
            for spawned_id in card.spawns_topics:
                if spawned_id in existing:
                    continue
                if len(topics) >= MAX_TOPICS:
                    # `continue`, not `break`: every dropped id must be named.
                    # Breaking would leave the rest of this card's spawns
                    # dropped with no event at all — a silent loss.
                    tracer.event(
                        "spawn_capped", reason=f"topic cap of {MAX_TOPICS} reached", dropped=spawned_id
                    )
                    continue
                beyond = depth > MAX_SPAWN_DEPTH
                topics.append(
                    Topic(
                        id=spawned_id,
                        title=spawned_id.replace("-", " ").capitalize(),
                        why_it_matters=f"Opened by deciding {topic.title.lower()}.",
                        status=TopicStatus.DEFERRED if beyond else TopicStatus.OPEN,
                        deferral_reason="beyond session spawn depth" if beyond else None,
                        priority=75,
                        source=TopicSource.SPAWNED,
                        parent_id=topic_id,
                    )
                )
                existing.add(spawned_id)
                tracer.event("topic_spawned", topic_id=spawned_id, parent_id=topic_id, deferred=beyond)

        return {"decisions": [*state["decisions"], record], "topics": topics}

    return recorder
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_recorder.py -v`
Expected: PASS (10 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/recorder.py tests/test_node_recorder.py
git commit -m "feat: recorder with accepted-risk capture, topic spawning, and caps"
```

---

## Task 17: doc_writer and finalize nodes

**Files:**
- Create: `app/nodes/writer.py`
- Test: `tests/test_node_writer.py`

**Interfaces:**
- Consumes: `app.render.render_document`, `app.llm.call_structured`, `app.state` (`TopicStatus`), `app.trace`.
- Produces:
  - `make_doc_writer() -> Callable` — writes `render_document(state)` to `state["doc_path"]`. Never raises; a write failure emits `fallback_taken` and returns `{}`.
  - `Closing(summary: str, build_steps: list[str])`
  - `make_finalize(model, handler=None) -> Callable` — marks all remaining open topics `DEFERRED`, generates `summary` and `build_steps` (the only two LLM-written sections), sets `finalized=True`, and writes the document one last time.

- [ ] **Step 1: Write the failing test**

`tests/test_node_writer.py`:

```python
from app.nodes.writer import Closing, make_doc_writer, make_finalize
from app.state import DecisionRecord, Topic, TopicStatus, new_state
from app.trace import MemorySink, Tracer


def state_at(tmp_path, **overrides):
    state = new_state("s", "Build a URL shortener", str(tmp_path / "design.md"))
    state["topics"] = [Topic(id="a", title="A", why_it_matters="w")]
    state["decisions"] = [
        DecisionRecord(topic_id="a", topic_title="A", decision="Postgres", rationale="r",
                       agent_recommended="Postgres", user_chose="Postgres")
    ]
    state.update(overrides)
    return state


def config(sink=None):
    return {"configurable": {"tracer": Tracer("s", sink or MemorySink())}}


def test_doc_writer_writes_the_document_to_disk(tmp_path):
    state = state_at(tmp_path)
    make_doc_writer()(state, config())
    written = (tmp_path / "design.md").read_text()
    assert "# Build a URL shortener" in written
    assert "Postgres" in written


def test_doc_writer_creates_missing_parent_directories(tmp_path):
    state = state_at(tmp_path, doc_path=str(tmp_path / "deep" / "nested" / "design.md"))
    make_doc_writer()(state, config())
    assert (tmp_path / "deep" / "nested" / "design.md").exists()


def test_doc_writer_is_idempotent(tmp_path):
    state = state_at(tmp_path)
    writer = make_doc_writer()
    writer(state, config())
    first = (tmp_path / "design.md").read_text()
    writer(state, config())
    assert (tmp_path / "design.md").read_text() == first


def test_doc_writer_failure_is_not_fatal(tmp_path):
    sink = MemorySink()
    # A directory where the file should be makes the write fail.
    (tmp_path / "design.md").mkdir()
    result = make_doc_writer()(state_at(tmp_path), config(sink))
    assert result == {}
    assert any(s.name == "fallback_taken" for s in sink.spans)


def test_finalize_defers_remaining_open_topics(tmp_path, monkeypatch):
    monkeypatch.setattr("app.nodes.writer.call_structured",
                        lambda *a, **k: Closing(summary="s", build_steps=["one"]))
    result = make_finalize(model=object())(state_at(tmp_path), config())
    assert result["topics"][0].status is TopicStatus.DEFERRED
    assert result["topics"][0].deferral_reason


def test_finalize_sets_summary_build_steps_and_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr("app.nodes.writer.call_structured",
                        lambda *a, **k: Closing(summary="A shortener.", build_steps=["Create schema"]))
    result = make_finalize(model=object())(state_at(tmp_path), config())
    assert result["summary"] == "A shortener."
    assert result["build_steps"] == ["Create schema"]
    assert result["finalized"] is True


def test_finalize_writes_the_final_document_with_prose_sections(tmp_path, monkeypatch):
    monkeypatch.setattr("app.nodes.writer.call_structured",
                        lambda *a, **k: Closing(summary="A shortener.", build_steps=["Create schema"]))
    make_finalize(model=object())(state_at(tmp_path), config())
    written = (tmp_path / "design.md").read_text()
    assert "A shortener." in written
    assert "1. Create schema" in written
    assert "_Generated when the session is finalized._" not in written


def test_finalize_still_finalizes_when_the_prose_call_fails(tmp_path, monkeypatch):
    sink = MemorySink()

    def boom(*a, **k):
        raise RuntimeError("model down")

    monkeypatch.setattr("app.nodes.writer.call_structured", boom)
    result = make_finalize(model=object())(state_at(tmp_path), config(sink))
    assert result["finalized"] is True
    assert result["summary"] is None
    assert any(s.name == "fallback_taken" for s in sink.spans)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_node_writer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.writer'`

- [ ] **Step 3: Write the implementation**

`app/nodes/writer.py`:

```python
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    def doc_writer(state: DesignState, config: Any) -> dict:
        tracer = get_tracer(config)
        if _write(state, tracer):
            tracer.event("doc_written", path=state["doc_path"])
        return {}

    return doc_writer


def make_finalize(model: Any, handler: Any | None = None) -> Callable:
    @traced_node("finalize")
    def finalize(state: DesignState, config: Any) -> dict:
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_node_writer.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add app/nodes/writer.py tests/test_node_writer.py
git commit -m "feat: document writer and finalize node with LLM summary and build steps"
```

---

## Task 18: SessionService seam

**Files:**
- Create: `app/session.py`
- Test: `tests/test_session.py`

**Interfaces:**
- Consumes: everything above — `build_graph`, all node factories, `Settings`, `Tracer`, `JsonlSink`, `TraceCallbackHandler`, `TavilySearch`, `new_state`.
- Produces:
  - `TurnResult(session_id, awaiting: Literal["agenda_approval","topic_decision","challenge_response","rationale","none"], prompt: str, options: list[Option], agenda: list[Topic], challenge: str | None, finalized: bool, doc_path: str)`
  - `SessionService(settings, checkpointer=None, model=None, search=None)` with `start(objective) -> TurnResult`, `resume(session_id, user_input) -> TurnResult`, `state(session_id) -> DesignState`.
  - `slugify(text: str) -> str` — for document filenames.

- [ ] **Step 1: Write the failing test**

`tests/test_session.py`:

```python
from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.nodes.advisor import AdvisorOutput
from app.nodes.agenda import ProposedAgenda
from app.nodes.challenger import Challenge
from app.nodes.selector import TopicChoice
from app.nodes.writer import Closing
from app.session import SessionService, TurnResult, slugify
from app.state import Citation, Option
from app.tools.tavily import SearchOutcome


class ScriptedSearch:
    def search(self, query, max_results=5):
        return SearchOutcome(degraded=True, error="offline in tests")


def scripted_call_structured(monkeypatch):
    """Route every structured call by schema so no model is needed."""
    cite = Citation(kind="kb", ref="sync-vs-async", title="Sync vs async")

    def fake(model, schema, messages, **kwargs):
        if schema is ProposedAgenda:
            return ProposedAgenda(topics=[])
        if schema is TopicChoice:
            return TopicChoice(topic_id="constraints", why_now="first")
        if schema is AdvisorOutput:
            return AdvisorOutput(
                options=[
                    Option(name="Postgres", pros=["p"], cons=["c"], when_to_pick="w", sources=[cite]),
                    Option(name="SQLite", pros=["p"], cons=["c"], when_to_pick="w", sources=[cite]),
                ],
                recommendation="Postgres",
                consequence_user_may_have_missed="writer lock contention at 8 workers",
            )
        if schema is Challenge:
            return Challenge(consequence="8 workers contend on the writer lock", component="workers")
        if schema is Closing:
            return Closing(summary="A design.", build_steps=["Step one"])
        raise AssertionError(f"unscripted schema {schema}")

    for module in ("agenda", "selector", "advisor", "challenger", "writer"):
        monkeypatch.setattr(f"app.nodes.{module}.call_structured", fake)


def make_service(tmp_path, monkeypatch) -> SessionService:
    scripted_call_structured(monkeypatch)
    # The advisor's validator only accepts refs in the evidence bundle; the
    # researcher gets its card from the real KB directory.
    settings = Settings(
        anthropic_api_key="k",
        docs_dir=tmp_path / "designs",
        runs_dir=tmp_path / "runs",
        checkpoint_db=tmp_path / "cp.sqlite",
    )
    return SessionService(
        settings, checkpointer=MemorySaver(), model=object(), search=ScriptedSearch()
    )


def test_slugify_produces_a_safe_filename():
    assert slugify("Build a URL shortener!") == "build-a-url-shortener"
    assert slugify("   ") == "session"


def test_start_runs_to_the_agenda_approval_interrupt(tmp_path, monkeypatch):
    result = make_service(tmp_path, monkeypatch).start("Build a job runner")
    assert isinstance(result, TurnResult)
    assert result.awaiting == "agenda_approval"
    assert len(result.agenda) >= 6
    assert result.finalized is False


def test_resume_after_agenda_approval_reaches_a_topic_decision(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    result = service.resume(started.session_id, "looks good")
    assert result.awaiting == "topic_decision"
    assert [o.name for o in result.options] == ["Postgres", "SQLite"]
    assert result.prompt


def test_agreement_path_advances_to_the_next_topic(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    service.resume(started.session_id, "looks good")
    result = service.resume(started.session_id, "Postgres because the team runs it")
    assert result.awaiting == "topic_decision"
    assert service.state(started.session_id)["decisions"][0].decision == "Postgres"


def test_divergence_path_surfaces_the_challenge(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    service.resume(started.session_id, "looks good")
    result = service.resume(started.session_id, "SQLite because one box is simpler")
    assert result.awaiting == "challenge_response"
    assert "writer lock" in (result.challenge or "")


def test_finish_command_finalizes_and_writes_the_document(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    service.resume(started.session_id, "looks good")
    result = service.resume(started.session_id, "/finish")
    assert result.awaiting == "none"
    assert result.finalized is True
    assert "A design." in open(result.doc_path).read()


def test_state_returns_the_persisted_design_state(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    state = service.state(started.session_id)
    assert state["objective"] == "Build a job runner"


def test_each_session_gets_its_own_trace_file(tmp_path, monkeypatch):
    service = make_service(tmp_path, monkeypatch)
    started = service.start("Build a job runner")
    trace = tmp_path / "runs" / started.session_id / "trace.jsonl"
    assert trace.exists() and trace.stat().st_size > 0


def test_resume_on_an_unknown_session_raises_keyerror(tmp_path, monkeypatch):
    import pytest

    service = make_service(tmp_path, monkeypatch)
    with pytest.raises(KeyError):
        service.resume("nope", "hi")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_session.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.session'`

- [ ] **Step 3: Write the implementation**

`app/session.py`:

```python
import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from langgraph.types import Command
from pydantic import BaseModel, Field

from app.callbacks import TraceCallbackHandler
from app.config import Settings
from app.graph import build_graph
from app.llm import get_model
from app.nodes.advisor import make_advisor
from app.nodes.agenda import agenda_review, make_agenda_builder
from app.nodes.challenger import make_challenger
from app.nodes.gates import challenge_gate, decision_gate
from app.nodes.recorder import make_recorder
from app.nodes.researcher import make_researcher
from app.nodes.selector import make_topic_selector
from app.nodes.writer import make_doc_writer, make_finalize
from app.state import DesignState, Option, Topic, new_state
from app.tools.tavily import TavilySearch
from app.trace import JsonlSink, Tracer

Awaiting = Literal["agenda_approval", "topic_decision", "challenge_response", "rationale", "none"]


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:60] or "session"


class TurnResult(BaseModel):
    """What the caller gets back when the graph pauses.

    Distinct from Span: Span is telemetry, TurnResult is the user-facing
    contract. `awaiting` tells the caller what kind of input is expected so
    neither the CLI nor the API has to infer intent from state.
    """

    session_id: str
    awaiting: Awaiting
    prompt: str = ""
    options: list[Option] = Field(default_factory=list)
    agenda: list[Topic] = Field(default_factory=list)
    challenge: str | None = None
    consequence: str | None = None
    finalized: bool = False
    doc_path: str = ""


class SessionService:
    """The seam. CLI and HTTP both drive the graph through this; the graph
    never knows which is calling it."""

    def __init__(
        self,
        settings: Settings,
        checkpointer: Any | None = None,
        model: Any | None = None,
        search: Any | None = None,
    ) -> None:
        self.settings = settings
        self.model = model if model is not None else get_model(settings)
        self.search = search if search is not None else TavilySearch(settings.tavily_api_key)
        self.checkpointer = checkpointer or self._sqlite_checkpointer()
        self._tracers: dict[str, Tracer] = {}
        self.graph = build_graph(self._nodes(), checkpointer=self.checkpointer)

    def _sqlite_checkpointer(self) -> Any:
        """Own the connection explicitly rather than entering the
        `from_conn_string` context manager and never exiting it — the
        service outlives any `with` block."""
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        self.settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.settings.checkpoint_db), check_same_thread=False
        )
        return SqliteSaver(self._conn)

    def close(self) -> None:
        """Release the checkpointer connection. Safe to call more than once."""
        conn = getattr(self, "_conn", None)
        if conn is not None:
            conn.close()
            self._conn = None

    def _nodes(self) -> dict[str, Any]:
        return {
            "agenda_builder": make_agenda_builder(self.model, self.settings),
            "agenda_review": agenda_review,
            "topic_selector": make_topic_selector(self.model),
            "researcher": make_researcher(self.search, self.settings),
            "advisor": make_advisor(self.model),
            "decision_gate": decision_gate,
            "challenger": make_challenger(self.model),
            "challenge_gate": challenge_gate,
            "recorder": make_recorder(self.settings),
            "doc_writer": make_doc_writer(),
            "finalize": make_finalize(self.model),
        }

    def _tracer_for(self, session_id: str) -> Tracer:
        if session_id not in self._tracers:
            path = self.settings.runs_dir / session_id / "trace.jsonl"
            self._tracers[session_id] = Tracer(session_id, JsonlSink(path))
        return self._tracers[session_id]

    def _config(self, session_id: str) -> dict:
        tracer = self._tracer_for(session_id)
        return {
            "configurable": {
                "thread_id": session_id,
                "tracer": tracer,
                "callbacks": [TraceCallbackHandler(tracer, self.settings.model)],
            }
        }

    def _snapshot(self, session_id: str) -> Any:
        return self.graph.get_state(self._config(session_id))

    def state(self, session_id: str) -> DesignState:
        values = self._snapshot(session_id).values
        if not values:
            raise KeyError(session_id)
        return values

    def _to_result(self, session_id: str) -> TurnResult:
        snapshot = self._snapshot(session_id)
        values: DesignState = snapshot.values
        payload: dict = {}
        for task in snapshot.tasks:
            for interrupt_obj in getattr(task, "interrupts", ()):
                if isinstance(interrupt_obj.value, dict):
                    payload = interrupt_obj.value

        return TurnResult(
            session_id=session_id,
            awaiting=payload.get("awaiting", "none"),
            prompt=payload.get("prompt", ""),
            options=list(values.get("current_options") or []),
            agenda=list(values.get("topics") or []),
            challenge=values.get("challenge_text"),
            consequence=values.get("current_consequence"),
            finalized=bool(values.get("finalized")),
            doc_path=values.get("doc_path", ""),
        )

    def start(self, objective: str) -> TurnResult:
        session_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
        doc_path = self.settings.docs_dir / f"{slugify(objective)}-{session_id}.md"
        state = new_state(session_id, objective, str(doc_path))
        self.graph.invoke(state, self._config(session_id))
        return self._to_result(session_id)

    def resume(self, session_id: str, user_input: str) -> TurnResult:
        if not self._snapshot(session_id).values:
            raise KeyError(session_id)
        self.graph.invoke(Command(resume=user_input), self._config(session_id))
        return self._to_result(session_id)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_session.py -v`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add app/session.py tests/test_session.py
git commit -m "feat: SessionService seam over the graph with per-session tracing"
```

---

## Task 19: CLI driver

**Files:**
- Create: `app/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `app.session` (`SessionService`, `TurnResult`), `app.config.Settings`.
- Produces:
  - `format_turn(result: TurnResult) -> str` — pure; what the REPL prints for one turn.
  - `run_repl(service, read_line, write_line, objective=None) -> str` — injectable IO so the loop is testable without a terminal. Returns the session id.
  - `main() -> None` — argparse entry point.

- [ ] **Step 1: Write the failing test**

`tests/test_cli.py`:

```python
from app.cli import format_turn, run_repl
from app.session import TurnResult
from app.state import Option, Topic


def turn(**overrides) -> TurnResult:
    base = dict(session_id="s1", awaiting="topic_decision", prompt="Pick one", doc_path="d.md")
    return TurnResult(**{**base, **overrides})


def test_format_turn_lists_options_with_the_recommendation_and_consequence():
    result = turn(
        options=[Option(name="Postgres", pros=["durable"], cons=["ops"], when_to_pick="w"),
                 Option(name="SQLite", pros=["simple"], cons=["one writer"], when_to_pick="w")],
        consequence="8 workers contend on the writer lock",
    )
    text = format_turn(result)
    assert "Postgres" in text and "SQLite" in text
    assert "durable" in text
    assert "writer lock" in text


def test_format_turn_renders_the_agenda_for_approval():
    result = turn(awaiting="agenda_approval",
                  agenda=[Topic(id="a", title="Constraints", why_it_matters="scale")])
    text = format_turn(result)
    assert "Constraints" in text
    assert "drop" in text.lower()


def test_format_turn_shows_the_challenge():
    text = format_turn(turn(awaiting="challenge_response", challenge="writer lock contention"))
    assert "writer lock contention" in text


def test_format_turn_announces_the_document_when_finalized():
    text = format_turn(turn(awaiting="none", finalized=True, doc_path="docs/designs/x.md"))
    assert "docs/designs/x.md" in text


class FakeService:
    def __init__(self, script):
        self.script = list(script)
        self.inputs = []

    def start(self, objective):
        self.inputs.append(("start", objective))
        return self.script.pop(0)

    def resume(self, session_id, user_input):
        self.inputs.append(("resume", user_input))
        return self.script.pop(0)


def test_run_repl_drives_until_finalized():
    service = FakeService([
        turn(awaiting="agenda_approval"),
        turn(awaiting="topic_decision"),
        turn(awaiting="none", finalized=True),
    ])
    replies = iter(["ok", "Postgres because reasons"])
    written: list[str] = []
    session_id = run_repl(service, lambda _p: next(replies), written.append, objective="Build X")

    assert session_id == "s1"
    assert service.inputs == [
        ("start", "Build X"),
        ("resume", "ok"),
        ("resume", "Postgres because reasons"),
    ]
    assert any("finalized" in line.lower() or "d.md" in line for line in written)


def test_run_repl_asks_for_the_objective_when_not_given():
    service = FakeService([turn(awaiting="none", finalized=True)])
    prompts: list[str] = []

    def read(prompt):
        prompts.append(prompt)
        return "Build a shortener"

    run_repl(service, read, lambda _l: None)
    assert "what are we building" in prompts[0].lower()
    assert service.inputs[0] == ("start", "Build a shortener")


@pytest.mark.parametrize("interrupt_exc", [EOFError, KeyboardInterrupt])
def test_run_repl_exits_cleanly_on_interruption(interrupt_exc):
    """Both exits must be covered: a refactor dropping either from the except
    clause would otherwise make Ctrl-C look like a crash mid-session."""
    service = FakeService([turn(awaiting="topic_decision")])

    def read(_prompt):
        raise interrupt_exc

    written: list[str] = []
    run_repl(service, read, written.append, objective="Build X")
    assert any("interrupted" in line.lower() for line in written)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.cli'`

- [ ] **Step 3: Write the implementation**

`app/cli.py`:

```python
import argparse
from collections.abc import Callable

from app.config import Settings
from app.session import SessionService, TurnResult

AGENDA_HELP = (
    "Reply to approve, or edit with `drop <id>` / `add <id>: <title>` "
    "(one command per line)."
)
DECISION_HELP = "Reply `<choice> because <reasoning>`. `/defer` to skip, `/finish` to end."


def format_turn(result: TurnResult) -> str:
    lines: list[str] = []

    if result.awaiting == "agenda_approval":
        lines.append("\nProposed agenda:")
        for topic in result.agenda:
            lines.append(f"  [{topic.id}] {topic.title} — {topic.why_it_matters}")
        lines.append(AGENDA_HELP)

    elif result.awaiting == "topic_decision":
        lines.append("")
        for option in result.options:
            lines.append(f"  {option.name}")
            for pro in option.pros:
                lines.append(f"    + {pro}")
            for con in option.cons:
                lines.append(f"    - {con}")
            if option.when_to_pick:
                lines.append(f"    pick when: {option.when_to_pick}")
        if result.consequence:
            lines.append(f"\n  You may have missed: {result.consequence}")
        lines.append(DECISION_HELP)

    elif result.awaiting == "challenge_response":
        lines.append(f"\n  Pushback: {result.challenge}")
        lines.append("Confirm, or name a different option.")

    elif result.awaiting == "rationale":
        lines.append(f"\n{result.prompt}")

    if result.finalized:
        lines.append(f"\nSession finalized. Design document: {result.doc_path}")

    return "\n".join(lines)


def run_repl(
    service: SessionService,
    read_line: Callable[[str], str],
    write_line: Callable[[str], None],
    objective: str | None = None,
) -> str:
    if objective is None:
        objective = read_line("Hey! So what are we building today? ").strip()

    result = service.start(objective)
    write_line(format_turn(result))

    while not result.finalized and result.awaiting != "none":
        try:
            reply = read_line("> ")
        except (EOFError, KeyboardInterrupt):
            write_line("\nSession interrupted. Resume it later with the same session id.")
            return result.session_id
        result = service.resume(result.session_id, reply)
        write_line(format_turn(result))

    return result.session_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Co-design an architecture, one decision at a time.")
    parser.add_argument("objective", nargs="?", help="What are we building?")
    args = parser.parse_args()

    service = SessionService(Settings())
    session_id = run_repl(service, input, print, objective=args.objective)
    print(f"\nsession id: {session_id}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add app/cli.py tests/test_cli.py
git commit -m "feat: CLI REPL over the session service with injectable IO"
```

---

## Task 20: Trace viewer

**Files:**
- Create: `scripts/trace_view.py`
- Test: `tests/test_trace_view.py`

**Interfaces:**
- Consumes: `app.trace` (`Span`, `build_tree`).
- Produces:
  - `load_spans(path: Path) -> list[Span]` — skips malformed lines.
  - `render_tree(spans: list[Span]) -> str` — indented tree with durations, token counts, and markers for retries and divergence.
  - `main() -> None` — argparse over a trace path.

- [ ] **Step 1: Write the failing test**

`tests/test_trace_view.py`:

```python
from datetime import UTC, datetime, timedelta

from app.trace import Span, SpanKind, SpanStatus
from scripts.trace_view import load_spans, render_tree

START = datetime(2026, 1, 1, tzinfo=UTC)


def span(name, seq, kind=SpanKind.NODE, parent=None, seconds=1.0, **attributes):
    return Span(
        session_id="s",
        span_id=f"id{seq}",
        parent_span_id=parent,
        seq=seq,
        ts_start=START,
        ts_end=START + timedelta(seconds=seconds),
        kind=kind,
        name=name,
        attributes=attributes,
    )


def test_render_tree_indents_children_under_parents():
    spans = [
        span("topic:datastore", 1, SpanKind.TOPIC),
        span("researcher", 2, parent="id1"),
        span("tavily.search", 3, SpanKind.TOOL, parent="id2"),
    ]
    output = render_tree(spans)
    lines = output.splitlines()
    assert lines[0].startswith("topic:datastore")
    assert lines[1].index("researcher") > 0
    assert lines[2].index("tavily.search") > lines[1].index("researcher")


def test_render_tree_shows_durations():
    assert "2.0s" in render_tree([span("advisor", 1, seconds=2.0)])


def test_render_tree_shows_token_counts_and_cost_for_llm_spans():
    llm = span("anthropic", 1, SpanKind.LLM, input_tokens=1200, output_tokens=340, cost_usd=0.0145)
    output = render_tree([llm])
    assert "1200" in output and "340" in output
    assert "$0.01" in output


def test_render_tree_marks_errors():
    bad = span("advisor", 1)
    bad.status = SpanStatus.ERROR
    bad.error = "model down"
    assert "ERROR" in render_tree([bad])


def test_render_tree_marks_retries():
    output = render_tree([span("AdvisorOutput.retry", 1, SpanKind.RETRY, attempt=1)])
    assert "retry" in output.lower()


def test_render_tree_flags_a_divergence():
    output = render_tree([span("challenge_issued", 1, component="worker pool")])
    assert "divergence" in output.lower()


def test_load_spans_skips_malformed_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    good = span("advisor", 1)
    path.write_text(good.model_dump_json() + "\nnot json at all\n{}\n")
    loaded = load_spans(path)
    assert [s.name for s in loaded] == ["advisor"]


def test_load_spans_on_a_missing_file_returns_empty(tmp_path):
    assert load_spans(tmp_path / "nope.jsonl") == []


def test_render_tree_on_no_spans_says_so():
    assert "no spans" in render_tree([]).lower()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_trace_view.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.trace_view'`

- [ ] **Step 3: Write the implementation**

Create `scripts/__init__.py` (empty) so the tests can import it.

`scripts/trace_view.py`:

```python
import argparse
import json
from pathlib import Path

from app.trace import Span, SpanKind, SpanNode, SpanStatus, build_tree


def load_spans(path: Path) -> list[Span]:
    """Read a trace file, skipping any line that is not a valid span."""
    path = Path(path)
    if not path.is_file():
        return []
    spans: list[Span] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            spans.append(Span.model_validate(json.loads(line)))
        except Exception:
            continue
    return spans


def _duration(span: Span) -> str:
    if span.ts_end is None:
        return "…"
    return f"{(span.ts_end - span.ts_start).total_seconds():.1f}s"


def _annotation(span: Span) -> str:
    parts: list[str] = []
    if span.kind is SpanKind.LLM:
        tokens_in = span.attributes.get("input_tokens")
        tokens_out = span.attributes.get("output_tokens")
        if tokens_in is not None:
            parts.append(f"{tokens_in}→{tokens_out} tok")
        cost = span.attributes.get("cost_usd")
        if cost:
            parts.append(f"${cost:.2f}")
    if span.kind is SpanKind.RETRY:
        parts.append(f"⚠ retry (attempt {span.attributes.get('attempt')})")
    if span.name == "challenge_issued":
        parts.append("← divergence")
    if span.name == "fallback_taken":
        parts.append(f"↯ fallback: {span.attributes.get('reason', '')[:60]}")
    if span.status is SpanStatus.ERROR:
        parts.append(f"ERROR {span.error or ''}")
    return "  ".join(parts)


def _render(node: SpanNode, depth: int, lines: list[str]) -> None:
    prefix = "" if depth == 0 else "│  " * (depth - 1) + "├─ "
    annotation = _annotation(node.span)
    suffix = f"  {annotation}" if annotation else ""
    lines.append(f"{prefix}{node.span.name} {_duration(node.span)}{suffix}")
    for child in node.children:
        _render(child, depth + 1, lines)


def render_tree(spans: list[Span]) -> str:
    if not spans:
        return "No spans in this trace."
    lines: list[str] = []
    for root in build_tree(spans):
        _render(root, 0, lines)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a session trace as a tree.")
    parser.add_argument("trace", type=Path, help="Path to runs/<session_id>/trace.jsonl")
    args = parser.parse_args()
    print(render_tree(load_spans(args.trace)))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_trace_view.py -v`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/ tests/test_trace_view.py
git commit -m "feat: terminal trace viewer rendering the span tree"
```

---

## Task 21: Scripted human-in-the-loop scenario tests

**Files:**
- Create: `tests/test_scenarios.py`
- Test: itself

**Interfaces:**
- Consumes: `SessionService`, `TurnResult`, and the scripted structured-output fixture from Task 18.
- Produces: three end-to-end scenarios proving the behaviours the project is pitched on, plus one live smoke test excluded from the default run.

These are the demo scenarios from the scope doc. If any of them fails, the product claim behind it is false.

- [ ] **Step 1: Write the failing test**

`tests/test_scenarios.py`:

```python
import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.session import SessionService
from tests.test_session import ScriptedSearch, scripted_call_structured


def service(tmp_path, monkeypatch) -> SessionService:
    scripted_call_structured(monkeypatch)
    settings = Settings(
        anthropic_api_key="k",
        docs_dir=tmp_path / "designs",
        runs_dir=tmp_path / "runs",
        checkpoint_db=tmp_path / "cp.sqlite",
    )
    return SessionService(settings, checkpointer=MemorySaver(), model=object(), search=ScriptedSearch())


def drive(svc, objective, replies):
    result = svc.start(objective)
    for reply in replies:
        if result.finalized or result.awaiting == "none":
            break
        result = svc.resume(result.session_id, reply)
    return result


def test_scenario_1_clean_run_has_no_accepted_risks(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        ["looks good"] + ["Postgres because the team already runs it"] * 10 + ["/finish"],
    )
    document = open(result.doc_path).read()
    assert "## Accepted Risks" not in document
    state = svc.state(result.session_id)
    assert state["decisions"], "the clean run recorded no decisions at all"
    assert all(d.risk_accepted is None for d in state["decisions"])


def test_scenario_2_one_override_produces_exactly_one_accepted_risk(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        [
            "looks good",
            "SQLite because one box is simpler",   # diverges -> challenger
            "sticking with SQLite",                # confirm after pushback
        ]
        + ["Postgres because the team already runs it"] * 10
        + ["/finish"],
    )
    document = open(result.doc_path).read()
    assert "## Accepted Risks" in document
    assert "writer lock" in document

    risks = [d for d in svc.state(result.session_id)["decisions"] if d.risk_accepted]
    assert len(risks) == 1
    assert risks[0].user_chose == "SQLite"
    assert risks[0].agent_recommended == "Postgres"


def test_scenario_2b_switching_after_the_pushback_records_no_risk(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        ["looks good", "SQLite because one box is simpler", "fine, Postgres then", "/finish"],
    )
    decisions = svc.state(result.session_id)["decisions"]
    assert decisions[0].user_chose == "Postgres"
    assert decisions[0].risk_accepted is None


def test_scenario_3_early_finish_preserves_open_questions(tmp_path, monkeypatch):
    svc = service(tmp_path, monkeypatch)
    result = drive(svc, "Build a job runner", ["looks good", "/finish"])
    document = open(result.doc_path).read()
    assert "## Open Questions" in document
    assert "session ended before this was decided" in document
    assert result.finalized is True
    from app.state import TopicStatus

    assert all(t.status != TopicStatus.OPEN for t in svc.state(result.session_id)["topics"])


def test_the_challenge_rate_metric_is_computable_from_the_trace(tmp_path, monkeypatch):
    """If this cannot be measured, the project's health metric does not exist."""
    from scripts.trace_view import load_spans

    svc = service(tmp_path, monkeypatch)
    result = drive(
        svc,
        "Build a job runner",
        ["looks good", "SQLite because one box is simpler", "sticking with it", "/finish"],
    )
    spans = load_spans(tmp_path / "runs" / result.session_id / "trace.jsonl")
    challenges = [s for s in spans if s.name == "challenge_issued"]
    decisions = [s for s in spans if s.name == "decision_recorded"]
    assert len(challenges) == 1
    assert len(decisions) >= 1


@pytest.mark.live
def test_live_smoke_one_real_turn():
    """Excluded from CI. Run with: pytest -m live"""
    svc = SessionService(Settings())
    result = svc.start("Design a rate limiter for a public API")
    assert result.awaiting == "agenda_approval"
    assert len(result.agenda) >= 6
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_scenarios.py -v`
Expected: FAIL — the scripted advisor always recommends Postgres, so the divergence scenarios need the fixture to be reachable; fix any import or fixture error until the failures are assertion failures, not import errors.

- [ ] **Step 3: Make the scenarios pass**

No new production code should be required. If a scenario fails:

- **Accepted Risks missing on divergence** → the recorder is not reading `challenge_text`; re-check Task 16.
- **More than one accepted risk** → `challenge_issued` is not being reset per topic; re-check the `_RESET` block in Task 11.
- **Open Questions empty after `/finish`** → `finalize` is not deferring open topics; re-check Task 17.
- **Trace file empty** → the tracer is not reaching nodes through `config`; re-check `_config()` in Task 18.

Fix the offending task's code, not the scenario.

- [ ] **Step 4: Run the whole suite**

Run: `pytest -v`
Expected: PASS, every test, with the `live` test deselected.

- [ ] **Step 5: Run one real session by hand**

```bash
cp .env.example .env   # fill in ANTHROPIC_API_KEY and TAVILY_API_KEY
python -m app.cli "Design a rate limiter for a public API"
```

Drive it through at least one agreement and one override. Then:

```bash
python scripts/trace_view.py runs/<session_id>/trace.jsonl
cat docs/designs/<slug>-<session_id>.md
```

**The thing to judge is whether the push-back is specific.** "Have you considered scalability?" means the project has failed; "SQLite serializes writes, so your 8 workers contend on the writer lock past ~200 writes/sec" means it works. If the output is generic, the fix is knowledge-base card quality (Task 6), not prompt tuning.

- [ ] **Step 6: Commit**

```bash
git add tests/test_scenarios.py
git commit -m "test: end-to-end scenarios for clean run, override, and early finish"
```

---

## Done criteria

The core engine is complete when all of these hold:

- `pytest -v` passes with no failures and no skips other than `live`.
- A real session runs end to end through the CLI and writes a document.
- The document contains an Accepted Risks section when — and only when — the user overrode a recommendation.
- `scripts/trace_view.py` renders a nested tree with LLM token counts and a visible divergence marker.
- Killing the process mid-session leaves a valid document on disk.

**Next plan:** FastAPI + SSE over `SessionService`, and the single-page frontend with the live agenda checklist and trace tab (spec build-order steps 5–6). The event bus and `TurnResult` contract built here are what that layer consumes, so it should be nearly free.

