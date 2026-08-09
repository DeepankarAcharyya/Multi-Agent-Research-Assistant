# Multi-Agent Research Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a LangGraph supervisor-routed research assistant where a critic node loops work back to the researcher until an answer meets a rubric, served behind FastAPI with a minimal trace-rendering frontend.

**Architecture:** One `StateGraph` over a typed `ResearchState`. A *deterministic* Python supervisor node decides the next hop from state fields (no LLM call); three specialist nodes (researcher, summarizer, critic) each do exactly one LLM/tool call and always return to the supervisor. Every node is produced by a factory that takes its dependencies (an LLM, a search function) as arguments, so every node is unit-testable with fakes and no network.

**Tech Stack:** Python 3.12, `uv`, LangGraph, LangChain (`init_chat_model`, default `anthropic:claude-opus-5`), `tavily-python`, Pydantic v2, FastAPI + Uvicorn, `pytest`, vanilla HTML/JS frontend.

## Global Constraints

- Python **3.12** (the state schema uses `X | None` and builtin generics). Managed with `uv`.
- Default model ID is exactly `claude-opus-5`. Never append a date suffix. The model is read from `RESEARCH_MODEL` env var so it can be swapped without a code change.
- **Never** pass `temperature`, `top_p`, `top_k`, or `budget_tokens` to the model — all four return HTTP 400 on `claude-opus-5`.
- Every node function has the signature `(state: ResearchState) -> dict` and returns **only the keys it changes**.
- Every node factory takes its dependencies as parameters. No node constructs an LLM client or a Tavily client at call time.
- No test may make a network call. All LLM and search dependencies are injected fakes.
- Secrets come from environment variables only (`ANTHROPIC_API_KEY`, `TAVILY_API_KEY`). Never hardcode a key, never commit `.env`.
- Package name is `app`. Tests live in `tests/` and import `from app...`.

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | Deps, Python pin, pytest config |
| `.env.example` | Documents required env vars |
| `app/state.py` | `ResearchState` TypedDict, `Finding`, `Verdict`, `initial_state()` |
| `app/config.py` | Env-var reading, `build_llm()` |
| `app/tools.py` | `make_tavily_search()` — returns a `(query) -> list[Finding]` function |
| `app/nodes/supervisor.py` | Deterministic router node + `route_from_supervisor()` edge function |
| `app/nodes/researcher.py` | `make_researcher(llm, search)` — plans a query, searches, appends findings |
| `app/nodes/summarizer.py` | `make_summarizer(llm)` — findings → draft answer with citations |
| `app/nodes/critic.py` | `make_critic(llm)` — rubric-graded structured verdict |
| `app/graph.py` | `build_graph()` — wires nodes/edges, compiles with `InMemorySaver` |
| `app/main.py` | FastAPI app: `POST /research`, `GET /research/stream` |
| `frontend/index.html` | Single-page demo UI rendering the live trace |
| `tests/test_supervisor.py` | Routing + termination truth table |
| `tests/test_nodes.py` | Researcher / summarizer / critic with fakes |
| `tests/test_graph.py` | End-to-end: one-pass, loop, max-iterations |
| `tests/test_api.py` | FastAPI endpoints with a stubbed graph |
| `README.md` | Problem, architecture, setup, demo |

---

### Task 1: Project scaffold and state schema

**Files:**
- Create: `pyproject.toml`, `.env.example`, `app/__init__.py`, `app/nodes/__init__.py`, `tests/__init__.py`
- Create: `app/state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Finding` (TypedDict: `source: str`, `url: str`, `content: str`), `Verdict = Literal["approved", "needs_more_research", "needs_rewrite"]`, `ResearchState` (TypedDict, fields listed in Step 3), and `initial_state(question: str, max_iterations: int = 3) -> ResearchState`.

- [ ] **Step 1: Create the project skeleton**

```bash
cd /Users/deepankaracharyya/Desktop/Multi-Agent-Research-Assistant
mkdir -p app/nodes tests frontend
touch app/__init__.py app/nodes/__init__.py tests/__init__.py
```

Write `pyproject.toml`:

```toml
[project]
name = "research-assistant"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "langgraph>=0.3",
    "langchain>=0.3",
    "langchain-anthropic>=0.3",
    "tavily-python>=0.5",
    "pydantic>=2.7",
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "sse-starlette>=2.1",
    "python-dotenv>=1.0",
]

[dependency-groups]
dev = ["pytest>=8.0", "httpx>=0.27"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["app"]
```

Write `.env.example`:

```bash
# Anthropic API key — https://console.anthropic.com
ANTHROPIC_API_KEY=sk-ant-...
# Tavily search API key — https://tavily.com (free tier available)
TAVILY_API_KEY=tvly-...
# Optional overrides
RESEARCH_MODEL=claude-opus-5
RESEARCH_MAX_ITERATIONS=3
```

Append to `.gitignore`:

```
.env
.venv/
__pycache__/
```

- [ ] **Step 2: Install and verify the toolchain**

Run: `uv sync --python 3.12`
Expected: creates `.venv`, resolves all dependencies, exits 0.

- [ ] **Step 3: Write the failing test**

Create `tests/test_state.py`:

```python
from app.state import initial_state


def test_initial_state_has_empty_accumulators():
    state = initial_state("What are the tradeoffs between LangGraph and CrewAI?")
    assert state["question"] == "What are the tradeoffs between LangGraph and CrewAI?"
    assert state["search_queries"] == []
    assert state["raw_findings"] == []
    assert state["draft_answer"] == ""
    assert state["critic_feedback"] == ""
    assert state["verdict"] is None
    assert state["iteration"] == 0
    assert state["max_iterations"] == 3
    assert state["new_results_last_pass"] is True
    assert state["route"] == ""
    assert state["trace"] == []


def test_initial_state_accepts_custom_max_iterations():
    state = initial_state("Anything", max_iterations=5)
    assert state["max_iterations"] == 5
```

- [ ] **Step 4: Run the test to verify it fails**

Run: `uv run pytest tests/test_state.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.state'`

- [ ] **Step 5: Write the implementation**

Create `app/state.py`:

```python
"""Shared state for the research graph.

Accumulators (`search_queries`, `raw_findings`, `trace`) are cumulative across
loop iterations: the critic's second pass can say "you have three sources on X
but nothing on Y" only because earlier findings survive. Nodes rebuild these
lists explicitly (old + new) rather than using a reducer, so a node that runs
twice can never silently double its own output.
"""

from typing import Literal, TypedDict

Verdict = Literal["approved", "needs_more_research", "needs_rewrite"]


class Finding(TypedDict):
    source: str
    url: str
    content: str


class ResearchState(TypedDict):
    question: str
    search_queries: list[str]        # every query the researcher has tried
    raw_findings: list[Finding]      # cumulative — never overwritten
    draft_answer: str
    critic_feedback: str             # what is missing, if anything
    verdict: Verdict | None
    iteration: int                   # loop-backs so far
    max_iterations: int              # safety valve
    new_results_last_pass: bool      # False => research is exhausted
    route: str                       # supervisor's decision for this cycle
    trace: list[dict]                # append-only log of every hop


def initial_state(question: str, max_iterations: int = 3) -> ResearchState:
    return ResearchState(
        question=question,
        search_queries=[],
        raw_findings=[],
        draft_answer="",
        critic_feedback="",
        verdict=None,
        iteration=0,
        max_iterations=max_iterations,
        new_results_last_pass=True,
        route="",
        trace=[],
    )
```

- [ ] **Step 6: Run the test to verify it passes**

Run: `uv run pytest tests/test_state.py -v`
Expected: 2 passed

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .env.example .gitignore app tests
git commit -m "feat: project scaffold and ResearchState schema"
```

---

### Task 2: Deterministic supervisor and termination logic

**Files:**
- Create: `app/nodes/supervisor.py`
- Test: `tests/test_supervisor.py`

**Interfaces:**
- Consumes: `app.state.ResearchState`, `initial_state`.
- Produces: `supervisor(state: ResearchState) -> dict` (returns `route`, and when looping back also `iteration` and `verdict`, plus an appended `trace`) and `route_from_supervisor(state: ResearchState) -> str` returning one of `"researcher"`, `"summarizer"`, `"critic"`, `"__end__"`.

This is the node worth doing carefully. It makes **no LLM call** — routing is a field check, which is what makes the loop debuggable and cheap.

- [ ] **Step 1: Write the failing test**

Create `tests/test_supervisor.py`:

```python
from app.nodes.supervisor import route_from_supervisor, supervisor
from app.state import initial_state


def test_routes_to_researcher_when_no_findings():
    state = initial_state("q")
    update = supervisor(state)
    assert update["route"] == "researcher"


def test_routes_to_summarizer_when_findings_but_no_draft():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    update = supervisor(state)
    assert update["route"] == "summarizer"


def test_routes_to_critic_when_draft_but_no_verdict():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    update = supervisor(state)
    assert update["route"] == "critic"


def test_ends_when_approved():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    state["verdict"] = "approved"
    update = supervisor(state)
    assert update["route"] == "__end__"


def test_loops_back_to_researcher_and_clears_verdict():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    state["verdict"] = "needs_more_research"
    update = supervisor(state)
    assert update["route"] == "researcher"
    assert update["iteration"] == 1
    assert update["verdict"] is None


def test_loops_back_to_summarizer_on_needs_rewrite():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    state["verdict"] = "needs_rewrite"
    update = supervisor(state)
    assert update["route"] == "summarizer"
    assert update["iteration"] == 1
    assert update["verdict"] is None


def test_ends_at_max_iterations():
    state = initial_state("q", max_iterations=2)
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    state["verdict"] = "needs_more_research"
    state["iteration"] = 2
    update = supervisor(state)
    assert update["route"] == "__end__"


def test_ends_when_research_is_exhausted():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    state["verdict"] = "needs_more_research"
    state["new_results_last_pass"] = False
    update = supervisor(state)
    assert update["route"] == "__end__"


def test_exhausted_research_still_allows_a_rewrite():
    state = initial_state("q")
    state["raw_findings"] = [{"source": "s", "url": "u", "content": "c"}]
    state["draft_answer"] = "draft"
    state["verdict"] = "needs_rewrite"
    state["new_results_last_pass"] = False
    update = supervisor(state)
    assert update["route"] == "summarizer"


def test_every_decision_is_logged_to_trace():
    state = initial_state("q")
    update = supervisor(state)
    assert len(update["trace"]) == 1
    entry = update["trace"][0]
    assert entry["node"] == "supervisor"
    assert entry["route"] == "researcher"
    assert "reason" in entry


def test_route_edge_function_reads_the_route_field():
    state = initial_state("q")
    state["route"] = "critic"
    assert route_from_supervisor(state) == "critic"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_supervisor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.supervisor'`

- [ ] **Step 3: Write the implementation**

Create `app/nodes/supervisor.py`:

```python
"""Deterministic router.

Routing is a field check, not another LLM call: the critic already returns a
structured verdict, so the supervisor only has to read it. That keeps the loop
cheap, reproducible, and trivially unit-testable.
"""

from app.state import ResearchState

END_ROUTE = "__end__"


def _log(state: ResearchState, route: str, reason: str) -> list[dict]:
    return state["trace"] + [
        {
            "node": "supervisor",
            "route": route,
            "reason": reason,
            "iteration": state["iteration"],
        }
    ]


def supervisor(state: ResearchState) -> dict:
    """Decide the next hop and record why."""
    # Cold start: nothing gathered yet.
    if not state["raw_findings"]:
        return {"route": "researcher", "trace": _log(state, "researcher", "no findings yet")}

    # Findings but nothing written.
    if not state["draft_answer"]:
        return {"route": "summarizer", "trace": _log(state, "summarizer", "draft not written")}

    # A fresh draft nobody has judged.
    if state["verdict"] is None:
        return {"route": "critic", "trace": _log(state, "critic", "draft awaiting review")}

    # Exit condition 1 — the critic is satisfied.
    if state["verdict"] == "approved":
        return {"route": END_ROUTE, "trace": _log(state, END_ROUTE, "critic approved")}

    # Exit condition 2 — safety valve.
    if state["iteration"] >= state["max_iterations"]:
        return {
            "route": END_ROUTE,
            "trace": _log(state, END_ROUTE, "max_iterations reached; returning best effort"),
        }

    # Exit condition 3 — more searching cannot help.
    if state["verdict"] == "needs_more_research" and not state["new_results_last_pass"]:
        return {
            "route": END_ROUTE,
            "trace": _log(state, END_ROUTE, "last research pass found nothing new"),
        }

    # Loop back. Clearing the verdict is what forces the critic to re-judge the
    # revised work instead of the supervisor re-reading a stale decision.
    target = "researcher" if state["verdict"] == "needs_more_research" else "summarizer"
    reason = f"critic returned {state['verdict']}"
    return {
        "route": target,
        "iteration": state["iteration"] + 1,
        "verdict": None,
        "trace": _log(state, target, reason),
    }


def route_from_supervisor(state: ResearchState) -> str:
    """Conditional-edge function: the supervisor already decided."""
    return state["route"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_supervisor.py -v`
Expected: 11 passed

- [ ] **Step 5: Commit**

```bash
git add app/nodes/supervisor.py tests/test_supervisor.py
git commit -m "feat: deterministic supervisor with three exit conditions"
```

---

### Task 3: Tavily search wrapper

**Files:**
- Create: `app/tools.py`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `app.state.Finding`.
- Produces: `make_tavily_search(api_key: str, max_results: int = 5) -> Callable[[str], list[Finding]]`. The returned function takes a query string and returns a list of `Finding`. Network failures return `[]` rather than raising, so one bad query cannot kill a run.

- [ ] **Step 1: Write the failing test**

Create `tests/test_tools.py`:

```python
from app.tools import make_tavily_search


class FakeTavilyClient:
    def __init__(self, response, raises=None):
        self.response = response
        self.raises = raises
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return self.response


def test_maps_tavily_results_to_findings():
    client = FakeTavilyClient(
        {
            "results": [
                {"title": "LangGraph docs", "url": "https://a.example", "content": "Graphs."},
                {"title": "CrewAI docs", "url": "https://b.example", "content": "Crews."},
            ]
        }
    )
    search = make_tavily_search("key", max_results=2, client=client)
    findings = search("langgraph vs crewai")
    assert findings == [
        {"source": "LangGraph docs", "url": "https://a.example", "content": "Graphs."},
        {"source": "CrewAI docs", "url": "https://b.example", "content": "Crews."},
    ]
    assert client.calls[0]["query"] == "langgraph vs crewai"
    assert client.calls[0]["max_results"] == 2


def test_missing_fields_become_empty_strings():
    client = FakeTavilyClient({"results": [{"url": "https://a.example"}]})
    search = make_tavily_search("key", client=client)
    assert search("q") == [{"source": "", "url": "https://a.example", "content": ""}]


def test_search_failure_returns_no_findings():
    client = FakeTavilyClient(None, raises=RuntimeError("network down"))
    search = make_tavily_search("key", client=client)
    assert search("q") == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_tools.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.tools'`

- [ ] **Step 3: Write the implementation**

Create `app/tools.py`:

```python
"""Tavily web search, wrapped down to the shape the graph actually needs."""

import logging
from typing import Callable

from app.state import Finding

logger = logging.getLogger(__name__)


def make_tavily_search(
    api_key: str,
    max_results: int = 5,
    client=None,
) -> Callable[[str], list[Finding]]:
    """Return a `(query) -> list[Finding]` function.

    `client` exists so tests can inject a fake; production passes only the key.
    """
    if client is None:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)

    def search(query: str) -> list[Finding]:
        try:
            response = client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
            )
        except Exception:
            # One dud query must not end the run — the supervisor's
            # "no new results" exit condition handles a persistently empty search.
            logger.exception("Tavily search failed for query %r", query)
            return []

        return [
            Finding(
                source=item.get("title", ""),
                url=item.get("url", ""),
                content=item.get("content", ""),
            )
            for item in response.get("results", [])
        ]

    return search
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_tools.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add app/tools.py tests/test_tools.py
git commit -m "feat: Tavily search wrapper returning Finding records"
```

---

### Task 4: Researcher node

**Files:**
- Create: `app/nodes/researcher.py`
- Modify: `tests/test_nodes.py` (create)

**Interfaces:**
- Consumes: `app.state.ResearchState`, `Finding`; the `(query) -> list[Finding]` callable from Task 3.
- Produces: `make_researcher(llm, search) -> Callable[[ResearchState], dict]`. `llm` must support `.with_structured_output(SearchPlan)`. The node returns `search_queries`, `raw_findings`, `new_results_last_pass`, and `trace`. Also exports the Pydantic model `SearchPlan` with field `queries: list[str]`.

The node dedupes new findings by URL against everything already gathered, and sets `new_results_last_pass=False` when a pass adds nothing — that is the third exit condition's input.

- [ ] **Step 1: Write the failing test**

Create `tests/test_nodes.py`:

```python
from app.nodes.researcher import SearchPlan, make_researcher
from app.state import initial_state


class FakeStructuredLLM:
    """Stands in for `llm.with_structured_output(Model)`."""

    def __init__(self, results):
        self.results = list(results)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.results.pop(0)


class FakeLLM:
    def __init__(self, results):
        self.structured = FakeStructuredLLM(results)
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self.structured


def test_researcher_records_queries_and_findings():
    llm = FakeLLM([SearchPlan(queries=["langgraph tradeoffs", "crewai tradeoffs"])])
    hits = {
        "langgraph tradeoffs": [{"source": "A", "url": "https://a.example", "content": "a"}],
        "crewai tradeoffs": [{"source": "B", "url": "https://b.example", "content": "b"}],
    }
    node = make_researcher(llm, lambda q: hits[q])

    update = node(initial_state("q"))

    assert update["search_queries"] == ["langgraph tradeoffs", "crewai tradeoffs"]
    assert [f["url"] for f in update["raw_findings"]] == [
        "https://a.example",
        "https://b.example",
    ]
    assert update["new_results_last_pass"] is True
    assert update["trace"][-1]["node"] == "researcher"


def test_researcher_keeps_prior_findings_and_dedupes_by_url():
    llm = FakeLLM([SearchPlan(queries=["second pass"])])
    existing = {"source": "A", "url": "https://a.example", "content": "a"}
    node = make_researcher(
        llm,
        lambda q: [
            existing,
            {"source": "C", "url": "https://c.example", "content": "c"},
        ],
    )

    state = initial_state("q")
    state["raw_findings"] = [existing]
    state["search_queries"] = ["first pass"]
    update = node(state)

    assert update["search_queries"] == ["first pass", "second pass"]
    assert [f["url"] for f in update["raw_findings"]] == [
        "https://a.example",
        "https://c.example",
    ]
    assert update["new_results_last_pass"] is True


def test_researcher_flags_a_pass_that_found_nothing_new():
    llm = FakeLLM([SearchPlan(queries=["dead end"])])
    existing = {"source": "A", "url": "https://a.example", "content": "a"}
    node = make_researcher(llm, lambda q: [existing])

    state = initial_state("q")
    state["raw_findings"] = [existing]
    update = node(state)

    assert update["raw_findings"] == [existing]
    assert update["new_results_last_pass"] is False


def test_researcher_prompt_carries_critic_feedback_on_a_second_pass():
    llm = FakeLLM([SearchPlan(queries=["fill the gap"])])
    node = make_researcher(llm, lambda q: [])

    state = initial_state("q")
    state["raw_findings"] = [{"source": "A", "url": "https://a.example", "content": "a"}]
    state["critic_feedback"] = "Nothing on pricing."
    node(state)

    assert "Nothing on pricing." in llm.structured.prompts[0]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.researcher'`

- [ ] **Step 3: Write the implementation**

Create `app/nodes/researcher.py`:

```python
"""Researcher node: plan search queries, run them, accumulate findings."""

from typing import Callable

from pydantic import BaseModel, Field

from app.state import Finding, ResearchState

MAX_QUERIES_PER_PASS = 3

PROMPT = """You are a research planner. Produce up to {max_queries} web search \
queries that will make progress on the question below.

Question: {question}

Queries already tried (do not repeat them):
{tried}

Sources already gathered:
{sources}

Feedback from the reviewer about what is still missing (may be empty):
{feedback}

Return only the queries. Each one must target a distinct gap."""


class SearchPlan(BaseModel):
    queries: list[str] = Field(description="Web search queries to run next.")


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "(none)"


def make_researcher(llm, search: Callable[[str], list[Finding]]):
    planner = llm.with_structured_output(SearchPlan)

    def researcher(state: ResearchState) -> dict:
        prompt = PROMPT.format(
            max_queries=MAX_QUERIES_PER_PASS,
            question=state["question"],
            tried=_bullets(state["search_queries"]),
            sources=_bullets([f"{f['source']} ({f['url']})" for f in state["raw_findings"]]),
            feedback=state["critic_feedback"] or "(none yet)",
        )
        plan = planner.invoke(prompt)
        queries = plan.queries[:MAX_QUERIES_PER_PASS]

        seen_urls = {f["url"] for f in state["raw_findings"]}
        new_findings: list[Finding] = []
        for query in queries:
            for finding in search(query):
                if finding["url"] in seen_urls:
                    continue
                seen_urls.add(finding["url"])
                new_findings.append(finding)

        return {
            "search_queries": state["search_queries"] + queries,
            "raw_findings": state["raw_findings"] + new_findings,
            "new_results_last_pass": bool(new_findings),
            "trace": state["trace"]
            + [
                {
                    "node": "researcher",
                    "queries": queries,
                    "new_findings": len(new_findings),
                    "total_findings": len(state["raw_findings"]) + len(new_findings),
                }
            ],
        }

    return researcher
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add app/nodes/researcher.py tests/test_nodes.py
git commit -m "feat: researcher node with URL dedupe and exhaustion signal"
```

---

### Task 5: Summarizer node

**Files:**
- Create: `app/nodes/summarizer.py`
- Modify: `tests/test_nodes.py`

**Interfaces:**
- Consumes: `app.state.ResearchState`.
- Produces: `make_summarizer(llm) -> Callable[[ResearchState], dict]`. `llm` must support `.invoke(prompt)` returning an object with a `.content` string. The node returns `draft_answer` and `trace`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_nodes.py`:

```python
from app.nodes.summarizer import make_summarizer


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChatLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return FakeMessage(self.replies.pop(0))


def test_summarizer_writes_the_draft_answer():
    llm = FakeChatLLM(["LangGraph gives you cycles [1]."])
    node = make_summarizer(llm)

    state = initial_state("q")
    state["raw_findings"] = [
        {"source": "A", "url": "https://a.example", "content": "cycles"}
    ]
    update = node(state)

    assert update["draft_answer"] == "LangGraph gives you cycles [1]."
    assert update["trace"][-1]["node"] == "summarizer"


def test_summarizer_prompt_includes_every_source_and_prior_feedback():
    llm = FakeChatLLM(["draft"])
    node = make_summarizer(llm)

    state = initial_state("q")
    state["raw_findings"] = [
        {"source": "A", "url": "https://a.example", "content": "alpha"},
        {"source": "B", "url": "https://b.example", "content": "beta"},
    ]
    state["critic_feedback"] = "Claim about pricing is unsupported."
    node(state)

    prompt = llm.prompts[0]
    assert "https://a.example" in prompt
    assert "https://b.example" in prompt
    assert "alpha" in prompt
    assert "Claim about pricing is unsupported." in prompt
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.summarizer'`

- [ ] **Step 3: Write the implementation**

Create `app/nodes/summarizer.py`:

```python
"""Summarizer node: condense the accumulated findings into a cited draft."""

from app.state import ResearchState

PROMPT = """Write an answer to the question using ONLY the sources below.

Question: {question}

Sources:
{sources}

Reviewer feedback on your previous attempt (may be empty — if present, fix it):
{feedback}

Rules:
- Cite every factual claim with the bracketed source number, e.g. [2].
- If the sources do not cover part of the question, say so explicitly instead of guessing.
- No preamble. Start with the answer."""


def _render_sources(state: ResearchState) -> str:
    if not state["raw_findings"]:
        return "(none)"
    return "\n\n".join(
        f"[{i}] {f['source']} — {f['url']}\n{f['content']}"
        for i, f in enumerate(state["raw_findings"], start=1)
    )


def make_summarizer(llm):
    def summarizer(state: ResearchState) -> dict:
        prompt = PROMPT.format(
            question=state["question"],
            sources=_render_sources(state),
            feedback=state["critic_feedback"] or "(none yet)",
        )
        draft = llm.invoke(prompt).content

        return {
            "draft_answer": draft,
            "trace": state["trace"]
            + [
                {
                    "node": "summarizer",
                    "sources_used": len(state["raw_findings"]),
                    "draft_chars": len(draft),
                }
            ],
        }

    return summarizer
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add app/nodes/summarizer.py tests/test_nodes.py
git commit -m "feat: summarizer node producing a cited draft"
```

---

### Task 6: Critic node with a rubric and a structured verdict

**Files:**
- Create: `app/nodes/critic.py`
- Modify: `tests/test_nodes.py`

**Interfaces:**
- Consumes: `app.state.ResearchState`, `Verdict`.
- Produces: `make_critic(llm) -> Callable[[ResearchState], dict]` and the Pydantic model `CriticVerdict` with fields `verdict: Literal["approved", "needs_more_research", "needs_rewrite"]` and `feedback: str`. The node returns `verdict`, `critic_feedback`, and `trace`. `llm` must support `.with_structured_output(CriticVerdict)`.

The rubric is what makes the demo interesting: an explicit checklist, judged item by item, returned as a typed field the supervisor can branch on without a second LLM call.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_nodes.py`:

```python
from app.nodes.critic import CriticVerdict, make_critic


def test_critic_approves_and_clears_feedback():
    llm = FakeLLM([CriticVerdict(verdict="approved", feedback="")])
    node = make_critic(llm)

    state = initial_state("q")
    state["draft_answer"] = "A well-cited answer [1]."
    update = node(state)

    assert update["verdict"] == "approved"
    assert update["critic_feedback"] == ""
    assert update["trace"][-1]["node"] == "critic"
    assert update["trace"][-1]["verdict"] == "approved"


def test_critic_returns_actionable_feedback_when_thin():
    llm = FakeLLM(
        [CriticVerdict(verdict="needs_more_research", feedback="No sources on pricing.")]
    )
    node = make_critic(llm)

    state = initial_state("q")
    state["draft_answer"] = "Thin answer."
    update = node(state)

    assert update["verdict"] == "needs_more_research"
    assert update["critic_feedback"] == "No sources on pricing."


def test_critic_prompt_contains_the_rubric_and_the_draft():
    llm = FakeLLM([CriticVerdict(verdict="approved", feedback="")])
    node = make_critic(llm)

    state = initial_state("Compare A and B on cost and speed")
    state["draft_answer"] = "The draft under review."
    state["raw_findings"] = [{"source": "A", "url": "https://a.example", "content": "a"}]
    node(state)

    prompt = llm.structured.prompts[0]
    assert "The draft under review." in prompt
    assert "Compare A and B on cost and speed" in prompt
    assert "unsupported" in prompt.lower()
    assert "https://a.example" in prompt


def test_critic_is_bound_to_the_structured_schema():
    llm = FakeLLM([CriticVerdict(verdict="approved", feedback="")])
    make_critic(llm)
    assert llm.schema is CriticVerdict
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.nodes.critic'`

- [ ] **Step 3: Write the implementation**

Create `app/nodes/critic.py`:

```python
"""Critic node: grade the draft against an explicit rubric.

Returns a structured verdict rather than free text so the supervisor's routing
is a field check, not another model call.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.state import ResearchState

PROMPT = """You are reviewing a research answer. Grade it against the rubric.

Question: {question}

Draft answer:
{draft}

Sources available to the writer:
{sources}

Rubric — judge each item separately:
1. Coverage: does the answer address every part of the question?
2. Support: is every factual claim traceable to one of the listed sources?
3. Citations: are bracketed citations present and pointing at real sources?
4. Substance: is the answer specific, or is it thin and generic?

Choose exactly one verdict:
- "approved" — every rubric item passes.
- "needs_more_research" — the sources do not contain what the answer needs.
- "needs_rewrite" — the sources are sufficient but the writing misuses them \
(unsupported claims, missing citations, or a part of the question left unanswered).

If not approved, `feedback` must name the specific gap — which sub-question, \
which unsupported claim. Never write generic advice like "add more detail"."""


class CriticVerdict(BaseModel):
    verdict: Literal["approved", "needs_more_research", "needs_rewrite"] = Field(
        description="The single rubric outcome."
    )
    feedback: str = Field(
        default="",
        description="What specifically is missing. Empty when approved.",
    )


def _render_sources(state: ResearchState) -> str:
    if not state["raw_findings"]:
        return "(none)"
    return "\n".join(
        f"[{i}] {f['source']} — {f['url']}"
        for i, f in enumerate(state["raw_findings"], start=1)
    )


def make_critic(llm):
    reviewer = llm.with_structured_output(CriticVerdict)

    def critic(state: ResearchState) -> dict:
        prompt = PROMPT.format(
            question=state["question"],
            draft=state["draft_answer"],
            sources=_render_sources(state),
        )
        result = reviewer.invoke(prompt)

        return {
            "verdict": result.verdict,
            "critic_feedback": result.feedback,
            "trace": state["trace"]
            + [
                {
                    "node": "critic",
                    "verdict": result.verdict,
                    "feedback": result.feedback,
                }
            ],
        }

    return critic
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add app/nodes/critic.py tests/test_nodes.py
git commit -m "feat: critic node with explicit rubric and structured verdict"
```

---

### Task 7: Config, graph assembly, and end-to-end loop tests

**Files:**
- Create: `app/config.py`, `app/graph.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: every node factory from Tasks 2–6, `app.tools.make_tavily_search`, `app.state.initial_state`.
- Produces:
  - `app/config.py`: `Settings` dataclass (`anthropic_api_key: str`, `tavily_api_key: str`, `model: str`, `max_iterations: int`), `load_settings() -> Settings`, `build_llm(settings: Settings)`.
  - `app/graph.py`: `build_graph(llm, search, checkpointer=None) -> CompiledStateGraph` and `build_default_graph() -> CompiledStateGraph`.

Invoke the compiled graph with `graph.invoke(initial_state(q), {"configurable": {"thread_id": "..."}})`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_graph.py`:

```python
from app.graph import build_graph
from app.nodes.critic import CriticVerdict
from app.nodes.researcher import SearchPlan
from app.state import initial_state


class _Message:
    def __init__(self, content):
        self.content = content


class _Bound:
    """What `with_structured_output(Schema)` returns: a queue of scripted replies."""

    def __init__(self, queue):
        self.queue = queue

    def invoke(self, prompt):
        return self.queue.pop(0)


class ScriptedLLM:
    """One fake driving both structured-output bindings and plain chat.

    `with_structured_output` hands back the queue matching the requested schema,
    so the researcher and the critic never steal each other's scripted replies.
    """

    def __init__(self, plans, verdicts, drafts):
        self.queues = {SearchPlan: list(plans), CriticVerdict: list(verdicts)}
        self.drafts = list(drafts)

    def with_structured_output(self, schema):
        return _Bound(self.queues[schema])

    def invoke(self, prompt):
        return _Message(self.drafts.pop(0))


CONFIG = {"configurable": {"thread_id": "test"}}


def test_single_pass_run_terminates_on_approval():
    llm = ScriptedLLM(
        plans=[SearchPlan(queries=["q1"])],
        verdicts=[CriticVerdict(verdict="approved", feedback="")],
        drafts=["A complete answer [1]."],
    )
    search = lambda q: [{"source": "A", "url": "https://a.example", "content": "a"}]

    result = build_graph(llm, search).invoke(initial_state("q"), CONFIG)

    assert result["verdict"] == "approved"
    assert result["draft_answer"] == "A complete answer [1]."
    assert result["iteration"] == 0
    assert [t["node"] for t in result["trace"]].count("critic") == 1


def test_critic_loop_sends_work_back_to_the_researcher():
    llm = ScriptedLLM(
        plans=[SearchPlan(queries=["q1"]), SearchPlan(queries=["q2"])],
        verdicts=[
            CriticVerdict(verdict="needs_more_research", feedback="Nothing on part two."),
            CriticVerdict(verdict="approved", feedback=""),
        ],
        drafts=["Thin answer [1].", "Complete answer [1][2]."],
    )
    hits = {
        "q1": [{"source": "A", "url": "https://a.example", "content": "a"}],
        "q2": [{"source": "B", "url": "https://b.example", "content": "b"}],
    }

    result = build_graph(llm, lambda q: hits[q]).invoke(initial_state("q"), CONFIG)

    assert result["verdict"] == "approved"
    assert result["iteration"] == 1
    assert len(result["raw_findings"]) == 2
    assert result["draft_answer"] == "Complete answer [1][2]."
    nodes = [t["node"] for t in result["trace"]]
    assert nodes.count("researcher") == 2
    assert nodes.count("critic") == 2


def test_run_stops_at_max_iterations_with_a_best_effort_answer():
    llm = ScriptedLLM(
        plans=[SearchPlan(queries=[f"q{i}"]) for i in range(1, 5)],
        verdicts=[CriticVerdict(verdict="needs_more_research", feedback="Still thin.")] * 4,
        drafts=[f"Draft {i}" for i in range(1, 5)],
    )
    counter = {"n": 0}

    def search(query):
        counter["n"] += 1
        return [
            {
                "source": f"S{counter['n']}",
                "url": f"https://s{counter['n']}.example",
                "content": "c",
            }
        ]

    result = build_graph(llm, search).invoke(initial_state("q", max_iterations=2), CONFIG)

    assert result["iteration"] == 2
    assert result["verdict"] == "needs_more_research"
    assert result["draft_answer"] != ""
    assert result["trace"][-1]["reason"].startswith("max_iterations reached")


def test_run_stops_when_search_is_exhausted():
    llm = ScriptedLLM(
        plans=[SearchPlan(queries=["q1"]), SearchPlan(queries=["q2"])],
        verdicts=[
            CriticVerdict(verdict="needs_more_research", feedback="Need more."),
            CriticVerdict(verdict="needs_more_research", feedback="Need more."),
        ],
        drafts=["Draft 1", "Draft 2"],
    )
    only_hit = [{"source": "A", "url": "https://a.example", "content": "a"}]

    result = build_graph(llm, lambda q: only_hit).invoke(
        initial_state("q", max_iterations=5), CONFIG
    )

    assert result["new_results_last_pass"] is False
    assert result["iteration"] < 5
    assert result["trace"][-1]["reason"] == "last research pass found nothing new"


def test_checkpointer_makes_a_run_replayable():
    llm = ScriptedLLM(
        plans=[SearchPlan(queries=["q1"])],
        verdicts=[CriticVerdict(verdict="approved", feedback="")],
        drafts=["Answer [1]."],
    )
    graph = build_graph(llm, lambda q: [{"source": "A", "url": "https://a.example", "content": "a"}])
    config = {"configurable": {"thread_id": "replay"}}

    graph.invoke(initial_state("q"), config)

    snapshot = graph.get_state(config)
    assert snapshot.values["verdict"] == "approved"
    assert len(list(graph.get_state_history(config))) > 1
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_graph.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.graph'`

- [ ] **Step 3: Write the config module**

Create `app/config.py`:

```python
"""Environment configuration and model construction."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "claude-opus-5"


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str
    tavily_api_key: str
    model: str
    max_iterations: int


def load_settings() -> Settings:
    missing = [
        name
        for name in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY")
        if not os.environ.get(name)
    ]
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )

    return Settings(
        anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
        tavily_api_key=os.environ["TAVILY_API_KEY"],
        model=os.environ.get("RESEARCH_MODEL", DEFAULT_MODEL),
        max_iterations=int(os.environ.get("RESEARCH_MAX_ITERATIONS", "3")),
    )


def build_llm(settings: Settings):
    """Model-agnostic construction.

    `init_chat_model` takes a `provider:model` string, so swapping providers is
    a config change. Do not pass `temperature`, `top_p`, `top_k`, or
    `budget_tokens` — all four return HTTP 400 on claude-opus-5.
    """
    from langchain.chat_models import init_chat_model

    model = settings.model
    if ":" not in model:
        model = f"anthropic:{model}"
    return init_chat_model(model, max_tokens=16000)
```

- [ ] **Step 4: Write the graph module**

Create `app/graph.py`:

```python
"""StateGraph assembly.

    supervisor ──▶ researcher ─┐
        ▲   │                  │
        │   ├──▶ summarizer ───┤
        │   │                  │
        │   ├──▶ critic ───────┘
        │   └──▶ END
        └──────────────────────┘

Specialists always return to the supervisor; only the supervisor's conditional
edge can reach END.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import build_llm, load_settings
from app.nodes.critic import make_critic
from app.nodes.researcher import make_researcher
from app.nodes.summarizer import make_summarizer
from app.nodes.supervisor import route_from_supervisor, supervisor
from app.state import ResearchState
from app.tools import make_tavily_search


def build_graph(llm, search, checkpointer=None):
    builder = StateGraph(ResearchState)

    builder.add_node("supervisor", supervisor)
    builder.add_node("researcher", make_researcher(llm, search))
    builder.add_node("summarizer", make_summarizer(llm))
    builder.add_node("critic", make_critic(llm))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "researcher": "researcher",
            "summarizer": "summarizer",
            "critic": "critic",
            "__end__": END,
        },
    )
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("summarizer", "supervisor")
    builder.add_edge("critic", "supervisor")

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def build_default_graph():
    """Production wiring: real model, real Tavily client."""
    settings = load_settings()
    return build_graph(
        llm=build_llm(settings),
        search=make_tavily_search(settings.tavily_api_key),
    )
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: all tests pass, including 5 in `tests/test_graph.py`

If `test_run_stops_at_max_iterations_with_a_best_effort_answer` errors with a LangGraph recursion limit, that is a real bug in the supervisor's exit conditions — fix the supervisor, do not raise the recursion limit.

- [ ] **Step 6: Commit**

```bash
git add app/config.py app/graph.py tests/test_graph.py
git commit -m "feat: graph assembly with checkpointing and loop termination tests"
```

---

### Task 8: FastAPI backend with a streaming endpoint

**Files:**
- Create: `app/main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `app.graph.build_default_graph`, `app.state.initial_state`.
- Produces: FastAPI `app` with `POST /research` (body `{"question": str, "max_iterations": int?}` → `{"question", "answer", "verdict", "iterations", "sources": [Finding], "trace": [dict]}`), `GET /research/stream?question=...` (SSE, one `data:` frame per node completion plus a final `event: done`), and `GET /healthz`. Exports `get_graph()` as a FastAPI dependency so tests can override it.

- [ ] **Step 1: Write the failing test**

Create `tests/test_api.py`:

```python
import json

from fastapi.testclient import TestClient

from app.main import app, get_graph


class StubGraph:
    def invoke(self, state, config):
        return {
            **state,
            "draft_answer": "Answer [1].",
            "verdict": "approved",
            "iteration": 1,
            "raw_findings": [{"source": "A", "url": "https://a.example", "content": "a"}],
            "trace": [{"node": "supervisor", "route": "researcher", "reason": "x"}],
        }

    async def astream(self, state, config, stream_mode="updates"):
        yield {"supervisor": {"route": "researcher"}}
        yield {"researcher": {"new_results_last_pass": True}}
        yield {"critic": {"verdict": "approved", "critic_feedback": ""}}


def client():
    app.dependency_overrides[get_graph] = lambda: StubGraph()
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_healthz():
    assert client().get("/healthz").json() == {"status": "ok"}


def test_research_returns_answer_verdict_sources_and_trace():
    response = client().post("/research", json={"question": "q"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Answer [1]."
    assert body["verdict"] == "approved"
    assert body["iterations"] == 1
    assert body["sources"] == [
        {"source": "A", "url": "https://a.example", "content": "a"}
    ]
    assert body["trace"][0]["node"] == "supervisor"


def test_research_rejects_an_empty_question():
    assert client().post("/research", json={"question": "   "}).status_code == 422


def test_stream_emits_one_frame_per_node_then_done():
    with client().stream("GET", "/research/stream", params={"question": "q"}) as response:
        assert response.status_code == 200
        payloads = [
            json.loads(line[len("data: ") :])
            for line in response.iter_lines()
            if line.startswith("data: ")
        ]

    assert [p["node"] for p in payloads[:3]] == ["supervisor", "researcher", "critic"]
    assert payloads[-1] == {"node": "done"}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.main'`

- [ ] **Step 3: Write the implementation**

Create `app/main.py`:

```python
"""FastAPI surface for the research graph."""

import json
import uuid
from functools import lru_cache

from fastapi import Depends, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.graph import build_default_graph
from app.state import initial_state

app = FastAPI(title="Multi-Agent Research Assistant")

# The demo frontend is a static file opened from disk, so it has a null origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_graph():
    """Built once per process; overridden in tests via dependency_overrides."""
    return build_default_graph()


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1)
    max_iterations: int = Field(default=3, ge=1, le=10)

    def cleaned_question(self) -> str:
        return self.question.strip()


def _thread_config() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/research")
def research(request: ResearchRequest, graph=Depends(get_graph)) -> dict:
    question = request.cleaned_question()
    if not question:
        # Pydantic's min_length passes on whitespace; reject it the same way.
        from fastapi import HTTPException

        raise HTTPException(status_code=422, detail="question must not be blank")

    final = graph.invoke(
        initial_state(question, max_iterations=request.max_iterations),
        _thread_config(),
    )
    return {
        "question": final["question"],
        "answer": final["draft_answer"],
        "verdict": final["verdict"],
        "iterations": final["iteration"],
        "sources": final["raw_findings"],
        "trace": final["trace"],
    }


@app.get("/research/stream")
async def research_stream(
    question: str = Query(min_length=1),
    max_iterations: int = Query(default=3, ge=1, le=10),
    graph=Depends(get_graph),
) -> StreamingResponse:
    """Server-Sent Events — one frame per node completion, so the frontend can
    render the loop as it happens."""

    async def event_source():
        state = initial_state(question.strip(), max_iterations=max_iterations)
        async for chunk in graph.astream(state, _thread_config(), stream_mode="updates"):
            for node_name, update in chunk.items():
                payload = {"node": node_name, "update": _serializable(update)}
                yield f"data: {json.dumps(payload)}\n\n"
        yield f"data: {json.dumps({'node': 'done'})}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")


def _serializable(update: dict) -> dict:
    """Trim the per-hop update to what the UI renders — full findings and the
    whole trace would repeat on every frame."""
    keep = ("route", "reason", "verdict", "critic_feedback", "queries", "new_findings",
            "total_findings", "sources_used", "draft_chars", "iteration")
    return {k: v for k, v in update.items() if k in keep}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_api.py -v`
Expected: 4 passed

- [ ] **Step 5: Smoke-test against the real API**

Requires `.env` filled in.

```bash
uv run uvicorn app.main:app --reload --port 8000
```

In another shell:

```bash
curl -s localhost:8000/healthz
curl -s -X POST localhost:8000/research \
  -H 'content-type: application/json' \
  -d '{"question":"What are the tradeoffs between LangGraph and CrewAI for multi-agent systems?"}' | head -c 2000
```

Expected: `{"status":"ok"}`, then a JSON body whose `answer` is non-empty and whose `trace` shows the supervisor's routing decisions.

- [ ] **Step 6: Commit**

```bash
git add app/main.py tests/test_api.py
git commit -m "feat: FastAPI /research and SSE /research/stream endpoints"
```

---

### Task 9: Frontend, scripted demo queries, and README

**Files:**
- Create: `frontend/index.html`, `scripts/run_demo_queries.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: the running FastAPI server at `http://localhost:8000`.
- Produces: no importable API. `scripts/run_demo_queries.py` is run directly and prints one section per demo query.

- [ ] **Step 1: Write the frontend**

Create `frontend/index.html`:

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Multi-Agent Research Assistant</title>
<style>
  body { font: 15px/1.55 system-ui, sans-serif; max-width: 46rem; margin: 2rem auto; padding: 0 1rem; }
  input { width: 100%; padding: .6rem; font: inherit; }
  button { margin-top: .5rem; padding: .5rem 1rem; font: inherit; }
  .hop { border-left: 3px solid #ccc; padding: .3rem .7rem; margin: .4rem 0; }
  .hop.supervisor { border-color: #666; }
  .hop.researcher  { border-color: #2a7; }
  .hop.summarizer  { border-color: #27a; }
  .hop.critic      { border-color: #c62; }
  .node { font-weight: 600; }
  pre { white-space: pre-wrap; background: #f6f6f6; padding: .8rem; }
</style>
</head>
<body>
<h1>Multi-Agent Research Assistant</h1>
<p>Watch the supervisor route, and the critic send thin answers back for another pass.</p>

<input id="q" placeholder="Ask a research question…"
       value="What are the tradeoffs between LangGraph and CrewAI for multi-agent systems?" />
<button id="go">Research</button>

<h2>Trace</h2>
<div id="trace"></div>

<h2>Answer</h2>
<pre id="answer">(none yet)</pre>

<script>
const API = "http://localhost:8000";
const traceEl = document.getElementById("trace");
const answerEl = document.getElementById("answer");

document.getElementById("go").onclick = () => {
  const question = document.getElementById("q").value.trim();
  if (!question) return;
  traceEl.innerHTML = "";
  answerEl.textContent = "(running…)";

  const source = new EventSource(
    `${API}/research/stream?question=${encodeURIComponent(question)}`
  );

  source.onmessage = (event) => {
    const frame = JSON.parse(event.data);
    if (frame.node === "done") {
      source.close();
      fetchFinalAnswer(question);
      return;
    }
    const div = document.createElement("div");
    div.className = `hop ${frame.node}`;
    div.innerHTML =
      `<span class="node">${frame.node}</span> ` +
      Object.entries(frame.update || {})
            .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
            .join(" · ");
    traceEl.appendChild(div);
  };

  source.onerror = () => { source.close(); answerEl.textContent = "(stream error)"; };
};

// The stream reports the loop; one POST fetches the finished answer and sources.
async function fetchFinalAnswer(question) {
  const res = await fetch(`${API}/research`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const data = await res.json();
  const sources = data.sources
    .map((s, i) => `[${i + 1}] ${s.source} — ${s.url}`)
    .join("\n");
  answerEl.textContent =
    `${data.answer}\n\n--- verdict: ${data.verdict} · loops: ${data.iterations} ---\n${sources}`;
}
</script>
</body>
</html>
```

- [ ] **Step 2: Verify the frontend end to end**

With the server running (`uv run uvicorn app.main:app --port 8000`), open `frontend/index.html` in a browser and click **Research**.
Expected: trace rows appear one at a time (`supervisor`, `researcher`, `supervisor`, `summarizer`, …), then the answer block fills in with a verdict, a loop count, and a numbered source list.

- [ ] **Step 3: Write the demo-query script**

Create `scripts/run_demo_queries.py`:

```python
"""Run the three demo queries against the real graph and print the traces.

    uv run python scripts/run_demo_queries.py

Query 1 should resolve in one pass; query 2 should trigger at least one
critic-driven loop; query 3 should hit max_iterations and return a best-effort
answer. The contrast between them is the whole point of the project.
"""

import uuid

from app.graph import build_default_graph
from app.state import initial_state

QUERIES = [
    ("single pass", "What is retrieval-augmented generation and why is it used?", 3),
    (
        "expected loop",
        "Compare LangGraph and CrewAI on both (a) control-flow expressiveness "
        "and (b) production observability tooling.",
        3,
    ),
    (
        "expected max_iterations",
        "What was the exact internal codename of the third prototype build of "
        "an unreleased 2019 hardware project at a private company?",
        2,
    ),
]


def main() -> None:
    graph = build_default_graph()
    for label, question, max_iterations in QUERIES:
        print("=" * 78)
        print(f"{label}: {question}\n")
        final = graph.invoke(
            initial_state(question, max_iterations=max_iterations),
            {"configurable": {"thread_id": str(uuid.uuid4())}},
        )
        for hop in final["trace"]:
            print("  ", hop)
        print(f"\n  verdict={final['verdict']} loops={final['iteration']} "
              f"sources={len(final['raw_findings'])}")
        print(f"\n{final['draft_answer']}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the demo script and confirm the three behaviours**

Run: `uv run python scripts/run_demo_queries.py`
Expected: query 1 ends with `verdict=approved loops=0`; query 2 shows at least one `route=researcher` hop with `reason=critic returned needs_more_research`; query 3 ends on a trace line whose `reason` starts with `max_iterations reached`.

If query 2 does not loop, tighten the critic rubric prompt rather than weakening the supervisor — a critic that approves everything is the failure this project exists to avoid.

- [ ] **Step 5: Write the README**

Replace `README.md`:

````markdown
# Multi-Agent Research Assistant

A LangGraph research assistant where a supervisor routes work between specialist
agents and a **critic loops thin answers back for another research pass**.

## Why this and not a chain

A plain LangChain chain cannot express any of the three things this does:
conditional branching on agent judgment, a genuine cycle (critic → researcher →
critic), and typed shared state that accumulates across nodes instead of a single
string threading through a pipeline.

## Architecture

```
        ┌──────────────┐
        │  Supervisor  │◀────────────┐
        └──────┬───────┘             │
               │ routes to           │
     ┌─────────┼─────────┐           │
     ▼         ▼         ▼           │
 Researcher  Summarizer  Critic ─────┘
     │                     │
     └────────►────────────┴──────► END
```

Design decisions worth the interview question:

- **The supervisor is deterministic Python, not an LLM.** The critic already
  returns a typed verdict, so routing is a field check. Cheaper, reproducible,
  and every decision is logged.
- **The critic returns a structured verdict, not free text.** A Pydantic model
  with `verdict` and `feedback`, graded against an explicit four-item rubric.
- **`raw_findings` is cumulative.** That is what makes the critic's second pass
  smarter than the first: it can say "three sources on X, nothing on Y" instead
  of starting over.
- **Three exit conditions, not one.** Approved; `iteration >= max_iterations`
  (best-effort answer, labelled); and *no new search results last pass* — the
  one that stops the loop on genuinely unanswerable questions.

## Setup

```bash
cp .env.example .env      # fill in ANTHROPIC_API_KEY and TAVILY_API_KEY
uv sync --python 3.12
uv run pytest             # all tests run offline against injected fakes
uv run uvicorn app.main:app --port 8000
```

Then open `frontend/index.html` in a browser.

## API

| Endpoint | Description |
|---|---|
| `POST /research` | `{"question": "...", "max_iterations": 3}` → answer, verdict, sources, full trace |
| `GET /research/stream?question=...` | SSE, one frame per node completion |
| `GET /healthz` | Liveness |

## Demo

```bash
uv run python scripts/run_demo_queries.py
```

Three scripted queries: one that resolves in a single pass, one that triggers a
critic-driven loop, and one that hits `max_iterations` and returns a labelled
best-effort answer. That last one matters most — it proves the safety valve works.

## What I'd do with more time

- Human-in-the-loop approval before the final answer, via LangGraph `interrupt`
  and `Command(resume=...)`.
- Swap `InMemorySaver` for a Postgres checkpointer so runs survive restarts.
- A fact-checker specialist that verifies individual claims against sources,
  rather than judging the answer holistically.
- LangSmith tracing with a shareable trace link.
- Deploy the backend (Fly.io) and frontend (Vercel) for a live demo link.
````

- [ ] **Step 6: Run the full suite one more time**

Run: `uv run pytest -v`
Expected: every test passes.

- [ ] **Step 7: Commit**

```bash
git add frontend scripts README.md
git commit -m "feat: demo frontend, scripted demo queries, and README"
```

---

## Verification

Before calling this done, all of the following must hold:

- [ ] `uv run pytest -v` — all tests pass, with no network access.
- [ ] `uv run python scripts/run_demo_queries.py` — query 1 approves in one pass, query 2 loops at least once, query 3 exits on `max_iterations`.
- [ ] `frontend/index.html` renders trace rows live and then fills in the answer.
- [ ] `.env` is untracked (`git status --porcelain | grep -c '\.env$'` returns `0`).
