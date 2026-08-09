# Multi-Agent Research Assistant — Project Scope

A weekend-scoped LangGraph project: a supervisor agent routes a research query to specialist sub-agents (web search, summarizer, critic), with the critic looping the work back to research if the answer is too thin. Served behind a FastAPI backend with a minimal frontend for demoing.

## 1. What it does

A user submits a research question (e.g. "What are the tradeoffs between LangGraph and CrewAI for multi-agent systems?"). The system:

1. A **supervisor** node reads the current state and decides which specialist to call next.
2. A **researcher** node calls a web search tool (Tavily) and appends raw findings to shared state.
3. A **summarizer** node condenses raw findings into a draft answer.
4. A **critic** node evaluates the draft against the original question — checking for thinness, missing sources, or unsupported claims — and either approves it or sends it back to the researcher with specific feedback on what's missing.
5. The loop continues (bounded by a max-iteration count) until the critic approves or the limit is hit, then the final answer is returned with citations.

This is the "classic" LangGraph demo, but the reason it's worth building yourself rather than copying the tutorial is that the value is in the details: a real critic with a rubric, real loop termination logic, and a real state schema — not just four nodes wired together.

## 2. Why this is a good portfolio piece

It demonstrates the things a plain LangChain chain literally cannot express: conditional branching based on agent judgment, a genuine cycle (critic → researcher → critic), and typed shared state that accumulates across nodes rather than passing a single string through a pipeline. It's also easy to make legible to a non-technical reviewer: you can show a graph diagram, a trace of the loop happening, and a before/after (thin answer → refined answer after critique).

## 3. Architecture

### Graph structure

```
        ┌─────────────┐
        │  Supervisor  │◄────────────┐
        └──────┬───────┘             │
               │ routes to           │
     ┌─────────┼─────────┐           │
     ▼         ▼         ▼           │
 Researcher  Summarizer  Critic ──────┘
     │                     │
     │                     │ approved
     └────────►────────────┴──────► END
```

In practice this is implemented as one `StateGraph` with conditional edges:

- `supervisor` → routes to `researcher`, `summarizer`, `critic`, or `END` based on state.
- `researcher` → always returns to `supervisor`.
- `summarizer` → always returns to `supervisor`.
- `critic` → returns to `supervisor` with a verdict (`approved` / `needs_more_research` / `needs_rewrite`).
- `supervisor` reads the critic's verdict and either ends, sends back to `researcher`, or sends back to `summarizer`.

A supervisor-as-router pattern (rather than the sub-agents deciding among themselves) keeps the control flow easy to reason about and easy to explain in an interview.

### Shared state schema

```python
class ResearchState(TypedDict):
    question: str
    search_queries: list[str]       # queries the researcher has tried
    raw_findings: list[dict]        # {source, url, content} per search hit
    draft_answer: str
    critic_feedback: str            # what's missing, if anything
    verdict: Literal["approved", "needs_more_research", "needs_rewrite", None]
    iteration: int
    max_iterations: int             # loop safety valve, e.g. 3
```

Keeping `raw_findings` cumulative (not overwritten each loop) is what makes the critic's second pass actually smarter than the first — it can say "you have three sources on X but nothing on Y" instead of starting from scratch.

### Loop termination — this is the part worth doing carefully

Three exit conditions, checked by the supervisor each cycle:

- Critic verdict is `approved`.
- `iteration >= max_iterations` (return best-effort answer, clearly labeled as such).
- No new search results came back on the last research pass (avoids infinite loops on genuinely hard-to-find info).

Log every routing decision the supervisor makes — this becomes both your debugging tool and your demo material.

## 4. Tech stack (per your choices)

- **Orchestration:** LangGraph (Python)
- **LLM:** provider left open — code against LangChain's model-agnostic interface (`init_chat_model` or equivalent) so you can swap Anthropic/OpenAI/local with one config change. Default to Claude (Anthropic) for development since tool-calling reliability matters here.
- **Web search:** Tavily API (has a free tier, designed for LLM agent consumption, returns clean snippets rather than raw HTML)
- **Backend:** FastAPI, with one primary endpoint (`POST /research`) that runs the graph and returns the final state, plus optionally a streaming endpoint (`GET /research/stream`) using Server-Sent Events so the frontend can show the loop happening live
- **Frontend:** minimal — a single HTML/JS page (or a small React app if you want it to look more polished) that submits a question and renders the trace: which agent ran, what it produced, whether the critic approved
- **Persistence/tracing:** LangGraph's built-in checkpointer (even just `MemorySaver` for the weekend build) so you can replay a run — and optionally LangSmith tracing, which gives you a shareable trace link for free and is a nice thing to link from your README

## 5. Suggested file structure

```
research-assistant/
├── app/
│   ├── graph.py          # StateGraph definition, nodes, edges
│   ├── state.py          # ResearchState TypedDict
│   ├── nodes/
│   │   ├── supervisor.py
│   │   ├── researcher.py
│   │   ├── summarizer.py
│   │   └── critic.py
│   ├── tools.py          # Tavily search wrapper
│   ├── main.py           # FastAPI app, /research endpoint
│   └── config.py         # model selection, API keys via env vars
├── frontend/
│   └── index.html        # single-page demo UI
├── tests/
│   └── test_graph.py     # a few scripted queries, assert loop terminates
├── .env.example
├── requirements.txt
└── README.md
```

## 6. Build plan (weekend scope)

**Saturday — core graph**
1. Set up project, env vars, install `langgraph`, `langchain`, `tavily-python`, `fastapi`, `uvicorn`.
2. Define `ResearchState` and the four node functions as plain Python functions first (test them individually with hardcoded input before wiring into a graph).
3. Wire up the `StateGraph`: add nodes, add the conditional edge from `supervisor`, add fixed edges back from the three specialists.
4. Add `MemorySaver` checkpointing and run a few queries from a script, inspecting state after each run.
5. Write the critic prompt carefully — this is the node that makes the demo interesting. Give it an explicit rubric (does the answer cite sources, does it address every part of the question, is any claim unsupported) and have it return structured output (a Pydantic model with `verdict` and `feedback` fields) rather than free text, so the supervisor's routing logic is a straightforward field check, not another LLM call.

**Sunday — wrap it in a product**
6. Build the FastAPI endpoint, test with `curl`/Postman.
7. Build the single-page frontend — even a plain fetch-and-render page is fine; prioritize showing the trace (which agent, what happened, loop count) over visual polish.
8. Write the README: problem statement, architecture diagram (the ASCII one above rendered nicely, or a quick draw.io/Excalidraw export), a GIF of a query running with a visible critic-triggered loop, setup instructions, and a "what I'd do with more time" section (see stretch goals below) — that last section signals seniority to reviewers.
9. Record a short demo: one query that resolves in one pass, one query that triggers a loop. The contrast is the whole point of the project — make sure it's visible.

## 7. Test queries worth scripting

- One that should resolve cleanly in a single pass (broad, well-covered topic).
- One that should trigger at least one critic-driven loop (a question with two sub-parts, where the first search pass plausibly only covers one).
- One that should hit `max_iterations` and return a best-effort answer (a genuinely obscure or unanswerable question) — this proves your safety valve works, which matters more to a technical reviewer than the happy path does.

## 8. Stretch goals (if you decide to extend past the weekend)

- Human-in-the-loop: pause before returning the final answer and let a human either approve or send it back for another round, using LangGraph's `interrupt`/`Command(resume=...)`.
- Swap `MemorySaver` for a Postgres or SQLite checkpointer so runs persist across restarts.
- Add a second specialist, e.g. a "fact-checker" that cross-references specific claims against sources rather than judging the answer holistically.
- Deploy the FastAPI backend (Render/Fly.io/Railway) and the frontend (Vercel/Netlify) so the portfolio link is a live demo, not just a repo.
- Add LangSmith tracing and link a sample trace from the README — this is a very low-effort way to make the project look more "real."

## 9. What to emphasize when you talk about this project

When describing it (README, interview, LinkedIn post), lead with the design decisions rather than the fact that you used LangGraph: why the supervisor pattern instead of letting sub-agents self-route, why the critic returns structured verdicts instead of free text, why cumulative state matters for the second research pass, and why the iteration cap exists. Those choices are what separate "I followed a tutorial" from "I understand the tradeoffs," and they're exactly what a technical interviewer will ask about.