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
        """`callbacks` must live at the TOP level of the returned dict, not
        inside `configurable`: it is a top-level `RunnableConfig` key, and
        `ensure_config` copies `configurable` wholesale without lifting keys
        out of it. A handler placed under `configurable` is inert — LangGraph
        builds a callback manager with zero handlers, and no `llm`/`tool`/
        `retry` span is ever written. `tracer` is our own lookup key (pulled
        via `get_tracer`), not a `RunnableConfig` field, so it stays under
        `configurable`."""
        tracer = self._tracer_for(session_id)
        return {
            "configurable": {
                "thread_id": session_id,
                "tracer": tracer,
            },
            "callbacks": [TraceCallbackHandler(tracer, self.settings.model)],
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
