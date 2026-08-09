import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableLambda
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


class StructuredFakeChatModel(GenericFakeChatModel):
    """A real BaseChatModel double whose `.with_structured_output()` actually
    calls through `self.invoke()`.

    The stock LangChain fakes (`FakeListChatModel`, `GenericFakeChatModel`
    itself) raise NotImplementedError for `.with_structured_output()`, so
    they can't drive `call_structured`. This subclass still runs a real
    `self.invoke()` — which builds a real LangChain callback manager from
    whatever config is ambient at call time — before parsing the message
    content into the target schema. That is the one thing every other
    integration test in this suite skips by monkeypatching
    `app.nodes.*.call_structured` directly: it never exercises app/llm.py or
    the LangChain callback path at all.
    """

    def with_structured_output(self, schema, **kwargs):
        def _invoke(input, config=None, **_kwargs):
            message = self.invoke(input, config=config)
            return schema.model_validate_json(str(message.content))

        return RunnableLambda(_invoke)


def test_a_real_chat_model_turn_writes_an_llm_span_nested_under_a_node_span(tmp_path):
    """Finding 1 regression.

    `SessionService._config()` used to put `callbacks` inside the
    `configurable` dict. `callbacks` is a top-level `RunnableConfig` key;
    `ensure_config` copies `configurable` wholesale and never lifts keys out
    of it, so LangGraph built a callback manager with zero handlers and no
    `llm`/`tool`/`retry` span was ever written in a real session — the
    entire self-hosted-observability claim, silently absent.

    This bug survived because every other integration test monkeypatches
    `app.nodes.*.call_structured` and passes `model=object()`, so
    `app/llm.py` and the whole LangChain callback path never run. This test
    drives one real turn through the compiled graph with an actual
    BaseChatModel double instead, and asserts on the callback path's actual
    output: an `llm` span whose parent resolves to a `node` span.
    """
    model = StructuredFakeChatModel(messages=iter(['{"topics": []}']))
    settings = Settings(
        anthropic_api_key="k",
        docs_dir=tmp_path / "designs",
        runs_dir=tmp_path / "runs",
        checkpoint_db=tmp_path / "cp.sqlite",
    )
    service = SessionService(
        settings, checkpointer=MemorySaver(), model=model, search=ScriptedSearch()
    )
    result = service.start("Build a job runner")
    assert result.awaiting == "agenda_approval"

    trace_path = tmp_path / "runs" / result.session_id / "trace.jsonl"
    spans = [json.loads(line) for line in trace_path.read_text().splitlines()]
    by_id = {s["span_id"]: s for s in spans}

    llm_spans = [s for s in spans if s["kind"] == "llm"]
    assert llm_spans, (
        "no llm span was written — the callback handler never fired, meaning "
        "callbacks never reached LangGraph's callback manager"
    )
    assert any(
        by_id.get(s["parent_span_id"], {}).get("kind") == "node" for s in llm_spans
    ), "the llm span must be nested under a node span (e.g. agenda_builder)"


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
