from types import SimpleNamespace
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
