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
