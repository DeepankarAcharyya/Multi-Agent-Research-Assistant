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
