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
