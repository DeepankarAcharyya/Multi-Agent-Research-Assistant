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


def test_switch_choice_treats_a_negated_mention_as_confirmation_not_a_switch():
    # "anything but SQLite" / "not Postgres" name the option only to reject
    # it. A bare substring match would read these as switching TO the named
    # option and write it into the design document and Accepted Risks.
    options = [Option(name="Postgres", pros=[], cons=[], when_to_pick=""),
               Option(name="SQLite", pros=[], cons=[], when_to_pick="")]
    assert switch_choice_from_reply("anything but SQLite", options) is None
    assert switch_choice_from_reply("not Postgres, obviously", options) is None
    assert switch_choice_from_reply("I'll take anything except SQLite", options) is None


def test_switch_choice_still_switches_on_a_plain_mention():
    # The negation guard must not swallow the ordinary switch case.
    options = [Option(name="Postgres", pros=[], cons=[], when_to_pick=""),
               Option(name="SQLite", pros=[], cons=[], when_to_pick="")]
    assert switch_choice_from_reply("let's use SQLite", options) == "SQLite"
    assert switch_choice_from_reply("fine, Postgres then", options) == "Postgres"
