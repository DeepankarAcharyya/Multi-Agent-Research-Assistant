from app.nodes.gates import challenge_gate, decision_gate, parse_decision, _command
from app.state import Option, Topic, new_state
from app.trace import MemorySink, Tracer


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


def test_command_rejects_choices_that_start_with_finish_but_are_not_the_command():
    # A real choice starting with /finish should not be misparsed as the command
    assert _command("/finished-migration") is None
    assert _command("/finalization-strategy") is None


def test_command_rejects_choices_that_start_with_defer_but_are_not_the_command():
    # A real choice starting with /defer should not be misparsed as the command
    assert _command("/deferral-strategy") is None
    assert _command("/deferred-decision") is None


def test_command_accepts_finish_alone():
    assert _command("/finish") == "/finish"


def test_command_accepts_defer_alone():
    assert _command("/defer") == "/defer"


def test_command_accepts_finish_with_rationale():
    # "/finish because we're done" -> choice="/finish", so _command should match it
    assert _command("/finish because we're done") == "/finish"


def test_command_accepts_defer_with_rationale():
    # "/defer because we need more time" -> choice="/defer", so _command should match it
    assert _command("/defer because we need more time") == "/defer"


def test_command_is_case_insensitive():
    assert _command("/FINISH") == "/finish"
    assert _command("/DEFER") == "/defer"


def test_command_handles_none_and_empty():
    assert _command(None) is None
    assert _command("") is None


def _gate_state():
    state = new_state("s", "Build a job runner with 8 workers", "x.md")
    state["topics"] = [Topic(id="a", title="Datastore", why_it_matters="w")]
    state["current_topic_id"] = "a"
    state["current_options"] = [
        Option(name="Postgres", pros=[], cons=[], when_to_pick="w"),
        Option(name="SQLite", pros=[], cons=[], when_to_pick="w"),
        Option(name="DynamoDB", pros=[], cons=[], when_to_pick="w"),
    ]
    state["current_recommendation"] = "Postgres"
    return state


def _config():
    return {"configurable": {"tracer": Tracer("s", MemorySink())}}


def test_decision_gate_reprompts_when_the_choice_is_empty(monkeypatch):
    # Finding 5 regression. parse_decision("") -> ("", ""); previously that
    # empty choice sailed through decision_gate untouched (the rationale loop
    # only checks the rationale) and the recorder silently no-op'd on it —
    # discarding a completed research/advisor cycle with no message and no
    # trace event. decision_gate must re-interrupt for the choice itself.
    calls: list[dict] = []
    replies = iter(["", "Postgres because the team already runs it"])

    def fake_interrupt(payload):
        calls.append(payload)
        return next(replies)

    monkeypatch.setattr("app.nodes.gates.interrupt", fake_interrupt)
    result = decision_gate(_gate_state(), _config())

    assert len(calls) == 2, "an empty choice must trigger a second interrupt"
    assert calls[1]["prompt"] == (
        "I didn't catch an option. Which one are you choosing? (/defer, /finish)"
    )
    assert result == {"user_choice": "Postgres", "user_rationale": "the team already runs it"}


def test_challenge_gate_switching_to_a_third_option_clears_the_stale_challenge_text(monkeypatch):
    # Finding 2 regression, verified with a 3-option fixture: the user chose
    # SQLite, the challenger pushed back with SQLite-specific text, then the
    # user switched to a third option (DynamoDB) neither the recommendation
    # nor the challenged choice. challenge_text was written about SQLite;
    # leaving it in place would attribute SQLite's risk to DynamoDB in the
    # design document's Accepted Risks section.
    state = _gate_state()
    state["user_choice"] = "SQLite"
    state["challenge_text"] = "SQLite serializes writes across your 8 workers"

    monkeypatch.setattr(
        "app.nodes.gates.interrupt", lambda payload: "let's go with DynamoDB instead"
    )
    result = challenge_gate(state, _config())

    assert result["user_choice"] == "DynamoDB"
    assert result["challenge_text"] is None


def test_challenge_gate_confirmation_leaves_choice_and_challenge_text_untouched(monkeypatch):
    state = _gate_state()
    state["user_choice"] = "SQLite"
    state["challenge_text"] = "SQLite serializes writes across your 8 workers"

    monkeypatch.setattr("app.nodes.gates.interrupt", lambda payload: "sticking with it")
    result = challenge_gate(state, _config())

    assert result == {}
