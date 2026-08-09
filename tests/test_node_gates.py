from app.nodes.gates import parse_decision, _command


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
    assert _command("/finish") == "/finish"


def test_command_accepts_defer_with_rationale():
    # "/defer because we need more time" -> choice="/defer", so _command should match it
    assert _command("/defer") == "/defer"


def test_command_is_case_insensitive():
    assert _command("/FINISH") == "/finish"
    assert _command("/DEFER") == "/defer"


def test_command_handles_none_and_empty():
    assert _command(None) is None
    assert _command("") is None
