from app.nodes.gates import parse_decision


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
