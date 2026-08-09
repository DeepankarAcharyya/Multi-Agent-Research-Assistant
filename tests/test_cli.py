import pytest

from app.cli import format_turn, run_repl
from app.session import TurnResult
from app.state import Option, Topic


def turn(**overrides) -> TurnResult:
    base = dict(session_id="s1", awaiting="topic_decision", prompt="Pick one", doc_path="d.md")
    return TurnResult(**{**base, **overrides})


def test_format_turn_lists_options_with_the_recommendation_and_consequence():
    result = turn(
        options=[Option(name="Postgres", pros=["durable"], cons=["ops"], when_to_pick="w"),
                 Option(name="SQLite", pros=["simple"], cons=["one writer"], when_to_pick="w")],
        consequence="8 workers contend on the writer lock",
    )
    text = format_turn(result)
    assert "Postgres" in text and "SQLite" in text
    assert "durable" in text
    assert "writer lock" in text


def test_format_turn_renders_the_agenda_for_approval():
    result = turn(awaiting="agenda_approval",
                  agenda=[Topic(id="a", title="Constraints", why_it_matters="scale")])
    text = format_turn(result)
    assert "Constraints" in text
    assert "drop" in text.lower()


def test_format_turn_shows_the_challenge():
    text = format_turn(turn(awaiting="challenge_response", challenge="writer lock contention"))
    assert "writer lock contention" in text


def test_format_turn_announces_the_document_when_finalized():
    text = format_turn(turn(awaiting="none", finalized=True, doc_path="docs/designs/x.md"))
    assert "docs/designs/x.md" in text


class FakeService:
    def __init__(self, script):
        self.script = list(script)
        self.inputs = []

    def start(self, objective):
        self.inputs.append(("start", objective))
        return self.script.pop(0)

    def resume(self, session_id, user_input):
        self.inputs.append(("resume", user_input))
        return self.script.pop(0)


def test_run_repl_drives_until_finalized():
    service = FakeService([
        turn(awaiting="agenda_approval"),
        turn(awaiting="topic_decision"),
        turn(awaiting="none", finalized=True),
    ])
    replies = iter(["ok", "Postgres because reasons"])
    written: list[str] = []
    session_id = run_repl(service, lambda _p: next(replies), written.append, objective="Build X")

    assert session_id == "s1"
    assert service.inputs == [
        ("start", "Build X"),
        ("resume", "ok"),
        ("resume", "Postgres because reasons"),
    ]
    assert any("finalized" in line.lower() or "d.md" in line for line in written)


def test_run_repl_asks_for_the_objective_when_not_given():
    service = FakeService([turn(awaiting="none", finalized=True)])
    prompts: list[str] = []

    def read(prompt):
        prompts.append(prompt)
        return "Build a shortener"

    run_repl(service, read, lambda _l: None)
    assert "what are we building" in prompts[0].lower()
    assert service.inputs[0] == ("start", "Build a shortener")


@pytest.mark.parametrize("interrupt_exc", [EOFError, KeyboardInterrupt])
def test_run_repl_exits_cleanly_on_interruption(interrupt_exc):
    """Both exits must be covered: a refactor dropping either from the except
    clause would otherwise make Ctrl-C look like a crash."""
    service = FakeService([turn(awaiting="topic_decision")])

    def read(_prompt):
        raise interrupt_exc

    written: list[str] = []
    run_repl(service, read, written.append, objective="Build X")
    assert any("interrupted" in line.lower() for line in written)
