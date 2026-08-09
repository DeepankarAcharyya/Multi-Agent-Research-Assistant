import argparse
from collections.abc import Callable

from app.config import Settings
from app.session import SessionService, TurnResult

AGENDA_HELP = (
    "Reply to approve, or edit with `drop <id>` / `add <id>: <title>` "
    "(one command per line)."
)
DECISION_HELP = "Reply `<choice> because <reasoning>`. `/defer` to skip, `/finish` to end."


def format_turn(result: TurnResult) -> str:
    lines: list[str] = []

    if result.awaiting == "agenda_approval":
        lines.append("\nProposed agenda:")
        for topic in result.agenda:
            lines.append(f"  [{topic.id}] {topic.title} — {topic.why_it_matters}")
        lines.append(AGENDA_HELP)

    elif result.awaiting == "topic_decision":
        lines.append("")
        for option in result.options:
            lines.append(f"  {option.name}")
            for pro in option.pros:
                lines.append(f"    + {pro}")
            for con in option.cons:
                lines.append(f"    - {con}")
            if option.when_to_pick:
                lines.append(f"    pick when: {option.when_to_pick}")
        if result.consequence:
            lines.append(f"\n  You may have missed: {result.consequence}")
        lines.append(DECISION_HELP)

    elif result.awaiting == "challenge_response":
        lines.append(f"\n  Pushback: {result.challenge}")
        lines.append("Confirm, or name a different option.")

    elif result.awaiting == "rationale":
        lines.append(f"\n{result.prompt}")

    if result.finalized:
        lines.append(f"\nSession finalized. Design document: {result.doc_path}")

    return "\n".join(lines)


def run_repl(
    service: SessionService,
    read_line: Callable[[str], str],
    write_line: Callable[[str], None],
    objective: str | None = None,
) -> str:
    if objective is None:
        objective = read_line("Hey! So what are we building today? ").strip()

    result = service.start(objective)
    write_line(format_turn(result))

    while not result.finalized and result.awaiting != "none":
        try:
            reply = read_line("> ")
        except (EOFError, KeyboardInterrupt):
            write_line("\nSession interrupted. Resume it later with the same session id.")
            return result.session_id
        result = service.resume(result.session_id, reply)
        write_line(format_turn(result))

    return result.session_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Co-design an architecture, one decision at a time.")
    parser.add_argument("objective", nargs="?", help="What are we building?")
    args = parser.parse_args()

    service = SessionService(Settings())
    session_id = run_repl(service, input, print, objective=args.objective)
    print(f"\nsession id: {session_id}")


if __name__ == "__main__":
    main()
