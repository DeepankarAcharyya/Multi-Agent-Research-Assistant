from pathlib import Path

import pytest

from app.kb.loader import KBCard, load_cards, match_cards

CARDS_DIR = Path(__file__).parent.parent / "app" / "kb" / "cards"


def write_card(directory: Path, card_id: str, triggers: list[str], spawns: list[str] = []) -> None:
    (directory / f"{card_id}.md").write_text(
        "---\n"
        f"id: {card_id}\n"
        f"triggers: [{', '.join(triggers)}]\n"
        f"spawns_topics: [{', '.join(spawns)}]\n"
        "---\n"
        f"# {card_id.replace('-', ' ').title()}\n\nBody text.\n"
    )


def test_load_cards_parses_front_matter(tmp_path):
    write_card(tmp_path, "sync-vs-async", ["background job", "webhook"], ["retry-semantics"])
    card = load_cards(tmp_path)[0]
    assert card.id == "sync-vs-async"
    assert card.triggers == ["background job", "webhook"]
    assert card.spawns_topics == ["retry-semantics"]
    assert card.title == "Sync Vs Async"
    assert "Body text." in card.body


def test_load_cards_skips_a_malformed_card_without_raising(tmp_path):
    write_card(tmp_path, "good", ["queue"])
    (tmp_path / "broken.md").write_text("no front matter here")
    assert [c.id for c in load_cards(tmp_path)] == ["good"]


def test_load_cards_on_a_missing_directory_returns_empty(tmp_path):
    assert load_cards(tmp_path / "nope") == []


def test_match_cards_scores_by_trigger_hits(tmp_path):
    write_card(tmp_path, "async", ["background job", "worker"])
    write_card(tmp_path, "cache", ["cache", "invalidation"])
    cards = load_cards(tmp_path)
    matched = match_cards(cards, "We need a background job run by a worker pool")
    assert [c.id for c in matched] == ["async"]


def test_match_cards_is_case_insensitive(tmp_path):
    write_card(tmp_path, "async", ["Background Job"])
    assert match_cards(load_cards(tmp_path), "a BACKGROUND JOB") != []


def test_match_cards_respects_the_limit_and_orders_by_score(tmp_path):
    write_card(tmp_path, "two-hits", ["queue", "worker"])
    write_card(tmp_path, "one-hit", ["queue"])
    cards = load_cards(tmp_path)
    matched = match_cards(cards, "queue and worker", limit=1)
    assert [c.id for c in matched] == ["two-hits"]


def test_match_cards_is_deterministic_on_ties(tmp_path):
    write_card(tmp_path, "b-card", ["queue"])
    write_card(tmp_path, "a-card", ["queue"])
    cards = load_cards(tmp_path)
    assert [c.id for c in match_cards(cards, "queue")] == ["a-card", "b-card"]


def test_shipped_cards_load_and_have_unique_ids():
    cards = load_cards(CARDS_DIR)
    assert len(cards) >= 6
    ids = [c.id for c in cards]
    assert len(ids) == len(set(ids))
    for card in cards:
        assert card.triggers, f"{card.id} has no triggers and can never fire"
