from pathlib import Path

import frontmatter
from pydantic import BaseModel, Field


class KBCard(BaseModel):
    id: str
    triggers: list[str] = Field(default_factory=list)
    spawns_topics: list[str] = Field(default_factory=list)
    title: str
    body: str
    path: Path


def _title_from(body: str, card_id: str) -> str:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return card_id.replace("-", " ").title()


def load_cards(directory: Path) -> list[KBCard]:
    """Load every card in `directory`. A malformed card is skipped, never
    fatal — a bad card must not take down a session."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    cards: list[KBCard] = []
    for path in sorted(directory.glob("*.md")):
        try:
            post = frontmatter.load(path)
            card_id = post.get("id")
            if not card_id:
                continue
            body = post.content
            cards.append(
                KBCard(
                    id=str(card_id),
                    triggers=[str(t) for t in (post.get("triggers") or [])],
                    spawns_topics=[str(t) for t in (post.get("spawns_topics") or [])],
                    title=_title_from(body, str(card_id)),
                    body=body,
                    path=path,
                )
            )
        except Exception:
            continue
    return cards


def match_cards(cards: list[KBCard], text: str, limit: int = 5) -> list[KBCard]:
    """Keyword match on triggers. Deliberately not embeddings: twenty cards
    do not justify a vector store."""
    haystack = text.lower()
    scored = [
        (sum(1 for trigger in card.triggers if trigger.lower() in haystack), card)
        for card in cards
    ]
    hits = [(score, card) for score, card in scored if score > 0]
    hits.sort(key=lambda pair: (-pair[0], pair[1].id))
    return [card for _, card in hits[:limit]]
