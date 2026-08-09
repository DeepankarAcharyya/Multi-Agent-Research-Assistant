from pathlib import Path
from typing import Literal, NamedTuple

from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ModelPrice(NamedTuple):
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float


# Anthropic first-party list prices, USD per million tokens.
MODEL_PRICING: dict[str, ModelPrice] = {
    "claude-opus-5": ModelPrice(5.00, 25.00),
    "claude-opus-4-8": ModelPrice(5.00, 25.00),
    "claude-sonnet-5": ModelPrice(3.00, 15.00),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00),
}

# Cache reads bill at ~0.1x the input rate; 5-minute cache writes at ~1.25x.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Local cost estimate. Unknown models cost 0.0 rather than raising —
    a pricing gap must never break a session."""
    price = MODEL_PRICING.get(model)
    if price is None:
        return 0.0
    per_token_in = price.input_per_mtok / 1_000_000
    per_token_out = price.output_per_mtok / 1_000_000
    return (
        input_tokens * per_token_in
        + output_tokens * per_token_out
        + cache_read_tokens * per_token_in * CACHE_READ_MULTIPLIER
        + cache_write_tokens * per_token_in * CACHE_WRITE_MULTIPLIER
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    tavily_api_key: str | None = None

    model: str = "claude-opus-5"
    effort: Effort = "high"
    # max_tokens caps thinking + response text together on claude-opus-5,
    # where thinking is on by default. Do not lower this without measuring.
    max_tokens: int = 16000

    docs_dir: Path = Path("docs/designs")
    runs_dir: Path = Path("runs")
    kb_dir: Path = Path("app/kb/cards")
    checkpoint_db: Path = Path("runs/checkpoints.sqlite")
    trace_enabled: bool = True
