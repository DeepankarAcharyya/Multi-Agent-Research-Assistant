from app.config import MODEL_PRICING, Settings, cost_usd


def test_default_model_is_opus_5(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    settings = Settings()
    assert settings.model == "claude-opus-5"
    assert settings.max_tokens >= 16000


def test_cost_usd_uses_per_mtok_rates():
    # claude-opus-5: $5 per MTok input, $25 per MTok output
    assert cost_usd("claude-opus-5", 1_000_000, 0) == 5.0
    assert cost_usd("claude-opus-5", 0, 1_000_000) == 25.0


def test_cost_usd_prices_cache_reads_at_one_tenth():
    assert cost_usd("claude-opus-5", 0, 0, cache_read_tokens=1_000_000) == 0.5


def test_cost_usd_prices_cache_writes_at_1_25x():
    assert cost_usd("claude-opus-5", 0, 0, cache_write_tokens=1_000_000) == 6.25


def test_cost_usd_unknown_model_is_zero_not_an_error():
    assert cost_usd("some-future-model", 1_000_000, 1_000_000) == 0.0


def test_pricing_table_covers_the_models_we_offer():
    for model_id in ("claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"):
        assert model_id in MODEL_PRICING
