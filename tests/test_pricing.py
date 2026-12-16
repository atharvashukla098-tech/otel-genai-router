import pytest

from otel_genai_router.pricing import FAST_MODEL, PRICES, STRONG_MODEL, estimate_cost


def test_strong_promo_and_standard():
    for model in (STRONG_MODEL, "gemini-3.6-flash"):
        cost = estimate_cost(model, 1_000_000, 1_000_000)
        assert cost["promo"] == pytest.approx(0.75 + 3.75)
        assert cost["standard"] == pytest.approx(1.50 + 7.50)


def test_fast_promo_equals_standard():
    cost = estimate_cost(FAST_MODEL, 1_000_000, 1_000_000)
    assert cost["promo"] == pytest.approx(0.30 + 2.50)
    assert cost["standard"] == cost["promo"]


def test_small_token_counts():
    cost = estimate_cost(STRONG_MODEL, 1000, 200)
    assert cost["promo"] == pytest.approx((1000 * 0.75 + 200 * 3.75) / 1e6)


def test_zero_tokens():
    assert estimate_cost(FAST_MODEL, 0, 0) == {"promo": 0.0, "standard": 0.0}


def test_unknown_model_raises():
    with pytest.raises(KeyError, match="no price entry"):
        estimate_cost("gemini-nope", 1, 1)


def test_all_entries_verified_official_with_source():
    for promo, standard in PRICES.values():
        for p in (promo, standard):
            assert p.verified_official is True
            assert p.source_url.startswith("https://aistudio.google.com/docs/pricing")
            assert p.retrieved == "2026-12-16"
