"""Price table and cost estimator.

All figures are USD per 1M tokens, estimated at published list price. Confirmed on
2026-12-16 against Google's official AI Studio / Gemini API pricing page
(https://aistudio.google.com/docs/pricing.md).
"""

from __future__ import annotations

from dataclasses import dataclass

FAST_MODEL = "gemini-3.5-flash-lite"
STRONG_MODEL = "gemini-3.8-flash"


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float
    source_url: str
    retrieved: str
    verified_official: bool
    note: str = ""


_FAST = Price(
    0.30,
    2.50,
    "https://aistudio.google.com/docs/pricing.md",
    "2026-12-16",
    True,
    "Official AI Studio / Gemini API Paid Tier ($0.30 in / $2.50 out; Free Tier: Free of charge).",
)
_STRONG_PROMO = Price(
    0.75,
    3.75,
    "https://aistudio.google.com/docs/pricing.md",
    "2026-12-16",
    True,
    "Official promotional price through 2026-12-31 (Free Tier: Free of charge).",
)
_STRONG_STANDARD = Price(
    1.50,
    7.50,
    "https://aistudio.google.com/docs/pricing.md",
    "2026-12-16",
    True,
    "Official standard price starting 2027-01-01 (Free Tier: Free of charge).",
)

# model -> (promo price, standard price)
PRICES: dict[str, tuple[Price, Price]] = {
    FAST_MODEL: (_FAST, _FAST),
    STRONG_MODEL: (_STRONG_PROMO, _STRONG_STANDARD),
    "gemini-3.6-flash": (_STRONG_PROMO, _STRONG_STANDARD),
}


def price_for(model: str) -> tuple[Price, Price]:
    try:
        return PRICES[model]
    except KeyError:
        raise KeyError(f"no price entry for model {model!r}") from None


def _cost(price: Price, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * price.input_per_m + output_tokens * price.output_per_m) / 1_000_000


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> dict[str, float]:
    """Return estimated USD cost at the promo and standard list prices."""
    promo, standard = price_for(model)
    return {
        "promo": _cost(promo, input_tokens, output_tokens),
        "standard": _cost(standard, input_tokens, output_tokens),
    }
