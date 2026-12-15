"""Price table and cost estimator.

All figures are USD per 1M tokens, estimated at published list price. None of the entries
could be confirmed on an official Google page (see ``verified_official``). Every price is
unverified until you confirm it in AI Studio, and ``verified_official`` stays ``False`` for all
entries. Confirm them at https://aistudio.google.com/docs/pricing before quoting any cost number.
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
    "https://models.litellm.ai/models/gemini-3.5-flash-lite",
    "2026-12-16",
    False,
    "Third-party sources only; no Google page confirmed it.",
)
_STRONG_PROMO = Price(
    0.75,
    3.75,
    "https://cloud.google.com/model-garden/pricing",
    "2026-12-16",
    False,
    "Promotional price through 2026-12-31 (Vertex page, not the AI Studio page).",
)
_STRONG_STANDARD = Price(
    1.50,
    7.50,
    "https://cloud.google.com/model-garden/pricing",
    "2026-12-16",
    False,
    "Standard price from 2027-01-01 (Vertex page, not the AI Studio page).",
)

# model -> (promo price, standard price)
PRICES: dict[str, tuple[Price, Price]] = {
    FAST_MODEL: (_FAST, _FAST),
    STRONG_MODEL: (_STRONG_PROMO, _STRONG_STANDARD),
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
