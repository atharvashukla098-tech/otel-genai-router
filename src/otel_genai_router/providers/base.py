"""Provider interface shared by the real Gemini adapter and the offline fake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class ProviderError(Exception):
    """A failed provider call. ``code`` is the HTTP status when known."""

    def __init__(self, code: int | None, message: str = ""):
        super().__init__(f"{code}: {message}" if code is not None else message)
        self.code = code
        self.message = message

    @property
    def retryable(self) -> bool:
        """Rate limits and server errors are retryable; other 4xx are not."""
        return self.code is None or self.code == 429 or self.code >= 500


@dataclass
class Response:
    text: str
    input_tokens: int
    output_tokens: int  # includes reasoning tokens
    reasoning_tokens: int = 0
    model: str | None = None  # model name reported by the provider, if any
    finish_reason: str | None = None
    raw_usage: dict = field(default_factory=dict)
    # Filled in by the tracer.
    cost_usd_promo: float | None = None
    cost_usd_standard: float | None = None
    latency_ms: float | None = None


class Provider(Protocol):
    def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        thinking_level: str | None = None,
    ) -> Response: ...
