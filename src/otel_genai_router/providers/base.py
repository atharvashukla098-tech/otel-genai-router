"""Provider interface shared by the real Gemini adapter and the offline fake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class ProviderError(Exception):
    """A failed provider call. ``code`` is the HTTP status when known."""

    def __init__(self, code: int | None, message: str = "", *, retryable: bool | None = None):
        super().__init__(f"{code}: {message}" if code is not None else message)
        self.code = code
        self.message = message
        self._retryable = retryable

    @property
    def retryable(self) -> bool:
        """Rate limits, server errors and unknown-code transport errors are retryable."""
        if self._retryable is not None:
            return self._retryable
        return self.code is None or self.code == 429 or self.code >= 500


class DailyQuotaExhausted(ProviderError):
    """A 429 for a per-day quota (quotaId contains ``PerDay``). Not retryable and never falls
    back: a retry cannot succeed before the quota resets, and a fallback would change the model."""

    def __init__(
        self,
        code: int | None = 429,
        message: str = "",
        *,
        model: str | None = None,
        retry_delay: str | None = None,
    ):
        super().__init__(code, message)
        self.model = model
        self.retry_delay = retry_delay

    @property
    def retryable(self) -> bool:
        return False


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
    trace_id: str | None = None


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
