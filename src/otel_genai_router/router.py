"""Rule-based fast/strong router.

ROUTER RULE v1 (frozen 2026-12-16, before any benchmark run)
1. task_type in {"classification", "extraction"}  -> FAST  (gemini-3.5-flash-lite)
2. task_type == "reasoning"                       -> STRONG (gemini-3.8-flash)
3. LENGTH OVERRIDE: len(prompt) > 6000 characters -> STRONG regardless of task_type
   (no prompt in prompts.jsonl exceeds this; the rule is exercised by unit tests only).
4. VALIDATION ESCALATION (fast tier only): if the fast output fails a cheap
   structural check (empty output; for extraction: not parseable JSON or fails the
   prompt's jsonschema; for classification: not exactly one label from the allowed
   set after strip/lower), re-ask the STRONG model once. The full grader and the
   answer key are never consulted by the router.
5. RATE LIMITS / SERVER ERRORS (429, 5xx): retry the same model with exponential
   backoff, max 4 retries, delays 2s,4s,8s,16s (+-20% jitter, cap 60s). If still
   failing, fall back once to the OTHER tier (arm B only). Persistent failure is
   recorded as a failed call.
Arms: A = always strong (retries only, no fallback). B = rules 1-5.
      C = always fast (retries only, no fallback, no escalation).
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from otel_genai_router.pricing import FAST_MODEL, STRONG_MODEL
from otel_genai_router.providers.base import DailyQuotaExhausted, ProviderError, Response
from otel_genai_router.tracer import traced_call

ROUTER_RULE_VERSION = "v1"
LENGTH_OVERRIDE_CHARS = 6000
FAST_TASKS = {"classification", "extraction"}
ARMS = ("A", "B", "C", "D")
ARM_D_THINKING_LEVEL = "LOW"
ARM_D_DEFINITION = (
    "Arm D = always strong (retries only, no fallback, no escalation) with thinking_level set "
    "to the lowest level documented as supported for gemini-3.8-flash (LOW; MINIMAL is "
    "documented as rejected). Override with env ROUTER_ARM_D_THINKING_LEVEL."
)


def models_from_env() -> dict[str, str]:
    return {
        "fast": os.environ.get("ROUTER_FAST_MODEL", FAST_MODEL),
        "strong": os.environ.get("ROUTER_STRONG_MODEL", STRONG_MODEL),
    }


def arm_d_thinking_level_from_env() -> str:
    return os.environ.get("ROUTER_ARM_D_THINKING_LEVEL") or ARM_D_THINKING_LEVEL


def choose_tier(task_type: str, prompt: str) -> str:
    """Rules 1-3: return "fast" or "strong"."""
    if task_type not in FAST_TASKS and task_type != "reasoning":
        raise ValueError(f"unknown task_type {task_type!r}")
    if len(prompt) > LENGTH_OVERRIDE_CHARS or task_type == "reasoning":
        return "strong"
    return "fast"


@dataclass
class RouterConfig:
    max_retries: int = 4
    base_delay: float = 2.0
    factor: float = 2.0
    cap: float = 60.0
    jitter: float = 0.2
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=random.Random)

    def delay(self, retry_index: int) -> float:
        base = min(self.base_delay * self.factor**retry_index, self.cap)
        scale = 1 + self.jitter * (2 * self.rng.random() - 1)
        return min(base * scale, self.cap)


def call_with_backoff(fn: Callable[[], Response], config: RouterConfig, stats: dict) -> Response:
    """Rule 5: retry retryable ProviderErrors with exponential backoff, then re-raise."""
    retries = 0
    while True:
        try:
            return fn()
        except ProviderError as exc:
            if exc.code == 429:
                stats["http_429"] = stats.get("http_429", 0) + 1
            if not exc.retryable or retries >= config.max_retries:
                raise
            config.sleep(config.delay(retries))
            retries += 1
            stats["retries"] = retries


@dataclass
class Attempt:
    model: str
    route: str
    tier: str
    response: Response | None
    error: ProviderError | None
    retries: int
    http_429: int
    fallback: bool = False
    fallback_reason: str | None = None
    thinking_level: str | None = None
    trace_id: str | None = None
    total_latency_ms: float | None = None


@dataclass
class RouterResult:
    arm: str
    attempts: list[Attempt]

    @property
    def final(self) -> Attempt:
        return self.attempts[-1]

    @property
    def ok(self) -> bool:
        return self.final.response is not None


def run_router(
    provider,
    prompt: str,
    task_type: str,
    *,
    arm: str,
    validator: Callable[[str], bool] | None = None,
    tracer=None,
    config: RouterConfig | None = None,
    models: dict[str, str] | None = None,
    arm_d_thinking_level: str | None = None,
    run_id: str | None = None,
    prompt_id: str | None = None,
    repeat: int | None = None,
) -> RouterResult:
    """Run one prompt under arm A (always strong), B (rules 1-5), C (always fast) or D."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    config = config or RouterConfig()
    models = models or models_from_env()
    attempts: list[Attempt] = []
    level = (arm_d_thinking_level or arm_d_thinking_level_from_env()) if arm == "D" else None

    def attempt(tier: str, route: str, fallback: bool = False, reason: str | None = None):
        stats: dict = {}
        resp = err = None
        try:
            resp = traced_call(
                provider,
                models[tier],
                prompt,
                route=route,
                tier=tier,
                arm=arm,
                tracer=tracer,
                call_wrapper=lambda fn: call_with_backoff(fn, config, stats),
                stats=stats,
                fallback=fallback,
                fallback_reason=reason,
                thinking_level=level,
                run_id=run_id,
                prompt_id=prompt_id,
                repeat=repeat,
            )
        except DailyQuotaExhausted:
            raise  # no retry, no fallback: the caller must stop and leave the key pending
        except ProviderError as exc:
            err = exc
        item = Attempt(
            models[tier],
            route,
            tier,
            resp,
            err,
            stats.get("retries", 0),
            stats.get("http_429", 0),
            fallback,
            reason,
            level,
            stats.get("trace_id"),
            stats.get("total_no_pacing_ms"),
        )
        attempts.append(item)
        return item

    if arm in ("A", "D"):
        tier = "strong"
    elif arm == "C":
        tier = "fast"
    else:
        tier = choose_tier(task_type, prompt)
    first = attempt(tier, tier)
    if arm != "B":
        return RouterResult(arm, attempts)

    if first.error is not None and first.error.retryable:
        other = "fast" if tier == "strong" else "strong"
        attempt(other, other, fallback=True, reason=f"provider_error_{first.error.code}")
    elif first.response is not None and tier == "fast":
        text = first.response.text
        if not text.strip() or (validator is not None and not validator(text)):
            attempt("strong", "strong", fallback=True, reason="validation_escalation")
    return RouterResult(arm, attempts)
