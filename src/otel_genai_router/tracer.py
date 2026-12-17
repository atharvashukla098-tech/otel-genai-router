"""``traced_call``: run one logical provider call inside an OpenTelemetry GenAI span.

Span name follows the GenAI client-inference convention ``{gen_ai.operation.name} {model}``
(spec status: Development; re-read at https://github.com/open-telemetry/semantic-conventions-genai
before quoting). Prompt and response text are never written to spans.
"""

from __future__ import annotations

import time

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from otel_genai_router.pricing import estimate_cost, price_for
from otel_genai_router.providers.base import ProviderError, Response

OPERATION = "generate_content"
PROVIDER_NAME = "gcp.gemini"


def traced_call(
    provider,
    model: str,
    prompt: str,
    *,
    route: str,
    tier: str,
    arm: str | None = None,
    temperature: float = 0.0,
    tracer=None,
    call_wrapper=None,
    stats: dict | None = None,
    fallback: bool = False,
    fallback_reason: str | None = None,
    thinking_level: str | None = None,
    run_id: str | None = None,
    prompt_id: str | None = None,
    repeat: int | None = None,
) -> Response:
    """Call ``provider.generate`` inside a span and return the response with cost and latency.

    ``call_wrapper(fn)`` may wrap the single-attempt ``fn`` (the router passes its backoff loop).
    ``stats`` is a dict the wrapper updates: ``retries`` and ``http_429``. The tracer records
    ``router.latency_ms`` (last request duration; uses ``provider.last_request_ms`` when present
    to exclude benchmark pacing waits) and ``router.total_ms`` (entire span wall clock including
    any retries, backoff sleeps, and wrapper waits). ``stats['total_no_pacing_ms']`` records total
    span duration minus any ``provider.total_wait_ms`` pacing wait.
    """
    price_for(model)  # unknown model raises before any call is made
    tracer = tracer or trace.get_tracer("otel_genai_router")
    stats = stats if stats is not None else {}
    stats.setdefault("retries", 0)
    stats.setdefault("http_429", 0)
    timing = {"last_ms": 0.0}
    wait_before = float(getattr(provider, "total_wait_ms", 0.0) or 0.0)

    def attempt() -> Response:
        start = time.perf_counter()
        try:
            if thinking_level is None:
                return provider.generate(model, prompt, temperature=temperature)
            return provider.generate(
                model, prompt, temperature=temperature, thinking_level=thinking_level
            )
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            req_ms = getattr(provider, "last_request_ms", None)
            timing["last_ms"] = float(req_ms) if req_ms is not None else elapsed_ms

    with tracer.start_as_current_span(f"{OPERATION} {model}", kind=SpanKind.CLIENT) as span:
        trace_id = format(span.get_span_context().trace_id, "032x")
        stats["trace_id"] = trace_id
        span.set_attribute("gen_ai.operation.name", OPERATION)
        span.set_attribute("gen_ai.provider.name", PROVIDER_NAME)
        span.set_attribute("gen_ai.request.model", model)
        span.set_attribute("gen_ai.request.temperature", float(temperature))
        span.set_attribute("router.route", route)
        span.set_attribute("router.tier", tier)
        if arm is not None:
            span.set_attribute("router.arm", arm)
        if run_id is not None:
            span.set_attribute("router.run_id", run_id)
        if prompt_id is not None:
            span.set_attribute("router.prompt_id", prompt_id)
        if repeat is not None:
            span.set_attribute("router.repeat", repeat)
        span.set_attribute("router.fallback", fallback)
        if thinking_level is not None:
            span.set_attribute("router.thinking_level", thinking_level)
        if fallback_reason:
            span.set_attribute("router.fallback_reason", fallback_reason)
        total_start = time.perf_counter()
        try:
            resp = call_wrapper(attempt) if call_wrapper else attempt()
        except ProviderError as exc:
            total_ms = (time.perf_counter() - total_start) * 1000
            wait_after = float(getattr(provider, "total_wait_ms", 0.0) or 0.0)
            stats["last_ms"] = timing["last_ms"]
            stats["total_ms"] = total_ms
            stats["total_no_pacing_ms"] = max(0.0, total_ms - (wait_after - wait_before))
            span.set_attribute("error.type", str(exc.code) if exc.code is not None else "network")
            span.set_attribute("router.status", "error")
            span.set_attribute("router.retry_count", stats["retries"])
            span.set_attribute("router.latency_ms", timing["last_ms"])
            span.set_attribute("router.total_ms", total_ms)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
        total_ms = (time.perf_counter() - total_start) * 1000
        wait_after = float(getattr(provider, "total_wait_ms", 0.0) or 0.0)
        stats["last_ms"] = timing["last_ms"]
        stats["total_ms"] = total_ms
        stats["total_no_pacing_ms"] = max(0.0, total_ms - (wait_after - wait_before))
        cost = estimate_cost(model, resp.input_tokens, resp.output_tokens)
        resp.cost_usd_promo = cost["promo"]
        resp.cost_usd_standard = cost["standard"]
        resp.latency_ms = timing["last_ms"]
        resp.trace_id = trace_id
        span.set_attribute("gen_ai.usage.input_tokens", resp.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", resp.output_tokens)
        if resp.reasoning_tokens:
            span.set_attribute("gen_ai.usage.reasoning.output_tokens", resp.reasoning_tokens)
        if resp.model:
            span.set_attribute("gen_ai.response.model", resp.model)
        if resp.finish_reason:
            span.set_attribute("gen_ai.response.finish_reasons", [resp.finish_reason])
        span.set_attribute("router.retry_count", stats["retries"])
        span.set_attribute("router.latency_ms", resp.latency_ms)
        span.set_attribute("router.total_ms", (time.perf_counter() - total_start) * 1000)
        span.set_attribute("router.cost_usd_estimated_promo", cost["promo"])
        span.set_attribute("router.cost_usd_estimated_standard", cost["standard"])
        span.set_attribute("router.status", "ok")
        return resp
