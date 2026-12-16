import random

import pytest

from otel_genai_router import router
from otel_genai_router.pricing import FAST_MODEL, STRONG_MODEL
from otel_genai_router.providers.base import DailyQuotaExhausted, ProviderError, Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.router import RouterConfig, choose_tier, run_router

MODELS = {"fast": FAST_MODEL, "strong": STRONG_MODEL}


def ok(text="ok"):
    return Response(text, 10, 5)


def cfg(sleeps):
    return RouterConfig(sleep=sleeps.append, rng=random.Random(0), jitter=0.0)


def run(provider, arm, task="extraction", validator=None, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return run_router(
        provider,
        "prompt",
        task,
        arm=arm,
        validator=validator,
        config=cfg(sleeps),
        models=MODELS,
    )


def test_docstring_has_frozen_rule():
    assert "ROUTER RULE v1 (frozen 2026-12-16, before any benchmark run)" in router.__doc__
    assert "VALIDATION ESCALATION (fast tier only)" in router.__doc__


@pytest.mark.parametrize(
    ("task", "tier"),
    [("classification", "fast"), ("extraction", "fast"), ("reasoning", "strong")],
)
def test_choose_tier(task, tier):
    assert choose_tier(task, "short") == tier


def test_length_override_boundary():
    assert choose_tier("extraction", "x" * 6000) == "fast"
    assert choose_tier("extraction", "x" * 6001) == "strong"


def test_unknown_task_and_arm():
    with pytest.raises(ValueError):
        choose_tier("poetry", "x")
    with pytest.raises(ValueError):
        run(FakeProvider(), "Z")


def test_arm_routes():
    for arm, task, model in [
        ("A", "extraction", STRONG_MODEL),
        ("C", "reasoning", FAST_MODEL),
        ("B", "extraction", FAST_MODEL),
        ("B", "reasoning", STRONG_MODEL),
    ]:
        fake = FakeProvider(default=ok())
        res = run(fake, arm, task)
        assert [c["model"] for c in fake.calls] == [model]
        assert res.ok and res.final.fallback is False


def test_429_then_success_sleeps_two_seconds():
    sleeps = []
    fake = FakeProvider([ProviderError(429), ok()])
    res = run(fake, "A", sleeps=sleeps)
    assert sleeps == [2.0]
    assert res.ok and res.final.retries == 1 and res.final.http_429 == 1


def test_backoff_delays_and_bounded_retries():
    sleeps = []
    fake = FakeProvider([ProviderError(429)] * 10)
    res = run(fake, "A", sleeps=sleeps)
    assert sleeps == [2.0, 4.0, 8.0, 16.0]
    assert len(fake.calls) == 5
    assert not res.ok and res.final.error.code == 429
    assert res.final.retries == 4 and res.final.http_429 == 5


def test_delay_cap_and_jitter():
    c = RouterConfig(rng=random.Random(1), jitter=0.2)
    for i in range(10):
        assert c.delay(i) <= 60.0
    assert 1.6 <= c.delay(0) <= 2.4


def test_arm_b_falls_back_to_other_tier_after_retries():
    fake = FakeProvider([ProviderError(503)] * 5 + [ok("from-fast")])
    res = run(fake, "B", task="reasoning")
    assert [c["model"] for c in fake.calls] == [STRONG_MODEL] * 5 + [FAST_MODEL]
    assert res.ok and res.final.fallback and res.final.fallback_reason == "provider_error_503"
    assert len(res.attempts) == 2


def test_arms_a_and_c_do_not_fall_back():
    for arm in ("A", "C"):
        fake = FakeProvider([ProviderError(429)] * 5)
        res = run(fake, arm)
        assert not res.ok and len(res.attempts) == 1 and len(fake.calls) == 5


def test_non_retryable_not_retried_and_no_fallback():
    sleeps = []
    fake = FakeProvider([ProviderError(400, "bad")])
    res = run(fake, "B", sleeps=sleeps)
    assert sleeps == [] and len(fake.calls) == 1
    assert not res.ok and len(res.attempts) == 1


def test_validation_failure_escalates_once():
    fake = FakeProvider([ok("garbage"), ok("good")])
    res = run(fake, "B", validator=lambda t: t == "good")
    assert [c["model"] for c in fake.calls] == [FAST_MODEL, STRONG_MODEL]
    assert res.final.fallback_reason == "validation_escalation" and res.ok
    assert len(res.attempts) == 2


def test_escalated_output_is_not_revalidated():
    fake = FakeProvider([ok("bad"), ok("also bad")])
    res = run(fake, "B", validator=lambda t: False)
    assert len(fake.calls) == 2 and len(res.attempts) == 2


def test_empty_output_escalates_without_validator():
    fake = FakeProvider([ok("  "), ok("answer")])
    res = run(fake, "B")
    assert len(fake.calls) == 2 and res.final.response.text == "answer"


def test_valid_fast_output_not_escalated():
    fake = FakeProvider([ok("good")])
    res = run(fake, "B", validator=lambda t: True)
    assert len(fake.calls) == 1 and len(res.attempts) == 1


def test_arm_c_does_not_escalate():
    fake = FakeProvider([ok("bad")])
    res = run(fake, "C", validator=lambda t: False)
    assert len(fake.calls) == 1 and res.ok


def test_no_escalation_after_fallback_to_fast():
    fake = FakeProvider([ProviderError(429)] * 5 + [ok("bad")])
    res = run(fake, "B", task="reasoning", validator=lambda t: False)
    assert len(res.attempts) == 2 and len(fake.calls) == 6


def test_escalated_call_is_traced():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    fake = FakeProvider([ok("bad"), ok("good")])
    run_router(
        fake,
        "p",
        "extraction",
        arm="B",
        validator=lambda t: t == "good",
        tracer=tp.get_tracer("t"),
        config=cfg([]),
        models=MODELS,
    )
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[1].attributes["router.fallback_reason"] == "validation_escalation"
    assert spans[1].attributes["router.route"] == "strong"


def test_retry_count_reaches_span():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    run_router(
        FakeProvider([ProviderError(429), ok()]),
        "p",
        "reasoning",
        arm="A",
        tracer=tp.get_tracer("t"),
        config=cfg([]),
        models=MODELS,
    )
    assert exporter.get_finished_spans()[0].attributes["router.retry_count"] == 1


def test_models_from_env(monkeypatch):
    monkeypatch.setenv("ROUTER_FAST_MODEL", "f-x")
    assert router.models_from_env() == {"fast": "f-x", "strong": STRONG_MODEL}


def test_arm_d_single_strong_call_with_low_thinking():
    provider = FakeProvider(default=ok())
    result = run(provider, "D", task="classification")
    assert [(c["model"], c["thinking_level"]) for c in provider.calls] == [(STRONG_MODEL, "LOW")]
    assert len(result.attempts) == 1 and result.final.thinking_level == "LOW"


def test_arm_d_no_fallback_and_backoff_like_arm_a():
    sleeps = []
    provider = FakeProvider([ProviderError(429, "q")] * 5, default=ok())
    result = run(provider, "D", sleeps=sleeps)
    assert not result.ok and len(result.attempts) == 1
    assert len(provider.calls) == 5 and all(c["model"] == STRONG_MODEL for c in provider.calls)
    assert sleeps == [2.0, 4.0, 8.0, 16.0]


def test_arm_d_no_escalation_on_bad_output():
    provider = FakeProvider(default=ok(""))
    result = run(provider, "D", validator=lambda _t: False)
    assert len(result.attempts) == 1


def test_arm_d_level_from_env(monkeypatch):
    monkeypatch.setenv("ROUTER_ARM_D_THINKING_LEVEL", "HIGH")
    provider = FakeProvider(default=ok())
    run(provider, "D")
    assert provider.calls[0]["thinking_level"] == "HIGH"
    assert router.ARM_D_DEFINITION and router.ARMS == ("A", "B", "C", "D")


@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_daily_quota_is_not_retried_and_propagates(arm):
    sleeps = []
    fake = FakeProvider([DailyQuotaExhausted(429, "PerDay", model=STRONG_MODEL)] * 5)
    task = "reasoning" if arm != "C" else "extraction"
    with pytest.raises(DailyQuotaExhausted):
        run(fake, arm, task=task, sleeps=sleeps)
    assert len(fake.calls) == 1 and sleeps == []


def test_daily_quota_in_arm_b_does_not_fall_back_to_the_other_tier():
    fake = FakeProvider([DailyQuotaExhausted(429, "PerDay", model=STRONG_MODEL), ok("fast")])
    with pytest.raises(DailyQuotaExhausted):
        run(fake, "B", task="reasoning")
    assert [c["model"] for c in fake.calls] == [STRONG_MODEL]
