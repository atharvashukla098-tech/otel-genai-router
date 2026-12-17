import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from otel_genai_router.pricing import FAST_MODEL, STRONG_MODEL
from otel_genai_router.providers.base import ProviderError, Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.tracer import traced_call


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider.get_tracer("test")


def test_span_attributes_and_cost(spans):
    exporter, tracer = spans
    fake = FakeProvider([Response("SECRET-ANSWER", 1000, 500, reasoning_tokens=200)])
    resp = traced_call(
        fake, STRONG_MODEL, "SECRET-PROMPT", route="strong", tier="strong", arm="B", tracer=tracer
    )
    (span,) = exporter.get_finished_spans()
    a = span.attributes
    assert span.name == f"generate_content {STRONG_MODEL}"
    assert span.kind == SpanKind.CLIENT
    assert a["gen_ai.operation.name"] == "generate_content"
    assert a["gen_ai.provider.name"] == "gcp.gemini"
    assert a["gen_ai.request.model"] == STRONG_MODEL
    assert a["gen_ai.request.temperature"] == 0.0
    assert a["gen_ai.usage.input_tokens"] == 1000
    assert a["gen_ai.usage.output_tokens"] == 500
    assert a["gen_ai.usage.reasoning.output_tokens"] == 200
    assert a["router.route"] == "strong" and a["router.arm"] == "B"
    assert a["router.cost_usd_estimated_promo"] == pytest.approx((1000 * 0.75 + 500 * 3.75) / 1e6)
    assert a["router.cost_usd_estimated_standard"] == pytest.approx((1000 * 1.5 + 500 * 7.5) / 1e6)
    assert a["router.latency_ms"] >= 0 and a["router.status"] == "ok"
    assert a["router.retry_count"] == 0 and a["router.fallback"] is False
    assert resp.cost_usd_promo == a["router.cost_usd_estimated_promo"]
    assert "gen_ai.system" not in a


def test_no_prompt_or_response_text_on_span(spans):
    exporter, tracer = spans
    fake = FakeProvider([Response("SECRET-ANSWER", 1, 1)])
    traced_call(fake, FAST_MODEL, "SECRET-PROMPT", route="fast", tier="fast", tracer=tracer)
    (span,) = exporter.get_finished_spans()
    assert "SECRET" not in repr(dict(span.attributes))
    assert "router.arm" not in span.attributes


def test_zero_reasoning_tokens_omitted(spans):
    exporter, tracer = spans
    traced_call(
        FakeProvider([Response("x", 1, 1)]),
        FAST_MODEL,
        "p",
        route="fast",
        tier="fast",
        tracer=tracer,
    )
    assert "gen_ai.usage.reasoning.output_tokens" not in exporter.get_finished_spans()[0].attributes


def test_error_span_and_reraise(spans):
    exporter, tracer = spans
    fake = FakeProvider([ProviderError(429, "quota")])
    with pytest.raises(ProviderError):
        traced_call(fake, FAST_MODEL, "p", route="fast", tier="fast", tracer=tracer)
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "429"
    assert span.attributes["router.status"] == "error"


def test_unknown_model_raises_before_call(spans):
    _, tracer = spans
    fake = FakeProvider()
    with pytest.raises(KeyError):
        traced_call(fake, "gemini-nope", "p", route="fast", tier="fast", tracer=tracer)
    assert fake.calls == []


def test_call_wrapper_and_stats_recorded(spans):
    exporter, tracer = spans
    stats = {}

    def wrapper(fn):
        stats["retries"] = 2
        stats["http_429"] = 2
        return fn()

    traced_call(
        FakeProvider([Response("x", 1, 1)]),
        FAST_MODEL,
        "p",
        route="fast",
        tier="fast",
        tracer=tracer,
        call_wrapper=wrapper,
        stats=stats,
        fallback=True,
        fallback_reason="escalation",
    )
    a = exporter.get_finished_spans()[0].attributes
    assert a["router.retry_count"] == 2
    assert a["router.fallback"] is True and a["router.fallback_reason"] == "escalation"


def test_thinking_level_attribute_only_when_set(spans):
    exporter, tracer = spans
    fake = FakeProvider([Response("x", 1, 1), Response("x", 1, 1)])
    kw = {"route": "strong", "tier": "strong", "tracer": tracer}
    traced_call(fake, STRONG_MODEL, "p", thinking_level="LOW", **kw)
    traced_call(fake, STRONG_MODEL, "p", **kw)
    with_level, without = exporter.get_finished_spans()
    assert with_level.attributes["router.thinking_level"] == "LOW"
    assert "router.thinking_level" not in without.attributes
    assert [c["thinking_level"] for c in fake.calls] == ["LOW", None]


def test_correlation_ids_and_pacing_isolated_latency(spans):
    exporter, tracer = spans

    class PacingFake:
        last_request_ms = 12.5
        total_wait_ms = 500.0

        def generate(self, model, prompt, **kw):
            self.total_wait_ms += 2000.0
            return Response("ok", 5, 2)

    stats = {}
    resp = traced_call(
        PacingFake(),
        FAST_MODEL,
        "p",
        route="fast",
        tier="fast",
        arm="C",
        tracer=tracer,
        stats=stats,
        run_id="run-123",
        prompt_id="cls-01",
        repeat=1,
    )
    span = exporter.get_finished_spans()[0]
    assert span.attributes["router.run_id"] == "run-123"
    assert span.attributes["router.prompt_id"] == "cls-01"
    assert span.attributes["router.repeat"] == 1
    assert span.attributes["router.latency_ms"] == pytest.approx(12.5)
    assert span.attributes["router.total_ms"] == stats["total_ms"]
    assert resp.latency_ms == pytest.approx(12.5)
    assert resp.trace_id == stats["trace_id"] and len(resp.trace_id) == 32
    assert stats["total_no_pacing_ms"] >= 0 and stats["total_no_pacing_ms"] < 1500.0
