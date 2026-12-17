from types import SimpleNamespace

import pytest
from google.genai import errors

from otel_genai_router.providers.base import DailyQuotaExhausted, ProviderError, Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.providers.gemini import GeminiProvider, map_usage


class StubModels:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def generate_content(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def stub_client(result):
    return SimpleNamespace(models=StubModels(result))


def make_response():
    usage = SimpleNamespace(
        prompt_token_count=100,
        candidates_token_count=20,
        thoughts_token_count=30,
        cached_content_token_count=None,
        tool_use_prompt_token_count=None,
        total_token_count=150,
    )
    return SimpleNamespace(
        text="hello",
        usage_metadata=usage,
        model_version="m-v1",
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
    )


def test_map_usage_adds_thoughts_to_output():
    in_tok, out_tok, reasoning, raw = map_usage(make_response().usage_metadata)
    assert (in_tok, out_tok, reasoning) == (100, 50, 30)
    assert raw["total_token_count"] == 150


def test_map_usage_missing():
    assert map_usage(None) == (0, 0, 0, {})


def test_generate_maps_response_and_config():
    client = stub_client(make_response())
    resp = GeminiProvider(client).generate("gemini-x", "hi", temperature=0.0)
    assert resp.text == "hello"
    assert (resp.input_tokens, resp.output_tokens, resp.reasoning_tokens) == (100, 50, 30)
    assert resp.model == "m-v1"
    assert resp.finish_reason == "STOP"
    kw = client.models.kwargs
    assert kw["model"] == "gemini-x" and kw["contents"] == "hi"
    assert kw["config"].temperature == 0.0
    assert kw["config"].max_output_tokens == 4096


def test_api_error_maps_to_provider_error():
    exc = errors.APIError(429, {"error": {"message": "slow down", "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(ProviderError) as info:
        GeminiProvider(stub_client(exc)).generate("m", "p")
    assert info.value.code == 429
    assert info.value.retryable


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiProvider().client  # noqa: B018


def test_provider_error_retryable_rules():
    assert ProviderError(429).retryable
    assert ProviderError(503).retryable
    assert ProviderError(None, "net").retryable
    assert not ProviderError(None, "sdk bug", retryable=False).retryable
    assert not ProviderError(400).retryable


def test_fake_provider_script_and_default():
    fake = FakeProvider([ProviderError(429), Response("x", 1, 2)])
    with pytest.raises(ProviderError):
        fake.generate("m", "p")
    assert fake.generate("m", "p").text == "x"
    assert fake.generate("m", "p").text == ""
    assert len(fake.calls) == 3


def test_transport_error_maps_to_retryable_provider_error():
    httpx2 = pytest.importorskip("httpx2")

    with pytest.raises(ProviderError) as info:
        GeminiProvider(stub_client(TimeoutError("read timed out"))).generate("m", "p")
    assert info.value.code is None and info.value.retryable
    with pytest.raises(ProviderError) as info2:
        GeminiProvider(stub_client(httpx2.ReadTimeout("socket timeout"))).generate("m", "p")
    assert info2.value.code is None and info2.value.retryable


def test_unexpected_sdk_exception_propagates_without_retry():
    with pytest.raises(TypeError, match="unexpected kwarg"):
        GeminiProvider(stub_client(TypeError("unexpected kwarg"))).generate("m", "p")


DAILY_429 = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'quota', 'details': ["
    "{'violations': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}, "
    "{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '46787s'}]}}"
)


def api_error(code, message):
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


def test_daily_quota_429_raises_non_retryable_with_model_and_delay():
    exc = api_error(429, DAILY_429)
    with pytest.raises(DailyQuotaExhausted) as info:
        GeminiProvider(stub_client(exc)).generate("gemini-3.6-flash", "hi")
    err = info.value
    assert isinstance(err, ProviderError) and err.code == 429 and not err.retryable
    assert err.model == "gemini-3.6-flash" and err.retry_delay == "46787s"


def test_per_minute_429_stays_a_retryable_provider_error():
    exc = api_error(429, "GenerateRequestsPerMinutePerProjectPerModel-FreeTier exceeded")
    with pytest.raises(ProviderError) as info:
        GeminiProvider(stub_client(exc)).generate("gemini-x", "hi")
    assert not isinstance(info.value, DailyQuotaExhausted) and info.value.retryable
