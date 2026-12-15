"""Arm D must not change what arms A, B and C send."""

from types import SimpleNamespace

import pytest
from google.genai import types

from otel_genai_router.pricing import FAST_MODEL, STRONG_MODEL
from otel_genai_router.providers.base import ProviderError, Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.providers.gemini import GeminiProvider
from otel_genai_router.router import RouterConfig, run_router

MODELS = {"fast": FAST_MODEL, "strong": STRONG_MODEL}


def cfg():
    return RouterConfig(sleep=lambda _s: None, jitter=0.0)


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_abc_never_pass_thinking_level(arm):
    provider = FakeProvider(default=Response("", 1, 1))  # empty output forces B to escalate
    run_router(provider, "p", "extraction", arm=arm, config=cfg(), models=MODELS)
    assert provider.calls and all(c["thinking_level"] is None for c in provider.calls)


class StubModels:
    def __init__(self):
        self.kwargs = None

    def generate_content(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(text="x", usage_metadata=None, model_version=None, candidates=[])


def test_gemini_config_has_no_thinking_config_by_default():
    client = SimpleNamespace(models=StubModels())
    GeminiProvider(client).generate("m", "p")
    assert client.models.kwargs["config"].thinking_config is None


def test_gemini_config_sets_thinking_level_low():
    client = SimpleNamespace(models=StubModels())
    GeminiProvider(client).generate("m", "p", thinking_level="low")
    config = client.models.kwargs["config"]
    assert config.thinking_config.thinking_level == types.ThinkingLevel.LOW


def test_gemini_invalid_level_raises_before_any_call():
    client = SimpleNamespace(models=StubModels())
    with pytest.raises(ValueError, match="thinking_level"):
        GeminiProvider(client).generate("m", "p", thinking_level="bogus")
    assert client.models.kwargs is None


def test_provider_error_is_still_exported():
    assert ProviderError(429).retryable
