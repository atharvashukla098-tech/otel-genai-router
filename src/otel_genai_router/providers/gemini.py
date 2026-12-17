"""Gemini adapter using ``client.models.generate_content`` from google-genai.

``client.interactions.create`` also exists in the installed SDK (3.9.0), but its request body
is untyped (``**body``), so this adapter uses the typed ``generate_content`` call instead.

Token accounting (not confirmed against an official page; ``smoke`` prints the raw fields):
    input_tokens  = prompt_token_count
    output_tokens = candidates_token_count + thoughts_token_count
"""

from __future__ import annotations

import http.client
import importlib
import os
import re

from otel_genai_router.providers.base import DailyQuotaExhausted, ProviderError, Response


def _transport_error_types() -> tuple[type[BaseException], ...]:
    """Return stdlib and installed HTTP-client transport exception classes."""
    classes: list[type[BaseException]] = [OSError, http.client.HTTPException]
    optional = (
        ("httpx", "TransportError"),
        ("httpx2", "TransportError"),
        ("requests.exceptions", "RequestException"),
        ("urllib3.exceptions", "HTTPError"),
        ("google.auth.exceptions", "TransportError"),
    )
    for mod_name, attr in optional:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, attr, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            classes.append(cls)
    return tuple(classes)


_TRANSPORT_ERRORS = _transport_error_types()

USAGE_FIELDS = (
    "prompt_token_count",
    "candidates_token_count",
    "thoughts_token_count",
    "cached_content_token_count",
    "tool_use_prompt_token_count",
    "total_token_count",
)


def map_usage(usage) -> tuple[int, int, int, dict]:
    """Return (input_tokens, output_tokens, reasoning_tokens, raw_usage) from usage_metadata."""
    raw = {name: getattr(usage, name, None) for name in USAGE_FIELDS} if usage else {}
    prompt = raw.get("prompt_token_count") or 0
    candidates = raw.get("candidates_token_count") or 0
    thoughts = raw.get("thoughts_token_count") or 0
    return prompt, candidates + thoughts, thoughts, raw


def daily_quota_error(code, message: str, model: str) -> DailyQuotaExhausted | None:
    """Return DailyQuotaExhausted when a 429 names a per-day quota (quotaId contains PerDay)."""
    if code != 429 or "PerDay" not in message:
        return None
    match = re.search(r"retryDelay\W+(\d+(?:\.\d+)?s)", message)
    return DailyQuotaExhausted(
        code, message, model=model, retry_delay=match.group(1) if match else None
    )


class GeminiProvider:
    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set")
            from google import genai

            self._client = genai.Client(api_key=key)
        return self._client

    def generate(
        self,
        model,
        prompt,
        *,
        temperature=0.0,
        max_output_tokens=4096,
        timeout_ms=120_000,
        thinking_level=None,
    ) -> Response:
        from google.genai import errors, types

        extra = {}
        if thinking_level is not None:
            name = str(thinking_level).upper()
            if name not in types.ThinkingLevel.__members__:
                raise ValueError(f"invalid thinking_level {thinking_level!r}")
            level = types.ThinkingLevel[name]
            extra["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            http_options=types.HttpOptions(timeout=timeout_ms),
            **extra,
        )
        client = self.client
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            daily = daily_quota_error(code, f"{exc} {getattr(exc, 'details', '')}", model)
            if daily is not None:
                raise daily from exc
            raise ProviderError(code, str(exc)) from exc
        except _TRANSPORT_ERRORS as exc:
            raise ProviderError(None, f"{type(exc).__name__}: {exc}", retryable=True) from exc
        in_tok, out_tok, reasoning, raw = map_usage(getattr(resp, "usage_metadata", None))
        finish = None
        candidates = getattr(resp, "candidates", None)
        if candidates and getattr(candidates[0], "finish_reason", None) is not None:
            finish = str(getattr(candidates[0].finish_reason, "name", candidates[0].finish_reason))
        return Response(
            text=resp.text or "",
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reasoning,
            model=getattr(resp, "model_version", None),
            finish_reason=finish,
            raw_usage=raw,
        )
