"""Live smoke check: one call per model, plus one strong-model call at arm D's thinking level.

Run: ``python -m otel_genai_router.smoke``. Exits with code 2 and no network access when
``GEMINI_API_KEY`` is unset. Makes exactly 3 provider calls. Writes ``artifacts/smoke.json``
(gitignored). If the API rejects the arm D thinking level, the error text is printed and
recorded, the exit code is 1, and no other level is tried. Any failed call stops the run.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from otel_genai_router.pricing import estimate_cost
from otel_genai_router.router import arm_d_thinking_level_from_env, models_from_env

PROMPT = "Reply with exactly one word: pong"
NO_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set. Set it in your environment and re-run; no call was made."
)


def thinking_check(default_row: dict, low_row: dict | None, error: str | None = None) -> dict:
    """Compare thoughts tokens of the default and low-thinking strong calls."""
    if error is not None or low_row is None:
        return {"error": error}
    default_thoughts = default_row["reasoning_tokens"]
    low_thoughts = low_row["reasoning_tokens"]
    return {
        "default_thoughts": default_thoughts,
        "low_thoughts": low_thoughts,
        "dropped": low_thoughts < default_thoughts,
    }


def main(out_path: str = "artifacts/smoke.json") -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2

    from google.genai import types

    from otel_genai_router.providers.gemini import GeminiProvider, map_usage

    provider = GeminiProvider()
    models = models_from_env()
    level = arm_d_thinking_level_from_env()
    plan = [
        ("fast", models["fast"], None),
        ("strong", models["strong"], None),
        ("strong_low_thinking", models["strong"], level),
    ]
    results = []
    error_text = None
    for tier, model, thinking in plan:
        config_kwargs: dict = {"http_options": types.HttpOptions(timeout=120_000)}
        if thinking is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking)
            )
        kwargs = {"config": types.GenerateContentConfig(**config_kwargs)}
        start = time.perf_counter()
        try:
            raw_resp = provider.client.models.generate_content(
                model=model, contents=PROMPT, **kwargs
            )
        except Exception as exc:
            error_text = f"{tier} call (thinking_level={thinking}): {type(exc).__name__}: {exc}"
            print(f"call failed: {error_text}", file=sys.stderr)
            break
        latency_ms = (time.perf_counter() - start) * 1000
        in_tok, out_tok, reasoning, raw_usage = map_usage(getattr(raw_resp, "usage_metadata", None))
        row = {
            "tier": tier,
            "requested_model": model,
            "thinking_level": thinking,
            "model_version": getattr(raw_resp, "model_version", None),
            "text": raw_resp.text,
            "raw_usage_metadata": raw_usage,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reasoning,
            "latency_ms": round(latency_ms, 1),
            "cost_estimate_usd": estimate_cost(model, in_tok, out_tok),
        }
        results.append(row)
        print(json.dumps(row, indent=2, default=str))
    low_row = results[2] if len(results) == 3 else None
    check = thinking_check(results[1] if len(results) > 1 else {}, low_row, error_text)
    print(json.dumps({"thinking_check": check}, indent=2))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"calls": results, "thinking_check": check}, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"wrote {path}")
    return 1 if error_text is not None else 0


if __name__ == "__main__":
    sys.exit(main())
