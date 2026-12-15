"""One live call per model to confirm model IDs and usage fields.

Run: ``python -m otel_genai_router.smoke``. Exits with code 2 and no network access when
``GEMINI_API_KEY`` is unset. Writes ``artifacts/smoke.json`` (gitignored).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from otel_genai_router.pricing import estimate_cost
from otel_genai_router.router import models_from_env

PROMPT = "Reply with exactly one word: pong"
NO_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set. Set it in your environment and re-run; no call was made."
)


def main(out_path: str = "artifacts/smoke.json") -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2

    from otel_genai_router.providers.gemini import GeminiProvider, map_usage

    provider = GeminiProvider()
    results = []
    for tier, model in models_from_env().items():
        start = time.perf_counter()
        raw_resp = provider.client.models.generate_content(model=model, contents=PROMPT)
        latency_ms = (time.perf_counter() - start) * 1000
        in_tok, out_tok, reasoning, raw_usage = map_usage(getattr(raw_resp, "usage_metadata", None))
        row = {
            "tier": tier,
            "requested_model": model,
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
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
