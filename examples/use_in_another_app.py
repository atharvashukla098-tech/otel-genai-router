"""Use the router and tracer from another application.

Offline by default (fake provider). Pass ``--live`` AND set ``GEMINI_API_KEY`` to call Gemini, so
the example never spends tokens by accident.

    python examples/use_in_another_app.py
    python examples/use_in_another_app.py --live
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from otel_genai_router.exporters import setup_tracing
from otel_genai_router.pricing import FAST_MODEL
from otel_genai_router.providers.base import Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.router import choose_tier, run_router
from otel_genai_router.tracer import traced_call


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--live", action="store_true", help="call Gemini (needs GEMINI_API_KEY)")
    args = parser.parse_args(argv)
    if args.live:
        if not os.environ.get("GEMINI_API_KEY"):
            print(
                "GEMINI_API_KEY is not set; set it before using --live or omit --live.",
                file=sys.stderr,
            )
            return 2
        from otel_genai_router.providers.gemini import GeminiProvider

        provider = GeminiProvider()
    else:
        provider = FakeProvider(default=Response("ok", input_tokens=10, output_tokens=5))

    trace_path = Path(tempfile.mkdtemp(prefix="otel_example_")) / "traces.jsonl"
    tracer = setup_tracing(trace_path, console=False).get_tracer("example-app")

    # 1. One direct traced call.
    prompt = "Reply with one word: pong"
    traced_call(provider, FAST_MODEL, prompt, route="fast", tier="fast", tracer=tracer)

    # 2. One routed call (arm B applies the router rules and only escalates when a validator
    # is supplied and returns False).
    task_type = "classification"
    allowed = {"pong", "ok"}
    result = run_router(
        provider,
        prompt,
        task_type,
        arm="B",
        validator=lambda text: text.strip().lower() in allowed,
        tracer=tracer,
    )

    print(f"tier for {task_type}: {choose_tier(task_type, prompt)}")
    print(f"routed via: {result.final.route} (model {result.final.model})")
    print(f"trace file: {trace_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
