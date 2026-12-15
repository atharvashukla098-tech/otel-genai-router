"""Scripted provider for offline tests and dry runs. Makes no network calls."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

from otel_genai_router.providers.base import Response


class FakeProvider:
    """Returns queued responses or raises queued exceptions, then falls back to ``default``."""

    def __init__(self, script=None, default: Response | None = None):
        self.script = deque(script or [])
        self.default = default or Response(text="", input_tokens=0, output_tokens=0)
        self.calls: list[dict] = []

    def generate(
        self, model, prompt, *, temperature=0.0, max_output_tokens=4096, thinking_level=None
    ):
        self.calls.append(
            {
                "model": model,
                "prompt": prompt,
                "temperature": temperature,
                "thinking_level": thinking_level,
            }
        )
        item = self.script.popleft() if self.script else self.default
        if isinstance(item, BaseException):
            raise item
        return replace(item, model=item.model or model)
