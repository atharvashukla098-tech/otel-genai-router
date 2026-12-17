"""Span exporters: JSONL file (no Docker needed) and optional console."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)


class JsonlSpanExporter(SpanExporter):
    """Appends one JSON line per finished span."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans) -> SpanExportResult:
        lines = [json.dumps(self._to_dict(s), default=str) for s in spans]
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS

    @staticmethod
    def _to_dict(span) -> dict:
        ctx = span.get_span_context()
        parent = span.parent
        return {
            "name": span.name,
            "trace_id": format(ctx.trace_id, "032x"),
            "span_id": format(ctx.span_id, "016x"),
            "parent_span_id": format(parent.span_id, "016x") if parent else None,
            "kind": span.kind.name,
            "start_time_unix_nano": span.start_time,
            "end_time_unix_nano": span.end_time,
            "status": {
                "code": span.status.status_code.name,
                "description": span.status.description,
            },
            "attributes": dict(span.attributes or {}),
        }

    def shutdown(self) -> None:
        pass


def setup_tracing(path, console: bool = True, otlp_endpoint: str | None = None) -> TracerProvider:
    """Build a TracerProvider writing to ``path`` (optional console and OTLP HTTP exporter)."""
    provider = TracerProvider(resource=Resource.create({"service.name": "otel-genai-router"}))
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
    if console:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    if otlp_endpoint is not None:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError as exc:
            raise RuntimeError(
                "otlp_endpoint requires the 'otlp' extra: pip install 'otel-genai-router[otlp]'"
            ) from exc
        provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    return provider
