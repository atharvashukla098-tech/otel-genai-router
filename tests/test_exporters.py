import json

from otel_genai_router.exporters import setup_tracing


def test_jsonl_exporter_writes_parseable_lines(tmp_path):
    path = tmp_path / "sub" / "traces.jsonl"
    provider = setup_tracing(path, console=False)
    tracer = provider.get_tracer("t")
    for i in range(2):
        with tracer.start_as_current_span(f"span {i}") as span:
            span.set_attribute("k", i)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["name"] for r in rows] == ["span 0", "span 1"]
    assert rows[1]["attributes"]["k"] == 1
    assert len(rows[0]["trace_id"]) == 32
    assert rows[0]["status"]["code"] == "UNSET"
    assert rows[0]["end_time_unix_nano"] >= rows[0]["start_time_unix_nano"]


def test_setup_tracing_otlp_endpoint_attaches_or_fails_clearly(tmp_path, monkeypatch):
    import sys
    import types

    sent = []

    class FakeOtlpExporter:
        def __init__(self, endpoint):
            sent.append(endpoint)

        def export(self, spans):
            from opentelemetry.sdk.trace.export import SpanExportResult

            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass

    fake_mod = types.ModuleType("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    fake_mod.OTLPSpanExporter = FakeOtlpExporter
    monkeypatch.setitem(
        sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", fake_mod
    )
    setup_tracing(tmp_path / "t.jsonl", console=False, otlp_endpoint="http://127.0.0.1:4318")
    assert sent == ["http://127.0.0.1:4318"]
