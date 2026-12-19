import json
import struct
from pathlib import Path

import pytest

import analyze
import make_charts

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_raw_runs.jsonl"
NAMES = ["cost_vs_passrate.png", "latency_p50_p95.png", "routing_split.png"]


@pytest.fixture(scope="module")
def summary():
    return analyze.summarize(analyze.load_rows(FIXTURE))


def png_info(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    idx = data.index(b"pHYs")
    ppu_x, ppu_y, unit = struct.unpack(">IIB", data[idx + 4 : idx + 13])
    return width, height, ppu_x, ppu_y, unit


def test_three_charts_at_300_dpi(summary, tmp_path):
    paths = make_charts.make_charts(summary, tmp_path)
    assert [p.name for p in paths] == NAMES
    for path in paths:
        width, height, ppu_x, ppu_y, unit = png_info(path)
        assert (width, height) == (2400, 1500)  # 8 x 5 inches at 300 DPI
        assert unit == 1 and round(ppu_x * 0.0254) == 300 == round(ppu_y * 0.0254)


def test_fixture_charts_refused_inside_artifacts(summary):
    refused_dir = make_charts.ARTIFACTS / "fixture_charts_test_refused"
    with pytest.raises(ValueError):
        make_charts.make_charts(summary, refused_dir)
    assert not refused_dir.exists()
    with pytest.raises(ValueError):
        make_charts.make_charts(summary, make_charts.ARTIFACTS / "charts")


def test_fixture_watermark_drawn_only_for_fixture(summary, tmp_path, monkeypatch):
    texts = []
    original = make_charts.plt.Figure.text

    def spy(self, x, y, s, *a, **k):
        texts.append(s)
        return original(self, x, y, s, *a, **k)

    monkeypatch.setattr(make_charts.plt.Figure, "text", spy)
    make_charts.make_charts(summary, tmp_path / "fixture")
    assert texts.count("SYNTHETIC FIXTURE") == 3
    texts.clear()
    real = json.loads(json.dumps(summary))
    real["metadata"]["fixture"] = False
    make_charts.make_charts(real, tmp_path / "real")
    assert "SYNTHETIC FIXTURE" not in texts and len(texts) == 3


def test_cli_reads_summary_and_writes_charts(summary, tmp_path):
    src = tmp_path / "summary.json"
    src.write_text(json.dumps(summary))
    assert make_charts.main(["--summary", str(src), "--out", str(tmp_path / "c")]) == 0
    assert all((tmp_path / "c" / n).exists() for n in NAMES)
    assert make_charts.main(["--summary", str(src), "--out", str(make_charts.ARTIFACTS)]) == 2


def test_four_arm_summary_draws_three_charts(tmp_path):
    import test_analyze

    rows = [test_analyze._row(a, "LOW" if a == "D" else None) for a in "ABCD"]
    summary = analyze.summarize(rows)
    paths = make_charts.make_charts(summary, tmp_path)
    assert len(paths) == 3 and all(p.exists() for p in paths)


def test_incomplete_run_watermark_drawn_when_unmatched(tmp_path, monkeypatch):
    import test_analyze

    texts = []
    original = make_charts.plt.Figure.text

    def spy(self, x, y, s, *a, **k):
        texts.append(s)
        return original(self, x, y, s, *a, **k)

    monkeypatch.setattr(make_charts.plt.Figure, "text", spy)
    partial = [
        test_analyze._row("A", None, 1),
        test_analyze._row("C", None, 1),
        dict(test_analyze._row("C", None, 1), prompt_id="cls-02"),
    ]
    make_charts.make_charts(analyze.summarize(partial), tmp_path)
    assert texts.count("INCOMPLETE RUN") == 3


def test_charts_handle_zero_and_hundred_percent_pass_rates(tmp_path):
    import test_analyze

    rows = [dict(test_analyze._row("A", None, 1), prompt_id=f"cls-{i:02d}") for i in range(1, 28)]
    rows += [
        dict(test_analyze._row("C", None, 1), prompt_id=f"cls-{i:02d}", grader_pass=False)
        for i in range(1, 28)
    ]
    rows_81 = [
        dict(test_analyze._row("D", "LOW", r), prompt_id=f"cls-{i:02d}")
        for r in (1, 2, 3)
        for i in range(1, 28)
    ]
    summary = analyze.summarize(rows + rows_81)
    assert summary["arms"]["C"]["pass_rate"] == 0.0
    assert summary["arms"]["D"]["pass_rate"] == 1.0
    paths = make_charts.make_charts(summary, tmp_path)
    assert len(paths) == 3 and all(p.exists() for p in paths)


def test_task_type_chart_draws_300_dpi_and_refuses_fixture_in_artifacts(summary, tmp_path):
    import make_task_chart

    out = tmp_path / "task_type_breakdown.png"
    src = tmp_path / "summary.json"
    src.write_text(json.dumps(summary), encoding="utf-8")
    assert make_task_chart.main(["--summary", str(src), "--out", str(out)]) == 0
    width, height, ppu_x, ppu_y, unit = png_info(out)
    assert (width, height) == (3450, 1440)
    assert unit == 1 and round(ppu_x * 0.0254) == 300 == round(ppu_y * 0.0254)
    refused = make_charts.ARTIFACTS / "charts" / "refused_task.png"
    assert make_task_chart.main(["--summary", str(src), "--out", str(refused)]) == 2
    assert not refused.exists()
