import json
from pathlib import Path

import pytest

import analyze
import report
from test_analyze import _row

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_raw_runs.jsonl"


@pytest.fixture(scope="module")
def summary():
    return analyze.summarize(analyze.load_rows(FIXTURE))


def data_rows(text):
    return [line for line in text.splitlines() if line.startswith("| ") and "---" not in line][1:]


def test_one_row_per_arm_and_per_arm_task_type(summary):
    text = report.build_report(summary)
    arm_table, task_table = text.split("## Per arm and task type")
    arm_lines = [ln for ln in arm_table.splitlines() if ln.startswith("| ")][2:]
    task_lines = [ln for ln in task_table.splitlines() if ln.startswith("| ")][2:]
    assert len(arm_lines) == len(summary["arms"])
    assert len(task_lines) == sum(len(a["by_task_type"]) for a in summary["arms"].values())


def test_cells_use_documented_formats(summary):
    text = report.build_report(summary)
    arm = summary["arms"]["A"]
    assert f"{arm['passes']}/{arm['keys']} (" in text
    lo, hi = arm["wilson95"]
    assert f"[{lo:.3f}, {hi:.3f}]" in text
    assert "SYNTHETIC FIXTURE" in text
    promo = arm["cost_usd_est"]["promo"]["per_key"]
    assert f"{promo:.6f}" in text
    assert (
        f"| {arm['tokens']['input']} | {arm['tokens']['output']} | {arm['tokens']['reasoning']} |"
        in text
    )


def test_null_values_render_as_na():
    stats = {
        "keys": 0,
        "passes": 0,
        "pass_rate": None,
        "wilson95": None,
        "cost_usd_est": {
            "promo": {"total": 0.0, "per_key": None},
            "standard": {"total": 0.0, "per_key": None},
        },
        "latency_ms": {"p50": None, "p95": None, "n": 0},
        "route_split": {"rows_by_tier": {"fast": 0, "strong": 0}},
        "counts": {
            "fallback_rows": 0,
            "validation_escalations": 0,
            "provider_fallbacks": 0,
            "http_429": 0,
            "retries": 0,
            "failed_keys": 0,
        },
    }
    cells = report._common(stats)
    assert cells["Pass rate"] == "n/a" and cells["Wilson 95%"] == "n/a"
    assert cells["Latency P50 (ms)"] == "n/a" and cells["Cost promo/key (USD)"] == "n/a"
    assert cells["Tokens in"] == "n/a" and cells["Tokens reasoning"] == "n/a"
    assert cells["Re-attempted keys"] == "0"


def test_four_arms_and_thinking_level_footer():
    rows = [_row(a, "LOW" if a == "D" else None) for a in "ABCD"]
    text = report.build_report(analyze.summarize(rows))
    assert len(data_rows(text.split("## Per arm and task type")[0])) == 4
    assert '"D": "LOW"' in text


def test_cli_stdout_equals_file_and_fixture_refused_in_artifacts(tmp_path, summary, capsys):
    src = tmp_path / "summary.json"
    src.write_text(json.dumps(summary), encoding="utf-8")
    out = tmp_path / "results_table.md"
    assert report.main(["--summary", str(src), "--out", str(out)]) == 0
    assert capsys.readouterr().out == out.read_text(encoding="utf-8")
    refused = report.ARTIFACTS / "results_table_test_refused.md"
    assert report.main(["--summary", str(src), "--out", str(refused)]) == 2
    assert not refused.exists()


def test_incomplete_run_marked_in_headings():
    text = report.build_report(
        analyze.summarize(
            [_row("A", None, 1), _row("C", None, 1), dict(_row("C", None, 1), prompt_id="cls-02")]
        )
    )
    assert "## Per arm (INCOMPLETE RUN)" in text
    assert "## Per arm and task type (INCOMPLETE RUN)" in text
