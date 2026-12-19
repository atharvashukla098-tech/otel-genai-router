import json
from pathlib import Path

import pytest

import analyze
import graders

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_raw_runs.jsonl"


@pytest.fixture(scope="module")
def rows():
    return analyze.load_rows(FIXTURE)


@pytest.fixture(scope="module")
def summary(rows):
    return analyze.summarize(rows)


def test_wilson_matches_hand_computed_values():
    lo, hi = analyze.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = analyze.wilson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-3)
    lo, hi = analyze.wilson(5, 10)
    assert (lo, hi) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    assert analyze.wilson(0, 27)[0] == 0.0
    assert analyze.wilson(81, 81)[1] == 1.0
    assert analyze.wilson(0, 0) is None


def test_percentile_linear_interpolation():
    assert analyze.percentile([1, 2, 3, 4], 50) == 2.5
    assert analyze.percentile([4, 1, 3, 2], 95) == pytest.approx(3.85)
    assert analyze.percentile([7], 95) == 7
    assert analyze.percentile([], 50) is None


def test_fixture_rows_are_all_flagged():
    rows = analyze.load_rows(FIXTURE)
    assert rows and all(r["fixture"] is True for r in rows)


def test_summary_counts_match_independent_tally(rows, summary):
    assert set(summary["arms"]) == {"A", "B", "C"}
    for arm in "ABC":
        arm_rows = [r for r in rows if r["arm"] == arm]
        finals = {}
        for r in arm_rows:
            k = (r["prompt_id"], r["repeat"])
            if k not in finals or r["attempt_index"] > finals[k]["attempt_index"]:
                finals[k] = r
        stats = summary["arms"][arm]
        assert stats["keys"] == len(finals) == 54
        assert stats["passes"] == sum(1 for f in finals.values() if f["grader_pass"] is True)
        assert stats["pass_rate"] == stats["passes"] / 54
        lo, hi = stats["wilson95"]
        assert 0 <= lo <= stats["pass_rate"] <= hi <= 1
        assert stats["counts"]["rows"] == len(arm_rows)
        assert stats["counts"]["http_429"] == sum(r["http_429_count"] for r in arm_rows)
        assert stats["tokens"]["input"] == sum(r["input_tokens"] or 0 for r in arm_rows)
        assert stats["cost_usd_est"]["promo"]["total"] == pytest.approx(
            sum(r["cost_usd_est_promo"] or 0 for r in arm_rows)
        )
        assert stats["cost_usd_est"]["standard"]["total"] >= stats["cost_usd_est"]["promo"]["total"]


def test_summary_has_special_cases_and_per_task_type(summary):
    a, b, c = (summary["arms"][x] for x in "ABC")
    assert a["counts"]["failed_keys"] == 1 and a["counts"]["http_429"] == 5
    assert b["counts"]["provider_fallbacks"] == 1 and b["counts"]["validation_escalations"] >= 1
    assert c["counts"]["fallback_rows"] == 0
    assert c["route_split"]["rows_by_tier"]["strong"] == 0
    assert a["route_split"]["rows_by_tier"]["fast"] == 0
    for stats in summary["arms"].values():
        assert set(stats["by_task_type"]) == {"classification", "extraction", "reasoning"}
        assert all(t["keys"] == 18 for t in stats["by_task_type"].values())
        assert stats["latency_ms"]["p50"] <= stats["latency_ms"]["p95"]


def test_metadata_fields(summary):
    meta = summary["metadata"]
    assert meta["fixture"] is True
    assert meta["prompts_sha256"] == graders.prompts_sha256()
    assert meta["router_rule_version"] == "v1"
    assert meta["python"] and "google-genai" in meta["packages"]
    assert set(meta["models"]) == {"gemini-3.5-flash-lite", "gemini-3.8-flash"}
    assert "n is small" in meta["note_small_n"]
    strong = meta["prices"]["gemini-3.8-flash"]
    assert strong["promo"]["output_per_m"] == 3.75 and strong["standard"]["output_per_m"] == 7.5
    assert strong["promo"]["verified_official"] is True
    assert "git_commit" in meta and "git_dirty" in meta and "run_date_utc" in meta
    json.dumps(summary)  # serialisable


def test_mixed_fixture_and_real_rows_are_rejected(rows):
    real = dict(rows[0], fixture=False)
    with pytest.raises(ValueError):
        analyze.summarize([*rows[:3], real])


def test_cli_writes_summary_to_given_path_and_refuses_artifacts(tmp_path):
    out = tmp_path / "summary.json"
    assert analyze.main(["--raw", str(FIXTURE), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["metadata"]["fixture"] is True
    refused = analyze.ARTIFACTS / "fixture_summary_test_refused.json"
    assert analyze.main(["--raw", str(FIXTURE), "--out", str(refused)]) == 2
    assert not refused.exists()
    existing = analyze.ARTIFACTS / "summary.json"
    before = existing.read_bytes() if existing.exists() else None
    assert analyze.main(["--raw", str(FIXTURE), "--out", str(existing)]) == 2
    assert (existing.read_bytes() if existing.exists() else None) == before


def _row(arm, level, repeat=1):
    return {
        "run_id": "r", "ts_utc": "2026-01-01T00:00:00+00:00", "prompt_id": "cls-01",
        "task_type": "classification", "arm": arm, "repeat": repeat, "attempt_index": 0,
        "model": "m", "route": "strong", "tier": "strong", "thinking_level": level,
        "input_tokens": 1, "output_tokens": 1, "reasoning_tokens": 0, "latency_ms": 1.0,
        "retries": 0, "fallback": False, "fallback_reason": None, "status": "ok",
        "error_type": None, "error_code": None, "http_429_count": 0, "output_text": "x",
        "grader_pass": True, "cost_usd_est_promo": 0.0, "cost_usd_est_standard": 0.0,
    }  # fmt: skip


def test_arm_settings_records_thinking_level_per_arm():
    summary = analyze.summarize([_row("A", None), _row("D", "LOW"), _row("D", "LOW", 2)])
    assert summary["metadata"]["arm_settings"] == {
        "A": {"thinking_level": None},
        "D": {"thinking_level": "LOW"},
    }


def test_arm_settings_rejects_mixed_levels_in_one_arm():
    with pytest.raises(ValueError, match="mixed thinking_level"):
        analyze.summarize([_row("D", "LOW"), _row("D", "HIGH", 2)])


def _attempt_row(attempt, status, repeat=1):
    row = _row("A", None, repeat)
    row["attempt"] = attempt
    row["status"] = status
    row["grader_pass"] = True if status == "ok" else None
    return row


def test_latest_attempt_supersedes_older_error_rows():
    rows = [_attempt_row(1, "error"), _attempt_row(2, "ok"), _attempt_row(1, "ok", repeat=2)]
    summary = analyze.summarize(rows)
    arm = summary["arms"]["A"]
    assert arm["keys"] == 2 and arm["passes"] == 2 and arm["counts"]["rows"] == 2
    assert arm["counts"]["reattempted_keys"] == 1
    assert arm["counts"]["superseded_error_rows"] == 1
    assert arm["counts"]["failed_keys"] == 0
    assert summary["metadata"]["reattempts"] == {"keys": 1, "by_arm": {"A": 1}}


def test_fixture_rows_without_attempt_report_no_reattempts(summary):
    assert summary["metadata"]["reattempts"]["keys"] == 0
    assert all(a["counts"]["reattempted_keys"] == 0 for a in summary["arms"].values())


def test_environment_metadata_keys(summary):
    meta = summary["metadata"]
    assert meta["platform"]
    assert meta["otel_genai_router_version"]
    assert set(meta["environment_packages"]) == {
        "opentelemetry-semantic-conventions",
        "pytest",
        "ruff",
    }
    expected = analyze.REPO_ROOT / "constraints.txt"
    if expected.exists():
        import hashlib

        assert meta["constraints_sha256"] == hashlib.sha256(expected.read_bytes()).hexdigest()
    else:
        assert meta["constraints_sha256"] is None
    assert "google-genai" in meta["packages"]  # existing keys unchanged


def test_mixed_strong_models_fail_loudly(rows):
    other = dict(next(r for r in rows if r["tier"] == "strong"), model="other-strong")
    with pytest.raises(ValueError, match="mix strong models"):
        analyze.summarize([*rows, other])


def test_models_by_tier_recorded_in_metadata(summary):
    by_tier = summary["metadata"]["models_by_tier"]
    assert len(by_tier["strong"]) == 1 and len(by_tier["fast"]) == 1


def test_mixed_fast_models_fail_loudly(rows):
    other = dict(next(r for r in rows if r["tier"] == "fast"), model="other-fast")
    with pytest.raises(ValueError, match="mix fast models"):
        analyze.summarize([*rows, other])


def test_incomplete_coverage_marked_and_rejected_with_require_complete(tmp_path):
    r1 = _row("A", None, 1)
    r2 = _row("C", None, 1)
    r3 = dict(_row("C", None, 1), prompt_id="cls-02")
    partial = [r1, r2, r3]
    summary = analyze.summarize(partial)
    assert summary["metadata"]["coverage"]["complete"] is False
    assert summary["metadata"]["coverage"]["matched_keys"] == 1
    assert "2 prompts x 1 repeat(s) across 2 arm(s)" in summary["metadata"]["note_small_n"]
    with pytest.raises(ValueError, match="incomplete coverage"):
        analyze.summarize(partial, require_complete=True)
    raw_file = tmp_path / "raw.jsonl"
    raw_file.write_text("".join(json.dumps(r) + "\n" for r in partial), encoding="utf-8")
    assert (
        analyze.main(
            ["--raw", str(raw_file), "--require-complete", "--out", str(tmp_path / "s.json")]
        )
        == 2
    )


def test_synthetic_run_type_marked_fixture():
    row = _row("A", None, 1)
    row["run_type"] = "synthetic"
    assert analyze.summarize([row])["metadata"]["fixture"] is True


def test_incomplete_attempt_final_false_never_counts_as_pass():
    row = _row("B", None, 1)
    row["attempt_final"] = False
    summary = analyze.summarize([row])
    assert summary["arms"]["B"]["passes"] == 0
    assert summary["arms"]["B"]["counts"]["failed_keys"] == 1


def test_superseded_ok_rows_count_toward_tokens_and_cost():
    prior_fast = dict(
        _row("B", None, 1),
        attempt=1,
        attempt_index=0,
        tier="fast",
        model="gemini-3.5-flash-lite",
        input_tokens=40,
        output_tokens=10,
        reasoning_tokens=0,
        cost_usd_est_promo=0.0001,
        cost_usd_est_standard=0.0001,
        grader_pass=False,
    )
    prior_err = dict(
        _row("B", None, 1),
        attempt=1,
        attempt_index=1,
        model="gemini-3.8-flash",
        status="error",
        error_code=503,
        error_type="503",
        input_tokens=None,
        output_tokens=None,
        reasoning_tokens=None,
        cost_usd_est_promo=None,
        cost_usd_est_standard=None,
        grader_pass=None,
    )
    final_ok = dict(
        _row("B", None, 1),
        attempt=2,
        attempt_index=0,
        tier="strong",
        model="gemini-3.8-flash",
        input_tokens=50,
        output_tokens=20,
        reasoning_tokens=5,
        cost_usd_est_promo=0.0005,
        cost_usd_est_standard=0.0010,
    )
    arm = analyze.summarize([prior_fast, prior_err, final_ok])["arms"]["B"]
    assert arm["keys"] == 1 and arm["passes"] == 1 and arm["counts"]["rows"] == 1
    assert arm["counts"]["superseded_ok_rows"] == 1
    assert arm["counts"]["superseded_error_rows"] == 1
    assert arm["tokens"] == {"input": 90, "output": 30, "reasoning": 5}
    assert arm["cost_usd_est"]["promo"]["total"] == pytest.approx(0.0006)
    assert arm["cost_usd_est"]["standard"]["total"] == pytest.approx(0.0011)
