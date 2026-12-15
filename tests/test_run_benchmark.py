import json
from collections import Counter

import pytest

import graders
import run_benchmark as rb
from otel_genai_router.pricing import FAST_MODEL, STRONG_MODEL
from otel_genai_router.providers.base import ProviderError, Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.router import RouterConfig

MODELS = {"fast": FAST_MODEL, "strong": STRONG_MODEL}
NO_SLEEP = RouterConfig(sleep=lambda _s: None)
PROMPTS = graders.load_prompts()
CLS01 = [p for p in PROMPTS if p["id"] == "cls-01"]


def read_rows(out):
    return [json.loads(line) for line in (out / "raw_runs.jsonl").read_text().splitlines()]


def fake(text="dry-run"):
    return FakeProvider(default=Response(text, input_tokens=100, output_tokens=10))


def run(out, provider=None, **kw):
    kw.setdefault("config", NO_SLEEP)
    kw.setdefault("models", MODELS)
    kw.setdefault("log", lambda _m: None)
    return rb.run_benchmark(PROMPTS, provider or fake(), out, **kw)


def test_dry_run_completes_all_324_keys_and_rerun_makes_no_calls(tmp_path):
    first = run(tmp_path)
    assert first["keys_total"] == 324 and first["keys_run"] == 324 and first["stopped"] is None
    rows = read_rows(tmp_path)
    keys = {(r["prompt_id"], r["arm"], r["repeat"]) for r in rows}
    assert len(keys) == 324
    provider = fake()
    second = run(tmp_path, provider)
    assert second["keys_run"] == 0 and second["keys_skipped"] == 324 and second["calls"] == 0
    assert provider.calls == []
    assert len(read_rows(tmp_path)) == len(rows)
    assert (tmp_path / "traces.jsonl").exists()


def test_every_row_has_every_field_and_repeat_is_outermost(tmp_path):
    run(tmp_path)
    rows = read_rows(tmp_path)
    assert all(set(r) == set(rb.ROW_FIELDS) for r in rows)
    repeats = [r["repeat"] for r in rows]
    assert repeats == sorted(repeats)
    assert Counter(r["arm"] for r in rows if r["attempt_index"] == 0) == {
        "A": 81,
        "B": 81,
        "C": 81,
        "D": 81,
    }


def test_interrupted_run_resumes_without_duplicates(tmp_path):
    first = run(tmp_path, max_calls=50)
    assert first["stopped"] == "max_calls" and first["calls"] >= 50
    done = first["keys_run"]
    assert 0 < done < 324
    second = run(tmp_path)
    assert second["keys_skipped"] == done and second["keys_run"] == 324 - done
    keys = [(r["prompt_id"], r["arm"], r["repeat"]) for r in read_rows(tmp_path)]
    assert len({k for k in keys}) == 324


def test_partial_trailing_line_is_ignored_on_resume(tmp_path):
    run(tmp_path, repeats=1, arms=["A"], max_calls=3)
    with (tmp_path / "raw_runs.jsonl").open("a") as fh:
        fh.write('{"prompt_id": "cls-0')
    assert len(rb.load_done_keys(tmp_path / "raw_runs.jsonl")) == 3


def test_rows_graded_costed_and_routed(tmp_path):
    provider = fake("billing")
    rb.run_benchmark(
        CLS01, provider, tmp_path, repeats=1, config=NO_SLEEP, models=MODELS, log=lambda _m: None
    )
    rows = read_rows(tmp_path)
    assert [(r["arm"], r["tier"], r["model"]) for r in rows] == [
        ("A", "strong", STRONG_MODEL),
        ("B", "fast", FAST_MODEL),
        ("C", "fast", FAST_MODEL),
        ("D", "strong", STRONG_MODEL),
    ]
    for r in rows:
        assert r["status"] == "ok" and r["grader_pass"] is True and r["output_text"] == "billing"
        assert r["input_tokens"] == 100 and r["output_tokens"] == 10
        assert r["cost_usd_est_promo"] > 0 and r["cost_usd_est_standard"] >= r["cost_usd_est_promo"]
        assert r["latency_ms"] is not None and r["fallback"] is False


def test_validation_escalation_adds_a_flagged_row(tmp_path):
    rb.run_benchmark(
        CLS01,
        fake("not a label"),
        tmp_path,
        arms=["B"],
        repeats=1,
        config=NO_SLEEP,
        models=MODELS,
        log=lambda _m: None,
    )
    first, second = read_rows(tmp_path)
    assert (first["attempt_index"], first["tier"], first["fallback"]) == (0, "fast", False)
    assert (second["attempt_index"], second["tier"], second["fallback"]) == (1, "strong", True)
    assert second["fallback_reason"] == "validation_escalation"
    assert first["grader_pass"] is False and second["grader_pass"] is False


def test_errors_are_kept_as_rows_with_no_grade(tmp_path):
    provider = FakeProvider(default=Response("", 0, 0))
    provider.script.extend([ProviderError(400, "bad request")] * 4)
    rb.run_benchmark(
        CLS01, provider, tmp_path, repeats=1, config=NO_SLEEP, models=MODELS, log=lambda _m: None
    )
    rows = read_rows(tmp_path)
    assert len(rows) == 4
    for r in rows:
        assert r["status"] == "error" and r["error_code"] == 400 and r["error_type"] == "400"
        assert r["grader_pass"] is None and r["output_text"] is None
        assert r["input_tokens"] is None and r["cost_usd_est_promo"] is None


def test_429_then_success_records_retry_and_last_call_latency(tmp_path):
    provider = FakeProvider(default=Response("billing", 100, 10))
    provider.script.append(ProviderError(429, "slow down"))
    rb.run_benchmark(
        CLS01,
        provider,
        tmp_path,
        arms=["C"],
        repeats=1,
        config=NO_SLEEP,
        models=MODELS,
        log=lambda _m: None,
    )
    (row,) = read_rows(tmp_path)
    assert row["status"] == "ok" and row["retries"] == 1 and row["http_429_count"] == 1
    assert row["grader_pass"] is True and row["latency_ms"] is not None


def test_stop_on_daily_quota_after_n_consecutive_429_keys(tmp_path):
    provider = FakeProvider(default=Response("", 0, 0))
    provider.script.extend([ProviderError(429, "RESOURCE_EXHAUSTED")] * 100)
    stats = rb.run_benchmark(
        PROMPTS,
        provider,
        tmp_path,
        arms=["A"],
        repeats=1,
        stop_on_quota=2,
        config=NO_SLEEP,
        models=MODELS,
        log=lambda _m: None,
    )
    assert stats["stopped"] == "daily_quota" and stats["keys_run"] == 2
    rows = read_rows(tmp_path)
    assert len(rows) == 2 and all(r["status"] == "error" and r["http_429_count"] == 5 for r in rows)


def test_pacing_enforces_min_interval_per_model():
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    paced = rb.PacedRecordingProvider(fake(), {"m1": 10.0}, clock=lambda: now[0], sleep=sleep)
    paced.generate("m1", "p")
    now[0] += 4
    paced.generate("m1", "p")
    paced.generate("m2", "p")  # no interval configured for m2
    assert sleeps == [6.0]
    assert len(paced.calls) == 3 and all(c["ok"] for c in paced.calls)


def test_cli_dry_run_writes_only_to_given_dir(tmp_path, capsys):
    assert rb.main(["--dry-run", "--out", str(tmp_path), "--repeats", "1"]) == 0
    assert len(rb.load_done_keys(tmp_path / "raw_runs.jsonl")) == 108
    assert "keys_run" in capsys.readouterr().out


def test_cli_refuses_dry_run_into_artifacts():
    assert rb.main(["--dry-run", "--out", str(rb.DEFAULT_OUT)]) == 2


def test_cli_live_requires_key(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert rb.main(["--out", str(tmp_path)]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "raw_runs.jsonl").exists()


def test_cli_rejects_unknown_arm(tmp_path):
    assert rb.main(["--dry-run", "--arms", "A,Z", "--out", str(tmp_path)]) == 2


@pytest.mark.parametrize("flag", ["--max-calls", "--stop-on-daily-quota"])
def test_cli_flags_exist(flag):
    assert rb.parse_args([flag, "5"])


def test_arm_d_rows_record_low_thinking_and_abc_do_not(tmp_path):
    provider = fake("billing")
    paced_levels = []
    orig = provider.generate

    def spy(model, prompt, **kw):
        paced_levels.append(kw.get("thinking_level"))
        return orig(model, prompt, **kw)

    provider.generate = spy
    rb.run_benchmark(
        CLS01, provider, tmp_path, repeats=1, config=NO_SLEEP, models=MODELS, log=lambda _m: None
    )
    rows = {r["arm"]: r for r in read_rows(tmp_path)}
    assert rows["D"]["thinking_level"] == "LOW" and rows["D"]["tier"] == "strong"
    assert all(rows[a]["thinking_level"] is None for a in "ABC")
    assert paced_levels.count("LOW") == 1 and paced_levels.count(None) == 3


NO_RETRY = RouterConfig(sleep=lambda _s: None, max_retries=0)
FIVE = PROMPTS[:5]


def run_c(out, provider, **kw):
    kw.setdefault("config", NO_RETRY)
    return rb.run_benchmark(
        FIVE,
        provider,
        out,
        arms=["C"],
        repeats=1,
        models=MODELS,
        log=lambda _m: None,
        **kw,
    )


def test_resume_retries_only_retryable_error_keys_and_keeps_old_rows(tmp_path):
    first = FakeProvider(default=Response("dry-run", 100, 10))
    first.script.extend([ProviderError(429, "q"), Response("dry-run", 1, 1)])
    first.script.extend([ProviderError(503, "s"), ProviderError(None, "net"), Response("x", 1, 1)])
    run_c(tmp_path, first)
    assert [r["status"] for r in read_rows(tmp_path)] == ["error", "ok", "error", "error", "ok"]
    second = FakeProvider(default=Response("dry-run", 100, 10))
    stats = run_c(tmp_path, second)
    assert stats["keys_retried"] == 3 and stats["keys_run"] == 3 and stats["keys_skipped"] == 2
    assert len(second.calls) == 3
    rows = read_rows(tmp_path)
    assert len(rows) == 8
    assert [r["attempt"] for r in rows[:5]] == [1] * 5
    assert [r["attempt"] for r in rows[5:]] == [2] * 3
    assert all(r["status"] == "ok" for r in rows[5:])
    third = FakeProvider()
    assert run_c(tmp_path, third)["keys_run"] == 0 and third.calls == []


def test_graded_failure_and_non_retryable_4xx_are_not_retried(tmp_path):
    first = FakeProvider([ProviderError(400, "bad"), Response("wrong answer", 1, 1)])
    first.default = Response("wrong answer", 1, 1)
    run_c(tmp_path, first)
    rows = read_rows(tmp_path)
    assert rows[0]["error_code"] == 400 and rows[1]["status"] == "ok"
    second = FakeProvider()
    stats = run_c(tmp_path, second)
    assert stats["keys_run"] == 0 and stats["keys_retried"] == 0 and second.calls == []


def test_two_consecutive_failures_give_attempt_three(tmp_path):
    for expected in (1, 2):
        provider = FakeProvider([ProviderError(429, "q")] * 5)
        run_c(tmp_path, provider)
        assert {r["attempt"] for r in read_rows(tmp_path)} == set(range(1, expected + 1))
    run_c(tmp_path, FakeProvider(default=Response("dry-run", 1, 1)))
    rows = read_rows(tmp_path)
    assert {r["attempt"] for r in rows} == {1, 2, 3}
    assert all(r["status"] == "ok" for r in rows if r["attempt"] == 3)


def test_load_key_state_treats_rows_without_attempt_as_attempt_one(tmp_path):
    path = tmp_path / "raw_runs.jsonl"
    old = {"prompt_id": "p", "arm": "A", "repeat": 1, "attempt_index": 0, "status": "ok"}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    assert rb.load_key_state(path) == {
        ("p", "A", 1): {"attempt": 1, "final_status": "ok", "final_error_code": None}
    }
