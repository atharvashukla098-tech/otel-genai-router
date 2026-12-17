import json
from collections import Counter

import pytest

import graders
import run_benchmark as rb
from otel_genai_router.pricing import FAST_MODEL, STRONG_MODEL
from otel_genai_router.providers.base import DailyQuotaExhausted, ProviderError, Response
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


def test_partial_trailing_line_is_trimmed_and_repaired_on_resume(tmp_path):
    run(tmp_path, repeats=1, arms=["A"], max_calls=3)
    raw_path = tmp_path / "raw_runs.jsonl"
    with raw_path.open("a", encoding="utf-8") as fh:
        fh.write('{"prompt_id": "cls-0')
    assert len(rb.load_done_keys(raw_path)) == 3
    run(tmp_path, repeats=1, arms=["A"], max_calls=2)
    rows = read_rows(tmp_path)
    assert len(rows) == 5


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


@pytest.mark.parametrize(
    "flag", ["--max-calls", "--stop-on-daily-quota", "--stop-on-5xx", "--max-retries"]
)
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


def test_env_pacing_defaults_and_cli_precedence(monkeypatch):
    for name in (
        "BENCH_MIN_INTERVAL_FAST",
        "BENCH_MIN_INTERVAL_STRONG",
        "BENCH_SLEEP_BETWEEN_KEYS",
    ):
        monkeypatch.delenv(name, raising=False)
    args = rb.parse_args([])
    assert (args.min_interval_fast, args.min_interval_strong, args.sleep_between_keys) == (
        4.5,
        13.0,
        0.0,
    )
    monkeypatch.setenv("BENCH_MIN_INTERVAL_FAST", "2")
    monkeypatch.setenv("BENCH_MIN_INTERVAL_STRONG", "7.5")
    monkeypatch.setenv("BENCH_SLEEP_BETWEEN_KEYS", "1")
    args = rb.parse_args([])
    assert (args.min_interval_fast, args.min_interval_strong, args.sleep_between_keys) == (
        2.0,
        7.5,
        1.0,
    )
    args = rb.parse_args(["--min-interval-fast", "9", "--sleep-between-keys", "0"])
    assert args.min_interval_fast == 9.0 and args.sleep_between_keys == 0.0


@pytest.mark.parametrize("value", ["abc", "-1", "nan"])
def test_invalid_pacing_env_exits_2(monkeypatch, capsys, value):
    monkeypatch.setenv("BENCH_MIN_INTERVAL_STRONG", value)
    with pytest.raises(SystemExit) as info:
        rb.parse_args([])
    assert info.value.code == 2
    assert "BENCH_MIN_INTERVAL_STRONG" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-3"])
def test_max_calls_must_be_positive(value):
    with pytest.raises(SystemExit) as info:
        rb.parse_args(["--max-calls", value])
    assert info.value.code == 2


def test_chunked_run_summary_and_progress_format(tmp_path):
    logs = []
    first = run(tmp_path, max_calls=5, log=logs.append)
    assert first["stopped"] == "max_calls" and first["remaining"] > 0
    assert first["done"] + first["remaining"] == first["keys_total"] == 324
    assert first["run_now"] == first["keys_run"] and first["calls"] >= 5
    assert "--max-calls 5" in first["next_command"]
    assert logs and logs[0].startswith("[1/324]") and "eta~" in logs[0]
    second = run(tmp_path)
    assert second["stopped"] is None and second["remaining"] == 0
    assert second["done"] == 324 and second["next_command"] is None
    assert second["failed"] == {"retryable_pending": 0, "not_retryable": 0}


def test_summary_splits_retryable_and_non_retryable_failures(tmp_path):
    provider = FakeProvider(default=Response("dry-run", 1, 1))
    provider.script.extend(
        [ProviderError(429, "q"), ProviderError(400, "bad"), Response("x", 1, 1)]
    )
    stats = run_c(tmp_path, provider)
    assert stats["failed"] == {"retryable_pending": 1, "not_retryable": 1}
    assert stats["done"] == 4 and stats["remaining"] == 1
    assert stats["done"] + stats["remaining"] == stats["keys_total"]


def test_sleep_between_keys_uses_injected_sleep(tmp_path):
    sleeps = []
    rb.run_benchmark(
        FIVE,
        fake(),
        tmp_path,
        arms=["C"],
        repeats=1,
        sleep_between_keys=2.5,
        config=NO_SLEEP,
        models=MODELS,
        sleep=sleeps.append,
        log=lambda _m: None,
    )
    assert sleeps == [2.5] * 5


def test_cli_prints_summary_and_max_calls_note(tmp_path, capsys):
    argv = ["--dry-run", "--out", str(tmp_path), "--repeats", "1", "--max-calls", "10"]
    assert rb.main(argv) == 0
    out = capsys.readouterr().out
    assert "max-calls counts provider calls including retries" in out
    assert "summary: done=" in out and "next: python benchmarks/run_benchmark.py" in out
    assert rb.main(["--dry-run", "--out", str(tmp_path), "--repeats", "1"]) == 0
    assert "remaining=0" in capsys.readouterr().out


def quota_provider(ok_calls):
    provider = fake()
    provider.script.extend([provider.default] * ok_calls)
    provider.script.append(DailyQuotaExhausted(429, "PerDay", model=STRONG_MODEL, retry_delay="9s"))
    return provider


def test_daily_quota_writes_no_row_keeps_key_pending_and_resume_continues(tmp_path):
    logs = []
    provider = quota_provider(3)
    stats = run(tmp_path, provider, arms=["A"], repeats=1, log=logs.append)
    assert stats["stopped"] == "daily_quota_exhausted" and stats["keys_run"] == 3
    assert len(provider.calls) == 4  # the 4th call hit the quota and was not retried
    assert stats["done"] == 3 and stats["remaining"] == 24
    assert len(read_rows(tmp_path)) == 3
    assert f"daily free quota exhausted for {STRONG_MODEL}; 3 keys done, 24 pending" in logs[-1]
    again = run(tmp_path, fake(), arms=["A"], repeats=1)
    assert again["keys_skipped"] == 3 and again["keys_run"] == 24 and again["stopped"] is None
    assert len(read_rows(tmp_path)) == 27


def test_daily_quota_in_arm_b_leaves_no_fast_substitute_row(tmp_path):
    reasoning = [p for p in PROMPTS if p["task_type"] == "reasoning"][:1]
    provider = FakeProvider([DailyQuotaExhausted(429, "PerDay", model=STRONG_MODEL)])
    stats = rb.run_benchmark(
        reasoning, provider, tmp_path, arms=["B"], repeats=1, config=NO_SLEEP,
        models=MODELS, log=lambda _m: None,
    )  # fmt: skip
    assert stats["stopped"] == "daily_quota_exhausted" and stats["remaining"] == 1
    assert [c["model"] for c in provider.calls] == [STRONG_MODEL]
    assert not (tmp_path / "raw_runs.jsonl").exists() or read_rows(tmp_path) == []


def test_cli_exits_3_with_message_on_daily_quota(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rb, "FakeProvider", lambda default=None: quota_provider(2))
    argv = ["--dry-run", "--out", str(tmp_path), "--repeats", "1", "--arms", "A"]
    assert rb.main(argv) == 3
    assert "daily free quota exhausted for" in capsys.readouterr().out
    assert len(read_rows(tmp_path)) == 2


def seed_state(out):
    """Arm A: 2 ok keys and 1 retryable 429 key; everything else pending."""
    rows = []
    for pid, status, code in [
        (PROMPTS[0]["id"], "ok", None),
        (PROMPTS[1]["id"], "ok", None),
        (PROMPTS[2]["id"], "error", 429),
    ]:
        rows.append({"prompt_id": pid, "arm": "A", "repeat": 1, "attempt": 1,
                     "attempt_index": 0, "status": status, "error_code": code})  # fmt: skip
    out.mkdir(exist_ok=True)
    (out / "raw_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_status_counts_per_arm_and_strong_calls_without_network(tmp_path):
    seed_state(tmp_path)
    models = {"fast": FAST_MODEL, "strong": "gemini-3.6-flash"}
    text = rb.status_report(PROMPTS, tmp_path / "raw_runs.jsonl", ["A", "B", "D"], 1, models)
    assert "arm A: done=2 error=1 pending=24 to_run=25 strong_calls_needed=25" in text
    assert "arm B: done=0 error=0 pending=27 to_run=27 strong_calls_needed=9" in text
    assert "arm D: done=0 error=0 pending=27 to_run=27 strong_calls_needed=27" in text
    assert "strong-model calls still needed (gemini-3.6-flash): 61" in text


def test_cli_status_needs_no_key_and_honours_strong_model(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    seed_state(tmp_path)
    argv = ["--status", "--out", str(tmp_path), "--repeats", "1", "--strong-model", "m-strong"]
    assert rb.main(argv) == 0
    out = capsys.readouterr().out
    assert "strong=m-strong" in out and "arm A: done=2 error=1" in out


def test_strong_and_fast_model_flags_override_env_and_reach_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("ROUTER_STRONG_MODEL", "gemini-3.8-flash")
    argv = ["--dry-run", "--out", str(tmp_path), "--repeats", "1", "--arms", "A,C"]
    assert rb.main([*argv, "--strong-model", "gemini-3.6-flash"]) == 0
    rows = read_rows(tmp_path)
    models = {(r["tier"], r["model"]) for r in rows}
    assert models == {("strong", "gemini-3.6-flash"), ("fast", FAST_MODEL)}
    assert all(r["fixture"] is True and r["run_type"] == "synthetic" for r in rows)
    assert all(r["trace_id"] and len(r["trace_id"]) == 32 for r in rows)


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--repeats", "0"],
        ["--repeats", "-1"],
        ["--min-interval-fast", "-1"],
        ["--min-interval-strong", "nan"],
        ["--sleep-between-keys", "inf"],
        ["--stop-on-daily-quota", "-1"],
        ["--stop-on-5xx", "-1"],
        ["--max-retries", "-1"],
    ],
)
def test_cli_validation_rejects_bad_flags(tmp_path, bad_args):
    with pytest.raises(SystemExit) as info:
        rb.main(["--dry-run", "--out", str(tmp_path), *bad_args])
    assert info.value.code == 2


def test_cli_rejects_duplicate_arms(tmp_path):
    assert rb.main(["--dry-run", "--out", str(tmp_path), "--arms", "A,A"]) == 2


def test_resume_rejects_changed_model_fingerprint(tmp_path):
    assert rb.main(["--dry-run", "--out", str(tmp_path), "--repeats", "1", "--arms", "A"]) == 0
    rc = rb.main(
        [
            "--dry-run",
            "--out",
            str(tmp_path),
            "--repeats",
            "1",
            "--arms",
            "A",
            "--strong-model",
            "other",
        ]
    )
    assert rc == 2


def test_max_retries_limits_provider_calls(monkeypatch, tmp_path):
    monkeypatch.setattr(rb, "RouterConfig", lambda **kw: RouterConfig(sleep=lambda _s: None, **kw))
    provider = FakeProvider([ProviderError(503, "busy"), Response("billing", 10, 5)])
    stats = rb.run_benchmark(
        CLS01,
        provider,
        tmp_path,
        arms=["A"],
        repeats=1,
        max_retries=0,
        models=MODELS,
        log=lambda _m: None,
    )
    assert stats["calls"] == 1
    assert read_rows(tmp_path)[0]["error_code"] == 503


def test_stop_on_5xx_aborts_early_and_detects_arm_b_fallback(tmp_path):
    reasoning = [p for p in PROMPTS if p["task_type"] == "reasoning"][:5]
    provider = FakeProvider(
        [
            ProviderError(503, "busy"),
            Response("fallback", 1, 1),
            ProviderError(503, "busy"),
            Response("fallback", 1, 1),
            Response("unused", 1, 1),
        ]
    )
    stats = rb.run_benchmark(
        reasoning,
        provider,
        tmp_path,
        arms=["B"],
        repeats=1,
        stop_on_5xx=2,
        config=NO_RETRY,
        models=MODELS,
        log=lambda _m: None,
    )
    assert stats["stopped"] == "upstream_5xx"
    assert stats["keys_run"] == 2
    assert stats["remaining"] == 3
    assert "upstream 5xx/network" in stats["message"]


def test_cli_exits_3_on_upstream_5xx_and_conserves_retries(monkeypatch, tmp_path, capsys):
    provider = FakeProvider([ProviderError(503, "busy")] * 10)
    monkeypatch.setattr(rb, "FakeProvider", lambda default=None: provider)
    argv = [
        "--dry-run",
        "--out",
        str(tmp_path),
        "--repeats",
        "1",
        "--arms",
        "A",
        "--max-retries",
        "1",
        "--stop-on-5xx",
        "2",
    ]
    assert rb.main(argv) == 3
    assert len(provider.calls) == 4  # 2 keys x (1 initial + 1 retry)
    assert len(read_rows(tmp_path)) == 2
    assert "stopped=upstream_5xx" in capsys.readouterr().out


def test_truncated_arm_b_escalation_is_retried_on_resume(tmp_path):
    first = FakeProvider([Response("not a label", 10, 2), Response("billing", 10, 2)])
    rb.run_benchmark(
        CLS01, first, tmp_path, arms=["B"], repeats=1, config=NO_SLEEP, models=MODELS,
        log=lambda _m: None,
    )  # fmt: skip
    raw_path = tmp_path / "raw_runs.jsonl"
    lines = raw_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["attempt_final"] is False
    assert json.loads(lines[1])["attempt_final"] is True
    # Simulate a crash that persisted row 0 cleanly and truncated row 1 mid-line.
    raw_path.write_text(lines[0] + "\n" + lines[1][:30], encoding="utf-8")
    rb.repair_jsonl_tail(raw_path)
    state = rb.load_key_state(raw_path)
    assert state[("cls-01", "B", 1)]["final_status"] == "incomplete"
    assert ("cls-01", "B", 1) not in rb.load_done_keys(raw_path)

    second = FakeProvider([Response("not a label", 10, 2), Response("billing", 10, 2)])
    stats = rb.run_benchmark(
        CLS01, second, tmp_path, arms=["B"], repeats=1, config=NO_SLEEP, models=MODELS,
        log=lambda _m: None,
    )  # fmt: skip
    assert stats["keys_retried"] == 1 and stats["done"] == 1
    rows = read_rows(tmp_path)
    assert len(rows) == 3
    assert rows[-1]["attempt"] == 2 and rows[-1]["grader_pass"] is True
    assert rows[-1]["attempt_final"] is True


def test_cli_and_runner_refuse_dry_run_under_artifacts_subdir():
    nested = rb.DEFAULT_OUT / "dry_run_test_nested"
    assert rb.main(["--dry-run", "--out", str(nested)]) == 2
    assert not nested.exists()
    with pytest.raises(ValueError, match="artifacts"):
        rb.run_benchmark(
            CLS01, fake(), nested, arms=["C"], repeats=1, config=NO_SLEEP, models=MODELS
        )
    assert not nested.exists()


def test_provider_requests_logs_transient_errors_and_daily_quota(tmp_path):
    provider = FakeProvider(
        [
            ProviderError(503, "busy"),
            Response("billing", 100, 10),
            DailyQuotaExhausted(429, "PerDay", model=STRONG_MODEL),
        ]
    )
    stats = rb.run_benchmark(
        PROMPTS[:2],
        provider,
        tmp_path,
        arms=["A"],
        repeats=1,
        config=NO_SLEEP,
        models=MODELS,
        log=lambda _m: None,
    )
    assert stats["stopped"] == "daily_quota_exhausted"
    req_rows = [
        json.loads(line)
        for line in (tmp_path / "provider_requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(req_rows) == 3
    assert [r["status"] for r in req_rows] == ["error", "ok", "error"]
    assert [r["error_code"] for r in req_rows] == [503, None, 429]
    assert [r["request_index"] for r in req_rows] == [0, 1, 0]
    assert [r["prompt_id"] for r in req_rows] == ["cls-01", "cls-01", "cls-02"]
