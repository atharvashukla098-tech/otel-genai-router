"""Run the frozen prompt set through arms A (always strong), B (router rules), C (always fast)
and D (always strong with thinking_level LOW; see ``router.ARM_D_DEFINITION``).

Loop order is repeat -> prompt -> arm, so an interrupted run is still balanced. Every call is
appended to ``<out>/raw_runs.jsonl`` (failures included) and the run is resumable on the key
``(prompt_id, arm, repeat)``. On resume, keys whose latest attempt ended in a retryable error
(transport, 429, 5xx) are re-run and appended with ``attempt`` + 1; older rows are kept. Graded
failures and non-retryable 4xx errors are not re-run. ``--dry-run`` uses the offline fake
provider and never touches the network or the default ``artifacts/`` directory.
A per-day quota 429 (``DailyQuotaExhausted``) is not retried and has no fallback. The key gets no
row (it stays pending), the run flushes, prints how many keys are done and pending, and exits 3.
Consecutive upstream 5xx/network errors can also stop early (``--stop-on-5xx``, exit 3), and
``--max-retries`` bounds retries per failed request to conserve strict daily free-tier caps.
``--status`` prints done/error/pending per arm and the strong-model calls still needed (no network).

    python benchmarks/run_benchmark.py --dry-run --out <temp dir>
    python benchmarks/run_benchmark.py              # live; needs GEMINI_API_KEY
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import graders
from otel_genai_router.exporters import setup_tracing
from otel_genai_router.providers.base import DailyQuotaExhausted, ProviderError, Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.router import (
    ARMS,
    ROUTER_RULE_VERSION,
    RouterConfig,
    arm_d_thinking_level_from_env,
    choose_tier,
    models_from_env,
    run_router,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "artifacts"
NO_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set. Set it in your environment or use --dry-run; no call was made."
)
ROW_FIELDS = (
    "run_id",
    "ts_utc",
    "prompt_id",
    "task_type",
    "arm",
    "repeat",
    "attempt",
    "attempt_index",
    "attempt_final",
    "model",
    "route",
    "tier",
    "thinking_level",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "latency_ms",
    "total_latency_ms",
    "retries",
    "fallback",
    "fallback_reason",
    "status",
    "error_type",
    "error_code",
    "http_429_count",
    "output_text",
    "grader_pass",
    "cost_usd_est_promo",
    "cost_usd_est_standard",
    "trace_id",
    "run_type",
    "fixture",
    "prompts_sha256",
    "config_fingerprint",
)


class PacedRecordingProvider:
    """Wraps a provider: enforces a minimum interval between requests to the same model and
    records the wall-clock latency of every provider call (pacing waits tracked separately)."""

    def __init__(self, inner, intervals=None, *, clock=time.monotonic, sleep=time.sleep):
        self.inner = inner
        self.intervals = intervals or {}
        self.clock = clock
        self.sleep = sleep
        self._last_start: dict[str, float] = {}
        self.calls: list[dict] = []
        self.last_request_ms: float | None = None
        self.total_wait_ms: float = 0.0

    def generate(self, model, prompt, **kwargs):
        interval = self.intervals.get(model, 0.0)
        last = self._last_start.get(model)
        if interval and last is not None:
            wait = interval - (self.clock() - last)
            if wait > 0:
                self.total_wait_ms += wait * 1000
                self.sleep(wait)
        self._last_start[model] = self.clock()
        start = time.perf_counter()
        ok = False
        error_code = None
        error_type = None
        try:
            response = self.inner.generate(model, prompt, **kwargs)
            ok = True
            return response
        except BaseException as exc:
            if isinstance(exc, ProviderError):
                error_code = exc.code
                error_type = str(exc.code) if exc.code is not None else "network"
            else:
                error_type = type(exc).__name__
            raise
        finally:
            req_ms = (time.perf_counter() - start) * 1000
            self.last_request_ms = req_ms
            self.calls.append(
                {
                    "model": model,
                    "latency_ms": req_ms,
                    "ok": ok,
                    "error_type": error_type,
                    "error_code": error_code,
                }
            )


def repair_jsonl_tail(raw_path: Path) -> bool:
    """Trim an incomplete or malformed trailing line left by a crash before appending."""
    if not raw_path.exists():
        return False
    data = raw_path.read_bytes()
    if not data:
        return False
    lines = data.splitlines(keepends=True)
    changed = False
    while lines:
        last = lines[-1]
        if not last.strip():
            lines.pop()
            changed = True
            continue
        if not last.endswith(b"\n"):
            lines.pop()
            changed = True
            continue
        try:
            json.loads(last.decode("utf-8"))
            break
        except (UnicodeDecodeError, ValueError):
            lines.pop()
            changed = True
    if changed:
        raw_path.write_bytes(b"".join(lines))
    return changed


def experiment_fingerprint(
    prompts_sha256: str, models: dict[str, str], thinking_level: str | None = None
) -> str:
    payload = {
        "prompts_sha256": prompts_sha256,
        "graders_sha256": graders.graders_sha256(),
        "router_rule_version": ROUTER_RULE_VERSION,
        "fast_model": models["fast"],
        "strong_model": models["strong"],
        "arm_d_thinking_level": thinking_level or arm_d_thinking_level_from_env(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def validate_experiment_dir(
    out_dir: Path,
    raw_path: Path,
    models: dict[str, str],
    prompts_sha256: str,
    fingerprint: str,
    *,
    is_fixture: bool,
) -> None:
    """Refuse resuming if existing config or rows come from a different experiment."""
    meta_path = out_dir / ".experiment_config.json"
    meta_payload = {
        "prompts_sha256": prompts_sha256,
        "graders_sha256": graders.graders_sha256(),
        "router_rule_version": ROUTER_RULE_VERSION,
        "models": dict(models),
        "arm_d_thinking_level": arm_d_thinking_level_from_env(),
        "fixture": is_fixture,
        "fingerprint": fingerprint,
    }
    if meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") != fingerprint or bool(saved.get("fixture")) != is_fixture:
            raise ValueError(
                f"experiment config mismatch in {out_dir} "
                f"(saved={saved.get('fingerprint')}, current={fingerprint}); "
                "use a separate --out directory"
            )
        return
    if raw_path.exists() and raw_path.stat().st_size > 0:
        with raw_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                row_tier = row.get("tier")
                row_model = row.get("model")
                if row_tier in models and row_model and row_model != models[row_tier]:
                    raise ValueError(
                        f"raw_runs.jsonl in {out_dir} uses {row_tier} model {row_model!r}, "
                        f"not {models[row_tier]!r}; use a separate --out directory"
                    )
                if row.get("prompts_sha256") and row["prompts_sha256"] != prompts_sha256:
                    raise ValueError(
                        f"raw_runs.jsonl in {out_dir} uses a different prompt file hash; "
                        "use a separate --out directory"
                    )
                row_fp = row.get("config_fingerprint")
                if row_fp and row.get("status") != "error" and row_fp != fingerprint:
                    raise ValueError(
                        f"raw_runs.jsonl in {out_dir} has config fingerprint {row_fp!r} != "
                        f"{fingerprint!r}; use a separate --out directory"
                    )
                if "fixture" in row and bool(row["fixture"]) != is_fixture:
                    raise ValueError(
                        f"raw_runs.jsonl in {out_dir} mixes synthetic and live runs; "
                        "use a separate --out directory"
                    )
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")


def load_key_state(raw_path: Path) -> dict[tuple[str, str, int], dict]:
    """Per key, the outcome of its latest run attempt (rows without ``attempt`` count as 1).

    The final row of an attempt is the one with the highest ``attempt_index``.
    """
    best: dict[tuple[str, str, int], tuple[int, int, dict]] = {}
    if not raw_path.exists():
        return {}
    with raw_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                key = (row["prompt_id"], row["arm"], int(row["repeat"]))
                order = (int(row.get("attempt") or 1), int(row.get("attempt_index") or 0))
            except (ValueError, KeyError, TypeError):
                continue  # a partially written trailing line is ignored
            if key not in best or order >= best[key][:2]:
                best[key] = (*order, row)
    return {
        key: {
            "attempt": attempt,
            "final_status": (
                "incomplete" if row.get("attempt_final") is False else row.get("status")
            ),
            "final_error_code": row.get("error_code"),
        }
        for key, (attempt, _index, row) in best.items()
    }


def is_retryable_state(state: dict) -> bool:
    """A key is re-run when its latest attempt is incomplete or ended in transport/429/5xx."""
    if state["final_status"] == "incomplete":
        return True
    if state["final_status"] != "error":
        return False
    code = state["final_error_code"]
    return code is None or code == 429 or code >= 500


def load_done_keys(raw_path: Path) -> set[tuple[str, str, int]]:
    """Keys that will not be re-run: finished, graded, or failed with a non-retryable error."""
    return {k for k, s in load_key_state(raw_path).items() if not is_retryable_state(s)}


def build_rows(
    run_id: str,
    prompt: dict,
    arm: str,
    repeat: int,
    result,
    call_log: list,
    attempt: int = 1,
    *,
    is_fixture: bool = False,
    prompts_sha: str | None = None,
    fingerprint: str | None = None,
) -> list:
    rows, cursor = [], 0
    for index, att in enumerate(result.attempts):
        chunk = call_log[cursor : cursor + att.retries + 1]
        cursor += att.retries + 1
        resp = att.response
        rows.append(
            {
                "run_id": run_id,
                "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "prompt_id": prompt["id"],
                "task_type": prompt["task_type"],
                "arm": arm,
                "repeat": repeat,
                "attempt": attempt,
                "attempt_index": index,
                "attempt_final": index == len(result.attempts) - 1,
                "model": att.model,
                "route": att.route,
                "tier": att.tier,
                "thinking_level": att.thinking_level,
                "input_tokens": resp.input_tokens if resp else None,
                "output_tokens": resp.output_tokens if resp else None,
                "reasoning_tokens": resp.reasoning_tokens if resp else None,
                "latency_ms": chunk[-1]["latency_ms"] if chunk else None,
                "total_latency_ms": att.total_latency_ms,
                "retries": att.retries,
                "fallback": att.fallback,
                "fallback_reason": att.fallback_reason,
                "status": "ok" if resp else "error",
                "error_type": None
                if att.error is None
                else (str(att.error.code) if att.error.code is not None else "network"),
                "error_code": att.error.code if att.error else None,
                "http_429_count": att.http_429,
                "output_text": resp.text if resp else None,
                "grader_pass": graders.grade(prompt, resp.text) if resp else None,
                "cost_usd_est_promo": resp.cost_usd_promo if resp else None,
                "cost_usd_est_standard": resp.cost_usd_standard if resp else None,
                "trace_id": att.trace_id,
                "run_type": "synthetic" if is_fixture else "live",
                "fixture": is_fixture,
                "prompts_sha256": prompts_sha,
                "config_fingerprint": fingerprint,
            }
        )
    return rows


def build_request_rows(
    run_id: str,
    prompt: dict,
    arm: str,
    repeat: int,
    result,
    call_log: list,
    attempt: int = 1,
    *,
    is_fixture: bool = False,
) -> list:
    """Return one row per individual provider request, including transient retries."""
    rows, cursor = [], 0
    ts = datetime.now(UTC).isoformat(timespec="seconds")
    attempts = result.attempts if result is not None else []
    for index, att in enumerate(attempts):
        chunk = call_log[cursor : cursor + att.retries + 1]
        cursor += att.retries + 1
        for req_index, call in enumerate(chunk):
            rows.append(
                {
                    "run_id": run_id,
                    "ts_utc": ts,
                    "prompt_id": prompt["id"],
                    "task_type": prompt["task_type"],
                    "arm": arm,
                    "repeat": repeat,
                    "attempt": attempt,
                    "attempt_index": index,
                    "request_index": req_index,
                    "model": call.get("model") or att.model,
                    "tier": att.tier,
                    "status": "ok" if call["ok"] else "error",
                    "error_type": call.get("error_type"),
                    "error_code": call.get("error_code"),
                    "latency_ms": call["latency_ms"],
                    "run_type": "synthetic" if is_fixture else "live",
                    "fixture": is_fixture,
                }
            )
    for extra_index, call in enumerate(call_log[cursor:]):
        rows.append(
            {
                "run_id": run_id,
                "ts_utc": ts,
                "prompt_id": prompt["id"],
                "task_type": prompt["task_type"],
                "arm": arm,
                "repeat": repeat,
                "attempt": attempt,
                "attempt_index": len(attempts),
                "request_index": extra_index,
                "model": call.get("model"),
                "tier": None,
                "status": "ok" if call["ok"] else "error",
                "error_type": call.get("error_type"),
                "error_code": call.get("error_code"),
                "latency_ms": call["latency_ms"],
                "run_type": "synthetic" if is_fixture else "live",
                "fixture": is_fixture,
            }
        )
    return rows


def _key_space(prompts, arms, repeats):
    return [
        (p["id"], arm, repeat) for repeat in range(1, repeats + 1) for p in prompts for arm in arms
    ]


def summarize_state(space, current, stats, max_calls, out_dir) -> dict:
    """Add the end-of-run summary fields (done/failed/remaining/next command) to ``stats``."""
    done = retryable_pending = not_retryable = 0
    for key in space:
        s = current.get(key)
        if s is None:
            continue
        if is_retryable_state(s):
            retryable_pending += 1
        else:
            done += 1
            if s["final_status"] == "error":
                not_retryable += 1
    stats["done"] = done
    stats["failed"] = {"retryable_pending": retryable_pending, "not_retryable": not_retryable}
    stats["remaining"] = len(space) - done
    stats["run_now"] = stats["keys_run"]
    command = "python benchmarks/run_benchmark.py"
    if Path(out_dir).resolve() != DEFAULT_OUT.resolve():
        command += f" --out {out_dir}"
    if max_calls is not None:
        command += f" --max-calls {max_calls}"
    stats["next_command"] = command if stats["remaining"] else None
    return stats


def _inside(path: Path, parent: Path) -> bool:
    resolved = path.resolve()
    base = parent.resolve()
    return resolved == base or base in resolved.parents


def run_benchmark(
    prompts: list[dict],
    provider,
    out_dir,
    *,
    arms=ARMS,
    repeats: int = 3,
    intervals: dict[str, float] | None = None,
    max_calls: int | None = None,
    stop_on_quota: int = 0,
    stop_on_5xx: int = 0,
    max_retries: int | None = None,
    sleep_between_keys: float = 0.0,
    config: RouterConfig | None = None,
    models: dict[str, str] | None = None,
    prompts_sha256: str | None = None,
    fixture: bool | None = None,
    clock=time.monotonic,
    sleep=time.sleep,
    log=print,
) -> dict:
    """Run all missing (prompt, arm, repeat) keys; return a stats dict with an end summary."""
    out_dir = Path(out_dir)
    is_fixture = bool(isinstance(provider, FakeProvider) if fixture is None else fixture)
    if is_fixture and _inside(out_dir, DEFAULT_OUT):
        raise ValueError("refusing to write synthetic dry-run outputs inside artifacts/")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_runs.jsonl"
    requests_path = out_dir / "provider_requests.jsonl"
    repair_jsonl_tail(raw_path)
    repair_jsonl_tail(requests_path)
    effective_models = models or models_from_env()
    effective_sha = prompts_sha256 or graders.prompts_sha256()
    fingerprint = experiment_fingerprint(effective_sha, effective_models)
    validate_experiment_dir(
        out_dir,
        raw_path,
        effective_models,
        effective_sha,
        fingerprint,
        is_fixture=is_fixture,
    )
    state = load_key_state(raw_path)
    current = dict(state)
    paced = PacedRecordingProvider(provider, intervals, clock=clock, sleep=sleep)
    tracer = setup_tracing(out_dir / "traces.jsonl", console=False).get_tracer("otel_genai_router")
    run_id = uuid.uuid4().hex[:12]
    space = _key_space(prompts, arms, repeats)
    in_space = set(space)
    total = len(space)
    stats = {
        "keys_total": total,
        "keys_skipped": 0,
        "keys_run": 0,
        "keys_retried": 0,
        "calls": 0,
        "stopped": None,
    }
    started = clock()
    prompt_by_id = {p["id"]: p for p in prompts}

    def finish(reason=None):
        stats["stopped"] = reason
        stats["calls"] = len(paced.calls)
        return summarize_state(space, current, stats, max_calls, out_dir)

    effective_config = (
        config
        if config is not None
        else (RouterConfig(max_retries=max_retries) if max_retries is not None else None)
    )
    consecutive_429 = 0
    consecutive_5xx = 0
    for key in space:
        prompt_id, arm, repeat = key
        prompt = prompt_by_id[prompt_id]
        if key in current and not is_retryable_state(current[key]):
            stats["keys_skipped"] += 1
            continue
        if max_calls is not None and len(paced.calls) >= max_calls:
            return finish("max_calls")
        before = len(paced.calls)
        run_attempt = state[key]["attempt"] + 1 if key in state else 1
        try:
            result = run_router(
                paced,
                prompt["prompt"],
                prompt["task_type"],
                arm=arm,
                validator=graders.structural_validator(prompt),
                tracer=tracer,
                config=effective_config,
                models=effective_models,
                run_id=run_id,
                prompt_id=prompt_id,
                repeat=repeat,
            )
        except DailyQuotaExhausted as exc:
            req_rows = build_request_rows(
                run_id,
                prompt,
                arm,
                repeat,
                None,
                paced.calls[before:],
                run_attempt,
                is_fixture=is_fixture,
            )
            if req_rows:
                with requests_path.open("a", encoding="utf-8", newline="\n") as rfh:
                    rfh.write("".join(json.dumps(r) + "\n" for r in req_rows))
                    rfh.flush()
            # No row for this key: it stays pending for the next day.
            stats["quota_model"] = exc.model
            stats["quota_retry_delay"] = exc.retry_delay
            finish("daily_quota_exhausted")
            stats["message"] = (
                f"daily free quota exhausted for {exc.model}; {stats['done']} keys done, "
                f"{stats['remaining']} pending; rerun after the reset"
            )
            log(stats["message"])
            return stats
        if key in state:
            stats["keys_retried"] += 1
        rows = build_rows(
            run_id,
            prompt,
            arm,
            repeat,
            result,
            paced.calls[before:],
            run_attempt,
            is_fixture=is_fixture,
            prompts_sha=effective_sha,
            fingerprint=fingerprint,
        )
        req_rows = build_request_rows(
            run_id,
            prompt,
            arm,
            repeat,
            result,
            paced.calls[before:],
            run_attempt,
            is_fixture=is_fixture,
        )
        with raw_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
            fh.flush()
        with requests_path.open("a", encoding="utf-8", newline="\n") as rfh:
            rfh.write("".join(json.dumps(r) + "\n" for r in req_rows))
            rfh.flush()
        final_row = rows[-1]
        current[key] = {
            "attempt": run_attempt,
            "final_status": final_row["status"],
            "final_error_code": final_row["error_code"],
        }
        stats["keys_run"] += 1
        final = result.final
        seen = sum(1 for k in current if k in in_space)
        elapsed = clock() - started
        eta = elapsed / stats["keys_run"] * max(total - seen, 0)
        log(
            f"[{seen}/{total}] repeat={repeat} {prompt['id']} arm={arm} "
            f"rows={len(rows)} status={'ok' if result.ok else 'error'} "
            f"elapsed={elapsed:.0f}s calls={len(paced.calls)} eta~{eta:.0f}s"
        )
        if final.error is not None and final.error.code == 429:
            consecutive_429 += 1
        else:
            consecutive_429 = 0
        if stop_on_quota and consecutive_429 >= stop_on_quota:
            return finish("daily_quota")
        has_5xx = any(
            att.error is not None and (att.error.code is None or att.error.code >= 500)
            for att in result.attempts
        )
        consecutive_5xx = consecutive_5xx + 1 if has_5xx else 0
        if stop_on_5xx and consecutive_5xx >= stop_on_5xx:
            finish("upstream_5xx")
            stats["message"] = (
                f"stopped after {consecutive_5xx} consecutive key(s) hitting upstream 5xx/network "
                f"errors to protect daily quota; {stats['done']} keys done, "
                f"{stats['remaining']} pending; rerun later"
            )
            log(stats["message"])
            return stats
        if sleep_between_keys > 0:
            sleep(sleep_between_keys)
    return finish(None)


def env_number(name: str, default: float) -> float:
    """Read a non-negative finite number from the environment; exit 2 if invalid."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not math.isfinite(value) or value < 0:
        print(f"{name} must be a non-negative finite number, got {raw!r}", file=sys.stderr)
        raise SystemExit(2)
    return value


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or positive")
    return value


def non_negative_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    return value


def status_report(prompts, raw_path, arms, repeats, models) -> str:
    """Per arm: done (latest attempt ok), error (latest attempt failed) and pending (no row).
    Keys that will run next are the pending ones plus errors with a retryable code. Strong calls
    still needed: arm A and D keys to run, plus arm B keys whose rule-1/2/3 tier is strong
    (validation escalations and fallbacks are not predictable and not counted)."""
    state = load_key_state(raw_path)
    lines = [f"models: fast={models['fast']} strong={models['strong']} repeats={repeats}"]
    strong_needed = 0
    for arm in arms:
        done = error = pending = to_run = strong = 0
        for key in _key_space(prompts, [arm], repeats):
            s = state.get(key)
            if s is None:
                pending += 1
            elif s["final_status"] == "ok":
                done += 1
                continue
            else:
                error += 1
                if not is_retryable_state(s):
                    continue
            to_run += 1
            prompt = next(p for p in prompts if p["id"] == key[0])
            if arm in ("A", "D") or (
                arm == "B" and choose_tier(prompt["task_type"], prompt["prompt"]) == "strong"
            ):
                strong += 1
        strong_needed += strong
        lines.append(
            f"arm {arm}: done={done} error={error} pending={pending} "
            f"to_run={to_run} strong_calls_needed={strong}"
        )
    lines.append(f"strong-model calls still needed ({models['strong']}): {strong_needed}")
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arms", default="A,B,C,D")
    p.add_argument("--repeats", type=positive_int, default=3)
    p.add_argument("--out", default=None, help="output dir (default artifacts/; dry-run: temp dir)")
    p.add_argument(
        "--min-interval-fast",
        type=non_negative_float,
        default=env_number("BENCH_MIN_INTERVAL_FAST", 4.5),
        help="seconds between fast-model requests (env BENCH_MIN_INTERVAL_FAST, default 4.5)",
    )
    p.add_argument(
        "--min-interval-strong",
        type=non_negative_float,
        default=env_number("BENCH_MIN_INTERVAL_STRONG", 13.0),
        help="seconds between strong-model requests (env BENCH_MIN_INTERVAL_STRONG, default 13)",
    )
    p.add_argument(
        "--sleep-between-keys",
        type=non_negative_float,
        default=env_number("BENCH_SLEEP_BETWEEN_KEYS", 0.0),
        metavar="SECONDS",
        help="extra pause after each key (env BENCH_SLEEP_BETWEEN_KEYS, default 0)",
    )
    p.add_argument(
        "--max-calls",
        type=positive_int,
        default=None,
        help="stop after N provider calls (counts retries; checked between keys)",
    )
    p.add_argument(
        "--stop-on-daily-quota",
        type=non_negative_int,
        default=3,
        metavar="N",
        help="abort after N consecutive keys that end in 429 after full backoff (0 disables)",
    )
    p.add_argument(
        "--stop-on-5xx",
        type=non_negative_int,
        default=2,
        metavar="N",
        help="abort after N consecutive keys hit 5xx/network errors to protect quota (0 disables)",
    )
    p.add_argument(
        "--max-retries",
        type=non_negative_int,
        default=4,
        metavar="N",
        help="retries per failed 429/5xx request (default 4; use e.g. 1 under daily free caps)",
    )
    p.add_argument(
        "--strong-model", default=None, help="strong model id (beats ROUTER_STRONG_MODEL)"
    )
    p.add_argument("--fast-model", default=None, help="fast model id (beats ROUTER_FAST_MODEL)")
    p.add_argument(
        "--status",
        action="store_true",
        help="print done/error/pending per arm from raw_runs.jsonl and exit (no network)",
    )
    p.add_argument("--dry-run", action="store_true", help="fake provider, no network")
    p.add_argument("--prompts", default=str(graders.PROMPTS_PATH))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms) or len(arms) != len(set(arms)):
        print(f"--arms must be a non-empty list of unique arms from {ARMS}", file=sys.stderr)
        return 2
    names = models_from_env()
    if args.fast_model:
        names["fast"] = args.fast_model
    if args.strong_model:
        names["strong"] = args.strong_model
    prompts_path = Path(args.prompts)
    prompts = graders.load_prompts(prompts_path)
    prompts_hash = graders.prompts_sha256(prompts_path)
    if args.status:
        out = Path(args.out) if args.out else DEFAULT_OUT
        print(status_report(prompts, out / "raw_runs.jsonl", arms, args.repeats, names))
        return 0
    if args.dry_run:
        out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="otel_dry_"))
        if _inside(out, DEFAULT_OUT):
            print("--dry-run must not write into artifacts/; choose another --out", file=sys.stderr)
            return 2
        provider = FakeProvider(default=Response("dry-run", input_tokens=100, output_tokens=10))
        intervals = {}
        config = RouterConfig(sleep=lambda _s: None, max_retries=args.max_retries)
    else:
        if not os.environ.get("GEMINI_API_KEY"):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
        from otel_genai_router.providers.gemini import GeminiProvider

        out = Path(args.out) if args.out else DEFAULT_OUT
        provider = GeminiProvider()
        intervals = {
            names["fast"]: args.min_interval_fast,
            names["strong"]: args.min_interval_strong,
        }
        config = None
    try:
        stats = run_benchmark(
            prompts,
            provider,
            out,
            arms=arms,
            repeats=args.repeats,
            intervals=intervals,
            max_calls=args.max_calls,
            stop_on_quota=args.stop_on_daily_quota,
            stop_on_5xx=args.stop_on_5xx,
            max_retries=args.max_retries,
            sleep_between_keys=0.0 if args.dry_run else args.sleep_between_keys,
            config=config,
            models=names,
            prompts_sha256=prompts_hash,
            fixture=bool(args.dry_run),
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if stats.get("message"):
        print(stats["message"])
    if args.max_calls is not None:
        print("max-calls counts provider calls including retries and is checked between keys")
    failed = stats["failed"]
    print(
        f"summary: done={stats['done']} remaining={stats['remaining']} "
        f"run_now={stats['run_now']} calls={stats['calls']} stopped={stats['stopped']} "
        f"failed_retryable_pending={failed['retryable_pending']} "
        f"failed_not_retryable={failed['not_retryable']}"
    )
    if stats["next_command"]:
        print(f"next: {stats['next_command']}")
    print(f"out={out} {json.dumps(stats)}")
    return 3 if stats["stopped"] in ("daily_quota", "daily_quota_exhausted", "upstream_5xx") else 0


if __name__ == "__main__":
    sys.exit(main())
