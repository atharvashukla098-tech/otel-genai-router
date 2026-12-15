"""Run the frozen prompt set through arms A (always strong), B (router rules), C (always fast)
and D (always strong with thinking_level LOW; see ``router.ARM_D_DEFINITION``).

Loop order is repeat -> prompt -> arm, so an interrupted run is still balanced. Every call is
appended to ``<out>/raw_runs.jsonl`` (failures included) and the run is resumable on the key
``(prompt_id, arm, repeat)``. On resume, keys whose latest attempt ended in a retryable error
(transport, 429, 5xx) are re-run and appended with ``attempt`` + 1; older rows are kept. Graded
failures and non-retryable 4xx errors are not re-run. ``--dry-run`` uses the offline fake provider and never touches the
network or the default ``artifacts/`` directory.

    python benchmarks/run_benchmark.py --dry-run --out <temp dir>
    python benchmarks/run_benchmark.py              # live; needs GEMINI_API_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import graders
from otel_genai_router.exporters import setup_tracing
from otel_genai_router.providers.base import Response
from otel_genai_router.providers.fake import FakeProvider
from otel_genai_router.router import ARMS, RouterConfig, models_from_env, run_router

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
    "model",
    "route",
    "tier",
    "thinking_level",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "latency_ms",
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
)


class PacedRecordingProvider:
    """Wraps a provider: enforces a minimum interval between requests to the same model and
    records the wall-clock latency of every provider call (retries included)."""

    def __init__(self, inner, intervals=None, *, clock=time.monotonic, sleep=time.sleep):
        self.inner = inner
        self.intervals = intervals or {}
        self.clock = clock
        self.sleep = sleep
        self._last_start: dict[str, float] = {}
        self.calls: list[dict] = []

    def generate(self, model, prompt, **kwargs):
        interval = self.intervals.get(model, 0.0)
        last = self._last_start.get(model)
        if interval and last is not None:
            wait = interval - (self.clock() - last)
            if wait > 0:
                self.sleep(wait)
        self._last_start[model] = self.clock()
        start = time.perf_counter()
        ok = False
        try:
            response = self.inner.generate(model, prompt, **kwargs)
            ok = True
            return response
        finally:
            self.calls.append({"latency_ms": (time.perf_counter() - start) * 1000, "ok": ok})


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
            "final_status": row.get("status"),
            "final_error_code": row.get("error_code"),
        }
        for key, (attempt, _index, row) in best.items()
    }


def is_retryable_state(state: dict) -> bool:
    """A key is re-run when its latest attempt ended in a transport, 429 or 5xx error."""
    if state["final_status"] != "error":
        return False
    code = state["final_error_code"]
    return code is None or code == 429 or code >= 500


def load_done_keys(raw_path: Path) -> set[tuple[str, str, int]]:
    """Keys that will not be re-run: finished, graded, or failed with a non-retryable error."""
    return {k for k, s in load_key_state(raw_path).items() if not is_retryable_state(s)}


def build_rows(
    run_id: str, prompt: dict, arm: str, repeat: int, result, call_log: list, attempt: int = 1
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
                "model": att.model,
                "route": att.route,
                "tier": att.tier,
                "thinking_level": att.thinking_level,
                "input_tokens": resp.input_tokens if resp else None,
                "output_tokens": resp.output_tokens if resp else None,
                "reasoning_tokens": resp.reasoning_tokens if resp else None,
                "latency_ms": chunk[-1]["latency_ms"] if chunk else None,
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
            }
        )
    return rows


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
    config: RouterConfig | None = None,
    models: dict[str, str] | None = None,
    clock=time.monotonic,
    sleep=time.sleep,
    log=print,
) -> dict:
    """Run all missing (prompt, arm, repeat) keys; return a small stats dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_runs.jsonl"
    state = load_key_state(raw_path)
    done = {k for k, s in state.items() if not is_retryable_state(s)}
    paced = PacedRecordingProvider(provider, intervals, clock=clock, sleep=sleep)
    tracer = setup_tracing(out_dir / "traces.jsonl", console=False).get_tracer("otel_genai_router")
    run_id = uuid.uuid4().hex[:12]
    total = repeats * len(prompts) * len(arms)
    stats = {
        "keys_total": total,
        "keys_skipped": 0,
        "keys_run": 0,
        "keys_retried": 0,
        "calls": 0,
        "stopped": None,
    }
    consecutive_429 = 0
    for repeat in range(1, repeats + 1):
        for prompt in prompts:
            for arm in arms:
                key = (prompt["id"], arm, repeat)
                if key in done:
                    stats["keys_skipped"] += 1
                    continue
                if max_calls is not None and len(paced.calls) >= max_calls:
                    stats["stopped"] = "max_calls"
                    stats["calls"] = len(paced.calls)
                    return stats
                before = len(paced.calls)
                result = run_router(
                    paced,
                    prompt["prompt"],
                    prompt["task_type"],
                    arm=arm,
                    validator=graders.structural_validator(prompt),
                    tracer=tracer,
                    config=config,
                    models=models,
                )
                run_attempt = state[key]["attempt"] + 1 if key in state else 1
                if key in state:
                    stats["keys_retried"] += 1
                rows = build_rows(
                    run_id, prompt, arm, repeat, result, paced.calls[before:], run_attempt
                )
                with raw_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write("".join(json.dumps(r) + "\n" for r in rows))
                    fh.flush()
                done.add(key)
                stats["keys_run"] += 1
                final = result.final
                log(
                    f"[{len(done)}/{total}] repeat={repeat} {prompt['id']} arm={arm} "
                    f"rows={len(rows)} status={'ok' if result.ok else 'error'}"
                )
                if final.error is not None and final.error.code == 429:
                    consecutive_429 += 1
                else:
                    consecutive_429 = 0
                if stop_on_quota and consecutive_429 >= stop_on_quota:
                    stats["stopped"] = "daily_quota"
                    stats["calls"] = len(paced.calls)
                    return stats
    stats["calls"] = len(paced.calls)
    return stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arms", default="A,B,C,D")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default=None, help="output dir (default artifacts/; dry-run: temp dir)")
    p.add_argument("--min-interval-fast", type=float, default=4.5)
    p.add_argument("--min-interval-strong", type=float, default=13.0)
    p.add_argument("--max-calls", type=int, default=None, help="stop after N provider calls")
    p.add_argument(
        "--stop-on-daily-quota",
        type=int,
        default=3,
        metavar="N",
        help="abort after N consecutive keys that end in 429 after full backoff (0 disables)",
    )
    p.add_argument("--dry-run", action="store_true", help="fake provider, no network")
    p.add_argument("--prompts", default=str(graders.PROMPTS_PATH))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        print(f"--arms must be a comma list of {ARMS}", file=sys.stderr)
        return 2
    if args.dry_run:
        out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="otel_dry_"))
        if out.resolve() == DEFAULT_OUT.resolve():
            print("--dry-run must not write into artifacts/; choose another --out", file=sys.stderr)
            return 2
        provider = FakeProvider(default=Response("dry-run", input_tokens=100, output_tokens=10))
        intervals = {}
        config = RouterConfig(sleep=lambda _s: None)
    else:
        if not os.environ.get("GEMINI_API_KEY"):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
        from otel_genai_router.providers.gemini import GeminiProvider

        out = Path(args.out) if args.out else DEFAULT_OUT
        provider = GeminiProvider()
        names = models_from_env()
        intervals = {
            names["fast"]: args.min_interval_fast,
            names["strong"]: args.min_interval_strong,
        }
        config = None
    stats = run_benchmark(
        graders.load_prompts(Path(args.prompts)),
        provider,
        out,
        arms=arms,
        repeats=args.repeats,
        intervals=intervals,
        max_calls=args.max_calls,
        stop_on_quota=args.stop_on_daily_quota,
        config=config,
    )
    print(f"out={out} {json.dumps(stats)}")
    return 3 if stats["stopped"] == "daily_quota" else 0


if __name__ == "__main__":
    sys.exit(main())
