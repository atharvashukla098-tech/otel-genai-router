"""Turn ``raw_runs.jsonl`` into ``summary.json``. Every number is computed from the raw rows.

Definitions
- A *key* is one (prompt_id, arm, repeat). Its outcome is its last row (the final attempt after
  any escalation or fallback). It passes only if status is ok and the deterministic grader passed;
  errors count as failures.
- Pass-rate confidence intervals are 95% Wilson intervals (z = 1.96) over keys. Repeats of the
  same prompt are not independent samples, so the intervals are optimistic.
- Latency per key is the sum of the wall-clock latency of each of its rows (last request of each
  attempt; backoff sleeps and pacing waits excluded). Percentiles use linear interpolation
  between order statistics (the same as numpy's default).
- Costs are estimated at published list prices (see ``metadata.prices``) from token counts,
  summed over the latest attempt of each key plus any successful (``status == "ok"``) calls from
  superseded prior attempts, so escalations, fallbacks, and partial-retry spend are included.
- Resume re-runs keys whose last attempt ended in a retryable error and appends rows with a
  higher ``attempt`` number. Superseded error attempts stay in ``raw_runs.jsonl`` and are excluded
  from pass/latency totals (reported via ``counts.superseded_error_rows``,
  ``counts.superseded_ok_rows``, ``counts.reattempted_keys``).

    python benchmarks/analyze.py --raw artifacts/raw_runs.jsonl --out artifacts/summary.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

import graders
from otel_genai_router.pricing import PRICES
from otel_genai_router.router import ROUTER_RULE_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
TIERS = ("fast", "strong")
LATENCY_DEFINITION = (
    "latency_ms per key: sum of the last-request provider call duration of each attempt row "
    "(excludes pacing and prior retry/backoff sleeps); latency_total_ms covers retries/backoff "
    "when recorded; OTel span duration covers retries, backoff sleeps, and wrapper waits."
)
COST_NOTE = "Estimated at published API list price from token counts; not a billed amount."


def small_n_note(rows: list[dict], complete: bool) -> str:
    n_prompts = len({r["prompt_id"] for r in rows})
    n_repeats = len({int(r.get("repeat") or 1) for r in rows})
    n_arms = len({r["arm"] for r in rows})
    status = "" if complete else "; incomplete coverage across arms"
    return (
        f"n is small ({n_prompts} prompts x {n_repeats} repeat(s) across {n_arms} arm(s){status}); "
        "confidence intervals are wide and repeats of the same prompt are not independent samples."
    )


def coverage_info(keys: dict[tuple, list[dict]]) -> dict:
    """Measure per-arm (prompt_id, repeat) coverage and whether all present arms match."""
    arm_sets: dict[str, set[tuple[str, int]]] = {}
    for pid, arm, repeat in keys:
        arm_sets.setdefault(arm, set()).add((pid, repeat))
    if not arm_sets:
        return {"complete": False, "matched_keys": 0, "union_keys": 0, "arms": {}}
    union_keys = set().union(*arm_sets.values())
    matched_keys = set.intersection(*arm_sets.values())
    complete = len(matched_keys) == len(union_keys) and len(union_keys) > 0
    return {
        "complete": complete,
        "matched_keys": len(matched_keys),
        "union_keys": len(union_keys),
        "arms": {
            arm: {
                "keys": len(s),
                "missing_from_union": len(union_keys - s),
            }
            for arm, s in sorted(arm_sets.items())
        },
    }


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; None when n is 0."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if successes == 0 else min(p, max(0.0, centre - margin))
    hi = 1.0 if successes == n else max(p, min(1.0, centre + margin))
    return lo, hi


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile, q in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def load_rows(path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def group_keys(rows: list[dict]) -> tuple[dict[tuple, list[dict]], dict[tuple, dict]]:
    """Group rows by key, keeping only the rows of each key's highest run ``attempt``.

    Returns ``(keys, info)``; ``info[key]`` has ``attempts`` (the highest attempt number) and
    ``superseded_error_rows`` (error rows that belong to older attempts of that key).
    """
    everything: dict[tuple, list[dict]] = {}
    for row in rows:
        everything.setdefault((row["prompt_id"], row["arm"], row["repeat"]), []).append(row)
    keys: dict[tuple, list[dict]] = {}
    info: dict[tuple, dict] = {}
    for key, group in everything.items():
        latest = max(r.get("attempt", 1) for r in group)
        keys[key] = sorted(
            (r for r in group if r.get("attempt", 1) == latest), key=lambda r: r["attempt_index"]
        )
        info[key] = {
            "attempts": latest,
            "superseded_error_rows": sum(
                1 for r in group if r.get("attempt", 1) < latest and r["status"] == "error"
            ),
            "superseded_ok_rows": [
                r for r in group if r.get("attempt", 1) < latest and r["status"] == "ok"
            ],
        }
    return keys, info


def _sum(rows: list[dict], field: str) -> float:
    return sum(r[field] or 0 for r in rows)


def stats_for(keys: list[list[dict]], info: list[dict] | None = None) -> dict:
    """Statistics over a list of keys (each a list of attempt rows).

    ``info`` is an optional parallel list of per-key dicts from ``group_keys``.
    """
    if info is None:
        info = [{"attempts": 1, "superseded_error_rows": 0, "superseded_ok_rows": []}] * len(keys)
    rows = [r for group in keys for r in group]
    prior_ok_rows = [r for i in info for r in i.get("superseded_ok_rows", ())]
    billed_rows = [*rows, *prior_ok_rows]
    finals = [group[-1] for group in keys]
    passes = sum(
        1
        for f in finals
        if f["status"] == "ok" and f.get("attempt_final", True) is True and f["grader_pass"] is True
    )
    n = len(keys)
    interval = wilson(passes, n)
    latencies = [
        sum(r["latency_ms"] for r in group if r["latency_ms"] is not None)
        for group in keys
        if any(r["latency_ms"] is not None for r in group)
    ]
    total_latencies = [
        sum(r["total_latency_ms"] for r in group)
        for group in keys
        if group and all(r.get("total_latency_ms") is not None for r in group)
    ]
    promo = _sum(billed_rows, "cost_usd_est_promo")
    standard = _sum(billed_rows, "cost_usd_est_standard")
    return {
        "keys": n,
        "passes": passes,
        "pass_rate": passes / n if n else None,
        "wilson95": list(interval) if interval else None,
        "tokens": {
            "input": int(_sum(billed_rows, "input_tokens")),
            "output": int(_sum(billed_rows, "output_tokens")),
            "reasoning": int(_sum(billed_rows, "reasoning_tokens")),
        },
        "cost_usd_est": {
            "promo": {"total": promo, "per_key": promo / n if n else None},
            "standard": {"total": standard, "per_key": standard / n if n else None},
        },
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "n": len(latencies),
        },
        "latency_total_ms": {
            "p50": percentile(total_latencies, 50),
            "p95": percentile(total_latencies, 95),
            "n": len(total_latencies),
        },
        "route_split": {
            "rows_by_tier": {t: sum(1 for r in rows if r["tier"] == t) for t in TIERS},
            "final_by_tier": {
                t: sum(1 for f in finals if f["tier"] == t) for t in ("fast", "strong")
            },
        },
        "counts": {
            "rows": len(rows),
            "fallback_rows": sum(1 for r in rows if r["fallback"]),
            "validation_escalations": sum(
                1 for r in rows if r["fallback_reason"] == "validation_escalation"
            ),
            "provider_fallbacks": sum(
                1 for r in rows if r["fallback"] and r["fallback_reason"] != "validation_escalation"
            ),
            "http_429": int(_sum(rows, "http_429_count")),
            "retries": int(_sum(rows, "retries")),
            "error_rows": sum(1 for r in rows if r["status"] == "error"),
            "failed_keys": sum(
                1 for f in finals if f["status"] == "error" or f.get("attempt_final") is False
            ),
            "reattempted_keys": sum(1 for i in info if i["attempts"] > 1),
            "superseded_error_rows": sum(i["superseded_error_rows"] for i in info),
            "superseded_ok_rows": len(prior_ok_rows),
        },
    }


def _version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=20
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _constraints_sha256() -> str | None:
    path = REPO_ROOT / "constraints.txt"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def collect_metadata(
    rows: list[dict], *, fixture: bool, coverage: dict, prompts_sha256: str | None = None
) -> dict:
    status = _git("status", "--porcelain")
    stamps = sorted(r["ts_utc"] for r in rows)
    row_hashes = sorted({r["prompts_sha256"] for r in rows if r.get("prompts_sha256")})
    effective_prompts_sha = prompts_sha256 or (
        row_hashes[0] if row_hashes else graders.prompts_sha256()
    )
    return {
        "fixture": fixture,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "otel_genai_router_version": _version("otel-genai-router"),
        "environment_packages": {
            name: _version(name)
            for name in ("opentelemetry-semantic-conventions", "pytest", "ruff")
        },
        "constraints_sha256": _constraints_sha256(),
        "packages": {
            name: _version(name)
            for name in (
                "google-genai",
                "opentelemetry-api",
                "opentelemetry-sdk",
                "jsonschema",
                "matplotlib",
            )
        },
        "models": sorted({r["model"] for r in rows}),
        "models_by_tier": {t: sorted({r["model"] for r in rows if r["tier"] == t}) for t in TIERS},
        "run_date_utc": {"first": stamps[0], "last": stamps[-1]} if stamps else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "prompts_sha256": effective_prompts_sha,
        "router_rule_version": ROUTER_RULE_VERSION,
        "latency_definition": LATENCY_DEFINITION,
        "cost_note": COST_NOTE,
        "prices": {
            model: {
                label: dataclasses.asdict(price)
                for label, price in zip(("promo", "standard"), pair, strict=True)
            }
            for model, pair in PRICES.items()
        },
        "coverage": coverage,
        "note_small_n": small_n_note(rows, coverage["complete"]),
    }


def arm_settings(rows: list[dict]) -> dict[str, dict]:
    """Per arm, the single thinking_level used (None when the arm never sets one)."""
    levels: dict[str, set] = {}
    for r in rows:
        levels.setdefault(r["arm"], set()).add(r.get("thinking_level"))
    settings = {}
    for arm in sorted(levels):
        if len(levels[arm]) > 1:
            raise ValueError(
                f"arm {arm} has mixed thinking_level values: {sorted(map(str, levels[arm]))}"
            )
        settings[arm] = {"thinking_level": next(iter(levels[arm]))}
    return settings


def summarize(
    rows: list[dict], *, require_complete: bool = False, prompts_sha256: str | None = None
) -> dict:
    flags = {bool(r.get("fixture") or r.get("run_type") == "synthetic") for r in rows}
    if len(flags) > 1:
        raise ValueError("raw rows mix fixture and real rows; refusing to summarize")
    settings = arm_settings(rows)
    for tier in TIERS:
        tier_models = sorted({r["model"] for r in rows if r["tier"] == tier})
        if len(tier_models) > 1:
            raise ValueError(
                f"raw rows mix {tier} models {tier_models}; mixing models invalidates the "
                f"comparison. Use one {tier} model for the whole study."
            )
    row_hashes = sorted({r["prompts_sha256"] for r in rows if r.get("prompts_sha256")})
    if len(row_hashes) > 1:
        raise ValueError(f"raw rows mix prompt hashes {row_hashes}; refusing to summarize")
    row_fps = sorted(
        {
            r["config_fingerprint"]
            for r in rows
            if r.get("config_fingerprint") and r.get("status") != "error"
        }
    )
    if len(row_fps) > 1:
        raise ValueError(f"raw rows mix config fingerprints {row_fps}; refusing to summarize")
    keys, info = group_keys(rows)
    coverage = coverage_info(keys)
    if require_complete and not coverage["complete"]:
        raise ValueError(
            f"incomplete coverage across arms ({coverage['matched_keys']}/{coverage['union_keys']} "
            "matched keys); finish the benchmark or omit --require-complete"
        )
    arms: dict[str, dict] = {}
    for arm in sorted({k[1] for k in keys}):
        arm_keys = {k: g for k, g in keys.items() if k[1] == arm}
        entry = stats_for(list(arm_keys.values()), [info[k] for k in arm_keys])
        entry["by_task_type"] = {}
        for tt in sorted({g[0]["task_type"] for g in arm_keys.values()}):
            sub = [k for k, g in arm_keys.items() if g[0]["task_type"] == tt]
            entry["by_task_type"][tt] = stats_for(
                [arm_keys[k] for k in sub], [info[k] for k in sub]
            )
        arms[arm] = entry
    metadata = collect_metadata(
        rows,
        fixture=flags == {True},
        coverage=coverage,
        prompts_sha256=prompts_sha256,
    )
    metadata["arm_settings"] = settings
    metadata["reattempts"] = {
        "keys": sum(1 for i in info.values() if i["attempts"] > 1),
        "by_arm": {
            arm: sum(1 for k, i in info.items() if k[1] == arm and i["attempts"] > 1)
            for arm in sorted({k[1] for k in info})
        },
    }
    return {"metadata": metadata, "arms": arms}


def _inside(path: Path, parent: Path) -> bool:
    return path.resolve() == parent.resolve() or parent.resolve() in path.resolve().parents


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Summarize raw_runs.jsonl into summary.json")
    p.add_argument("--raw", default=str(ARTIFACTS / "raw_runs.jsonl"))
    p.add_argument("--out", default=str(ARTIFACTS / "summary.json"))
    p.add_argument("--prompts", default=None, help="optional prompts file to record SHA-256")
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="refuse to summarize unless all arms share identical (prompt_id, repeat) keys",
    )
    args = p.parse_args(argv)
    rows = load_rows(args.raw)
    if not rows:
        print(f"no rows in {args.raw}", file=sys.stderr)
        return 2
    prompts_sha = graders.prompts_sha256(Path(args.prompts)) if args.prompts else None
    try:
        summary = summarize(
            rows, require_complete=args.require_complete, prompts_sha256=prompts_sha
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    out = Path(args.out)
    if summary["metadata"]["fixture"] and _inside(out, ARTIFACTS):
        print("refusing to write a fixture summary into artifacts/", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
