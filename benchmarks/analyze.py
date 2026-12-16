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
  summed over all rows, so escalations and fallbacks are included.
- Resume re-runs keys whose last attempt ended in a retryable error and appends rows with a
  higher ``attempt`` number. Superseded attempts stay in ``raw_runs.jsonl`` but are excluded from
  totals; their count is reported (``counts.superseded_error_rows``, ``counts.reattempted_keys``).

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
SMALL_N_NOTE = (
    "n is small (27 prompts x 3 repeats per arm); confidence intervals are wide and repeats of "
    "the same prompt are not independent samples."
)
TIERS = ("fast", "strong")
LATENCY_DEFINITION = "per key: sum of the last-request wall-clock latency of each attempt row"
COST_NOTE = "Estimated at published API list price from token counts; not a billed amount."


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; None when n is 0."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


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
        }
    return keys, info


def _sum(rows: list[dict], field: str) -> float:
    return sum(r[field] or 0 for r in rows)


def stats_for(keys: list[list[dict]], info: list[dict] | None = None) -> dict:
    """Statistics over a list of keys (each a list of attempt rows).

    ``info`` is an optional parallel list of per-key dicts from ``group_keys``.
    """
    if info is None:
        info = [{"attempts": 1, "superseded_error_rows": 0}] * len(keys)
    rows = [r for group in keys for r in group]
    finals = [group[-1] for group in keys]
    passes = sum(1 for f in finals if f["status"] == "ok" and f["grader_pass"] is True)
    n = len(keys)
    interval = wilson(passes, n)
    latencies = [
        sum(r["latency_ms"] for r in group if r["latency_ms"] is not None)
        for group in keys
        if any(r["latency_ms"] is not None for r in group)
    ]
    promo = _sum(rows, "cost_usd_est_promo")
    standard = _sum(rows, "cost_usd_est_standard")
    return {
        "keys": n,
        "passes": passes,
        "pass_rate": passes / n if n else None,
        "wilson95": list(interval) if interval else None,
        "tokens": {
            "input": int(_sum(rows, "input_tokens")),
            "output": int(_sum(rows, "output_tokens")),
            "reasoning": int(_sum(rows, "reasoning_tokens")),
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
            "failed_keys": sum(1 for f in finals if f["status"] == "error"),
            "reattempted_keys": sum(1 for i in info if i["attempts"] > 1),
            "superseded_error_rows": sum(i["superseded_error_rows"] for i in info),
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


def collect_metadata(rows: list[dict], *, fixture: bool) -> dict:
    status = _git("status", "--porcelain")
    stamps = sorted(r["ts_utc"] for r in rows)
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
        "prompts_sha256": graders.prompts_sha256(),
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
        "note_small_n": SMALL_N_NOTE,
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


def summarize(rows: list[dict]) -> dict:
    flags = {bool(r.get("fixture")) for r in rows}
    if len(flags) > 1:
        raise ValueError("raw rows mix fixture and real rows; refusing to summarize")
    settings = arm_settings(rows)
    strong_models = sorted({r["model"] for r in rows if r["tier"] == "strong"})
    if len(strong_models) > 1:
        raise ValueError(
            f"raw rows mix strong models {strong_models}; mixing models invalidates the "
            "comparison. Use one strong model for the whole study (run_benchmark --strong-model)."
        )
    keys, info = group_keys(rows)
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
    metadata = collect_metadata(rows, fixture=flags == {True})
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
    args = p.parse_args(argv)
    rows = load_rows(args.raw)
    if not rows:
        print(f"no rows in {args.raw}", file=sys.stderr)
        return 2
    try:
        summary = summarize(rows)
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
