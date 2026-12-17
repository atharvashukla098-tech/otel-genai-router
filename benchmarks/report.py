"""Format ``summary.json`` as markdown tables (no analysis; every number is read from the summary).

    python benchmarks/report.py --summary artifacts/summary.json --out artifacts/results_table.md

The same text is printed to stdout and written to ``--out``. Tables built from a synthetic
fixture are marked ``SYNTHETIC FIXTURE`` and are refused if ``--out`` is inside ``artifacts/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
NA = "n/a"

ARM_COLUMNS = (
    "Arm",
    "Keys",
    "Pass rate",
    "Wilson 95%",
    "Cost promo total (USD)",
    "Cost promo/key (USD)",
    "Cost standard total (USD)",
    "Cost standard/key (USD)",
    "Latency P50 (ms)",
    "Latency P95 (ms)",
    "Tokens in",
    "Tokens out",
    "Tokens reasoning",
    "Rows fast",
    "Rows strong",
    "Fallback rows",
    "Validation escalations",
    "Provider fallbacks",
    "HTTP 429",
    "Retries",
    "Failed keys",
    "Re-attempted keys",
)
TASK_COLUMNS = (
    "Arm",
    "Task type",
    "Keys",
    "Pass rate",
    "Wilson 95%",
    "Cost promo/key (USD)",
    "Cost standard/key (USD)",
    "Latency P50 (ms)",
    "Latency P95 (ms)",
    "Tokens in",
    "Tokens out",
    "Tokens reasoning",
    "Rows fast",
    "Rows strong",
    "Fallback rows",
    "HTTP 429",
    "Retries",
    "Failed keys",
    "Re-attempted keys",
)


def fmt_num(value, digits: int) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def fmt_int(value) -> str:
    return NA if value is None else str(int(value))


def fmt_pass(stats: dict) -> str:
    if stats["pass_rate"] is None:
        return NA
    return f"{stats['passes']}/{stats['keys']} ({stats['pass_rate'] * 100:.1f}%)"


def fmt_interval(stats: dict) -> str:
    interval = stats.get("wilson95")
    if not interval:
        return NA
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]"


def _common(stats: dict) -> dict:
    cost = stats["cost_usd_est"]
    counts = stats["counts"]
    tokens = stats.get("tokens") or {}
    return {
        "Keys": str(stats["keys"]),
        "Pass rate": fmt_pass(stats),
        "Wilson 95%": fmt_interval(stats),
        "Cost promo total (USD)": fmt_num(cost["promo"]["total"], 6),
        "Cost promo/key (USD)": fmt_num(cost["promo"]["per_key"], 6),
        "Cost standard total (USD)": fmt_num(cost["standard"]["total"], 6),
        "Cost standard/key (USD)": fmt_num(cost["standard"]["per_key"], 6),
        "Latency P50 (ms)": fmt_num(stats["latency_ms"]["p50"], 0),
        "Latency P95 (ms)": fmt_num(stats["latency_ms"]["p95"], 0),
        "Tokens in": fmt_int(tokens.get("input")),
        "Tokens out": fmt_int(tokens.get("output")),
        "Tokens reasoning": fmt_int(tokens.get("reasoning")),
        "Rows fast": str(stats["route_split"]["rows_by_tier"]["fast"]),
        "Rows strong": str(stats["route_split"]["rows_by_tier"]["strong"]),
        "Fallback rows": str(counts["fallback_rows"]),
        "Validation escalations": str(counts["validation_escalations"]),
        "Provider fallbacks": str(counts["provider_fallbacks"]),
        "HTTP 429": str(counts["http_429"]),
        "Retries": str(counts["retries"]),
        "Failed keys": str(counts["failed_keys"]),
        "Re-attempted keys": str(counts.get("reattempted_keys", 0)),
    }


def table(columns: tuple[str, ...], rows: list[dict]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines += ["| " + " | ".join(row[c] for c in columns) + " |" for row in rows]
    return lines


def build_report(summary: dict) -> str:
    meta = summary["metadata"]
    tags = []
    if meta.get("fixture"):
        tags.append("SYNTHETIC FIXTURE")
    if not meta.get("coverage", {}).get("complete", True):
        tags.append("INCOMPLETE RUN")
    marker = f" ({', '.join(tags)})" if tags else ""
    arm_rows, task_rows = [], []
    for arm, stats in sorted(summary["arms"].items()):
        arm_rows.append({"Arm": arm, **_common(stats)})
        for task_type, sub in sorted(stats["by_task_type"].items()):
            task_rows.append({"Arm": arm, "Task type": task_type, **_common(sub)})
    settings = meta.get("arm_settings") or {}
    levels = {arm: s.get("thinking_level") for arm, s in settings.items()}
    lines = [f"## Per arm{marker}", ""]
    lines += table(ARM_COLUMNS, arm_rows)
    lines += ["", f"## Per arm and task type{marker}", ""]
    lines += table(TASK_COLUMNS, task_rows)
    lines += [
        "",
        "## Metadata",
        "",
        f"- git commit: {meta.get('git_commit') or NA}",
        f"- git dirty: {meta.get('git_dirty')}",
        f"- prompts sha256: {meta.get('prompts_sha256') or NA}",
        f"- models: {', '.join(meta.get('models') or []) or NA}",
        f"- python: {meta.get('python') or NA}",
        f"- thinking level by arm: {json.dumps(levels, sort_keys=True)}",
        f"- fixture: {bool(meta.get('fixture'))}",
        f"- coverage: {json.dumps(meta.get('coverage'), sort_keys=True)}",
        f"- sample size note: {meta.get('note_small_n') or NA}",
        f"- latency definition: {meta.get('latency_definition') or NA}",
        f"- re-attempted keys: {json.dumps(meta.get('reattempts'), sort_keys=True)}",
        f"- cost note: {meta.get('cost_note') or NA}",
    ]
    return "\n".join(lines) + "\n"


def _inside(path: Path, parent: Path) -> bool:
    return path.resolve() == parent.resolve() or parent.resolve() in path.resolve().parents


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Format summary.json as markdown tables")
    p.add_argument("--summary", default=str(ARTIFACTS / "summary.json"))
    p.add_argument("--out", default=str(ARTIFACTS / "results_table.md"))
    args = p.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out = Path(args.out)
    if summary["metadata"].get("fixture") and _inside(out, ARTIFACTS):
        print("refusing to write a fixture table into artifacts/", file=sys.stderr)
        return 2
    text = build_report(summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
