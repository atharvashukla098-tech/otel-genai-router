"""Draw a 300 DPI per-task-type breakdown chart from ``summary.json`` for the poster.

    python benchmarks/make_task_chart.py --summary artifacts/matched_26_summary.json \
        --out artifacts/charts_matched/task_type_breakdown.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

import make_charts

TASKS = ("classification", "extraction", "reasoning")
ARM_ORDER = ("A", "B", "C", "D")


def make_task_chart(summary: dict, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_dir = out_path.parent
    if summary["metadata"].get("fixture") and (
        out_dir.resolve() == make_charts.ARTIFACTS.resolve()
        or make_charts.ARTIFACTS.resolve() in out_dir.resolve().parents
    ):
        raise ValueError("refusing to write fixture charts into artifacts/")
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [a for a in ARM_ORDER if a in summary["arms"]]
    fig, (ax_pass, ax_lat) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    width = 0.25 if len(arms) <= 3 else 0.20
    x_pos = list(range(len(TASKS)))

    for idx, arm in enumerate(arms):
        offset = (idx - (len(arms) - 1) / 2) * width
        color = make_charts.ARM_COLORS.get(arm, "#555555")
        label = make_charts._label(arm)
        xs = [x + offset for x in x_pos]

        rates, latencies, tok_labels = [], [], []
        for task in TASKS:
            sub = summary["arms"][arm]["by_task_type"].get(task)
            if sub and sub["pass_rate"] is not None:
                rates.append(sub["pass_rate"] * 100)
                latencies.append(sub["latency_ms"]["p50"] or 0.0)
                reason_tok = sub["tokens"]["reasoning"]
                tok_labels.append(f"{reason_tok}r" if reason_tok else "0r")
            else:
                rates.append(0.0)
                latencies.append(0.0)
                tok_labels.append("n/a")

        bars_p = ax_pass.bar(xs, rates, width, label=label, color=color)
        ax_pass.bar_label(bars_p, fmt="%.0f%%", fontsize=7.5, padding=2)

        bars_l = ax_lat.bar(xs, latencies, width, label=label, color=color)
        lat_text = [
            f"{lat / 1000:.1f}s\n{tok}" if lat >= 1000 else f"{lat:.0f}ms\n{tok}"
            for lat, tok in zip(latencies, tok_labels, strict=True)
        ]
        ax_lat.bar_label(bars_l, labels=lat_text, fontsize=6.5, padding=2)

    ax_pass.set_xticks(x_pos, [t.title() for t in TASKS])
    ax_pass.set_ylim(0, 118)
    ax_pass.set_ylabel("Pass rate (%)")
    ax_pass.set_title("Pass rate by task type")
    ax_pass.grid(axis="y", alpha=0.3)
    ax_pass.legend(fontsize=7, loc="lower left")

    ax_lat.set_xticks(x_pos, [t.title() for t in TASKS])
    max_lat = max(
        (
            summary["arms"][a]["by_task_type"].get(t, {}).get("latency_ms", {}).get("p50") or 0
            for a in arms
            for t in TASKS
        ),
        default=1000,
    )
    ax_lat.set_ylim(0, max_lat * 1.24 if max_lat > 0 else 100)
    ax_lat.set_ylabel("Median last-request latency (ms)")
    ax_lat.set_title("Median latency & reasoning tokens (r)")
    ax_lat.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    make_charts._finish(
        fig,
        summary,
        out_path,
        "Labels above right bars show median API latency and total reasoning tokens (r).",
    )
    return out_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Draw per-task-type breakdown chart from summary.json")
    p.add_argument("--summary", default=str(make_charts.ARTIFACTS / "summary.json"))
    p.add_argument(
        "--out", default=str(make_charts.ARTIFACTS / "charts" / "task_type_breakdown.png")
    )
    args = p.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    try:
        path = make_task_chart(summary, Path(args.out))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
