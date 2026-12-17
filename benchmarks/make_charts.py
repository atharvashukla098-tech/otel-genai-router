"""Draw three 300 DPI PNG charts from ``summary.json`` (never from hard-coded numbers).

    python benchmarks/make_charts.py --summary artifacts/summary.json --out artifacts/charts

Charts built from a synthetic fixture carry a visible watermark and are refused if the output
directory is inside ``artifacts/``. Costs are estimated at published list prices.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DPI = 300
FIGSIZE = (8, 5)
REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
ARM_LABELS = {
    "A": "A: always strong",
    "B": "B: router",
    "C": "C: always fast",
    "D": "D: always strong, low thinking",
}
ARM_COLORS = {"A": "#1b6ca8", "B": "#2a9d5c", "C": "#d9822b", "D": "#8e44ad"}
COST_CAPTION = "Costs are estimated at published API list price (not billed amounts)."


def _label(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def _finish(fig, summary: dict, path: Path, caption: str) -> None:
    fig.text(0.01, 0.01, caption, fontsize=7, color="#444444")
    if summary["metadata"].get("fixture"):
        fig.text(
            0.5,
            0.5,
            "SYNTHETIC FIXTURE",
            fontsize=40,
            color="red",
            alpha=0.25,
            ha="center",
            va="center",
            rotation=25,
        )
    if not summary["metadata"].get("coverage", {}).get("complete", True):
        fig.text(
            0.5,
            0.35,
            "INCOMPLETE RUN",
            fontsize=34,
            color="#b45309",
            alpha=0.30,
            ha="center",
            va="center",
            rotation=25,
        )
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def cost_vs_passrate(summary: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for arm, stats in summary["arms"].items():
        lo, hi = stats["wilson95"]
        rate = stats["pass_rate"]
        yerr = [[max(0.0, rate - lo)], [max(0.0, hi - rate)]]
        for price, marker, fill in (("promo", "o", True), ("standard", "s", False)):
            ax.errorbar(
                stats["cost_usd_est"][price]["per_key"],
                rate,
                yerr=yerr,
                fmt=marker,
                capsize=4,
                color=ARM_COLORS.get(arm),
                markerfacecolor=ARM_COLORS.get(arm) if fill else "white",
                label=f"{_label(arm)} ({price} price)",
            )
    ax.set_xlabel("Estimated USD per prompt run (list price)")
    ax.set_ylabel("Pass rate (95% Wilson interval)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Estimated cost vs pass rate")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, summary, path, COST_CAPTION)


def latency_p50_p95(summary: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    arms = list(summary["arms"])
    width = 0.38
    for offset, key in ((-width / 2, "p50"), (width / 2, "p95")):
        values = [summary["arms"][a]["latency_ms"][key] or 0 for a in arms]
        bars = ax.bar([i + offset for i in range(len(arms))], values, width, label=key.upper())
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(range(len(arms)), [_label(a) for a in arms])
    ax.set_ylabel("Last-request latency per prompt run (ms)")
    ax.set_title("Last-request latency P50 / P95")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(
        fig,
        summary,
        path,
        "Last-request API latency only (excludes pacing; spans include retries/pacing).",
    )


def routing_split(summary: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    arms = list(summary["arms"])
    fast = [summary["arms"][a]["route_split"]["rows_by_tier"]["fast"] for a in arms]
    strong = [summary["arms"][a]["route_split"]["rows_by_tier"]["strong"] for a in arms]
    ax.bar(range(len(arms)), fast, label="fast model calls", color="#d9822b")
    ax.bar(range(len(arms)), strong, bottom=fast, label="strong model calls", color="#1b6ca8")
    ticks = []
    for arm in arms:
        c = summary["arms"][arm]["counts"]
        ticks.append(
            f"{_label(arm)}\nfallbacks {c['fallback_rows']}, 429s {c['http_429']}, "
            f"failed {c['failed_keys']}"
        )
    ax.set_xticks(range(len(arms)), ticks, fontsize=8)
    ax.set_ylabel("Provider call rows")
    ax.set_title("Model split, fallbacks and errors")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(
        fig,
        summary,
        path,
        "Rows include escalations and fallbacks; failed = final attempt error.",
    )


def make_charts(summary: dict, out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    if summary["metadata"].get("fixture") and (
        out_dir.resolve() == ARTIFACTS.resolve() or ARTIFACTS.resolve() in out_dir.resolve().parents
    ):
        raise ValueError("refusing to write fixture charts into artifacts/")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in (
        ("cost_vs_passrate.png", cost_vs_passrate),
        ("latency_p50_p95.png", latency_p50_p95),
        ("routing_split.png", routing_split),
    ):
        fn(summary, out_dir / name)
        paths.append(out_dir / name)
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Draw charts from summary.json")
    p.add_argument("--summary", default=str(ARTIFACTS / "summary.json"))
    p.add_argument("--out", default=str(ARTIFACTS / "charts"))
    args = p.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    try:
        paths = make_charts(summary, args.out)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    for path in paths:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
