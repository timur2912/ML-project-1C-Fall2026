"""Plots: training curve from runs/<id>/train.log, and base-vs-lora metric charts from results/*.json.

  python scripts/plots.py --train-log runs/<id>/train.log --runs base lora
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# categorical slots 1 and 2 of the reference palette (light surface)
SERIES = {"base": "#257de0", "lora": "#f47230"}
FALLBACK = ["#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
# mlx-lm >= 0.30 table format: "    10    0.600 ▼       73      2.6k" / "    50    val 0.296    31.89s"
TRAIN_RE = re.compile(r"^\s*(\d+)\s+(\d+\.\d+)\s*[▼▲]?\s", re.MULTILINE)
VAL_RE = re.compile(r"^\s*(\d+)\s+val\s+(\d+\.\d+)", re.MULTILINE)
# older plain format
TRAIN_RE_OLD = re.compile(r"Iter (\d+): Train loss ([\d.]+)")
VAL_RE_OLD = re.compile(r"Iter (\d+): Val loss ([\d.]+)")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def color_for(name: str, i: int) -> str:
    return SERIES.get(name, FALLBACK[i % len(FALLBACK)])


def plot_training(log: Path, out: Path) -> None:
    text = ANSI_RE.sub("", log.read_text(encoding="utf-8"))
    tr = [(int(i), float(v)) for i, v in (TRAIN_RE.findall(text) or TRAIN_RE_OLD.findall(text))]
    va = [(int(i), float(v)) for i, v in (VAL_RE.findall(text) or VAL_RE_OLD.findall(text))]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    if tr:
        ax.plot(*zip(*tr), color=SERIES["base"], linewidth=2, label="train loss")
    if va:
        ax.plot(*zip(*va), color=SERIES["lora"], linewidth=2, marker="o", markersize=5, label="val loss")
    ax.set_xlabel("iteration", color=TEXT2)
    ax.set_ylabel("loss", color=TEXT2)
    ax.set_title("LoRA training loss", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def grouped_bars(ax, labels: list[str], series: dict[str, list[float | None]], fmt="{:.2f}"):
    n = len(series)
    width = 0.8 / n
    for i, (name, vals) in enumerate(series.items()):
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(labels))]
        vs = [v if v is not None else 0 for v in vals]
        bars = ax.bar(xs, vs, width=width * 0.92, color=color_for(name, i), label=name, linewidth=0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    "–" if v is None else fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=0)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=n)
    style(ax)


def plot_overall(runs: dict[str, dict], out: Path) -> None:
    metrics = ["answer_acc", "tool_seq_acc", "valid_call_rate", "calc_when_needed", "finished_rate"]
    series = {n: [r["metrics"]["overall"].get(m) for m in metrics] for n, r in runs.items()}
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    grouped_bars(ax, metrics, series)
    ax.set_ylim(0, 1.12)
    ax.set_title("Overall metrics on the test set (higher is better)", color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_by_type(runs: dict[str, dict], out: Path) -> None:
    types = sorted({t for r in runs.values() for t in r["metrics"]["by_type"]})
    series = {n: [r["metrics"]["by_type"].get(t, {}).get("answer_acc") for t in types] for n, r in runs.items()}
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    grouped_bars(ax, types, series)
    ax.set_ylim(0, 1.12)
    ax.set_title("Answer accuracy by task type", color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_turns(run_dirs: dict[str, Path], out: Path) -> None:
    """Distribution of assistant turns per episode, from the full eval json in runs/."""
    counts = {}
    for name, d in run_dirs.items():
        ep = json.load(open(d / f"eval-{name}.json", encoding="utf-8"))["episodes"]
        c = {}
        for e in ep:
            c[e["score"]["turns"]] = c.get(e["score"]["turns"], 0) + 1
        counts[name] = c
    turns = sorted({t for c in counts.values() for t in c})
    series = {n: [c.get(t, 0) / sum(c.values()) for t in turns] for n, c in counts.items()}
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    grouped_bars(ax, [str(t) for t in turns], series)
    ax.set_xlabel("assistant turns per episode", color=TEXT2)
    ax.set_ylabel("share of episodes", color=TEXT2)
    ax.set_ylim(0, 1.12)
    ax.set_title("Turns per episode", color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["base", "lora"])
    ap.add_argument("--train-log", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    out = args.results_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for n in args.runs:
        p = args.results_dir / f"{n}.json"
        if p.exists():
            runs[n] = json.load(open(p, encoding="utf-8"))
    if runs:
        plot_overall(runs, out / "metrics_overall.png")
        plot_by_type(runs, out / "answer_acc_by_type.png")
        plot_turns({n: Path(r["run_dir"]) for n, r in runs.items()}, out / "turns_distribution.png")
    if args.train_log:
        plot_training(args.train_log, out / "training_loss.png")
    print("plots written to", out)


if __name__ == "__main__":
    main()
