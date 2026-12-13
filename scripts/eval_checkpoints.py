"""Evaluate every saved LoRA checkpoint (NNNN_adapters.safetensors) on a test subset -> learning curve.

  python scripts/eval_checkpoints.py --train-run runs/<id>-train --data data_v2/test.jsonl --limit 50
  python scripts/eval_checkpoints.py --watch --data data_v2/test.jsonl --limit 50   # follow the newest train run

Writes runs/<id>-train/checkpoints_eval.json and results/plots/checkpoint_curve.png.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from litetuning.agent import build_graph, run_episode  # noqa: E402
from litetuning.datagen import read_jsonl  # noqa: E402
from litetuning.metrics import aggregate, score  # noqa: E402

CKPT_RE = re.compile(r"^(\d+)_adapters\.safetensors$")


def list_checkpoints(adapters: Path) -> list[tuple[int, Path]]:
    out = [(int(m.group(1)), p) for p in adapters.glob("*_adapters.safetensors") if (m := CKPT_RE.match(p.name))]
    return sorted(out)


def checkpoint_dir(adapters: Path, step: int, ckpt: Path) -> Path:
    """mlx-lm loads <dir>/adapters.safetensors + adapter_config.json, so stage each checkpoint in its own dir."""
    d = adapters.parent / "ckpt_eval" / f"{step:07d}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(adapters / "adapter_config.json", d / "adapter_config.json")
    if not (d / "adapters.safetensors").exists():
        shutil.copy(ckpt, d / "adapters.safetensors")
    return d


def evaluate(model_path: str, adapter_dir: Path, examples: list[dict], max_turns: int, max_tokens: int) -> dict:
    from mlx_lm import load

    model, tokenizer = load(model_path, adapter_path=str(adapter_dir))
    graph = build_graph(model, tokenizer, max_turns=max_turns, max_tokens=max_tokens)
    rows = []
    for ex in examples:
        ep = run_episode(graph, ex["messages"][0]["content"], ex["messages"][1]["content"], tools=ex["tools"])
        rows.append(score(ep, ex["meta"]))
    return aggregate(rows)


def plot_curve(results: dict, out: Path, base: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plots import SERIES, TEXT, TEXT2, style

    steps = sorted(int(k) for k in results)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    colors = {"overall": SERIES["lora"], "sum": SERIES["base"], "date": "#00b894", "calc": "#f2a600"}
    for key, color in colors.items():
        ys = [(results[str(s)]["overall"] if key == "overall" else results[str(s)]["by_type"].get(key, {}))
              .get("answer_acc") for s in steps]
        if any(y is not None for y in ys):
            ax.plot(steps, [y or 0 for y in ys], marker="o", markersize=5, linewidth=2, color=color, label=key)
    if base:
        ax.axhline(base["overall"]["answer_acc"], color=TEXT2, linestyle="--", linewidth=1, label="base overall")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("training iteration", color=TEXT2)
    ax.set_ylabel("answer_acc", color=TEXT2)
    ax.set_title("Answer accuracy vs training iteration (test subset)", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5)
    style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-run", type=Path, default=None)
    ap.add_argument("--watch", action="store_true", help="follow the newest runs/*-train and wait for checkpoints")
    ap.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data_v2/test.jsonl"))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--base-results", type=Path, default=Path("results/base-v2.json"))
    ap.add_argument("--plot", type=Path, default=Path("results/plots/checkpoint_curve.png"))
    args = ap.parse_args()

    examples = read_jsonl(args.data)[: args.limit]
    base = json.load(open(args.base_results))["metrics"] if args.base_results.exists() else None

    run = args.train_run
    if args.watch:
        started = time.strftime("%Y%m%d-%H%M%S")
        while True:
            # only train runs created after this script started (run dirs are named <timestamp>-train)
            runs = sorted(p for p in Path("runs").glob("*-train") if p.name > started or p == args.train_run)
            if runs and (runs[-1] / "adapters" / "adapter_config.json").exists():
                run = runs[-1]
                break
            print("waiting for a train run with adapter_config.json ...", flush=True)
            time.sleep(60)
    assert run is not None, "--train-run or --watch required"
    adapters = run / "adapters"
    out_json = run / "checkpoints_eval.json"
    results = json.load(open(out_json)) if out_json.exists() else {}
    print(f"train run: {run}, subset: {len(examples)} examples", flush=True)

    while True:
        pending = [(s, p) for s, p in list_checkpoints(adapters) if str(s) not in results]
        for step, ckpt in pending:
            t0 = time.time()
            m = evaluate(args.model, checkpoint_dir(adapters, step, ckpt), examples, args.max_turns, args.max_tokens)
            results[str(step)] = m
            json.dump(results, open(out_json, "w"), ensure_ascii=False, indent=2)
            by = {t: round(v["answer_acc"], 2) for t, v in m["by_type"].items()}
            print(f"step {step}: answer_acc={m['overall']['answer_acc']:.3f} {by} "
                  f"tool_seq={m['overall']['tool_seq_acc']:.2f} ({time.time() - t0:.0f}s)", flush=True)
            plot_curve(results, args.plot, base)
        final_done = (adapters / "adapters.safetensors").exists()
        if not args.watch or (final_done and not pending):
            break
        time.sleep(60)
    print("checkpoint curve:", args.plot)


if __name__ == "__main__":
    main()
