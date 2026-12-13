"""Evaluate a model (optionally with a LoRA adapter) on data/test.jsonl with the LangGraph agent.

  python scripts/evaluate.py --name base
  python scripts/evaluate.py --name lora --adapter-path runs/<id>/adapters
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from litetuning import runlog  # noqa: E402
from litetuning.agent import build_graph, run_episode  # noqa: E402
from litetuning.datagen import read_jsonl  # noqa: E402
from litetuning.metrics import aggregate, score  # noqa: E402

DEFAULT_MODEL = "models/Qwen2.5-1.5B-Instruct"  # local copy of Qwen/Qwen2.5-1.5B-Instruct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name, e.g. base or lora")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    from mlx_lm import load

    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    graph = build_graph(model, tokenizer, max_turns=args.max_turns, max_tokens=args.max_tokens)

    examples = read_jsonl(args.data)
    if args.limit:
        examples = examples[: args.limit]

    config = {"model": args.model, "adapter_path": args.adapter_path, "data": str(args.data),
              "n_examples": len(examples), "max_turns": args.max_turns, "max_tokens": args.max_tokens,
              "decoding": "greedy"}
    run = runlog.new_run(f"eval-{args.name}", config)

    rows, episodes = [], []
    t0 = time.time()
    for i, ex in enumerate(examples):
        system, user = ex["messages"][0]["content"], ex["messages"][1]["content"]
        ep = run_episode(graph, system, user, tools=ex["tools"])
        s = score(ep, ex["meta"])
        rows.append(s)
        episodes.append({"idx": i, "meta": ex["meta"], "score": s, "final_answer": ep["final_answer"],
                         "calls": ep["calls"], "messages": ep["messages"], "raw_outputs": ep["raw_outputs"]})
        mark = "✓" if s["answer_acc"] else "✗"
        print(f"[{i + 1}/{len(examples)}] {mark} {s['type']:4s} turns={s['turns']} "
              f"calls={[c['name'] for c in ep['calls']]} answer={ep['final_answer'][:80]!r}", flush=True)

    metrics = aggregate(rows)
    metrics["elapsed_sec"] = round(time.time() - t0, 1)
    out = {"name": args.name, "config": config, "metrics": metrics,
           "run_dir": str(run.relative_to(runlog.ROOT))}

    runlog.write_json(run / f"eval-{args.name}.json", {**out, "episodes": episodes})
    runlog.write_json(args.results_dir / f"{args.name}.json", out)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"run dir: {run}")


if __name__ == "__main__":
    main()
