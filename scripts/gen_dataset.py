"""Generate the synthetic dataset.

  python scripts/gen_dataset.py --n 3000 --seed 0 --out data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from litetuning import datagen, datagen_v2  # noqa: E402
from litetuning.tools import execute  # noqa: E402


def verify(examples: list[dict]) -> int:
    """Re-run every tool call in the reference trajectories and compare with stored outputs."""
    bad = 0
    for ex in examples:
        ms = ex["messages"]
        for i, m in enumerate(ms):
            if m["role"] == "assistant" and m.get("tool_calls"):
                for j, call in enumerate(m["tool_calls"]):
                    fn = call["function"]
                    result, ok = execute(fn["name"], fn["arguments"])
                    if not ok or json.loads(ms[i + 1 + j]["content"]) != json.loads(result):
                        bad += 1
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--version", type=int, choices=[1, 2], default=2)
    args = ap.parse_args()

    gen = datagen if args.version == 1 else datagen_v2
    examples = gen.generate(args.n, args.seed)
    bad = verify(examples)
    stats = datagen.write_splits(args.out, examples, args.valid_frac, args.test_frac)
    from collections import Counter
    stats["types"] = dict(Counter(e["meta"]["type"] for e in examples))
    stats["sum_with_calculator"] = sum(1 for e in examples if e["meta"]["type"] == "sum"
                                       and "calculator" in e["meta"]["tool_seq"])
    stats["version"] = args.version
    stats["seed"] = args.seed
    stats["n"] = args.n
    stats["tool_output_mismatches"] = bad
    with open(args.out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if bad:
        sys.exit(f"ERROR: {bad} tool outputs in the dataset do not match the real tools")


if __name__ == "__main__":
    main()
