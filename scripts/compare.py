"""results/*.json -> results/comparison.md

  python scripts/compare.py base lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ["answer_acc", "tool_seq_acc", "valid_call_rate", "calc_when_needed", "finished_rate",
           "avg_turns", "avg_gen_tokens"]


def fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}" if 0 <= v <= 1 else f"{v:.1f}"
    return str(v)


def table(runs: dict[str, dict], section: str, key: str | None = None) -> str:
    names = list(runs)
    lines = [f"| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for m in METRICS:
        vals = []
        for n in names:
            block = runs[n]["metrics"][section] if key is None else runs[n]["metrics"][section].get(key, {})
            vals.append(fmt(block.get(m)))
        lines.append(f"| {m} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    runs = {n: json.load(open(args.results_dir / f"{n}.json", encoding="utf-8")) for n in args.names}
    parts = ["# Comparison", "", "## Overall", "", table(runs, "overall")]
    types = sorted({t for r in runs.values() for t in r["metrics"]["by_type"]})
    for t in types:
        n = next(iter(runs.values()))["metrics"]["by_type"][t]["n"]
        parts += ["", f"## Type: {t} (n={n})", "", table(runs, "by_type", t)]
    parts += ["", "## Configs", ""]
    for n, r in runs.items():
        parts.append(f"- **{n}**: model `{r['config']['model']}`, adapter `{r['config']['adapter_path']}`, "
                     f"n={r['config']['n_examples']}, run `{r['run_dir']}`")
    md = "\n".join(parts) + "\n"
    (args.results_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
