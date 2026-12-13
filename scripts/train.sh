#!/usr/bin/env bash
# Train a LoRA adapter with mlx-lm, logging everything into runs/<timestamp>-train/.
#   scripts/train.sh [configs/lora_qwen2.5_1.5b.yaml]
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/lora_qwen2.5_1.5b.yaml}"
DATA="${2:-data}"
RUN="runs/$(date +%Y%m%d-%H%M%S)-train"
mkdir -p "$RUN/adapters" "$RUN/data"

cp "$CONFIG" "$RUN/config.yaml"
cp "$DATA"/*.jsonl "$DATA"/stats.json "$RUN/data/" 2>/dev/null || true
.venv/bin/python - "$RUN" "$CONFIG" <<'EOF'
import json, sys, yaml
from pathlib import Path
sys.path.insert(0, ".")
from litetuning import runlog
run, cfg = Path(sys.argv[1]), yaml.safe_load(open(sys.argv[2]))
runlog.write_json(run / "config.json", {"name": "train", "env": runlog.environment(), "lora": cfg})
EOF

echo "run dir: $RUN"
.venv/bin/python -m mlx_lm lora -c "$CONFIG" --adapter-path "$RUN/adapters" 2>&1 | tee "$RUN/train.log"
echo "done: $RUN"
