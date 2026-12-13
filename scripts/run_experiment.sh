#!/usr/bin/env bash
# Full pipeline for one experiment iteration: eval base -> train LoRA -> eval lora -> compare -> plots
#   scripts/run_experiment.sh                       # v1: data/, configs/lora_qwen2.5_1.5b.yaml, names base/lora
#   scripts/run_experiment.sh v2                    # v2: data_v2/, configs/lora_v2_qwen2.5_1.5b.yaml, names base-v2/lora-v2
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
V="${1:-v1}"
if [ "$V" = "v1" ]; then DATA=data; CONFIG=configs/lora_qwen2.5_1.5b.yaml; SUF=""; else DATA=data_$V; CONFIG=configs/lora_${V}_qwen2.5_1.5b.yaml; SUF="-$V"; fi

echo "### STAGE eval-base$SUF"
$PY scripts/evaluate.py --name "base$SUF" --data "$DATA/test.jsonl"
echo "### STAGE train$SUF"
scripts/train.sh "$CONFIG" "$DATA"
TRAIN_RUN=$(ls -td runs/*-train | head -1)
echo "### STAGE eval-lora$SUF ($TRAIN_RUN)"
$PY scripts/evaluate.py --name "lora$SUF" --data "$DATA/test.jsonl" --adapter-path "$TRAIN_RUN/adapters"
echo "### STAGE compare$SUF"
$PY scripts/compare.py "base$SUF" "lora$SUF"
$PY scripts/plots.py --runs "base$SUF" "lora$SUF" --train-log "$TRAIN_RUN/train.log"
echo "### STAGE done$SUF"
