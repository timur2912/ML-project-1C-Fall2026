# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "transformers>=4.51",
#   "trl>=0.19",
#   "peft>=0.14",
#   "accelerate",
#   "datasets",
#   "huggingface_hub",
# ]
# ///
"""LoRA fine-tuning on a cloud GPU (Colab / any CUDA box / Hugging Face Jobs) with TRL + PEFT, same data
and hyperparameters as the local mlx-lm run, so results are comparable.

Hugging Face Jobs (the inline metadata above makes this a UV script; see scripts/hf_job.sh):
  hf jobs uv run --flavor a100-large --secrets HF_TOKEN -v ./data_v2:/data --timeout 3h \
      scripts/train_trl.py --model Qwen/Qwen2.5-3B-Instruct --data /data --out /tmp/out \
      --push-to-hub <user>/litetuning-qwen2.5-3b-tools-v2

Pipeline:
  1. unrolled chat+tools jsonl  ->  prompt/completion strings via the model's own chat template
     (prompt = everything before the last assistant turn, completion = that turn + <|im_end|>)
  2. SFTTrainer with completion-only loss (== mlx-lm --mask-prompt)
  3. save the LoRA adapter, merge it into the base weights and save a plain HF model that mlx-lm can load
     directly (python scripts/evaluate.py --name lora-v2-3b --model <merged_dir> --data data_v2/test.jsonl),
     optionally push both to the Hub.

Colab:
  !pip install -q "trl>=0.19" "peft>=0.14" "transformers>=4.51" accelerate datasets
  !python scripts/train_trl.py --model Qwen/Qwen2.5-3B-Instruct --data data_v2 --out runs_cloud/v2-3b \
       --max-steps 1500 --push-to-hub <user>/litetuning-qwen2.5-3b-tools-v2

Local check without a GPU (only renders prompt/completion files):
  python scripts/train_trl.py --model models/Qwen2.5-1.5B-Instruct --data data_v2 --out /tmp/x --export-only
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def to_prompt_completion(rows: list[dict], tokenizer) -> list[dict]:
    out = []
    for r in rows:
        msgs, tools = r["messages"], r.get("tools")
        assert msgs[-1]["role"] == "assistant", "unrolled examples must end with an assistant turn"
        prompt = tokenizer.apply_chat_template(msgs[:-1], tools=tools, add_generation_prompt=True, tokenize=False)
        full = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False)
        assert full.startswith(prompt), "chat template is not prefix-consistent"
        out.append({"prompt": prompt, "completion": full[len(prompt):]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data_v2"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=2560)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--push-to-hub", default=None, help="repo id for the merged model; adapter goes to <repo>-lora")
    ap.add_argument("--export-only", action="store_true", help="only write prompt/completion jsonl and exit")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    args.out.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name in ("train", "valid"):
        rows = to_prompt_completion(load_jsonl(args.data / f"{name}.jsonl"), tokenizer)
        splits[name] = rows
        with open(args.out / f"{name}_pc.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} prompt/completion pairs")
    json.dump({k: v for k, v in vars(args).items() if not isinstance(v, Path)} | {"data": str(args.data)},
              open(args.out / "config.json", "w"), indent=2)
    if args.export_only:
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    train_ds = Dataset.from_list(splits["train"]).shuffle(seed=args.seed)
    eval_ds = Dataset.from_list(splits["valid"]).select(range(min(100, len(splits["valid"]))))

    peft_config = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = dict(
        output_dir=str(args.out / "checkpoints"),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=250,
        save_total_limit=3,
        seed=args.seed,
        report_to="none",
        completion_only_loss=True,
        gradient_checkpointing=True,
    )
    try:
        sft_config = SFTConfig(max_length=args.max_length, **cfg)
    except TypeError:  # older TRL
        sft_config = SFTConfig(max_seq_length=args.max_length, **cfg)

    trainer = SFTTrainer(model=model, args=sft_config, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.train()

    # training curve for scripts/plots.py (plain "Iter N: Train loss X" format)
    with open(args.out / "train.log", "w") as f:
        for rec in trainer.state.log_history:
            if "loss" in rec:
                f.write(f"Iter {rec['step']}: Train loss {rec['loss']:.4f}\n")
            if "eval_loss" in rec:
                f.write(f"Iter {rec['step']}: Val loss {rec['eval_loss']:.4f}\n")

    adapter_dir = args.out / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    merged = trainer.model.merge_and_unload()
    merged_dir = args.out / "merged"
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print("adapter:", adapter_dir, "\nmerged:", merged_dir)

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        for repo, folder in [(args.push_to_hub, merged_dir), (args.push_to_hub + "-lora", adapter_dir)]:
            api.create_repo(repo, exist_ok=True)
            api.upload_folder(repo_id=repo, folder_path=str(folder))
            print("pushed", repo)


if __name__ == "__main__":
    main()
