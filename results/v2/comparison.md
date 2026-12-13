# Comparison

## Overall

| metric | base-v2 | lora-v2 |
|---|---|---|
| answer_acc | 0.167 | 0.413 |
| tool_seq_acc | 0.147 | 0.540 |
| valid_call_rate | 0.672 | 1.000 |
| calc_when_needed | 0.790 | 0.343 |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 1.9 | 2.2 |
| avg_gen_tokens | 157.0 | 426.2 |

## Type: calc (n=11)

| metric | base-v2 | lora-v2 |
|---|---|---|
| answer_acc | 0.909 | 1.000 |
| tool_seq_acc | 1.000 | 1.000 |
| valid_call_rate | 1.000 | 1.000 |
| calc_when_needed | – | – |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 2.0 | 2.0 |
| avg_gen_tokens | 50.3 | 48.2 |

## Type: date (n=11)

| metric | base-v2 | lora-v2 |
|---|---|---|
| answer_acc | 0.909 | 1.000 |
| tool_seq_acc | 1.000 | 1.000 |
| valid_call_rate | 1.000 | 1.000 |
| calc_when_needed | – | – |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 2.0 | 2.0 |
| avg_gen_tokens | 107.2 | 102.0 |

## Type: sum (n=128)

| metric | base-v2 | lora-v2 |
|---|---|---|
| answer_acc | 0.039 | 0.312 |
| tool_seq_acc | 0.000 | 0.461 |
| valid_call_rate | 0.646 | 1.000 |
| calc_when_needed | 0.790 | 0.343 |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 1.9 | 2.3 |
| avg_gen_tokens | 170.5 | 486.6 |

## Configs

- **base-v2**: model `models/Qwen2.5-1.5B-Instruct`, adapter `None`, n=150, run `runs/20261205-012508-eval-base-v2`
- **lora-v2**: model `models/Qwen2.5-1.5B-Instruct`, adapter `runs/20261205-014308-train/adapters`, n=150, run `runs/20261205-035629-eval-lora-v2`
