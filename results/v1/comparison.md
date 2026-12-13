# Comparison

## Overall

| metric | base | lora |
|---|---|---|
| answer_acc | 0.353 | 0.373 |
| tool_seq_acc | 0.593 | 0.947 |
| valid_call_rate | 0.805 | 0.987 |
| calc_when_needed | 0.705 | 1.000 |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 1.9 | 2.6 |
| avg_gen_tokens | 160.2 | 303.8 |

## Type: calc (n=36)

| metric | base | lora |
|---|---|---|
| answer_acc | 0.806 | 0.833 |
| tool_seq_acc | 1.000 | 1.000 |
| valid_call_rate | 1.000 | 1.000 |
| calc_when_needed | – | – |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 2.0 | 2.0 |
| avg_gen_tokens | 50.6 | 57.7 |

## Type: date (n=28)

| metric | base | lora |
|---|---|---|
| answer_acc | 0.750 | 0.929 |
| tool_seq_acc | 1.000 | 1.000 |
| valid_call_rate | 1.000 | 1.000 |
| calc_when_needed | – | – |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 2.0 | 2.0 |
| avg_gen_tokens | 83.7 | 90.1 |

## Type: sum (n=86)

| metric | base | lora |
|---|---|---|
| answer_acc | 0.035 | 0.000 |
| tool_seq_acc | 0.291 | 0.907 |
| valid_call_rate | 0.722 | 0.983 |
| calc_when_needed | 0.705 | 1.000 |
| finished_rate | 1.000 | 1.000 |
| avg_turns | 1.8 | 3.0 |
| avg_gen_tokens | 231.0 | 476.4 |

## Configs

- **base**: model `models/Qwen2.5-1.5B-Instruct`, adapter `None`, n=150, run `runs/20261205-000450-eval-base`
- **lora**: model `models/Qwen2.5-1.5B-Instruct`, adapter `runs/20261205-001646-train/adapters`, n=150, run `runs/20261205-005438-eval-lora`
