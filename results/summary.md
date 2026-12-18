# Evaluation Summary

## Accuracy by Model and Condition

| Model | Condition | Correct | Total | Accuracy (%) | Invalid | Baseline (%) |
|---|---|---:|---:|---:|---:|---:|
| cosmos-turkish-llama-8b-dpo | `en_standard` | 16 | 64 | 25.00% | 4 | 12.50% |
| cosmos-turkish-llama-8b-dpo | `tr_standard` | 11 | 64 | 17.19% | 3 | 12.50% |
| cosmos-turkish-llama-8b-dpo | `tr_distractor` | 8 | 64 | 12.50% | 3 | 12.50% |
| gemini-3.1-flash-lite | `en_standard` | 63 | 64 | 98.44% | 0 | 12.50% |
| gemini-3.1-flash-lite | `tr_standard` | 59 | 64 | 92.19% | 0 | 12.50% |
| gemini-3.1-flash-lite | `tr_distractor` | 63 | 64 | 98.44% | 0 | 12.50% |

## Paired Case-Level Transitions

| Model | Comparison | Paired N | C→C | I→I | C→I | I→C | Net Δ | McNemar p | C→I Case IDs | I→C Case IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| cosmos-turkish-llama-8b-dpo | `en_vs_tr` | 64 | 5 | 42 | 11 | 6 | -5 | 0.3323 | full_001, full_010, full_014, full_016, full_025, full_039, full_044, full_051, full_053, full_054, full_055 | full_020, full_037, full_049, full_050, full_059, full_060 |
| cosmos-turkish-llama-8b-dpo | `tr_vs_tr_distractor` | 64 | 4 | 49 | 7 | 4 | -3 | 0.5488 | full_012, full_034, full_037, full_040, full_046, full_049, full_059 | full_024, full_026, full_045, full_053 |
| gemini-3.1-flash-lite | `en_vs_tr` | 64 | 58 | 0 | 5 | 1 | -4 | 0.2188 | full_004, full_006, full_016, full_041, full_051 | full_042 |
| gemini-3.1-flash-lite | `tr_vs_tr_distractor` | 64 | 59 | 1 | 0 | 4 | +4 | 0.1250 | — | full_004, full_006, full_041, full_051 |
