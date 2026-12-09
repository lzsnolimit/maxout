# Maxout Scorecards Leaderboard

Auto-generated from `scorecards/*/*/latest.json` by `python3 eval/render_scorecards.py`.

## Cross-Engine Performance, Quality & Quantization Matrix

| Engine | Hardware | Quant / KV | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Speculative 1-Way | Multi-Way / HTTP SSE | Quality Gate | Quant Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`apple-m4pro-macos-metal/inkling2-mini`](../engines/apple-m4pro-macos-metal/inkling2-mini/README.md) | Apple M4 Pro (20-core GPU, 48 GiB Unified RAM) | `12g-tight-dq6 + k8v4 (484K)` | `566.4 -> 411.7` | `46.74 -> 31.69` | `53.4-77.3` (`40.1` @ 64K) | `91.3-101.1` HTTP (`337ms` 28K) | **PASS** (`dNLL +0.0000`) | KLD `0.0322` / Top-1 `95.7%` / Needle `PASS` |
| [`apple-m4pro-macos-metal/qwen4-35b-a3b`](../engines/apple-m4pro-macos-metal/qwen4-35b-a3b/README.md) | Apple M4 Pro (20-core GPU, 48 GiB Unified RAM) | `oQ4e-1207 + Q8 KV (500K)` | `949.7 -> 905.3` (`796.6` @ 300K) | `59.23 -> 57.29` | `76.7-157.3` (`222.4` @ 66K) | `138.7-148.2` HTTP / `197-241` W=4 | **PASS** (`dNLL +0.0065`) | KLD `0.0240` / Top-1 `95.7%` / Needle `PASS` |
| [`nvidia-rtx4060ti-win-cuda/inkling2-mini`](../engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/README.md) | NVIDIA GeForce RTX 4060 Ti 16 GB | `12g-tight-dq6-pi + k4v4-g3 (297K)` | `2994.6 -> 2379.0` | `51.86 -> 40.79` | `49.6-70.3` (not exact) | `43.90` C=1 / `109.7` C=4 / `93.15` C=6 HTTP | **FAIL** (L0 fail, L2 fail) (`dNLL +0.0000`); 6 parts not supported | KLD `0.0322` / Top-1 `95.7%` / Needle `PASS` |

## History & Schema

Each engine stores its authoritative latest snapshot at `scorecards/<hardware>/<model>/latest.json` and an append-only milestone log at `scorecards/<hardware>/<model>/history.jsonl`.
