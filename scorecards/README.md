# Maxout Scorecards Leaderboard

Auto-generated from `scorecards/*/*/latest.json` by `python3 eval/render_scorecards.py`.

## Cross-Engine Performance, Quality & Quantization Matrix

| Engine | Hardware | Quant / KV | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Speculative 1-Way | Multi-Way / HTTP SSE | Quality Gate | Quant Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`apple-m4pro-macos-metal/inkling2-mini`](../engines/apple-m4pro-macos-metal/inkling2-mini/README.md) | Apple M4 Pro (20-core GPU, 48 GiB Unified RAM) | `12g-tight-dq6 + k8v4 (484K)` | `566.4 -> 411.7` | `46.74 -> 31.69` | `53.4-77.3` (`40.1` @ 64K) | `91.3-101.1` HTTP (`337ms` 28K) | **PASS** (`dNLL +0.0000`) | KLD `0.0322` / Top-1 `95.7%` / Needle `PASS` |
| [`apple-m4pro-macos-metal/qwen4-35b-a3b`](../engines/apple-m4pro-macos-metal/qwen4-35b-a3b/README.md) | Apple M4 Pro (20-core GPU, 48 GiB Unified RAM) | `oQ4e + Q8 KV (500K)` | `949.7 -> 905.3` (`796.6` @ 300K) | `59.23 -> 57.29` | `76.5-150.0` (`217.1` @ 66K) | `138.7-148.2` HTTP / `194-241` W=4 | **PASS** (`dNLL +0.0065`) | KLD `0.0240` / Top-1 `95.7%` / Needle `PASS` |
| [`nvidia-rtx4060ti-win-cuda/inkling2-mini`](../engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/README.md) | NVIDIA GeForce RTX 4060 Ti 16 GB | `12g-tight + k4v4-g3 (312K)` | `1956.0 -> 1497.0` | `50.80 -> 46.00` | `53-68` short (`46-55` @ 64K) | `89.1-111.6` W=4 (`161.3` CLI) | **PASS** (`dNLL +0.0000`) | KLD `0.0216` / Top-1 `96.9%` / Needle `PASS` |

## History & Schema

Each engine stores its authoritative latest snapshot at `scorecards/<hardware>/<model>/latest.json` and an append-only milestone log at `scorecards/<hardware>/<model>/history.jsonl`.
