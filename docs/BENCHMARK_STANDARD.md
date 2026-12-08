# Maxout Standardized Evaluation Contract (Speed + Quality + Quantization)

Every engine under `engines/<hardware>/<model>/` must ship an `engine.json` manifest and pass three standardized gates before any optimization merges to `main`.

## 1. Speed (`eval/bench_speed.py`)
- **Protocol A (`llama-bench` Offline)**: Prompt processing (`pp512`, `pp2048`, `pp4096`, `pp8192`, `pp16384`, `pp32768`, `pp65536`, plus max-context) and plain autoregressive generation (`tg128`, speculation OFF) across context depths `d = 0, 512, 4K, 16K, 64K`.
- **Protocol B (Lossless Speculative)**: Fixed multi-workload 1-way suite (`novel_prose`, `coding_refactor`, `agent_json_edit`, `code_class_edit`) plus `W=4` concurrent real workloads, reporting tok/s, speedup, TPOT, avg tokens/round, acceptance %, and exact parity.
- **Protocol C (OpenAI HTTP SSE Serving)**: Live `POST /v1/chat/completions` (`stream: true`, `max_tokens: 128`) at `C = 1, 4, 6` measuring TTFT p50, TPOT/ITL p50, per-stream tok/s, aggregate E2E tok/s, and Cold vs. Warm Prefix-Cache TTFT.
- **Protocol D (Interleaved `A B B A A B` + Roofline %)**: Every speed optimization is validated with strict interleaved `A B B A A B` against the previous baseline (non-overlapping ranges) and reported as `%` of the device's measured ceiling in `eval/hardware.json`.

## 2. Quality Gate (`eval/check_quality.py`, Rule A)
- **L0**: Zero-warning Release + ASan/UBSan builds; `ctest` passes 100% under both `HLO=ON` and `REF=1`.
- **L1**: Teacher-forced NLL/PPL parity (`HLO` vs `REF=1`) on `eval/datasets/realistic_mixed_corpus.txt`.
- **L2**: Speculative lossless proof (exact greedy match + Monte Carlo rejection-sampling TVD `<= 0.002` + state rollback on sparse/SWA boundaries).
- **L3**: Server E2E (OpenAI + Anthropic SSE, tool calls, 4/4 warm CoW prefix-cache exact match vs cold, 0 memory leaks).

## 3. Quantization Audit (`eval/eval_quant.py` + `quant/`)
- Static artifact audit: exact size, SHA-256, per-tensor SQNR (dB) and cosine similarity, zero trailing-payload / zero Jinja2 supply-chain check.
- Dynamic quality vs. lossless reference: Logit KLD, `delta_ppl`, Top-1 / Top-5 agreement, and long-context Needle-in-a-Haystack retrieval on `eval/datasets/long_context_source.txt`.

## 4. Scorecards (`scorecards/<hardware>/<model>/`)
- `latest.json`: authoritative latest snapshot (`schema_version: 1`).
- `history.jsonl`: append-only milestone log tracking speed, quality, quantization, and Roofline utilization over time.
- `scorecards/README.md`: auto-rendered by `python3 eval/render_scorecards.py`.
