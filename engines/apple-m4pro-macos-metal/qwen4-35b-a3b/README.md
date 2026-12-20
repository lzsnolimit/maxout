<div align="center">

# qwen4-metal

**Native C++20 / Metal 3.1 + Metal 4.0 MPP inference engine for Qwen4-35B-A3B on Apple Silicon**

[![Platform](https://img.shields.io/badge/macOS-Apple%20Silicon%20Metal%203.1%20%2B%204.0-2563eb?style=flat-square)](#6-build--quick-start)
[![Device](https://img.shields.io/badge/M4%20Pro%2020--Core%2048GB-Verified-1f883d?style=flat-square)](#2-standard-benchmark-results-apple-m4-pro-48-gib)
[![Context Pool](https://img.shields.io/badge/Paged%20Q8%20KV-500K%20Tokens-0969da?style=flat-square)](#4-architecture--key-optimizations)
[![License](https://img.shields.io/badge/License-MITNC--1.0-6b7280?style=flat-square)](../../../LICENSE)

[Benchmark Methodology](#1-standard-benchmark-methodologies) | [Benchmarks](#2-standard-benchmark-results-apple-m4-pro-48-gib) | [M4 Pro Hardware](#3-apple-m4-pro-apple9-hardware-characteristics--why-prefill-leads) | [Architecture](#4-architecture--key-optimizations) | [Quality Parity](#5-zero-loss-quality-verification) | [Quick Start](#6-build--quick-start)

</div>

| `950 -> 905 tok/s` (`2K -> 64K` Prefill) | `59.2 -> 57.3 tok/s` (`512 -> 64K` Plain Decode) | `76.7 - 222.4 tok/s` (Lossless `1207` MTP) | `154 ms` Warm `10K` TTFT (`82x`) |
| :---: | :---: | :---: | :---: |
| `796.6 tok/s` even at `300K` (`T=1024`) | Only `-3.3%` decode drop over `128x` context | `156 - 157 tok/s` on real JSON/code edits (`2.6x-2.7x`) | `500,000-tok` Q8 Paged KV + CoW Hybrid Prefix Trie |

---

## 1. Standard Benchmark Methodologies

To make performance directly comparable with community benchmarks (`llama-bench`, `mlx-lm`, `vLLM`, `ollama`), all numbers below are reported under **three standard protocols** on the same hardware and commit (`3ba4070`):

1. **`llama-bench` Style (`ppN` / `tg128` across context depth `d`)**:
   - **`ppN` (Prompt Processing, tok/s)**: Pure prefill throughput at `N = 512, 2048, 4096, 8192, 16384, 32768, 65536` (and `300K`), with `--kv-quant q8 --mtp 0`.
   - **`tg128 @ d` (Plain Token Generation, tok/s & TPOT ms/tok)**: Pure autoregressive 1-way generation of 128 tokens with **speculation OFF (`--mtp 0`)** at `d = 0, 512, 4K, 16K, 64K`. This measures raw memory-bandwidth decode speed independent of prompt predictability.
2. **Lossless Speculative Decoding (`--mtp 3`, `1207` MTP Weights, 4 Workload Profiles + Multi-Way)**:
   - Speculative acceptance depends strongly on workload predictability, so results are broken out honestly across **open-ended prose** (`novel_prose`), **algorithmic code** (`coding_refactor`), **agent JSON editing** (`agent_json_edit`), **C++ class editing** (`code_class_edit`), **long-context continuation** (`66K`), and **4-way concurrent coding/JSON** (`--bench-spec-multi`).
3. **OpenAI HTTP SSE Serving (`vLLM` / `mlx-lm` / `ollama` API Style)**:
   - Live streaming `POST /v1/chat/completions` (`stream: true`, `temperature: 0.0`, `max_tokens: 128`) measuring end-to-end **TTFT** (Time To First Token), **TPOT / ITL** (Time Per Output Token / Inter-Token Latency), **Cold vs. Warm Prefix-Cache TTFT**, and **Concurrent Throughput** at `C = 1, 4, 6`.

---

## 2. Standard Benchmark Results (Apple M4 Pro, 48 GiB)

**Test Environment**:
- **Hardware**: Apple M4 Pro (20-core GPU, 48 GiB Unified Memory, 273 GB/s nominal / `265.4 GB/s` measured DRAM peak, `8.00 TFLOPS` measured FP16/BF16 silicon peak)
- **OS / Toolchain**: macOS 26.4 (`Build 25E246`), Apple Clang C++20, Metal 3.1 + Metal 4.0 (`mpp::tensor_ops::matmul2d`)
- **Model**: `Qwen4-35B-A3B-oQ4e-mtp` (40 layers: 30 GDN linear attention + 10 QSA sparse attention, 256 routed experts Top-8 + 1 shared expert, 1-layer native MTP drafter, 248,320 vocab; Q4 MoE + Q8 dense + Q6 `lm_head`; `--kv-quant q8`, 500K paged KV pool)
- **Isolation**: CLI benchmarks run with GPU idle (`mac-llm off`); HTTP benchmarks run against live `qwen4_server` on `127.0.0.1:18090` (`--kv-tokens 500000 --kv-quant q8 --mtp-draft 3`).

### 2.1 `llama-bench` Style: Prompt Processing (`pp`) & Plain Decode (`tg128`, `--mtp 0`)

| Context / Prompt Length | `pp` Speed (tok/s) | `pp` Time | `tg128` Plain (tok/s) | Plain TPOT (ms/tok) |
| :--- | :---: | :---: | :---: | :---: |
| **`d = 0`** (15-tok prompt) | -- | -- | **`56.87`** | `17.58` |
| **`pp512`** (`d = 512`) | **`801.65`** | `0.64 s` | **`59.23`** | `16.88` |
| **`pp2048`** (`d = 2K`) | **`949.69`** | `2.16 s` | -- | -- |
| **`pp4096`** (`d = 4K`) | **`936.50`** | `4.37 s` | **`57.78`** | `17.31` |
| **`pp8192`** (`d = 8K`) | **`922.55`** | `8.88 s` | -- | -- |
| **`pp16384`** (`d = 16K`) | **`916.21`** | `17.88 s` | **`58.48`** | `17.10` |
| **`pp32768`** (`d = 32K`) | **`909.13`** | `36.04 s` | -- | -- |
| **`pp65536`** (`d = 64K`) | **`905.33`** | `72.39 s` | **`57.29`** | `17.45` |
| **`pp300K`** (`d = 300K`, `T=1024`) | **`796.60`** | `1.29 s / 1K` | `133.9` agg (`W=4`) | -- |

> **Flat Long-Context Scaling**: Because 30/40 layers are O(1)-state GDN linear attention and 10/40 layers are block-sparse QSA (`top-512` blocks = `2,048` active KV tokens), prefill drops only **`-4.7%`** from `2K` to `64K`, and plain 1-way decode drops only **`-3.3%`** (`59.23 -> 57.29 tok/s`) across a **`128x`** context increase.

### 2.2 Zero-Loss Hybrid Speculative Decoding (`--mtp 3`, `1207` MTP Default Engine)

Combines zero-GPU-cost Suffix/N-gram drafting with **single-CB chained linear `K=3` Active-Chunk Native MTP** (`M=4` verify batch, 64K active-chunk draft `lm_head`, zero-backup GDN/PLE verify), tuned specifically for the **`2026-12-07` (`1207`) updated Qwen4 MTP weights** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp@b2ba2a33a3`, where step-2/step-3 acceptance jumped from `~49%/16%` to `~68%/54%`). Top-2 Tree MTP remains available via `QWEN4_SPEC_TREE_MTP=1` for legacy `1204` weights.

| Workload (`128` output tokens) | Plain (`--mtp 0`) | Old `1204` MTP (`d2` Tree) | **`1207` MTP Linear `K=3` (Default)** | Speedup vs Plain | TPOT (ms/tok) | Avg Emit / Round | Greedy Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`novel_prose`** (1-way open-ended prose) | `57.75 tok/s` | `76.07 tok/s` | **`76.73 tok/s`** (`77.63` w/ `g2r=0`) | **`1.33x`** | `13.03` | `2.31` | Lossless |
| **`coding_refactor`** (1-way algorithm code) | `57.85 tok/s` | `87.86 tok/s` | **`95.36 tok/s`** (`102.0` w/ Tree `d2`) | **`1.65x`** | `10.49` | `2.89` | Lossless |
| **`agent_json_edit`** (1-way Agent JSON edit) | `58.39 tok/s` | `131.59 tok/s` | **`157.31 tok/s`** (`+19.5%` vs `1204`) | **`2.69x`** | `6.36` | `5.29` | **128/128 BIT-EXACT** |
| **`code_class_edit`** (1-way C++ class edit) | `59.36 tok/s` | `148.40 tok/s` | **`156.36 tok/s`** (`157.5` @ `K=4`) | **`2.63x`** | `6.40` | `5.52` | **128/128 BIT-EXACT** |
| **`66K` Long-Context (`GUARD W=1 MTP=3`)** | `~57.3 tok/s` | `217.08 tok/s` | **`222.40 tok/s`** | **`3.88x`** | `4.50` | -- | Lossless |
| **`W=4` Concurrent Coding/JSON (`--bench-spec-multi`)** | `151.92 tok/s` | `195.74 tok/s` | **`197.10 tok/s`** (`49.3/stream`) | **`1.30x`** | `20.29` /stream | `2.70` /stream | **4/4 Streams EXACT** |
| **`W=4` Long-Context (`DEC-MTP W=4 @ 66K`)** | `145.99 tok/s` | `241.06 tok/s` | **`241.06 tok/s`** (`60.3/stream`) | **`1.65x`** | `16.59` /stream | -- | Lossless |
| **`W=6` Long-Context (`67K / 300K` Plain)** | **`171.9 / 169.2 tok/s`** | `189.9 tok/s` | **`189.9 tok/s`** (`66K` MTP) | -- | -- | -- | Lossless |

#### Why Linear `K=3` Beats Tree MTP on `1207` Weights (Pure MTP `QWEN4_SPEC_SUFFIX=0` Sweep)

| Configuration (Pure MTP, `SUFFIX=0`) | `novel_prose` | `coding_refactor` | `agent_json_edit` | `code_class_edit` | 4-Workload Avg |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Old `1204` MTP (`TREE_MODE=1`, 4-node `d2`, `K=2`) | `73.42` | `83.49` | `91.79` | `85.26` | `83.49 tok/s` |
| New `1207` MTP (`TREE_MODE=1`, 4-node `d2`, `K=2`) | `74.43` | `92.53` | `101.89` | `94.22` | `90.77 tok/s` (`+8.7%`) |
| New `1207` MTP (`TREE_MODE=2`, 6-node `d3`, `K=3`) | `66.85` | `83.18` | `103.71` | `84.12` | `84.47 tok/s` (`T=6` overhead) |
| **New `1207` MTP (Linear `K=3`, `TREE=0`, Default)** | **`76.46`** | `92.26` | **`130.97`** (`96%` acc) | **`101.02`** | **`100.18 tok/s` (`+20.0%`)** |
| New `1207` MTP (Linear `K=4`, `TREE=0`) | `72.28` | **`93.41`** | **`137.10`** (`4.54/rnd`) | **`102.00`** | **`101.20 tok/s` (`+21.2%`)** |

Because `1207` MTP achieves `80%-96%` acceptance on code/JSON through step 3, a straight `K=3` chain (`T=4` verify = `0.98x` of `M=1` on M4 Pro) beats both `4-node d2` (`+10.4%`) and `6-node d3` (`+18.6%`, avoiding `T=6` verify cost), while also accelerating stochastic (`temperature > 0`) requests uniformly.

#### Wave M1 Upgrades: Dynamic Multi-Step `W=2..4` MTP (`M <= 16`), `C=1` Confidence-Gated `ADAPT-TREE`, and Warm-MTP Prefix Checkpoints

Wave M1 upgrades the speculative engine across three dimensions while preserving `<= 16 KiB` TG SRAM discipline and zero quality loss:
- **Dynamic Multi-Step `1207` MTP + Per-Stream Suffix (`W = 2..4`, `W*(K+1) <= 16`)**: replaces `K=1`-only multi-way MTP fallback with single-CB chained `K`-step `1207` MTP (`W=2 -> K=5`, `W=3 -> K=4`, `W=4 -> K=3`, blended per-stream with Suffix lookup) gated by an unbiased step-0 rolling acceptance EMA (`mtp_acc_ema`, thresholds `0.68` / `0.78`) so high-acceptance code/JSON runs full `K=3..5` while hard prose and stochastic streams lock onto `K=1` without oscillation or 256-expert coupon-collector MoE read bloat.
- **`C=1` Confidence-Gated Adaptive Depth / `ADAPT-TREE`**: Phase 1A runs `L1 = 3` draft steps via `op_top2_margin_indexed` (recording `top1`, `top2`, and logit margin `v1 - v2`). Low step-0 margin (`m0 < 0.45`) verifies a free 5-node Top-2 leaf tree (`[0->1->2->3, 0->4]`, zero extra MTP steps); medium/high `min_m` (`>= 2.4` / `>= 3.6`) extends to `K = 5` (`M = 6`) or `K = 7` (`M = 8`).
- **Warm-MTP CoW Prefix Checkpoints & Shortlist Fix**: persists up to `512` tokens (`<= 1.15 MiB`) of warm MTP Layer-0 KV + `last_backbone_hidden` inside CoW prefix checkpoints, continues MTP KV seamlessly across warm prefix remainders `<= 256` tokens (and preserves prefill-warmed MTP KV in `qwen4_server`), and derives active 4K shortlist chunks from `active_vocab_blocks()` (`sl` 100% active).

Strict back-to-back A/B `[M]` results on Apple M4 Pro (note: shared-host GPU contention from external `maxout-g4` Metal emulators scaled raw plain decode during the A/B window; deterministic `rounds`/`avg_emit`, back-to-back `Control` vs `Wave M1` ratios, and measured `temp=0` text parity vs `Control OFF` via `--compare-texts` are reported verbatim):

| Benchmark (`128` output tokens/stream, `--kv-quant q8`) | Control (`Wave M1 OFF`) | **Wave M1 (`ON`)** | Delta | Measured Parity |
| :--- | :---: | :---: | :---: | :---: |
| **CLI `C=1 coding_refactor` (`--bench-spec`)** | `44 rnds`, `2.89 emit/rnd` (`1.66x`) | **`39 rnds`, `3.26 emit/rnd` (`1.78x-1.96x`)** | **`+12.8%` emit/rnd** | `DIFF@6` (pre-existing, same as OFF) |
| **CLI `C=1 agent_json_edit` (`--bench-spec`)** | `24 rnds`, `5.29 emit/rnd` (`2.63x`) | **`21 rnds`, `6.05 emit/rnd` (`3.08x`)** | **`+14.4%` emit/rnd** | **128/128 BIT-EXACT** |
| **CLI `C=1 code_class_edit` (`--bench-spec`)** | `23 rnds`, `5.52 emit/rnd` (`2.63x`) | **`22 rnds`, `5.77 emit/rnd` (`3.53x`)** | **`+4.5%` emit/rnd** | **128/128 BIT-EXACT** |
| **CLI `C=1 novel_prose` (`--bench-spec`)** | `55 rnds`, `2.31 emit/rnd` (`1.34x`) | **`48 rnds`, `2.65 emit/rnd`** | **`+14.7%` emit/rnd** | `DIFF@39` (pre-existing, same as OFF) |
| **CLI `W=4` Coding/JSON (`--bench-spec-multi`)** | `46 rnds`, `2.76/str`, `1.29x` (`134.40` @ `104.41` plain) | **`36 rnds`, `3.53/str`, `1.55x` (`108.90` @ `70.06` plain)** | **`+27.9%` emit / `+20.2%` ratio** | **4/4 Streams EXACT** |
| **HTTP SSE `C=1 code_edit` (A/B)** | `91.27 tok/s` dec (`63.93` E2E) | **`94.98 tok/s` dec (`66.33` E2E)** | **`+4.1%` dec** | **1/1 EXACT vs OFF** |
| **HTTP SSE `C=1 json_edit` (A/B)** | `94.81 tok/s` dec (`64.31` E2E) | **`113.21 tok/s` dec (`68.97` E2E)** | **`+19.4%` dec** | **1/1 EXACT vs OFF** |
| **HTTP SSE `C=1 novel` (A/B)** | `32.51 tok/s` dec (`31.26` E2E) | **`41.80 tok/s` dec (`39.21` E2E)** | **`+28.6%` dec** | `0/1` vs OFF (near-tie); `prefixWRM` **1/1 EXACT vs cold** |
| **HTTP SSE `C=2` Coding (A/B)** | `44.15/str`, `80.83 tok/s` agg E2E | **`59.49/str`, `107.22 tok/s` agg E2E** | **`+32.6%` agg E2E** | `1/2 EXACT vs OFF` (`M`-dep near-tie) |
| **HTTP SSE `C=3` Coding (A/B)** | `31.95/str`, `86.78 tok/s` agg E2E | **`41.51/str`, `107.07 tok/s` agg E2E** | **`+23.4%` agg E2E** | `2/3 EXACT vs OFF` (`M`-dep near-tie) |
| **HTTP SSE `C=4` Coding (A/B)** | `28.00/str`, `100.90 tok/s` agg E2E | **`30.77/str`, `110.58 tok/s` agg E2E** | **`+9.6%` agg E2E** | `3/4 EXACT vs OFF` (`M`-dep near-tie) |
| **HTTP SSE `C=4 novel_mtp` (A/B, final EMA)** | `15.11/str`, `55.85 tok/s` agg E2E | **`16.06/str`, `58.25 tok/s` agg E2E** | **`+4.3%` agg E2E** | `3/4 EXACT vs OFF` (`M`-dep near-tie) |
| **HTTP SSE `C=4 temp=0.7` (A/B)** | `17.01/str`, `61.69 tok/s` agg E2E | **`19.10/str`, `71.73 tok/s` agg E2E** | **`+16.3%` agg E2E** | Stochastic (exact rejection sampling) |

> **Greedy Near-Tie Note (`test_qwen4_server.py` 4-Way Cold vs. Warm)**: Across 5 consecutive runs, unmodified `tests/test_qwen4_server.py` passes **5/5** with Wave M1 enabled (while `Wave M1 OFF` reproduces a stream-0 token-2 mismatch `"## Two"` -> `" Key"` vs `" Benefits"` in `5/5` runs whenever cold stream 0 starts decoding at `W=1` GEMV before streams 1..3 finish prefill). Direct target logit inspection at token index 2 measures a pre-existing near-tie of `0.19376` (`5141 " Key": 22.19224` vs `36835 " Benefits": 21.99849` under HLO), which even inverts to `0.33264` (`36835: 22.39560` vs `5141: 22.06295`) under `QWEN4_REF=1`.

#### Wave M2 Upgrades: Apple NVMe SSD 3-Tier Persistent Prefix Cache, Async SSE `StreamOutbox`, and Idle-GPU Prefill/Serving Audit

Wave M2 adds persistent cross-restart prefix caching, non-blocking SSE delivery, and expanded Hot-PLE RAM caching (`32,768` slots/head, `~134 MiB`):
- **Apple NVMe SSD 3-Tier Persistent Prefix Cache (`--ssd-cache-dir <dir> --ssd-cache-gb <G>`)**: binary checkpoint format (`Q4MPFX01`, 96-byte header, deterministic `model_fingerprint`, `token_hash`, IEEE 802.3 CRC32) persisting paged QSA K/V (Q8 or BF16), lossless BF16 `PK`, 30-layer GDN conv/SSM, PLE conv/history, and warm MTP Layer-0 KV + `last_backbone_hidden`. Includes a dedicated background async writer thread (bounded queue `<= 2`, atomic `.tmp -> rename()`, shared-budget LRU eviction with `>= 4 GiB` free-space reserve), fast startup header scan, unlocked queue & store mutexes during SSD reads, automatic RAM CoW trie promotion on hit, and explicit `file_invalid` signaling so transient KV pool exhaustion never deletes valid SSD checkpoints.
- **Async SSE `StreamOutbox` Thread (`tools/qwen4_server.cpp`)**: decouples HTTP SSE framing/socket writes and socket teardown from the GPU scheduler loop, eliminating client-side backpressure jitter across `C=1..4` streaming while propagating disconnects atomically.
- **Prefill Physical-Ceiling Audit (`pp512 / pp2048 / pp16384`)**: per-node Metal profiling confirmed `T=1024` prefill already operates at `~96-97%` of M4 Pro's physical ceiling (`pp512 = 810.07 tok/s`, `pp2048 = 945.92 tok/s`, `pp16384 = 908.53 tok/s`; `moe_grouped_gate_up_mma_32x64_v2` runs at `2.004x` of `down_p4` for `2.00x` FLOPs/bytes; tested `BM=32 x BN=32 x BK=64` was neutral `+0.4%/-0.7%` and reverted; `PleHeadCache` expanded `8x` from `4,096` to `32,768` slots/head).

Idle-GPU (`0` competing GPU processes) `[M]` results on Apple M4 Pro:

| Wave M2 Verified Scenario (`--kv-quant q8 --mtp-draft 3`) | Control / Cold | **Wave M2 (`ON` + `StreamOutbox`)** | Delta / Speedup | Parity / Verification |
| :--- | :---: | :---: | :---: | :---: |
| **Kill/Restart SSD Prefix Cache (`5,966` tok prompt)** | `6,876.1 ms` cold TTFT (`69.11 tok/s`) | **`364.3 ms` restart SSD TTFT** (`5,952` cached, `127.3 MiB`) | **`18.87x` TTFT** | **100% BIT-EXACT vs cold** + RAM promoted (`Turn 2: 286.3 ms`) |
| **HTTP SSE `C=1 code_edit` (Idle GPU A/B)** | `162.71 tok/s` dec (`94.76` E2E) | **`167.44 tok/s` dec (`95.98` E2E)** | **`+2.9%` dec** | **1/1 EXACT vs OFF** |
| **HTTP SSE `C=1 json_edit` (Idle GPU A/B)** | `168.78 tok/s` dec (`106.13` E2E) | **`175.79 tok/s` dec (`108.14` E2E)** | **`+4.2%` dec** | **1/1 EXACT vs OFF** |
| **HTTP SSE `C=1 novel` (Idle GPU A/B)** | `68.49 tok/s` dec (`63.72` E2E) | **`78.69 tok/s` dec (`72.35` E2E)** | **`+14.9%` dec** | `0/1` vs OFF (near-tie) |
| **HTTP SSE `C=1 prefixWRM` (`1985` tok, Idle GPU)** | `86.03 tok/s` dec (`ttft=19.9ms`) | **`90.25 tok/s` dec (`ttft=20.4ms`)** | **`+4.9%` dec** | **1/1 EXACT vs cold** (warm-MTP ckpt) |
| **HTTP SSE `C=2` Coding (Idle GPU A/B)** | `84.85/str`, `163.38 tok/s` agg E2E | **`95.09/str`, `180.38 tok/s` agg E2E** | **`+10.4%` agg E2E** | **2/2 EXACT vs OFF** |
| **HTTP SSE `C=3` Coding (Idle GPU A/B)** | `55.04/str`, `149.96 tok/s` agg E2E | **`60.44/str`, `163.33 tok/s` agg E2E** | **`+8.9%` agg E2E** | **3/3 EXACT vs OFF** |
| **HTTP SSE `C=4` Coding (Idle GPU A/B)** | `44.75/str`, `166.64 tok/s` agg E2E | **`47.03/str`, `175.06 tok/s` agg E2E** | **`+5.1%` agg E2E** | `3/4 EXACT vs OFF` (`M`-dep near-tie) |
| **HTTP SSE `C=4 novel_mtp` (Idle GPU A/B)** | `35.66/str`, `127.99 tok/s` agg E2E | `34.32/str`, `121.11 tok/s` agg E2E | `-5.4%` agg E2E | `3/4 EXACT vs OFF` (`M`-dep near-tie) |
| **HTTP SSE `C=4 temp=0.7` (Idle GPU A/B)** | `46.62/str`, `178.90 tok/s` agg E2E | **`47.68/str`, `182.40 tok/s` agg E2E** | **`+2.0%` agg E2E** | Stochastic (exact rejection sampling) |
| **CLI Prefill `pp512 / pp2048 / pp16384` (Idle GPU)** | `801.7 / 949.7 / 916.2 tok/s` | **`810.1 / 945.9 / 908.5 tok/s`** | At `~96-97%` silicon ceiling | Exact token IDs |

### 2.3 OpenAI HTTP SSE Serving (`POST /v1/chat/completions`, `stream: true`)

Measured end-to-end over HTTP SSE against live `qwen4_server` (`--kv-tokens 500000 --kv-quant q8 --mtp-draft 2`, `128` output tokens/request):

| Scenario | Prompt Tokens | Cached Tokens | TTFT (p50) | TPOT / ITL (p50) | Per-Stream Decode | Aggregate Output (E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C=1` Short Coding** | `~40` | `0` | `209.7 ms` | **`11.68 ms/tok`** | **`85.59 tok/s`** | `75.45 tok/s` |
| **`C=1` Cold `~0.8K`** | `817` | `0` | `1,082.6 ms` | `15.20 ms/tok` | `65.79 tok/s` | -- |
| **`C=1` Cold `~6.6K`** | `6,580` | `0` | `7,861.5 ms` | `15.70 ms/tok` | `63.70 tok/s` | -- |
| **`C=1` Cold `~27K`** | `27,013` | `0` | `32,269.5 ms` | `14.91 ms/tok` | `67.06 tok/s` | -- |
| **`C=1` Warm `10.7K` Multi-Turn** | `10,692` | **`10,656` (`99.7%`)** | **`154.1 ms` (`82.1x`)** | **`13.96 ms/tok`** | **`71.65 tok/s`** | -- |
| **`C=1` Warm `27K` Partial Prefix** | `27,011` | **`24,576` (`91.0%`)** | **`2,984.7 ms` (`10.8x`)** | `14.86 ms/tok` | `67.29 tok/s` | -- |
| **`C=4` Concurrent HTTP SSE** | `4 x ~40` | shared sys | `539.2 ms` | `23.62 ms/tok` | `42.33 tok/s` | **`138.69 tok/s`** |
| **`C=6` Concurrent HTTP SSE** | `6 x ~40` | shared sys | `801.9 ms` | `33.13 ms/tok` | `30.24 tok/s` | **`148.21 tok/s`** |

### 2.4 Engine Comparison on Apple M4 Pro (48 GiB, 20-Core GPU)

#### Same-Machine, Same-Weights Direct Comparison (`Qwen4-35B-A3B-oQ4e-mtp`)

Measured on this Apple M4 Pro 48 GiB machine on 2026-12-12 against **`oMLX` 0.8.6rc1** (Apple MLX) with the same `Qwen4-35B-A3B-oQ4e-mtp` weights. Method: HTTP on loopback, greedy decoding, each engine alone on the GPU, speculative decoding on in the two engines (`--mtp-draft 3` for the engine, MTP for `oMLX`), `256` output tokens for each stream in the short cells and `128` in the long cells. Each range is 3 runs; a new server process starts for each run. The engine is the production build with `--kv-tokens 500000 --kv-quant q8 --chunk 512 --prefill-interleave-chunk 256 --decode-steps-per-chunk 4 --ssd-cache-dir off`. The script is the `bench_vs_omlx.py` script of the `inkling2-mini` engine.

| Cell | `oMLX` 0.8.6rc1 (Same Machine) | **`qwen4-metal` (Same Machine)** | Engine vs `oMLX` |
| :--- | :---: | :---: | :---: |
| 1-way decode | `67.6 - 68.6 tok/s` | **`84.8 - 89.9 tok/s`** | **`1.24x - 1.33x`** |
| 1-way TTFT | `221 - 230 ms` | **`160 - 163 ms`** | `1.36x - 1.44x` faster |
| 2-way aggregate | `93.3 - 97.3 tok/s` | `95.3 - 98.9 tok/s` | Ranges overlap: no proven difference |
| 4-way aggregate | `126.7 - 131.9 tok/s` | `129.8 - 134.6 tok/s` | Ranges overlap: no proven difference |
| 4 cold prompts at the same time (30K tokens in total), prefill rate | **`769 - 807 tok/s`** | `719 - 723 tok/s` | `0.89x - 0.94x` (slower) |
| Same cell, wall time for all replies | **`41.1 - 43.2 s`** | `44.1 - 44.3 s` | `0.93x - 0.98x` (slower) |
| Same cell, mean TTFT | `34.1 - 35.7 s` | **`25.8 - 25.9 s`** | `1.31x - 1.39x` faster |
| Same 4 prompts warm (30.7K tokens cached), mean TTFT | `1,560 - 1,613 ms` | **`575 - 868 ms`** | `1.80x - 2.81x` faster |
| One cold prompt, 7.6K tokens (see the note) | `845 tok/s` (1 run) | `849 - 868 tok/s` (`--chunk 512`) / `913 - 930 tok/s` (`--chunk 1024`) | No proven difference at `--chunk 512` |
| One cold prompt, 30K tokens (see the note) | `819 tok/s` (1 run) | `855 tok/s` (`--chunk 512`, 1 run) | One run each: no proven difference |

Notes: the prefill rate of the 4-prompt cell is the sum of the prompt tokens divided by the largest TTFT. In that cell `oMLX` gives a higher rate and a shorter wall time, and the engine gives the first token of the average prompt earlier. The two rows for one cold prompt are from a later development build of the engine (not this commit), and `oMLX` has one run in each row.

The `oMLX` numbers that were in this section before (`627.15 tok/s` at `pp512`, `407.4 tok/s` at `2.5K`, `48.03 tok/s` plain decode) are removed: they came from a stale `oMLX` process and are not valid. The quality comparison (`oMLX` PPL `7.7996` against `7.6005`) was not measured again.

#### Community Reference Ranges on Apple M4 Pro 48 GiB (4-bit `Qwen4 / Qwen3.5 35B-A3B`)

Public community benchmarks on Apple M4 Pro (48 GiB, 273 GB/s) across common runtimes (note: exact numbers vary by 4-bit quant such as `oQ4e`, `Q4_K_M`, or `UD-IQ4_XS` and batch flags):

| Engine | Backend / Format | `pp512` / Long Prefill | 1-Way Plain Decode (`tg128`) | 1-Way with MTP / Spec | Long Context & Serving |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`qwen4-metal` (This Repo)** | Native C++20 + Metal 3.1 / 4.0 MPP (`oQ4e-mtp 1207`) | **`802`** (`pp512`), **`950->905`** (`2K->64K`), **`797`** (`300K`) | **`56.9 - 59.2 tok/s`** (`57.3` @ `64K`) | **`76.7 - 157.3 tok/s`** (`222` @ `66K`) | `500K` Q8 paged pool, `154 ms` warm `10.7K` TTFT, `W=4/6` batched spec |
| **`oMLX`** (Same-machine 0.8.6rc1 + community) | Apple MLX (`oQ4e-mtp`) | `845` (one cold `7.6K` prompt), `819` (`30K`), local HTTP; community peak `~790` | Not measured | `67.6 - 68.6 tok/s` (local, native MTP); community `~55 - 75` | `126.7 - 131.9 tok/s` 4-way HTTP (local); SSD mmap Engram |
| **`mlx-lm`** (Community) | Apple MLX 4-bit | `~300 - 450 tok/s` (`pp512`) | `~45 - 60 tok/s` | Experimental MTP | Single-stream focused |
| **`llama.cpp` Metal** (Community) | GGUF `Q4_K_M` / `UD-IQ4_XS` | `~370 - 440 tok/s` (`pp512`); tuned batch `~600 - 800` | `~42 - 58 tok/s` | `~55 - 77 tok/s` (`+15%-39%` MTP) | No built-in Suffix + Top-2 Tree + multi-way Suffix-K |
| **`Ollama` / `LM Studio`** (Community) | Wrapped MLX / `llama.cpp` | `~250 - 380 tok/s` | `~40 - 58 tok/s` | `~63 - 77 tok/s` (Ollama MLX warm) | Higher wrapper overhead on concurrency / long ctx |

### 2.5 Hardware Utilization vs. Measured M4 Pro Silicon Limits

| Bottleneck | Measured M4 Pro Silicon Peak | `qwen4-metal` Achieved | Utilization |
| :--- | :---: | :---: | :---: |
| **QSA BF16 Attention (`qsa_attn`)** | `8.00 TFLOPS` (Apple9 FP16/BF16) | `7.52 TFLOPS` | **`94.0%`** |
| **300K QSA Indexer (`Metal 4.0 MPP`)** | `7.57 TFLOPS` (`mpp::matmul2d`) | `7.25 TFLOPS` | **`95.8%`** |
| **Dense Q8 Projection (`gdn_in_proj`)** | `7.19 TFLOPS` (Apple MPS FP16) | `6.85 TFLOPS` | **`95.3%`** |
| **Plain 1-Way Decode (`3.04 GB` read for each token)** | `265.4 GB/s` -> floor `11.46 ms` (`87.3 tok/s`) | `16.88 ms` (`59.23 tok/s`, `180 GB/s` effective) | **`67.9%`** |

> **Plain decode is not at the DRAM limit.** One decode step reads `3.04 GB` (`2.92 GB` of weights and the GDN state), not `5.5 GB`. The floor is `3.04 GB / 265.4 GB/s = 11.46 ms`. The measured step is `16.88 ms`: about `5.4 ms` of each step is not memory bandwidth.

---

## 3. Apple M4 Pro (Apple9) Hardware Characteristics & Why Prefill Leads

Community reports for generic engines (`mlx-lm`, `llama.cpp`, `Ollama`) give `250 - 450 tok/s` on `pp512` on M4 Pro. `oMLX` 0.8.6rc1 is faster than that: on this machine it holds `819 - 845 tok/s` for one cold prompt of `7.6K - 30K` tokens (section 2.4). `qwen4-metal` sustains **`950 -> 905 tok/s` (`2K -> 64K`)** and **`797 tok/s` (`300K`)** by designing directly around five empirically measured Apple9 hardware characteristics (full probe report and confirmed dead ends: [`docs/M4_PRO_HARDWARE_GUIDE.md`](docs/M4_PRO_HARDWARE_GUIDE.md)):

1. **True Apple9 Compute & Memory Ceilings (`8.00 TFLOPS` / `265.4 GB/s`)**:
   - FP16, BF16, and FP32 execute at **1x rate** on M4 Pro (`bfloat*bfloat->float` hits **`8.00 TFLOPS`** with zero penalty vs FP16; `half` accumulation drops to `1.74 TF`).
   - Real DRAM peak is **`265.4 GB/s`** (`97.2%` of 273 GB/s nominal). `StorageModeShared` is within `< 1%` of `StorageModePrivate` beyond 4x SLC (`104 MB`), and verifying `M = 4..6` tokens costs only **`0.98x - 1.05x`** of `M = 1` (`M = 8..16` costs `1.26x - 1.42x`), directly unlocking 2x-3.5x zero-loss speculative decode.
2. **Breaking MoE's Hidden Prefill Bandwidth Wall (`T = 1024` on 24 MiB SLC)**:
   - With `256` routed experts (Top-8), standard `T = 512` chunks average only `16` tokens/expert (half-empty `BM=32` MMA tiles) while streaming **18.1 GB** of Q4 MoE weights per 512 tokens (`~75 ms` pure DRAM floor).
   - Adaptive **`T = 1024`** chunking halves MoE weight bytes/token and fills complete `BM=32` tiles (`avg cnt = 32`), hitting the 24 MiB SLC sweet spot (beating both `T=512` and `T=2048`), stacked with `uchar4` vectorized Q4 unpack on MoE `down` (`-17%`).
3. **Strict `<= 16 KiB` Threadgroup SRAM Discipline**:
   - Exceeding `16 KiB` threadgroup SRAM on Apple9 drops occupancy from **2 TGs/core -> 1 TG/core**, causing **`+16% to +23%`** slowdown. Every high-TG prefill kernel in `qwen4-metal` is budgeted `<= 16 KiB`.
4. **Native Metal 4.0 `mpp::tensor_ops::matmul2d` (`7.68 TFLOPS` = 96% Silicon Peak)**:
   - Beats Apple's own Metal 3 `MPSMatrixMultiplication` (`6.82 - 7.19 TF`). Deployed on pure BF16 `300K qsa_indexer` (`7.25 TF`, `64.3 -> 54.2 ms`) and `moe_router` (`6.4 -> 4.45 ms`), paired with a barrier-free 11-bit histogram Top-512 kernel (`-38%..-53%`), eliminating the `> 2K` sparse-prefill cliff. (Group-64 affine `mpp` drops to `4.12 TF`, so quantized GEMMs stay on custom Metal 3.1 kernels.)
5. **Apple9 Lane-Map Repacking & Compiler Trap Avoidance**:
   - Exploits the exact Apple9 `8x8` `simdgroup_matrix` lane map for zero-`sB`/zero-`sC` direct-register narrow-N Q8 repacking (`hc.down_and_inject` `1.48x`), avoids Apple9's C-array `simdgroup_float8x8 a[4][4]` stack-spill trap (`+22 ms`) and `4x4` FP32 MMA spill cliff (`1.39 TF`), fuses Qwen4's heterogeneous GDN + QSA + 4-stream HC + PLE pipeline (`~0.6 ms` CPU encode/chunk), and keeps QSA strictly on `bfloat` (never FP16) while keeping Q8 MMA on `half`/`float` (never 7-bit `bfloat`).

---

## 4. Architecture & Key Optimizations

- **Metal 3.1 + Metal 4.0 MPP Hybrid Kernel Suite** (`kernels/metal/`):
  - **Metal 4.0 `mpp::tensor_ops::matmul2d`** (`qwen4_m4_mpp.metal`, `-std=metal4.0`): zero-SRAM-C, zero-barrier 300K QSA indexer (`64.3 -> 54.2 ms`, bit-exact `0.000000`) and BF16 MoE router.
  - **16 KiB Threadgroup SRAM Discipline**: all high-TG prefill kernels stay `<= 16 KiB` SRAM to avoid Apple9's 2-TG -> 1-TG/core occupancy cliff.
  - **Strictly BF16 MMA in QSA Attention**: `simdgroup_bfloat8x8` runs at full `8.00 TFLOPS` on M4 Pro with zero FP16 attention-sink underflow/overflow risk.
  - **Load-Time Apple9 Lane-Map Weight Repacking**: direct-register repacked narrow-N Q8 (`hc.down_and_inject` / `final_mixer.mix_down`, gated `M >= 384`), `uchar4` vectorized MoE `down` Q4 unpack, barrier-free 11-bit histogram Top-512 indexer (`-38%..-53%`), zero-copy strided `split4` elimination, and exact non-FMA `bfloat4` vectorized non-GEMM kernels.
  - **Adaptive `T = 1024` Prefill Chunking**: halves MoE Q4 weight reads per token during idle prefill (`>= 32 GiB` RAM guard), automatically interleaving `256`-token chunks when decode streams are active.
- **Zero-Loss Hybrid Speculative Engine** (`src/core/spec_draft.hpp`, `src/core/sampling.cpp`, `src/engine/qwen4_runner.cpp`):
  - Zero-GPU-cost incremental Suffix/N-gram drafter blended with native MTP drafting (`64K` self-adapting active-chunk draft `lm_head` cutting draft `lm_head` from `1.85 -> 0.28 ms` while target verify runs full `248,320` vocab).
  - Confidence-gated `C=1` adaptive depth / `ADAPT-TREE` (`op_top2_margin_indexed`, free 5-node Top-2 leaf tree on low step-0 margin, linear `K=5..7` on high confidence) alongside legacy Top-2 Tree MTP with zero-backup DFS tree PLE/GDN/QSA and single-dispatch paged KV compaction.
  - Multi-way (`W = 2..4`, `W*(K+1) <= 16`) dynamic acceptance-gated multi-step `1207` MTP blended per-stream with Suffix-Lookup, keeping `M <= 16` on zero-SRAM `moe_grouped_decode_*` and preserving warm MTP KV across suffix rounds.
  - Exact stochastic rejection sampling (`min(1, p/q)` + residual `norm(max(0, p - q))`) with penalty support.
- **Serving Runtime** (`tools/qwen4_server.cpp`, `src/cache/qwen4_kv_pool.cpp`):
  - **500,000-token Paged Q8 KV Pool** (`5.36 GiB` Q8 vs. `9.84 GiB` BF16), continuous batching (`W = 1..8`), Copy-on-Write **3-Tier Hybrid Prefix Cache** (RAM CoW Trie + Apple NVMe SSD persistent store with `--ssd-cache-dir` / `--ssd-cache-gb`, IEEE 802.3 CRC32 integrity, atomic writes, and warm MTP Layer-0 KV up to `512` tokens), dedicated **Async SSE `StreamOutbox`** thread, soft thinking-token budgets, and both **OpenAI (`/v1/chat/completions`)** and **Anthropic (`/v1/messages`)** SSE APIs.
- **Full Kill-Switch & Per-Path Toggles** (`src/core/qwen4_hlo_config.hpp`): set `QWEN4_REF=1` to bypass all HLO kernels and run the clean reference path.

---

## 5. Zero-Loss Quality Verification

Every optimization is gated by strict numerical and end-to-end parity checks:
- **Perplexity (`--eval-ppl`, 917-tok prose)**: HLO `mean_nll=1.330262 / ppl=3.7820` vs `QWEN4_REF=1` `1.323800 / 3.7577` (within BF16/MMA rounding parity; `0` FP16 MMA in QSA).
- **Greedy Speculative Parity**: `128/128` bit-exact match on `code_class_edit` and `agent_json_edit`; `4/4` streams exact on `--bench-spec-multi W=4`; `200K`-trial Monte Carlo rejection-sampling TVD `<= 0.0011`.
- **Sanitizers & Server E2E**: Release and ASan+UBSan builds compile with **0 warnings**; `test_qwen4_kernels` passes **100%** under ASan+UBSan for both HLO ON and `QWEN4_REF=1` (including Wave M2 SSD Q8/BF16 round-trip, 1-byte CRC32 tamper rejection, transient OOM safety, and restart header scan, `0` KV page leaks; LSan is unsupported on arm64 macOS); `tests/test_qwen4_server.py` passes **100%** (`4/4` warm CoW prefix-cache outputs exact match vs. cold, `0` KV page leaks); live kill/restart SSD HTTP E2E passes with **100% bit-exact parity** (`18.87x` TTFT speedup on `5,966` tokens).

---

## 6. Build & Quick Start

### Build (macOS Apple Silicon, Xcode / Command Line Tools, CMake >= 3.24)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_qwen4_kernels
```

### Run the OpenAI / Anthropic Compatible Server

```bash
./build/qwen4_server \
  --model ./weights/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 18090 \
  --kv-tokens 500000 --kv-quant q8 \
  --mtp-draft 3 --default-reasoning-effort low \
  --ssd-cache-dir ~/.cache/qwen4-metal/kv_cache --ssd-cache-gb 10
```

> By default `qwen4_server` enables the 3-tier NVMe SSD prefix cache at `~/.cache/qwen4-metal/kv_cache` (`10 GiB` shared budget; pass `--ssd-cache-dir off` or `--ssd-cache-gb 0` to disable, or point `--ssd-cache-dir` at an `ink4060-metal` `kv_cache` directory to share one global LRU pool).

- Health check: `curl -sf http://127.0.0.1:18090/health`
- OpenAI endpoint: `http://127.0.0.1:18090/v1/chat/completions` (Model ID: `Qwen4-35B-A3B`)
- Anthropic endpoint: `http://127.0.0.1:18090/v1/messages`

### Reproduce the Standard Benchmarks

```bash
# 1. llama-bench style pp512..pp65536 + tg128 plain (--mtp 0)
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --prefill-len 512   --max-tokens 128 --kv-quant q8 --mtp 0
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --prefill-len 4096  --max-tokens 128 --kv-quant q8 --mtp 0
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --prefill-len 16384 --max-tokens 128 --kv-quant q8 --mtp 0
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --prefill-len 65536 --max-tokens 128 --max-seq-len 70000 --kv-quant q8 --mtp 0

# 2. Lossless speculative parity + speed across 4 real workloads (1-way & 4-way)
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --bench-spec --kv-quant q8 --mtp 3 --max-tokens 128
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --bench-spec-multi --kv-quant q8 --max-tokens 128

# 3. Full 64K & 300K HLO benchmark suites
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --bench-hlo --kv-quant q8 --mtp 3
./build/qwen4_cli --model ./weights/Qwen4-35B-A3B-oQ4e-mtp --bench-hlo-300k --kv-quant q8

# 4. Server E2E & CoW prefix-cache verification
python3 tests/test_qwen4_server.py
```

---

<div align="center">

[MIT + NO CLAUDE License (MITNC-1.0)](../../../LICENSE)

</div>
