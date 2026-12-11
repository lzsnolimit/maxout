# maxout / nvidia-rtx4060ti-win-cuda / qwen4-35b-a3b

Dedicated C++20 / CUDA `sm_89` (Ada Lovelace) inference engine for **Qwen4-35B-A3B (EXL3 `2.65bpw_h4_ng8`)** on **Windows 10/11 + NVIDIA GeForce RTX 4060 Ti 16 GB**, built under the Hardware-Limit Optimization (HLO) contract in [CONTRACT.md](CONTRACT.md).

## Why This Exists (vs Generic ExLlamaV3 v1.7.1)

On a 16 GB WDDM RTX 4060 Ti host with only `15.9 GB [M]` system RAM, generic ExLlamaV3 v1.7.1 tops out at `65,536` (`64K`) `k4v4` KV tokens (`14,753 MiB [M]` VRAM; `300K` projects to `~17,550 MiB [C]` and cannot fit without OOM or WDDM host paging).

`maxout` runs **100% of Transformer + `1207` MTP weights (`12,369.6 MiB [M]`) AND a `300,032`-token full-VRAM Paged KV pool (`+4,096` MTP ring buffer = `1,833.8 MiB [M]`) inside `15,502 MiB [M]` VRAM** with **`0 MiB` host-RAM weight offload**, bounded `544 MiB` direct-mapped Hot-PLE RAM cache (`QWEN4_PLE_RAM_MIB=0` disables to `0 MiB`), and **`0/0` register spills**, beating ExLlamaV3 v1.7.1 across prefill, plain decode, and lossless speculative decode simultaneously:

| Benchmark (RTX 4060 Ti 16 GB Windows WDDM) | ExLlamaV3 v1.7.1 (`65,536` KV max) | **maxout `sm_89` (`300,032` 1W / `267,776` 4W KV)** | **Advantage** |
|---|---:|---:|---:|
| **Full-VRAM KV Pool (`0 MiB` offload)** | `65,536` tokens `[M]` | **`300,032` + `4,096` MTP `[M]`** | **`4.58x` capacity** |
| **Prefill `pp2048` Cold (`0 MiB` PLE RAM, ABBAAB)** | `2,643.58` / `2,662.16 tok/s [M]` (`wall 2,454`) | **`3,492.55` / `3,512.96 tok/s [M]`** (`3,481.5` wall / `3,616.2` prof) | **`+32.1%` faster** (`1.42x` wall) |
| **Prefill `pp2048` Hot-PLE (`544 MiB` RAM, `0` VRAM)** | `2,643.58` / `2,662.16 tok/s [M]` | **`3,957.77` first / `4,553.44 tok/s` warm `[M]`** (`ple_nvme = 0.01 ms`) | **`1.50x - 1.72x` faster** (`99.5%` GPU peak) |
| **Prefill `pp16384` Cold / Hot-PLE (Wave S5 TC Sparse)** | `3,131.74` / `3,130.24 tok/s [M]` | **`4,028.77` wall / `4,126.04 tok/s` prof (`pp32768`: `4,000.27` wall / `4,053.75` prof) `[M]`** | **`+28.6% - +31.8%` faster (`2.08x - 2.59x` `qsa_attn`)** |
| **Plain 1-way Decode (`tg128` ABBAAB mean / median)** | `77.80` / `77.69 tok/s [M]` | **`86.30` / `86.36 tok/s [M]`** | **`+10.9%` faster** |
| **`1207` MTP `K=4` Decode (`tg128` ABBAAB mean / median)** | `124.46` / `124.26 tok/s [M]` | **`182.52` / `182.49 tok/s [M]`** (`exact=129/129`) | **`+46.6%` faster** |
| **Lossless `ADAPT-TREE` (`T in {5,7,9}` ABBAAB mean / median)** | `124.46` / `124.26 tok/s [M]` (ExL3 MTP4) | **`192.62` / `192.48 tok/s [M]`** (`229.2` JSON peak, `exact=129/129`) | **`+54.8%` faster** (`2.48x` vs ExL3 Plain) |
| **4-Way Concurrent Decode (`W=2..4`, `268K` KV, `0` offload)** | Single-stream (`77.8` / `124.5 tok/s [M]`) | **`297.5` (`W=2`) / `340.6` (`W=3`) / `357.7 tok/s` (`W=4`, `exact=516/516`)**; HTTP SSE **`320.4` (`temp=0`) / `279.2` (`temp=0.7`)** agg decode (`173.8` / `131.4` `C=1`) | **`2.87x - 4.60x` aggregate throughput** |
| **Long-Context `16,384`-tok Decode (`268K` KV, Full CUDA Graph)** | Eager fallback (`42.6` plain / `53.1` MTP `[M]`) | **`75.2` Plain / `132.7` `ADAPT-TREE` (`exact=65/65`, det) / `113.6` `temp=0.7` / `357.0` `W=4` (`exact=65/65`) / `242.2` `W=4 temp=0.7` `[M]`** | **`1.77x - 2.50x` faster at `16K` ctx** |
| **40L Quality Parity vs ExLlamaV3** | Reference (`CacheLayer_quant k4v4`) | **`top1 MATCH`, `cos_sim=0.9827`, `KL=0.0374`, `greedy32=32/32`, 4-way `exact=516/516`, `2.8K..16K` `exact=65/65`, 200K MC-TVD `<= 0.0022` `[M]`** | **Zero quality loss** |
| **VRAM Used / Host RSS (load)** | `14,753 MiB` (`64K`) `[M]` | **`15,502 MiB` (`300K` 1W) / `15,492 MiB` (`268K` 4W) / `258 MiB` (`PLE=0`) or `802 MiB` (`544 MiB` Hot-PLE) `[M]`** | **Zero spill (`< 15,639 MiB` cliff)** |

> Evidence tags: `[M]` = measured on real target RTX 4060 Ti 16 GB; `[C]` = computed from hardware specs or layout; `[E]` = estimated.

## Key Hardware-Specific Optimizations

1. **Zero-Offload, Zero-Spill 16 GB WDDM Budget (`15,502.4 / 16,379.4 MiB [M]`)**:
   - Single flat CUDA weight slab (`12,369.6 MiB [M]`); unused Vision encoder (`533.6 MiB [M]`) skipped at load (`0 MiB` permanent VRAM, text-only mode).
   - PLE `19.37 GiB` NG8 N-gram table streamed directly from NVMe SSD via Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (`0 MiB` VRAM), accelerated by a bounded `544 MiB` direct-mapped Hot-PLE host-RAM cache (`4,194,304` hot 130-byte rows, `QWEN4_PLE_RAM_MIB=0` to disable to `0 MiB` RAM) that slashes warm `pp2048` NVMe wait from `124.6 ms` to `0.01 ms [M]` (`4,553.44 tok/s [M]`, `93.9%` NVMe reads eliminated on `pp16384`).
   - Zero historical `raw_k` pool: only a `1 KiB`/layer 4-token raw tail is kept; completed 4-token blocks pool into lossless BF16 `PK_pool` (`18.3 MiB/100K`).
   - Exact H32-rotated 16-level midpoint `k4v4` group-32 Paged KV (`144 B/head/token`), matching ExLlamaV3 `CacheLayer_quant(4,4)` math.
   - Disjoint phase-aliased prefill/scratch slabs (`d_pf_union_`, `d_spec_gdn_qkv/conv_` aliased into `d_pf_streams_`) and dedicated `2 MiB` cuBLAS workspace stay `~136 MiB` safely below the `15,639 MiB [C]` WDDM eviction cliff.
2. **Native Ada `sm_89` Prefill Tensor-Core Pipeline (`4,575.5 tok/s [M]` Pure GPU)**:
   - Register-fused `128x128` EXL3 `mma.sync.m16n8k16` GEMM with 2-stage `cp.async.cg` and fused `WHT128_post * svh` (`FP16` accum for `K<=2048` at `97.2 TFLOPS`, exact `FP32` accum for `K=4096`), zero dequant weight buffer (`gemm_recon_cublas = 0`).
   - `C=1024` grouped EXL3 `K=2.5` MoE Tensor-Core MMA, `NC=4` Batched-128 WY-GDN with `ldmatrix.x4` FP32 state loop, `BQ=8` GQA 8:1 dense QSA FlashAttention-2 with `ldmatrix.x4` + Split-K, and hierarchical `K=128` FP16->FP32 fused `hc_down_silu_mma_prefill_kernel` + FP32 `hc_up_collapse_mma_prefill_kernel`.
3. **100% Lossless Adaptive Speculative Decode (`ADAPT-TREE` `T in {5,7,9}` -> `192.62 tok/s [M]`)**:
   - Confidence-gated adaptive tree (`T=5` uncertain with 0 Phase-2 steps, `T=7` medium with 1 batched `M=2` MTP beam step, `T=9` high-confidence depth 7-8) + active-vocab-block masked `lm_head` + `SuffixDraftIndex` N-gram skip + 3-stage overlapped Direct-NVMe PLE prefetch.
   - Unique-expert deduplicated `4x4` coalesced burst MoE (`M <= 16`) + unified `m16` TC HC/Router inside static 2-Graph WDDM CUDA Graphs -> Verify hits `~99%` of RTX 4060 Ti's sustained `250 GB/s` GDDR6 bandwidth with `exact = 129/129 [M]` across all prompts.
   - Full `QWEN4_CUDA_REF=1` fallback switch, zero register spills (`0/0`), and live kernel launch counters (`gemv_fast`, `moe_fused`, `ref_fallbacks`).

4. **4-Way Fused Concurrent Serving (`max_slots=4`) + Win32 OpenAI HTTP SSE Server + 3-Tier `VRAM <-> RAM <-> Shared 200 GiB SSD` Prefix Cache (Wave S1 + S2 + S3)**:
   - Auto-sizes trunk KV pool to `267,776` tokens (`+4,096` MTP partitioned into `4 x 1,024` isolated rings, `0 MiB` extra MTP VRAM) so 4 full GDN/PLE recurrent slots stay at `15,492.4 MiB [M]` (`0 MiB` offload, `0 MiB` WDDM spill; single-slot still keeps `300,032` tokens).
   - 9 fused multi-slot CUDA kernels (`0/0` register spills) drive `W`-way Plain (`246.58 agg tok/s [M]`, `exact=516/516`) and dynamic `W x (K+1) <= 16` (`W=1->K4, W=2->K5, W=3->K4, W=4->K3`) + per-stream `SuffixDraftIndex` CUDA-Graphed lossless `1207` MTP (`296.82` `W=2`, `340.45` `W=3`, `357.56 agg tok/s [M]` `W=4`, `exact=516/516`, `>2K` sparse QSA `plain_w2=25/25` & `mtp_w2=25/25`), while `C=1` keeps full `ADAPT-TREE` speed.
   - Native Win32 Winsock2 OpenAI HTTP SSE server (`qwen4_cuda_server.exe`: `/health`, `/api/status`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, Qwen4 `<think>` + XML `<tool_call>` parsing) with dedicated async `StreamOutbox` & async SSD writer threads and a **3-Tier CoW Hybrid Prefix Cache (`VRAM <-> RAM <-> Shared 200 GiB SSD`)** designed for Claude Code multi-turn sessions (`--ssd-cache-dir <dir> --ssd-cache-gb 200`, namespace `q4_<fp>/*.bin` 100% compatible with `inkling2-mini`'s shared `kv_cache` global LRU pool, atomic `MoveFileExW` replace, IEEE CRC32 + model fingerprint verification, `exact=49/49` CLI & `exact_vs_ram=True` across full server kill/restart, `3,608/3,613` `99.86%` restart hit in `483 ms` vs `1,629 ms` cold).

5. **Full `> 2,048` Long-Context CUDA Graphs, Unlocked `ADAPT-TREE`, Deterministic Top-512 & Exact Lossless Rejection Sampling (Wave S4)**:
   - Persistent static-grid Graph-safe QSA sparse indexer (`0` `atomicAdd`, exact 32-bit ordered-`uint32` binary search + warp-ballot prefix-sum Top-512 emission in strictly ascending order) and unified warp-striped sparse attention unlock full static CUDA Graphs + `C=1` `ADAPT-TREE` across `0..268K/300K` contexts with `0 MiB` extra VRAM and `0/0` register spills across `208` kernels (`16,384`-tok `ADAPT-TREE` `53.08 -> 132.65 tok/s [M]` = `2.50x`, `exact=65/65`, `100%` run-to-run deterministic; `W=4` `356.97 agg tok/s [M]`, `exact_s0=65/65`).
   - Mathematically exact GPU Leviathan et al. 2023 speculative rejection sampling (`min(1, p(x)/q(x))` + exact residual `norm(max(0, p - q))`, verified by `200K`-trial Monte Carlo TVD `0.00158` stochastic / `0.00220` suffix-delta and `8K`-sample production-kernel TVD `0.00782 [M]`) enables full `1207` MTP + Suffix speculation for `temperature > 0` on both `C=1` and `C=2..4` with zero host logit copies (`W=1` `145.94 tok/s`, `W=4` `310.00 agg tok/s` CLI; HTTP SSE `C=4 temp=0.7` `256.67` e2e / `279.16` agg decode short, `213.46` agg decode at `8,696`-tok context `[M]`).

6. **Long-Context Tensor-Core QSA Prefill (`4,000+ tok/s` at `16K` & `32K`) + `pi` `reasoning_effort` Soft Thinking Budget (Wave S5)**:
   - Batched `sm_89` Tensor-Core QSA indexer (`qsa_indexer_score_tc_kernel`, `BM=64 x BN=64`, `256x` paged BF16 `PK` reuse across 4 heads x 64 queries, exact FP32 MMA, `1.0000` Top-512 parity) + `128`-thread Split-D `BN=32` sparse QSA FA2 v2 (`qsa_attn_k4v4_prefill_tc_sparse_v2_kernel`, `4` blocks/SM = `16` warps/SM, reused `s_u.kv`, hardware `ldmatrix.x2.trans`, `rmse = 2e-6`) cut `qsa_attn` by **`2.08x`** at `16K` (`1,322.6 -> 636.8 ms`) and **`2.59x`** at `32K` (`3,642.3 -> 1,405.4 ms`), lifting **`pp16384` to `4,028.77` wall / `4,126.04` prof tok/s (`+17.1%`)** and **`pp32768` to `4,000.27` wall / `4,053.75` prof tok/s (`+27.7%`)** with `0 MiB` extra VRAM and `0/0` register spills.
   - `qwen4_cuda_server.exe` adds `--default-reasoning-effort <off|minimal|low|medium|high|xhigh>` and `--max-thinking-tokens <N>` plus per-request `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort`, model `:low`/`:high`/`:off` suffix, and `max_thinking_tokens` soft thinking-token budget enforcement (clean `</think>` injection with zero speculative overshoot, `6/6` SSE + non-stream checks PASS).

## Build & Run (Windows, CUDA 13.x + VS2022 + Ninja)

```cmd
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 6

:: 1. Unit parity (EXL3 M=1..207, HC M=1..207, QSA T=207, MoE, Direct-NVMe PLE, 300K KV)
build\test_exl3_dq_parity.exe C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw

:: 2. Full 3-prompt benchmark suite (Plain 1W + MTP K=4..8 + ADAPT-TREE + TREE T=9) + pp2048
build\qwen4_cuda_bench.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --kv-tokens 300032 --prefill 2048 --gen 128 --suite

:: 3. 4-way fused parity + throughput + CoW prefix checkpoint benchmark (auto-sized 267,776 KV)
build\qwen4_cuda_bench.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --bench-4way --gen 128

:: 3b. Long-context (>2K / 8K / 16K) full CUDA Graph + ADAPT-TREE + stochastic rejection-sampling benchmark
build\qwen4_cuda_bench.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --max-slots 4 --bench-long-ctx 16384 --gen 64

:: 4. 40-layer ExLlamaV3 parity check
build\qwen4_cuda_bench.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --parity C:\qwen4\exl3_ref_code_edit.bin --gen 0

:: 5. OpenAI-compatible 4-way HTTP SSE server (with shared 200 GiB SSD cache + pi reasoning_effort defaults)
build\qwen4_cuda_server.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --host 127.0.0.1 --port 18089 --max-slots 4 --prefix-ram-mib 1536 --ssd-cache-dir D:\ink4060\build-release\kv_cache --ssd-cache-gb 200 --default-reasoning-effort off --max-thinking-tokens 0
```

See [BENCHMARKS.md](BENCHMARKS.md) for the full wave-by-wave HLO progression, per-node GPU profiles, parity verification, and raw `A B B A A B` trial logs.
