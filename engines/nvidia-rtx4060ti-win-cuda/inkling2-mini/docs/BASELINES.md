# `ink4060` Benchmark & Baseline Ledger

All GPU measurements taken on the reference Windows RTX 4060 Ti 16 GB test rig:
- **GPU**: NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89`, 34 SMs, 32 MB L2 / 22 MiB max persisting L2, 288 GB/s GDDR6, Driver 596.21 / CUDA 13.2.51, WDDM ~14.1–14.8 GiB usable VRAM)
- **CPU / RAM / Bus**: AMD Ryzen 5 5600G, 16 GB DDR4 RAM, PCIe 3.0 x8
- **Toolchain**: MSVC 19.44.35230.0 (VS 2022 Build Tools), CUDA 13.2.51 (`nvcc`), CMake 3.31.6, Ninja 1.12.1

---

## Reference Baseline: Strata (`strata-inkling 0.1.67`)

### Strata `SQ-10-abliterated` (`128K + chunk=1024 + parallel=1 + k8v4 + --kv-offload off + dspark`)
- Idle VRAM: `13,322 / 16,380 MiB`
- `bench-inkling.ps1`:
  - `code`: `79.4 tok/s` decode
  - `math`: `94.9 tok/s` decode
  - `prefill_2k`: `1,563.2 tok/s` prefill / `95.6 tok/s` decode
  - PCIe traffic: `17.5 MB RX / 14.6 MB TX`
  - DSpark accept rate: `46.0%`
- Large-context Python codebase benchmark:
  - `16K`: `1,377.8 tok/s` prefill / `96.9 tok/s` decode
  - `32K`: `1,215.3 tok/s` prefill / `89.0 tok/s` decode
  - `64K`: `969.6 tok/s` prefill / `56.8 tok/s` decode (T2 cached: `0.27s` / `56.4 tok/s`)
  - `100K`: `789.8 tok/s` prefill / `48.0 tok/s` decode (T2 cached: `0.35s` / `49.6 tok/s`, VRAM `15,022 / 16,380 MiB`, DSpark accept `60.1%`, PCIe `13.6 MB RX / 18.5 MB TX`)
- Quality: WikiText-2 KLD = `0.07199`
- Priority B capabilities:
  - Dynamic KV without fixed `--parallel`: **No** (`--parallel 1` fixed)
  - Cross-independent-request System Prompt reuse: **No** (`reused=0`)
  - RAM multi-session Prompt Cache parking (`--conversation-cache-mib`): **Unsupported** in `0.1.67`

### Strata `SQ-15` tuned (`16K + k8v4`, 189 host-spilled experts)
- Speed: `961.9 tok/s` prefill / `39.5–42.0 tok/s` decode
- PCIe traffic: `942 MB` (heavy PCIe 3.0 x8 spill bottleneck)
- Quality: WikiText-2 KLD = `0.01071`

---

## Step 0 — RTX 4060 Ti (`sm_89`) Hardware Probe Baseline (`ink4060_probe.exe`)
Measured on the RTX 4060 Ti 16 GB test rig alongside idle baseline server:
- **Device**: `NVIDIA GeForce RTX 4060 Ti (sm_89)`, `34 SMs`, `16,379.38 MiB` GlobalMem, `32.00 MiB` L2 Cache, **`22.00 MiB` Max Persisting L2**
- **GDDR6 Peak Streaming Read (256 MiB, `L2::256B`)**: `1.051 ms/pass` → **`255.41 GB/s`** (88.7% of 288 GB/s theoretical)
- **32 MB L2 Persistent Cache (3× reuse passes)**:
  - `16 MiB × 3`: unpinned `1,044.68 GB/s` (`0.048 ms`) | L2-pinned **`1,075.54 GB/s` (`0.047 ms`, 1.03×)**
  - `24 MiB × 3`: unpinned `1,084.24 GB/s` (`0.070 ms`) | L2-pinned **`1,103.71 GB/s` (`0.068 ms`, 1.02×)**
- **WDDM Kernel Launch Overhead (500 tiny kernels / step)**:
  - Normal stream: `1.497 ms/step`
  - **CUDA Graph**: **`0.472 ms/step`** → **Saved `1.025 ms/step` (3.17× faster)**

---

## Step 1 — Core 48-Visit Plan & Priority B Dynamic KV / Prefix Cache / RAM Parking Baseline
Verified with ASan+UBSan on macOS (`clang++ -std=c++20`) and MSVC Release + real CUDA 13.2 on Windows RTX 4060 Ti (`ink4060_test_core_cache.exe`, `ink4060_test_cuda_cache.exe`):
- **48-Visit Plan (`config.json`)**: `48` visits (`8` global visits `[5, 11, 17, 23, 29, 35, 41, 47]`, `40` local SWA-1024 visits, `8` AttnRes blocks, DSpark taps `[5, 23, 41, 48]`, `is_varloop=true` refused).
- **Dynamic Total `k8v4` Paged KV Geometry**:
  - `212,992 B / 16-token block` (`13.0 KiB/token` across all 8 global visits) → **`128K` global KV = `1.625 GiB`**
  - Hybrid Checkpoint (40× SWA-1024 rings + 48×4 ShortConv 3-tap FP32 states): **`68.66 MiB`** (`65.00 MiB` SWA + `3.66 MiB` ShortConv)
  - Dynamic concurrency proven: `1×2048` OR `8×256` active sequences sharing the exact same pool with zero fixed `--parallel`, plus bit-exact DSpark Block-8 KV + ShortConv rewind.
- **Cross-Request Independent System Prompt Reuse**:
  - `reused_tokens = 512 / 512` across concurrent independent requests (CoW global KV refcount=3, zero VRAM duplication, bit-exact SWA + ShortConv restore) vs Strata `reused=0`.
- **Host Cache Baseline (Ryzen 5 5600G, MSVC Release)**:
  - `16K` prefix block-hash (`1024` blocks): **`55.16 µs`**
  - `1K` Hybrid Checkpoint save: `13.99 ms` (`4.79 GB/s`)
  - `1K` Global KV park VRAM→RAM: `7.47 ms` (`13.00 MiB`)
  - `1K` Promote+Restore RAM→VRAM: `8.83 ms` (`81.66 MiB`, `9.03 GB/s`)
- **Real CUDA PCIe 3.0 x8 Parking Baseline (RTX 4060 Ti VRAM ↔ Pinned Host RAM)**:
  - `1K` Hybrid Checkpoint D2H (`68.66 MiB`): **`18.48 ms` (`3.63 GB/s`)**
  - `1K` Global KV Park D2H (`13.00 MiB`): **`7.92 ms` (`1.60 GB/s`)**
  - `1K` Promote + Checkpoint Restore H2D (`81.66 MiB`): **`16.51 ms` (`4.83 GB/s`)** — bit-exact roundtrip verified!

---

## Step 2 — `IK4060-12G` Quantization Footprint & Accuracy Baseline (`ink4060_quantize.exe`)
Quantized directly from SHA-256-verified `nokeepai/Inkling-2-Mini-Unbound` (`19.526 GB` + `0.636 GB` `mtp.safetensors`) → `weights/ink4060-12g-tight.ik4060` (`13.117 GiB`, `748` tensors, `136.6 s` multithreaded streaming, 8 threads, vision tower stripped):
- **Loop-Core Experts (`layers 6..17`, 3×/token)**: **`6.407 GiB`** — **100% LOSSLESS native NVFP4 (`SQNR = ∞ dB`, `cos = 1.000000`)**
- **Outer Experts (`layers 0..5, 18..23`, 1×/token)**: **`4.627 GiB`** (`NF3_G32_E4M3`, 3.25 bpw)
  - From NVFP4 (`layers 0..5, 18..19`): **`SQNR = 15.89 dB`, `cos = 0.987041`**
  - From MXFP8 (`layers 20..23`): **`SQNR = 15.75 dB`, `cos = 0.986600`**
- **Dense Attention (`wq/wk/wv/wo/gate/wr`)**: **`0.487 GiB`** (`Q6_G32`, **`SQNR = 32.80 dB`, `cos = 0.999737`**)
- **Unembed (LM Head, unpadded `200058 × 2304`)**: **`0.349 GiB`** (`Q6_G32`, **`SQNR = 33.13 dB`, `cos = 0.999757`**)
- **Controllers / Norms / ShortConv / Router / AttnRes**: **`0.073 GiB`** (**100% LOSSLESS BF16/FP32**, **`10.68 MiB` GPU L2-Persist Slab** strictly within RTX 4060 Ti `22.00 MiB` `persistingL2CacheMaxSize`)
- **DSpark Block-8 Drafter (`mtp`, 54 tensors)**: **`0.315 GiB`** (`Q8_G32`, **`SQNR = 45.79 dB`, `cos = 0.999987`**)
- **TOTAL GPU VRAM WEIGHTS + DRAFTER**: **`12.259 GiB` (`12,553 MiB`)** *(769 MiB smaller than Strata `SQ-10` idle `13,322 MiB`)*
- **Host-Pinned `embed.weight` (`200058 × 2304` BF16)**: **`0.859 GiB`** (`0.00 GiB` GPU VRAM, lossless)
- **Projected 128K Total VRAM**: **`14.204 GiB`** (`12.259` weights + `1.625` 128K `k8v4` KV + `0.070` SWA + `0.250` scratch — zero PCIe expert spill)

---

## Step 3 — RTX 4060 Ti `sm_89` CUDA Kernels Microbenchmark Baseline (`ink4060_test_kernels.exe`)

| Kernel (RTX 4060 Ti `sm_89`, batch=1 decode) | v1 Baseline | v2 Optimized | v3 Sub-Warp Optimized | v3 vs v1 | v3 Achieved BW | Numerical Error vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| Loop-Core `NVFP4` MoE `W13 + SwiGLU` (Top-8) | `114.5 µs` | `117.9 µs` | **`108.7 µs`** | **1.05×** | **`219.7 GB/s`** | `0.0000` |
| Loop-Core `NVFP4` MoE `W2 + Sorted Combine` (Top-8) | `242.6 µs` | `82.1 µs` | **`60.0 µs`** | **4.04×** | **`199.1 GB/s`** | `0.0000` (order-invariant) |
| Outer `NF3_G32` MoE `W13 + SwiGLU` (Top-8) | `311.1 µs` | `149.2 µs` | **`141.5 µs`** | **2.20×** | **`121.9 GB/s`** | `0.0000` |
| Outer `NF3_G32` MoE `W2 + Sorted Combine` (Top-8) | `361.3 µs` | `108.9 µs` | **`56.1 µs`** | **6.44×** | **`153.8 GB/s`** | `0.0000` |
| Dense `Q6_G32` GEMV (`3072 × 2304`, tail+fp32) | `30.9 µs` | `30.9 µs` | **`28.6 µs`** | **1.08×** | **`200.8 GB/s`** | `0.0000` |
| Dense `Q8_G32` GEMV (`3072 × 2304`, tail+fp32) | — | — | **`28.2 µs`** | — | **`266.9 GB/s`** | `0.0000` |
| Paged `k8v4` GQA-24/8 Attn (`4K`, with `rel_tab`) | `367.6 µs` | `44.9 µs` *(no rel)* | **`48.7 µs`** *(with rel)* | **7.55×** | **`140.1 GB/s`** | `0.0703` (`1..1025`, `rel`+`log`+splitK) |
| Paged `k8v4` GQA-24/8 Attn (`16K`, with `rel_tab`) | `1,593.4 µs` | `157.2 µs` *(no rel)* | **`178.5 µs`** *(with rel)* | **8.93×** | **`152.7 GB/s`** | `0.0703` |
| ShortConv 4-tap Static & Dynamic (`C=2304/1024`) | static only | static only | **static + dynamic** | — | — | `0.000000` (state shift bit-exact) |
| **Projected 48-Visit Plain Decode (NO DSpark)** | `32.55 ms` (`30.7 tok/s`) | `19.27 ms` (`51.9 tok/s`) | **`16.88 ms` (`59.2 tok/s`)** | **1.93×** | — | — |

Key v2→v3 optimizations verified by measurement:
1. Replaced `__constant__` dynamic-indexed NF3 table (8-way replay stall) with branchless register-only symmetric `nf3_decode_reg`.
2. Split `W2` across `(N/block, top_k)` (reducing shared memory from `36 KiB` → `4.5 KiB` for full SM occupancy) + ascending-expert-ID sorted L2 combine matching the Inkling-2-Mini MoE contract.
3. Eliminated 25–44% warp tail waste (`72 % 32 = 8` and `36 % 32 = 4`) via 8-lane (`W13`, `NVFP4 W2`, `Q6`, `Q8`) and 4-lane (`NF3 W2`) sub-warp reductions with exact per-subwarp active masks + `float4` shared-memory vector loads.
4. FlashDecoding Split-K (`8 KV heads × 16 splits = 128 blocks`) with GQA-3 KV reuse, verified across `seq_len ∈ {1, 15, 16, 17, 257, 1025}` with `rel_tab != nullptr` and `log_scaling` (`tau > 1.0`).

---

## Step 4 — Full 26.4B Real-Model Text Inference, CUDA Graph & Priority-B Baseline (`ink4060_cli.exe --bench-phase4`)
Measured on RTX 4060 Ti 16 GB (`ink4060-12g-tight.ik4060`, `694` main-model tensors, `12,230.23 MiB` GPU weights + `879.16 MiB` host-pinned `embed.weight` + `1,664.0 MiB` 128K `k8v4` KV pool + `176.71 MiB` scratch, `chunk=256`, NO DSpark yet):
- **Miniature 48-Visit Full-Topology E2E Parity (`ink4060_test_e2e_mini.exe`)**:
  - Single-token & 24-token prefill + 4-step decode vs CPU FP64/FP32 ref: `cos = 0.9867–0.9944`, `GATE 1a–1d` PASS; WDDM CUDA Graph (`1,424 nodes`): `5.183 ms → 2.887 ms` (`1.79×`), `max_diff = 0.0000000`; Priority-B reuse, RAM parking, and concurrent variable-length sequences: `logit_diff = 0.0000000` PASS.
- **Native C++20 BPE Tokenizer (`ink4060_test_tokenizer.exe`)**: `vocab = 200,058`, `load = 271.3 ms`, 19/19 fixtures lossless (`160` tokens), exact `chat_template.jinja` parity.
- **Full 26.4B Quality Sanity**:
  - 188-token teacher-forced passage: **`avg_NLL = 0.6539`, `PPL = 1.923`**, coherent thinking + Python code generation, zero NaN/Inf.
- **Plain Decode A/B (NO DSpark, 48 visits, 128-tok ctx)**:
  - Eager Stream (`L2=ON`): `42.97 tok/s` (`23.27 ms/tok`)
  - WDDM CUDA Graph (`L2=OFF`, `1,424 nodes`): **`47.76 tok/s` (`20.94 ms/tok`, `1.11×` vs eager)**
  - WDDM CUDA Graph (`L2=ON`, `10.68 MiB` pinned): **`47.75 tok/s` (`20.94 ms/tok`, `1.11×` vs eager)**
  - Exact Logit Parity: `eager_vs_graph_max_diff = 0.0000000`, `l2_on_vs_off_max_diff = 0.0000000`
- **Context Scaling (`2K .. 128K`, Plain Decode WITHOUT DSpark, Zero VRAM Growth)**:

| Context Length | Prefill (`chunk=256`) | Plain Decode (NO DSpark) | VRAM Used / Total | Global KV Blocks |
|---:|---:|---:|---:|---:|
| `2,048 tok` | `647.6 tok/s` (`3.16s`) | **`45.25 tok/s`** (`22.10 ms/tok`) | `15,420 / 16,379 MiB` | `131` |
| `16,384 tok` | `475.0 tok/s` (`34.49s`) | **`42.53 tok/s`** (`23.51 ms/tok`) | `15,429 / 16,379 MiB` | `1,027` |
| `32,768 tok` | `375.8 tok/s` (`87.20s`) | **`39.69 tok/s`** (`25.19 ms/tok`) | `15,428 / 16,379 MiB` | `2,051` |
| `65,536 tok` | `264.6 tok/s` (`247.64s`) | **`35.50 tok/s`** (`28.17 ms/tok`) | `15,429 / 16,379 MiB` | `4,099` |
| `102,400 tok` | `198.6 tok/s` (`515.55s`) | **`31.72 tok/s`** (`31.53 ms/tok`) | `15,420 / 16,379 MiB` | `6,403` |
| **`128,000 tok`** | `169.3 tok/s` (`755.94s`) | **`29.44 tok/s`** (`33.97 ms/tok`) | **`15,420 / 16,379 MiB`** | `8,003` |

- **Real 26.4B Priority-B End-to-End Proofs**:
  - **[B.3 Cross-Request System Prompt Reuse (`1,024 tok`)]**: `reused = 1,024 / 1,024`, `cold_TTFT = 1,577.2 ms → warm_TTFT = 139.8 ms` (**`11.28×` faster**), `logit_diff = 0.0000000`, `gen_exact = YES` *(vs Strata `reused=0`)*.
  - **[B.2 RAM Parking `1K`]**: park `64` blks in `6.8 ms` D2H → promote + restore in `15.9 ms` H2D, `logit_diff = 0.0000000`, `gen_exact = YES`.
  - **[B.2 RAM Parking `16K`]**: ckpt `21.3 ms`, park `1,024` blks in `113.0 ms` D2H → promote + restore in **`92.6 ms`** H2D, `next_tok_exact = YES`.
  - **[B.2 RAM Parking `64K`]**: ckpt `20.2 ms`, park `4,096` blks in `418.4 ms` D2H → promote + restore in **`339.0 ms`** H2D (**`730×` faster** than 247.6s cold prefill!), `next_tok_exact = YES`.
  - **[B.1 Dynamic KV Pool Concurrency]**: `1K + 8K` concurrent active blocks `640 / 8,192` (`free_after = 8,128`), `8K_gen_exact = YES`.


---

## Step 5 — DSpark Block-8 Speculative Decoding, Auto-VRAM Dynamic Context Pool & Native C++20 HTTP/SSE Server (`ink4060_server.exe` + `ink4060_cli.exe --test-dspark`)

Measured on RTX 4060 Ti 16 GB (`ink4060-12g-tight.ik4060`, all `748` tensors including 54 `mtp.*` DSpark tensors = `12,552.9 MiB` GPU VRAM + `879.2 MiB` host-pinned `embed.weight`, **ZERO Python in serving path**, **ZERO fixed `--parallel` cap**, **AUTO-VRAM total context pool sizing**):

### 5.1 Auto-VRAM Total Context Pool Sizing & Virtual Local Slots
- Startup with **no `--max-total-ctx` / `--kv-mib` flag**:
  - `[AUTO-CTX] Mode=AUTO-VRAM | Free VRAM after weights=2475.4 / 16379.4 MiB | Reserved=955.6 MiB`
  - **`Total Dynamic Context Pool = 102,880 tokens`** (`Target KV = 1,306.1 MiB`, `DSpark Layer-1 Global KV = 213.5 MiB`, `DSpark init + LM head fold = 67.4–68.7 ms`)
- Over-capacity guard (`115K`-token prompt): cleanly rejected with HTTP 400 JSON (`"Prompt length exceeds total dynamic context pool capacity"`), **zero OOM / zero crash**.
- Unit/ASan/Windows verification (`test_virtual_slots_total_context_pool`): **16 concurrent mixed-length sequences sharing ONLY 2 resident VRAM slots**, bit-exact across `46` virtual-slot swaps (ZERO fixed `--parallel` cap).

### 5.2 DSpark Block-8 Verify/Draft Kernel Profile & Parity (`ink4060_cli.exe --effort low --test-dspark`)
- Zero-SMEM L1-broadcast multi-row verify/draft kernels (`gemv_batch_q6_g32<2..8>`, `gemv_batch_q8_g32<2..8>`, `moe_{nvfp4,nf3}_{w13,w2}_verify` with `cnt==1`/`cnt==2` fast paths) + multi-row FP32 `loop_gate_{down,up}_batch` + Split-K Global Verify Attention (`attn_k8v4_global_verify_split`):
  - **`verify(4)` (`rows=4, pos0=64`)**: **`39.77 ms`** (`100.6 tok/s` raw): MoE NVFP4 `15.77 ms` + MoE NF3 `7.29 ms` + QKV/Rel/Gate Q6 `4.96 ms` + Wo Q6 `1.70 ms` + Unembed `1.53 ms` + Controllers `1.34 ms` *(7.7× faster than eager WMMA `11.44 ms`)* + KV/Attn `2.18 ms`.
  - **`verify(8)` (`rows=8, pos0=64`)**: **`59.34 ms`** (`134.8 tok/s` raw): MoE NVFP4 `26.30 ms` + MoE NF3 `10.99 ms` + QKV/Rel/Gate Q6 `7.53 ms` + Wo Q6 `2.64 ms` + Unembed `2.62 ms` + Controllers `1.52 ms`.
  - **SWA-1024 Wrap-Boundary Rewind (`pos=1020..1052`)**: **`100% EXACT`** (`first_diff=-1`, `Accept=88.9%`, `6.33 tok/rnd`).
  - **Adaptive Horizon (`Adapt-K`, `K ∈ [4..8]`) vs Plain CUDA Graph (`47.8 tok/s`)**:
    - `code` (`256 tok`): Plain `47.79 tok/s` → **DSpark Adapt-K `52.34 tok/s` (`1.10×`, `44.9%` accept, `2.90 tok/rnd`, `draft=5.57 ms`, `verify=48.87 ms`, `ingest=0.30 ms`)**; Fixed-8 `42.80 tok/s` (`28.6%` accept, `verify=61.74 ms`).
    - `math` (`256 tok`): Plain `47.76 tok/s` → **DSpark Adapt-K `52.42 tok/s` (`1.10×`, `44.7%` accept, `2.90 tok/rnd`, `draft=5.52 ms`, `verify=48.84 ms`, `ingest=0.29 ms`)**; Fixed-8 `42.49 tok/s` (`28.4%` accept).
  - **Note on Greedy Token Parity**: `Verify-path(8)` vs `8× Decode(1)` shows `max_abs_diff = 1.038` (top-1 exact on diag, occasional tie-flip at `first_diff = 6` on `code`, `43` on `math`) due to Split-K vs sequential attention reduction flipping an occasional Top-8/128 MoE router boundary across 48 looped visits; ShortConv + SWA-1024 + KV rewind itself is verified bit-exact (`100% EXACT` across `pos=1020..1052`).

### 5.3 Live Native C++20 HTTP/SSE Server Benchmarks (`ink4060_server.exe :18088`, `bench_phase5_win.ps1` + Strata reference `bench-inkling.ps1`)
Monitored continuously with `nvidia-smi dmon -s mt -d 1` across **402 seconds / 29 requests** (`16K`, `32K`, `64K`, 8-way concurrency, SSE streaming, 2K system prompt reuse, and Strata's `bench-inkling.ps1`):
- **Peak VRAM (`dmon fb`)**: **`15,351 / 16,380 MiB`** (zero OOM)
- **Steady-State PCIe Traffic (`367` samples)**: **`28.49 MB/s RX avg` (max `123 MB/s`) | `19.78 MB/s TX avg` (max `205 MB/s`)** — **ZERO expert PCIe spill!**
- **SSE Streaming (`stream=true`)**: `10` chunks received, terminates cleanly with `data: [DONE]`.
- **Priority B.3 — Cross-Request Independent System Prompt Reuse (`2,441 tok`)**:
  - `sys_req1_cold`: `Reused = 0`, `Wall = 4.74s`, `Prefill = 620.0 tok/s`, **`Decode = 58.5 tok/s` (`73.6%` DSpark accept)**
  - `sys_req2_warm`: **`Reused = 2,416 / 2,447 (98.7%)`**, **`Wall = 1.36s` (`3.5×` faster)**, `Decode = 45.4 tok/s`
  - `sys_req3_warm`: **`Reused = 2,416 / 2,443 (98.9%)`**, **`Wall = 1.35s` (`3.5×` faster)**, `Decode = 45.3 tok/s`
- **Priority B.1 — 8 Concurrent Mixed-Length Requests (`97..587 tok`, ZERO `--parallel` cap, 2 resident VRAM slots)**:
  - All 8 requests completed cleanly (`conc_1..conc_8`: `33.4..57.1 tok/s` initial wave, `9.8..15.8 tok/s` under overlap, total `4` virtual-slot swaps across all 8 requests, aggregate `384` gen tok in `20.31s` including PowerShell `Start-Job` spawn overhead).
- **Priority B.2 + Long-Context Codebase Suite via Live HTTP (`16K / 32K / 64K` Cold T1 + Cached T2, Auto RAM Parking)**:

| Workload (Live HTTP `:18088`) | Prompt Tok | Reused Tok | Wall Time | Prefill TPS | Decode TPS | DSpark Accept |
|---|---:|---:|---:|---:|---:|---:|
| `code` (`256 tok`, DSpark ON) | `38` | `0` | `5.32s` | `184.3` | **`49.9 tok/s`** | `41.7%` |
| `code` (`256 tok`, Plain OFF) | `38` | `32` | `5.38s` | `123.1` | `47.8 tok/s` | — |
| `math` (`256 tok`, DSpark ON) | `54` | `0` | `5.02s` | `238.9` | **`53.2 tok/s`** | `44.9%` |
| `math` (`256 tok`, Plain OFF) | `54` | `48` | `5.39s` | `112.9` | `47.8 tok/s` | — |
| `prefill_2k` (`64 tok`, DSpark ON) | `2,305` | `0` | `4.71s` | **`687.3`** | **`47.5 tok/s`** | `52.9%` |
| `16K` Codebase T1 Cold | `16,317` | `0` | `33.25s` | **`503.6`** | **`36.8 tok/s`** | `42.6%` |
| `16K` Codebase T2 Warm | `16,316` | **`16,288` (`99.8%`)** | **`1.15s` (`28.9×`)** | — | **`42.6 tok/s`** | *(Graph)* |
| `32K` Codebase T1 Cold | `32,739` | `0` | `79.91s` | **`414.6`** | **`33.6 tok/s`** | `40.8%` |
| `32K` Codebase T2 Warm | `32,738` | **`32,720` (`99.95%`)** | **`1.14s` (`70.1×`)** | — | **`39.8 tok/s`** | *(Graph)* |
| `64K` Codebase T1 Cold | `65,445` | `0` | `216.74s` | **`303.4`** | **`30.0 tok/s`** | `40.8%` |
| `64K` Codebase T2 Warm | `65,444` | **`65,424` (`99.97%`)** | **`1.38s` (`157×`)** | — | **`35.9 tok/s`** | *(Graph)* |

- `/metrics` final snapshot: `requests_completed = 28`, `requests_failed = 1` *(intentional 115K over-capacity test)*, `prefix_reused_tokens_total = 121,744`, `prefix_ram_blocks_parked = 1,083` (`1.50 GiB` automatically parked to host RAM without OOM), `dspark_accept_rate = 44.84%` (`avg 2.95–3.25 tok/rnd`).
- Reference `bench-inkling.ps1 -Url http://127.0.0.1:18088`: PASS (`code 46.4 tok/s`, `math 46.9 tok/s`, `prefill_2k 1.50s` cached / `45.6 tok/s`).

### 5.4 Honest Head-to-Head Summary: `ink4060` vs Strata `SQ-10` & `SQ-15` on RTX 4060 Ti 16 GB

| Metric / Capability | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` tuned (`0.1.67`) | **`ink4060` (Native CUDA C++20)** |
|---|---|---|---|
| **GPU Weights + Drafter VRAM** | `13,322 MiB` | Spills 189 experts to RAM | **`12,553 MiB`** *(769 MiB smaller than SQ-10!)* |
| **Auto-VRAM Total Context Pool** | Manual `--ctx-size` | Manual `--ctx-size` | **Automatic** (`102,880` tok w/ DSpark; `128,000` tok plain) |
| **Dynamic Concurrency (NO `--parallel` cap)** | **No** (fixed `--parallel 1`) | **No** (fixed `--parallel`) | **Yes** (virtual local slots, proven 8-way HTTP / 16-way unit) |
| **Cross-Request System Prompt Reuse** | **No** (`reused = 0`) | **No** | **Yes** (`2,416/2,447` = `98.7%`, `16K–64K` = `99.9%`) |
| **RAM Multi-Session Cache Parking** | **Unsupported** | **Unsupported** | **Yes** (`1,083` blks / `1.50 GiB` auto-parked; `64K` promote `339 ms`) |
| **Steady-State PCIe Spill** | `17.5 MB/s` (zero spill) | `942 MB` (heavy spill) | **`28.5 MB/s RX / 19.8 MB/s TX`** (zero expert spill) |
| **Short-Prompt Decode (`code` / `math`)** | **`79.4 / 94.9 tok/s`** | `39.5–42.0 tok/s` | `49.9–53.2 tok/s` (DSpark) / `47.8 tok/s` (Plain Graph) |
| **2K Prefill Speed** | **`1,563.2 tok/s`** | `961.9 tok/s` | `687.3 tok/s` (`chunk=256`) |
| **64K Cold Prefill / Decode** | **`969.6 / 56.8 tok/s`** | OOM / heavy spill | `303.4 / 30.0 tok/s` (DSpark) / `35.5 tok/s` (Plain) |
| **64K Warm T2 TTFT / Decode** | `0.27s` / `56.4 tok/s` *(same slot)* | N/A | **`1.38s`** / `35.9 tok/s` *(cross-request + RAM-parkable)* |
| **Loop-Core Precision** | Uniform ~4.5-bit (`KLD 0.072`) | ~5.5-bit (`KLD 0.011`) | **Lossless Native NVFP4 Core (`SQNR=∞`)** + NF3 outer (`PPL 1.923`) |

> **Honest Perf Gap Analysis vs Strata `SQ-10`**:
> `ink4060` achieves every architectural, VRAM-budget, auto-sizing, and Priority-B goal (zero `--parallel` cap, 99.9% cross-request System Prompt reuse, automatic RAM parking up to 64K+, 102K–128K zero-spill VRAM fit, and beating Strata `SQ-15` on decode speed + zero spill). However, Strata `SQ-10` remains **~1.6×–1.8× faster on raw short-prompt decode (`79–95 tok/s` vs `50–59 tok/s`) and ~2.3× faster on prefill (`1,563` vs `687 tok/s`)** for three concrete, measurable reasons:
> 1. **NF3 outer-layer accept-rate drag on DSpark**: `ink4060-12g-tight` quantizes outer layers `0..5, 18..23` to 3.25-bit `NF3_G32` to save 769 MiB VRAM, shifting target logits slightly vs the BF16/NVFP4-trained DSpark drafter (`~28%` Fixed-8 / `~44%` Adapt-K accept vs Strata `SQ-10`'s `46–60%` Fixed-8 accept).
> 2. **Verify(K) lacks WDDM CUDA Graph capture**: `verify(4..8)` still executes ~1,400 kernels eagerly per round (~4–6 ms WDDM launch overhead/round), and `verify(4)` MoE bandwidth (`23 ms`) + dense/overhead (`17 ms`) gives `~40–49 ms/round` vs Strata's heavily fused/graphed block-8 pipeline.
> 3. **Prefill chunk=256 + custom scalar/WMMA kernels vs cuBLAS/FlashAttention**: `chunk=256` with custom `k8v4` prefill attention achieves `687 tok/s` at 2K vs Strata's `chunk=1024` FlashAttention (`1,563 tok/s`).

### 5.5 Phase 5 Adversarial Stress, Concurrency & Protocol Hardening (Verified on RTX 4060 Ti)
- **Unit suite (`ink4060_test_server_http.exe` + macOS ASan/UBSan `test_core_cache`)**: PASS — `test_utf8_streaming_splitter` (split 2/3/4-byte UTF-8 emojis & CJK), `test_chunked_http_decoder`, `test_json_escape`, `test_sampling_probs_top_p`, `test_auto_context_budget` (auto, explicit, clamped).
- **Simultaneous 16-client Total-Context-Pool Saturation (`--max-total-ctx 4096`, `scripts/test_server_adversarial_win.ps1`)**: **16/16 HTTP 200, 0 failures** (`81` virtual-slot swaps, `141` blocks / `463 MiB` auto-parked to RAM; fixed prior 3/16 HTTP 500 `DynamicKvPool exhausted` over-admission bug).
- **Active Preemption & Silent Resume (`--max-total-ctx 2048`, 5 simultaneous `prompt=31 + max_tokens=480` = `2,555 > 2,048` tok)**: **5/5 HTTP 200**, every request completed all `480` tokens seamlessly without OOM.
- **Over-Capacity Pool Guard (`4,514 > 4,096` tok)**: Exact **HTTP 400** OpenAI JSON error (`"code":"context_length_exceeded"`) for both `stream=false` and `stream=true` (fixed prior HTTP 500 / HTTP 200 bug).
- **Sampled DSpark Rejection Sampling (`temperature=0.9, top_p=0.9`, `draft=true`)**: `50.6–70.7 tok/s`, consistent `top_p` nucleus filtering across draft + verify + bonus token, fresh randomized seed when omitted, deterministic when explicit `seed` is passed, unique per-request IDs (`chatcmpl-<ts>-<id>`).
- **HTTP/1.1 & OpenAI Protocol**: `Expect: 100-continue` → `HTTP/1.1 100 Continue`, `Transfer-Encoding: chunked` → `HTTP/1.1 200 OK`, `/v1/completions` `stop=["6"]` cleanly strips stop sequence, strict UTF-8 SSE streaming (`0` invalid chunks), and 5× SSE mid-stream TCP RST disconnects survived with `0` active requests / `0` virtual slots leaked (`shared_ptr<RequestSyncState>`, zero stack UAF).
- **CLI `--dspark` Standard Generation (`auto-VRAM`)**: Auto-sized `113,120`-tok pool from `2,626.5 MiB` free VRAM; `mode=DSpark-Block8` achieved `56.93 tok/s` (`46.8%` accept, `3.20 tok/rnd`, `VRAM 15,858 / 16,379 MiB`).

---

## Step 6 — `chunk=1024` Tensor Core Prefill, SQ-15 High-Fidelity Tiers (`sq15-nvfp4` / `sq15-lossless`), & 200K Large Context (`k4v4` + Two-Tier Mapped Host KV)

Measured on RTX 4060 Ti 16 GB (`sm_89`, WDDM ~15.19 GiB usable VRAM, Ryzen 5 5600G, 16 GB DDR4, PCIe 3.0 x8, CUDA 13.2.51, MSVC 19.44, **zero `--use_fast_math`**). All 5 test suites (`test_core_cache` incl. `k4v4` & Tier-0/Tier-1 `PrefixCache`, `test_cuda_cache`, `test_server_http`, `test_e2e_mini`, `test_kernels`) + live HTTP/SSE `run_phase5_all_win.ps1` + `test_server_adversarial_win.ps1` (16-way saturation, preemption, protocol, SSE disconnects) **100% PASS**.

### 6.1 Primary Goal: `chunk=1024` Tensor Core Prefill vs Strata `SQ-10` Raw Speed (`ink4060-12g-tight.ik4060`, `k8v4`)
- **Key Architectural Upgrades**:
  - **Aliased Compact Scratch (`137.49 MiB` at `chunk=1024`)**: Replaced `432 MiB` `d_msg_buf_` with 2-bank `9 MiB` BF16 snapshots + on-the-fly `loop_messages_role_kernel` and unioned disjoint Phase A1/A2/B buffers (`chunk=1024` scratch is `40.5 MiB` SMALLER than old `chunk=256`!).
  - **Tensor Core FlashAttention-2 Prefill (`attn_k8v4_prefill_tc_kernel`)**: `kPairs=128`, `kKeys=64`, XOR-swizzled 32 KiB BF16 SMEM, `ldmatrix.x4` / `ldmatrix.x4.trans`, `mma.sync.m16n8k16`, `exp2f` + `log2(e)`, and zero-bias fast skip when `dist >= 1024`.
  - **Coalesced `BM=64, BN=64` Tensor Core GEMM & Grouped MoE (`tile=64`)**: 128-bit `uint4` SMEM weight staging (`BK_STAGE=128/64/32`), Tensor Core `loop_gate_up_tc_kernel` + `rowdot_bf16_tc_kernel`, 2D parallel `sconv_batch_parallel_kernel`, and 1-sort-per-row `moe_combine_batch_kernel`.
- **Component Profile (`rows=1024, pos0=0`)**: **`504.46 ms` (`2,029.9 tok/s` raw single-chunk)** — MoE NVFP4 `213.68 ms` + MoE NF3 `77.06 ms` + QKV/Rel/Gate `61.04 ms` + KV/Attn `33.11 ms` + Controllers `27.04 ms` + AttnRes `22.64 ms` + Wo `19.67 ms` + ShortConv `6.75 ms`.
- **Numerical Parity**: `avg_NLL = 0.6539, PPL = 1.923` (unchanged); `Prefill(24) vs 24× Decode(1)` top-1 `EXACT`.

| Context Length | Old `ink4060` (`chunk=256`) | Strata `SQ-10` Target | **New `ink4060` CLI (`chunk=1024`)** | **Delta vs Strata `SQ-10`** | **New `ink4060` Live HTTP/SSE (`:18088`, DSpark ON)** | Plain Decode (`ink4060` Graph) |
|---|---:|---:|---:|---:|---:|---:|
| **2K (`2,048`)** | `687.3 tok/s` | `1,563.2 tok/s` | **`1,956.4 tok/s`** (`1.05s`) | **`+25.2%` FASTER** | **`1,739.5 tok/s`** (`2,305 tok`, `2.97s` wall) | `45.48 tok/s` |
| **16K (`16,384`)** | `503.6 tok/s` | `1,377.8 tok/s` | **`1,810.1 tok/s`** (`9.05s`) | **`+31.4%` FASTER** | **`1,748.1 tok/s`** (`10.20s` cold / `0.97s` warm) | `42.70 tok/s` |
| **32K (`32,768`)** | `414.6 tok/s` | `1,215.3 tok/s` | **`1,695.1 tok/s`** (`19.33s`) | **`+39.5%` FASTER** | **`1,661.0 tok/s`** (`20.64s` cold / `1.00s` warm) | `39.87 tok/s` |
| **64K (`65,536`)** | `303.4 tok/s` | `969.6 tok/s` | **`1,496.5 tok/s`** (`43.79s`) | **`+54.3%` FASTER** | **`1,470.8 tok/s`** (`45.56s` cold / `1.15s` warm) | `35.59 tok/s` |
| **100K (`102,400`)** | `169.3 tok/s` *(128K)* | `789.8 tok/s` | **`1,321.9 tok/s`** (`77.47s`) | **`+67.4%` FASTER** | *(AUTO-VRAM pool `111,088` tok w/ DSpark)* | `31.89 tok/s` |

- **Live HTTP/SSE Server Regression & Priority-B Check (`ink4060_server.exe --chunk 1024`, AUTO-VRAM = `111,088 tok`, ZERO `--parallel` cap)**:
  - `code_dspark` / `math_dspark`: `53.2 / 57.3 tok/s` (`45.6% / 48.9%` accept); `sys_req1_cold`: `1,606.2 tok/s` prefill, `58.6 tok/s` decode (`73.6%` accept); `sys_req2/3_warm`: `2,416/2,447` reused (`1.24–1.25s` wall); 8-way concurrent: `8/8` PASS; 64K T2 warm: `65,424/65,444` reused (`1.15s` wall, `39.6×` faster than cold `45.56s`); Peak `dmon fb = 15,377 MiB`, Steady PCIe `RX 40.3 MB/s`, `0` OOM, `633` blocks auto-parked to RAM.
  - **Bug fixed during adversarial testing**: `ContinuousScheduler::ensure_vram_headroom` took `size_t active_idx` by value instead of `size_t& active_idx` (causing an out-of-bounds `*active[i]` crash when the last active job preempted `active[i-1]` under 16-client saturation with `chunk=1024`), and `worker_loop` over-estimated `need_blks` by `prefill_chunk_tokens` instead of clamping to remaining prompt tokens. Fixed both → `test_server_adversarial_win.ps1` **16/16 HTTP 200, 0 FAIL, 0 leaks** (`79` virtual-slot swaps, `144` RAM-parked blocks).

### 6.2 Optional Goal A: SQ-15 High-Fidelity Weight Tiers on RTX 4060 Ti 16 GB (Exact KLD, Speed, VRAM & PCIe 得失)
Measured on a fixed 420-token mixed prose + Python + Bayes/Shannon math + C++ corpus (`ink4060_cli.exe --eval-kld-dump / --eval-kld-ref`), using **`sq15-lossless`** (layers `0..19` lossless native NVFP4 + layers `20..23` lossless native MXFP8 + Q8 dense/unembed) as exact `KLD = 0.000000` ground truth:

| Weight Tier / Engine | Outer Layers `0..5,18..23` | GPU Weights (Plain / +DSpark) | HostMapped Weight Spill | Exact KLD vs Native | Top-1 / Top-5 Match | Prefill (`2K / 16K / 32K`) | Plain Decode (`2K / 16K`) | DSpark Adapt-K Decode | Max VRAM-Only Ctx (`k8v4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sq15-lossless`** (`ink4060`) | 0..19 NVFP4 exact + 20..23 MXFP8 exact + Q8 | `14,134 MiB` (capped) | `2,005 MiB` (4 MXFP8 tensors) | **`0.000000`** *(ref)* | `100.0% / 100.0%` | `663.8 / 741.2 / —` tok/s | `18.31 / 17.80` tok/s | — | `43,360 tok` |
| **`sq15-nvfp4`** (`ink4060`) | **0..19 NVFP4 exact + 20..23 NVFP4 (`20.47 dB`) + Q6** | **`14,053 / 14,375 MiB`** | **`0.00 MiB` (ZERO spill!)** | **`0.008729`** *(p99 `0.101`)* | **`98.81% / 100.0%`** | **`1,627.9 / 1,826.6 / 1,707.3`** tok/s | **`45.46 / 42.18`** tok/s (`47.59` @128) | **`51.09–54.30` tok/s** (`43.1–46.0%` acc) | **`49,664 tok`** *(74K in `k4v4`)* |
| *Strata `SQ-15` tuned (`0.1.67`)* | Uniform EXL3 ~5.5-bit (re-quantizes NVFP4!) | Spills 189 experts | `942 MB` heavy PCIe spill | `0.01071` *(Strata ref)* | `~96.7%` | `961.9 / — / —` tok/s | `39.5–42.0` tok/s | *(combined)* | Limited / spills |
| **`12g-hq`** (`ink4060`) | `0, 6..17, 20..23` NVFP4 + `1..5, 18..19` NF3 | `12,990 / 13,312 MiB` | `0.00 MiB` | `0.014071` | `97.86% / 100.0%` | — | — | — | `~105K tok` |
| **`12g-tight`** (`ink4060`, `k8v4`) | `6..17` NVFP4 exact + `0..5, 18..23` NF3 | **`12,230 / 12,553 MiB`** | **`0.00 MiB`** | **`0.013779`** *(p99 `0.112`)* | **`97.38% / 100.0%`** | **`1,956.4 / 1,810.1 / 1,695.1`** tok/s | **`45.48 / 42.70`** tok/s (`47.98` @128) | **`52.34–57.30` tok/s** (`45–49%` acc) | **`128,000+ tok`** *(`111K` w/ DSpark)* |
| **`12g-tight`** (`ink4060`, `k4v4`) | Same weights, `k4v4` KV (`9.0 KiB/tok`) | **`12,230 MiB`** | **`0.00 MiB`** | `0.021560` *(KV-only Δ `0.01266`)* | `96.90% / 100.0%` | **`1,495.4`** @64K / **`1,002.7`** @200K | **`35.34`** @64K / **`23.80`** @200K | — | **`204,864 tok` (200K!)** |

- **SQ-15 Trade-Off (得失) Summary**:
  - **Why `sq15-nvfp4` beats Strata `SQ-15`**: Because native HF `Inkling-2-Mini-Unbound` stores layers `0..19` in native NVFP4 and layers `20..23` in native MXFP8, preserving `0..19` losslessly and quantizing ONLY layers `20..23` from MXFP8→NVFP4 achieves **`KLD = 0.008729` (`98.81%` Top-1, `100%` Top-5)** in **`14,053 MiB` VRAM with ZERO PCIe expert spill** — beating Strata `SQ-15`'s `KLD 0.01071`, `961.9 tok/s` prefill (`+69%` to `+90%` faster), and `39.5–42.0 tok/s` decode (`45.5–54.3 tok/s`)!
  - **What you give up with `sq15-nvfp4` vs `12g-tight`**: `+1,823 MiB` weight VRAM reduces VRAM-only `k8v4` KV capacity from `~128K` down to **`49,664 tok`** (or `16K–32K` with DSpark), and DSpark accept rate did NOT significantly increase (`43.1–46.0%` vs `44.7–48.9%`), proving that our DSpark decode gap vs Strata `SQ-10` is dominated by ungraphed `verify(K)` (`47–49 ms/rnd`) and drafter calibration rather than NF3 outer layers.
  - **What you give up with `sq15-lossless`**: Exact `KLD = 0.000000` (zero weight loss anywhere) runs cleanly via automatic outer-layer GPU-mapped Host RAM spill (`2,005 MiB` of layers 22–23 MXFP8), but PCIe 3.0 x8 reduces prefill `-59.4%` (`741 tok/s`) and decode `-59.7%` (`18.3 tok/s`).

### 6.3 Optional Goal B: 200K Large Context (`204,800 tok`) on RTX 4060 Ti 16 GB (3 Modes, Exact Speed / VRAM / PCIe / Quality 得失)
Measured with `ink4060_cli.exe --chunk 1024 --slots 1 --vram-headroom-mib 256 --max-total-ctx 204864` (CUDA Graph + L2 Pinning ON):

| 200K Mode | Model + KV Layout | VRAM KV / HostMapped KV | Quality (`KLD` / `Top-1`) | `64K` Prefill / Decode | `128K` Prefill / Decode | **`200K` (`204,800 tok`) Prefill** | **`200K` (`204,800 tok`) Decode** | Peak VRAM | Host Blocks @ 200K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mode A (Recommended): 100% VRAM `k4v4`** | `12g-tight` + `--kv-quant k4v4` (`9.0 KiB/tok`) | **`1,800.6 MiB` / `0.0 MiB`** | `0.02156` / `96.90%` | `1,495.4` / `35.34` tok/s | `1,213.2` / `28.71` tok/s | **`1,002.7 tok/s`** (`204.26s`) | **`23.80 tok/s`** (`42.01 ms/tok`) | **`15,435 / 16,379 MiB`** | **`0` (ZERO PCIe spill!)** |
| **Mode B: Full-`k8v4` Two-Tier VRAM+RAM** | `12g-tight` + `k8v4` (`13.0 KiB/tok`) + `--host-kv-mib 1200` | `2,444.6 MiB` / `156.2 MiB` | **`0.01378`** / **`97.38%`** | `1,495.1` / `35.24` tok/s | `1,214.3` / `28.90` tok/s | **`984.3 tok/s`** (`208.06s`) | **`17.21 tok/s`** (`58.11 ms/tok`) | `16,092 / 16,379 MiB` | `768` (`156 MiB`, only >192K spills!) |
| **Mode C: SQ-15 + 200K Combined** | `sq15-nvfp4` + `k4v4` + `--host-kv-mib 1500` | `650.5 MiB` / `1,150.0 MiB` | **`~0.016`** / `~98%` | **`1,496.0`** / **`35.18`** tok/s *(0 host)* | *(spills >74K)* | `331.6 tok/s` (`617.61s`) | `3.13 tok/s` (`319.41 ms/tok`) | `16,102 / 16,379 MiB` | `8,177` (`1,150 MiB` PCIe-bound) |

- **200K Trade-Off (得失) Summary**:
  - **Mode A (`12g-tight + k4v4`)**: **100% VRAM-resident at `204,800` tokens** (`15,435 MiB` VRAM, `944 MiB` WDDM headroom left, **ZERO PCIe spill!**). Keeps **>1,000 tok/s prefill (`1,002.7 tok/s`)** and **`23.80 tok/s` decode** at 200K, at the cost of a small KV quantization delta (`+0.0078` KLD over `k8v4`, Top-5 still `100.00%`).
  - **Mode B (`12g-tight + k8v4` Two-Tier)**: Preserves full `k8v4` precision (`KLD 0.01378`); the first **`192,560 tokens`** (`12,035` blocks) stay **100% in VRAM** (zero slowdown up to 192K!), and only the final `12.3K` tokens (`156 MiB`) spill to GPU-mapped pinned Host RAM — costing only **`-1.8%` prefill (`984.3 tok/s`)** and **`-27.7%` decode (`17.21 tok/s`)** at 200K.
  - **Mode C (`sq15-nvfp4 + k4v4` Two-Tier)**: Proves SQ-15 fidelity AND 200K context can coexist on a single 16 GB card (`0` spill up to `74,016 tok` at `1,496 / 35.2 tok/s`), but beyond 74K up to 200K the `1,150 MiB` Host-mapped KV slab saturates PCIe 3.0 x8 during every global attention pass (`331.6 tok/s` prefill, `3.13 tok/s` decode).

### 6.4 Updated Head-to-Head Summary: `ink4060` (Phase 6) vs Strata `SQ-10` & `SQ-15` on RTX 4060 Ti 16 GB

| Metric / Capability | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) | **`ink4060` `12g-tight` (Default)** | **`ink4060` `sq15-nvfp4` (SQ-15 Tier)** | **`ink4060` 200K (`k4v4` / `k8v4` Tiered)** |
|---|---|---|---|---|---|
| **2K Prefill (`chunk=1024`)** | `1,563.2 tok/s` | `961.9 tok/s` | **`1,956.4 tok/s` (`+25.2%`)** | **`1,627.9 tok/s` (`+69.2%` vs SQ-15)** | **`1,956 tok/s`** |
| **16K Prefill** | `1,377.8 tok/s` | Spills / OOM | **`1,810.1 tok/s` (`+31.4%`)** | **`1,826.6 tok/s`** | **`1,810 tok/s`** |
| **32K Prefill** | `1,215.3 tok/s` | Spills / OOM | **`1,695.1 tok/s` (`+39.5%`)** | **`1,707.3 tok/s`** | **`1,695 tok/s`** |
| **64K Prefill** | `969.6 tok/s` | OOM | **`1,496.5 tok/s` (`+54.3%`)** | **`1,496.0 tok/s`** (`k4v4`, 0 spill) | **`1,495.4 tok/s`** |
| **100K Prefill** | `789.8 tok/s` | OOM | **`1,321.9 tok/s` (`+67.4%`)** | Tiered Host KV | **`1,213 tok/s` (128K) / `1,002.7 tok/s` (200K!)** |
| **Short Decode (Plain / DSpark)** | **`79.4–94.9 tok/s`** | `39.5–42.0 tok/s` | `48.0` / `53–59 tok/s` *(up to `77.8`)* | **`47.6` / `51–54 tok/s`** *(beats SQ-15!)* | `23.8` (`k4v4`) / `17.2` (`k8v4`) @ **200K** |
| **Weight Quality (KLD vs Native)** | `0.04422` (`SQ-10`) | `0.01071` (`SQ-15`) | **`0.01378`** (`97.4%` Top-1) | **`0.00873`** (`98.8%` Top-1 — beats SQ-15!) | `0.02156` (`k4v4`) / `0.01378` (`k8v4`) |
| **Expert PCIe Spill** | `0` | `942 MB` (189 experts) | **`0`** | **`0`** | **`0`** (`k4v4`) / `156 MB` KV (`k8v4` >192K) |
| **Max Context (16 GB Card)** | `100K` (manual) | Limited | `111K` AUTO-VRAM (DSpark) / `128K+` plain | `49.7K` (`k8v4`) / `74K` (`k4v4`) / `200K` tiered | **`204,800 tok` (200K) verified!** |
| **Priority-B (No `--parallel` cap, SysPrompt Reuse, RAM Park)** | No | No | **Yes (100% verified)** | **Yes** | **Yes** |

### 6.5 Round 2 Adversarial Audit & Hardening Fixes (Verified on RTX 4060 Ti 16 GB)
- **Bug Fix 1 (`Q8_G32` Unembed in DSpark Folding)**: `DSparkDrafter::init_derived_weights` previously handled only `Q6_G32` and fell through to `BF16` copy for `Q8_G32`, causing out-of-bounds VRAM reads and **`0.0%` DSpark accept (`7.44 tok/s`)** on `sq15-lossless` / `12g`. Added `launch_dspark_dequant_q8_rows` + explicit `Q8_G32` branch → `sq15-lossless --dspark` jumped to **`40.8%` accept (`2.72 tok/rnd`, `16.50 tok/s`, +2.22×)**; bit-exact `max_err = 0.000000` in `ink4060_test_kernels.exe`.
- **Bug Fix 2 (Two-Tier VRAM Priority over Slow Host Spill + Stream Sync + Separate Mapped/Pinned Allocators)**:
  - `PrefixCache::ensure_seq_capacity` & `acquire_prefix` previously fell back to slow PCIe Tier-1 Host blocks before evicting idle cached Tier-0 VRAM prefixes (`Req2` got stuck in Host RAM at `3,257.9 ms` with `0` parks). Added `alloc_vram_only_block()` / `alloc_host_only_block()` and `vram_tier_only` eviction → live HTTP `Req2` evicted `Req1` to RAM (`540` parked blocks) and dropped to **`2,704.0 ms`** (`-17%` at 4K), spilling only the exact `210` excess blocks of `8,414`-tok `Req3` to Host RAM.
  - Added `MemoryBackend::sync()` before CPU `memcpy` on Tier-1 Host blocks (preventing GPU-write / CPU-read races during RAM parking/promotion) and separated `alloc_mapped_ram()` (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`, used ONLY for Tier-1 KV & spilled weights) from `alloc_pinned_ram()` (`cudaHostAllocDefault`, used for `879 MiB` CPU-only `embed.weight`, PrefixCache cold RAM, and virtual slots).
  - Exposed `ink4060_kv_host_blocks_used` / `ink4060_kv_host_blocks_total` in `/metrics` and fixed immediate `active_requests` / `active_context_tokens` reset on job completion.
- **200K Needle-in-a-Haystack Semantic Recall & 200K PrefixCache Bit-Exactness (`--test-needle 204800`, needle at ~10% depth = ~183K tokens before query)**:
  - **Mode A (`12g-tight + k4v4`, 100% VRAM, `0` Host blocks)**: `203,755 tok` cold prefill **`1,010.6 tok/s`** (`201.61s`), decode **`23.79 tok/s`**, VRAM `15,435 / 16,379 MiB`, Needle `"ALPHA-7392-QUARTZ"` **`Recall=EXACT PASS`**, PrefixCache (`203,696 tok` ckpt in `25.8 ms` → warm TTFT `306.6 ms`, **`657.5×`**) **`logit_diff=0.0000000`, `gen_exact=YES (BIT-EXACT)`**.
  - **Mode B (`12g-tight + k8v4`, Two-Tier `2,454.6 MiB` VRAM + `146.2 MiB` Host, `651` Host blocks)**: `203,755 tok` cold prefill **`999.8 tok/s`** (`203.79s`), decode **`17.96 tok/s`**, VRAM `16,109 / 16,379 MiB`, Needle `"ALPHA-7392-QUARTZ"` **`Recall=EXACT PASS`**, PrefixCache (`203,696 tok` ckpt in `33.5 ms` → warm TTFT `362.8 ms`, **`561.7×`**) **`logit_diff=0.0000000`, `gen_exact=YES (BIT-EXACT)`**.
- **Additional Verified Combinations & Unit Tests**:
  - `12g-tight + k4v4 --test-dspark`: SWA-1024 wrap rewind (`pos=1020..1052`) **`100% EXACT`** (`Accept=88.9%`), `code/math` Adapt-K **`49.77 / 52.14 tok/s`**.
  - Isolated GPU-vs-CPU kernel unit tests added to `ink4060_test_kernels.exe`: `MXFP8` MoE decode + TC prefill (`err=0.0000`), `DSpark Q8_G32` unembed dequant (`err=0.000000`), Two-Tier `VRAM+HostMapped` `k8v4` & `k4v4` TC FlashAttention-2 (`TC_vs_Dec=0.00098`, `TC_vs_CPU=0.0125/0.0126`).
  - Re-ran all 6 C++/CUDA test suites + full `test_server_adversarial_win.ps1`: **100% PASS** (`16/16` saturation, `0` OOM, `0` leaks).

---

## Step 7 — Multimodal Vision Preserved (0 MiB Permanent VRAM), Graphed DSpark-ON Coding Acceleration, & 100K/150K Context with Vision + DSpark ON

Measured on RTX 4060 Ti 16 GB (`sm_89`, WDDM `16,379 MiB` total / `~15.19 GiB` usable VRAM, Ryzen 5 5600G, 16 GB DDR4, PCIe 3.0 x8, CUDA 13.2.51, MSVC 19.44, **zero `--use_fast_math`**, **zero Python in serving path**).

### 7.1 Native Multimodal Vision Preservation (`model.visual.*`, 0 MiB Permanent VRAM Penalty)
- **Weight Format & Lazy Slab (`tools/quantize_ik4060.cpp`, `src/format/ik4060_loader.cpp`)**:
  - Preserves all **422 `model.visual.*` tensors** in lossless BF16 (`607.03 MiB`, flagged `TENSOR_FLAG_VISION`) by default (`--no-vision` opt-out).
  - Regenerated both `ink4060-12g-tight.ik4060` (`13.710 GiB`, `1,170` tensors, `136.2s`) and `ink4060-sq15-nvfp4.ik4060` (`15.490 GiB`, `1,170` tensors, `105.4s`).
  - **Permanent GPU VRAM overhead = `0.00 MiB`** (`12g-tight` GPU weights remain exactly `12,552.90 MiB`; `sq15-nvfp4` remains `14,375.40 MiB`; `0 MiB` Host-Pinned RAM consumed).
  - On first image request, `VisionEncoder` lazily loads the `607.03 MiB` slab into pageable host RAM and streams the 23-layer PE-Lang ViT (`20px` HWC patches, interpolated `32×32` 2D pos-emb, interleaved 2D RoPE `theta=10000`, `2×2` spatial merge, `proj_in -> GELU -> proj_out`) layer-by-layer (~24 MiB/layer) **borrowing idle `ModelRunner::scratch_slab()` (`<= 82 MiB` peak inside existing `167 MiB` scratch => `0 MiB` extra peak VRAM!)**.
  - Native Windows WIC (`windowscodecs.lib`) decodes PNG/JPEG/BMP/WebP/GIF + pure C++20 BMP/PPM fallback + base64 `data:image/...;base64,...` URIs; OpenAI multimodal `content` arrays wired into `/v1/chat/completions` and CLI `--image <path>`; audio parts cleanly rejected with HTTP 400.
- **Verified End-to-End Accuracy, Latency & Cache Safety (RTX 4060 Ti, `12g-tight + DSpark ON`)**:
  - **CLI Test 1 — PNG Code Screenshot (`640×320 -> 8×16 = 128` visual tokens)**: Cold encode `1,484.6 ms` (incl. ~1.3s one-time SSD slab load), VRAM before `15,806 MiB` → after `15,813 MiB` (`+6 MiB` runtime noise, `0 MiB` retained). Model transcribed `def calc_secret(x): return x * 42 + 7` verbatim and computed `calc_secret(10) = 427` at **`60.32 tok/s`** (`50.6%` DSpark accept).
  - **CLI Test 2 — JPEG Shapes + Text (`480×360 -> 9×12 = 108` visual tokens)**: Cold encode `1,472.3 ms`, VRAM before `15,811 MiB` → after `15,804 MiB` (`-7 MiB`). Accurately identified plain white background, solid red circle upper-left, solid blue square upper-right, and bold black text `"INK4060 RTX"` below.
  - **Live HTTP `/v1/chat/completions` (`:18088`, AUTO-VRAM `111,520 tok`, `vision_available: true`)**:
    - Request 1 (base64 PNG code screenshot, COLD lazy slab load): `wall = 3,404 ms` (`prompt=181, comp=96`) → exact Python transcription + `427`.
    - Request 2 (base64 JPEG shapes+text, **WARM host slab**): `wall = 2,114 ms` (`prompt=156, comp=96`, **~1.3s faster** with host slab cached; ~200 ms vision encode!) → `"White background with a red circle on the left, a blue square on the right, and black text below reading 'INK4060 RTX'."`
    - Request 3 (**PrefixCache Non-Collision Check**: Image 1 re-sent with Image 2's identical system prompt & user question): `wall = 1,527 ms` (`comp=64`) → accurately described Image 1's dark background & `def calc_secret(x):` code (**zero cross-image PrefixCache collision** thanks to image-hashed negative synthetic cache keys!).
    - Request 4 (`input_audio` part): cleanly refused with **HTTP 400**.
  - **Vision CUDA Kernels (`ink4060_test_kernels.exe`)**: All 6 custom kernels vs CPU FP32 PASS (`pos=0.00391, ln=0.00782, rope2d=0.00195, bidir_attn=0.00046, ls+gelu=0.00194`).

### 7.2 DSpark ON ("草稿必开") Coding Decode Acceleration (WDDM CUDA Graph + Fused Markov Top-1 + Warm-Turn `DSparkPrefixCache`)
- **Key Optimizations**:
  1. **WDDM CUDA Graph for `ModelRunner::verify_block(K)` (`K=2..8`, `1,864` nodes at `K=5`)** + async GPU rewind (`SWA-1024` + `ShortConv`).
  2. **Zero-Sync WDDM CUDA Graph for Greedy `DSparkDrafter::draft_block(NS)` (`NS=1..7`, `73` nodes at `NS=4`)** + **Fused Greedy Markov Q8 GEMV + Softcap + Top-1 Kernel (`launch_dspark_markov_q8_top1`)**: eliminates 7 mid-draft CPU syncs, 3.2 MiB DRAM traffic/step, and 2 full-vocab launches/step (`draft(7)` dropped `6.62 ms -> 6.20 ms`, `verify(5)` dropped `47.84 ms -> 44.94 ms`, `verify(8)` dropped `61.54 ms -> 57.66 ms`).
  3. **RAM-Backed LRU `DSparkPrefixCache` (`512 MiB` budget)**: saves/restores DSpark Layer-1 paged Global KV + local SWA rings + `f_rnn` alongside `PrefixCache` checkpoints — **eliminating warm-turn fallback to Plain decode on multi-turn coding sessions!**
- **CLI A/B (`ink4060_cli.exe --effort low --test-dspark`, `12g-tight`, Vision preserved)**:
  - Eager (`--no-graph`) → Graphed (`v5=1864, d4=73`): `code` Adapt-K `50.68 -> 53.58 tok/s` (`verify 47.84 -> 44.94 ms`), `math` Adapt-K `51.37 -> 53.79 tok/s` (up to `57.68 tok/s` at tighter floor), SWA-1024 wrap rewind `100% EXACT` (`94.1%` accept, `6.33 tok/rnd`).
  - `sq15-nvfp4` (Vision preserved, default headroom `1` spilled weight tensor `364.5 MiB`): Plain `37.24 tok/s` → Graphed DSpark `46.10 tok/s` (`1.24×`, `49.0%` accept on `code`) / `44.71 tok/s` (`1.20×`, `47.9%` accept on `math`).
- **Live HTTP/SSE Server Coding & Warm-Turn Results (`ink4060_server.exe :18088`, `12g-tight + Vision + DSpark ON + chunk=1024`, AUTO-VRAM `111,520 tok`)**:

| Workload (Live HTTP `:18088`, DSpark ON) | Prompt Tok | Reused Tok | Wall Time | Prefill TPS | Step 6 Decode TPS | **Step 7 Decode TPS (Graphed + `DSparkPrefixCache`)** | DSpark Accept |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code_dspark` (`256 tok`) | `38` | `0` | **`4.40s`** | `219.6` | `53.2 tok/s` | **`60.4 tok/s` (`+13.5%`)** | `47.4%` |
| `math_dspark` (`256 tok`) | `54` | `0` | **`4.58s`** | `282.4` | `57.3 tok/s` | **`58.1 tok/s`** | `45.0%` |
| `prefill_2k_dspark` (`64 tok`) | `2,305` | `0` | **`2.67s`** | **`1,723.1`** | `47.5 tok/s` | **`48.6 tok/s`** | `51.8%` |
| `sys_req1_cold` (`2.4K sys`) | `2,441` | `0` | **`2.30s`** | **`1,588.2`** | `58.6 tok/s` | **`62.1 tok/s`** | `73.6%` |
| `sys_req2_warm` / `sys_req3_warm` | `2,447` / `2,443` | `2,416` (`98.9%`) | `1.48s` / `1.24s` | — | `45.4` / `45.3` *(Plain)* | `37.8` / **`46.5 tok/s`** *(DSpark ON!)* | `37.3%` / `52.2%` |
| `ctx_16k_T1_cold` | `16,317` | `0` | `10.25s` | **`1,730.8`** | `36.8 tok/s` | **`38.1 tok/s`** | `40.8%` |
| **`ctx_16k_T2_warm`** | `16,316` | **`16,288` (`99.8%`)** | **`1.02s`** | — | `42.6 tok/s` *(Plain)* | **`45.7 tok/s` (`+7.3%`, DSpark ON!)** | **`50.0%`** |
| `ctx_32k_T1_cold` | `32,739` | `0` | `20.79s` | **`1,644.7`** | `33.6 tok/s` | **`35.4 tok/s`** | `40.8%` |
| **`ctx_32k_T2_warm`** | `32,738` | **`32,720` (`99.95%`)** | **`1.06s`** | — | `39.8 tok/s` *(Plain)* | **`54.5 tok/s` (`+36.9%`, DSpark ON!)** | **`70.6%`** |
| `ctx_64k_T1_cold` | `65,445` | `0` | `45.92s` | **`1,457.6`** | `30.0 tok/s` | **`31.0 tok/s`** | `40.8%` |
| **`ctx_64k_T2_warm`** | `65,444` | **`65,424` (`99.97%`)** | **`1.24s`** | — | `35.9 tok/s` *(Plain)* | **`49.8 tok/s` (`+38.7%`, DSpark ON!)** | **`77.4%`** |

- Overall 27-request `/metrics` (`3` Vision + `24` text/coding/8-way/64K): `requests_completed = 27`, `requests_failed = 0`, `vision_images_encoded_total = 3`, `dspark_accept_rate = 51.38%` (`3.42 tok/rnd`, up from `44.84%` / `2.95 tok/rnd` in Step 6!), `prefix_reused_tokens_total = 119,376`, `prefix_ram_blocks_parked = 563`, `kv_host_blocks_total = 0`, `8-way concurrent wall = 17.05s` (`22.5 tok/s` aggregate, `4` virtual swaps).

### 7.3 100K Hard Floor & 150K Stretch Goal ("加鸡腿") with Vision Preserved + DSpark ON (`12g-tight`, RTX 4060 Ti 16 GB)

| Configuration (ALL with **Vision Preserved + DSpark ON + `chunk=1024`**) | Total Dynamic Context Pool | VRAM KV / HostMapped KV / DSpark KV | Resident Slots | `64K` Prefill / DSpark Decode | `100K` (`102,400`) Prefill / DSpark Decode | **`150K` (`153,600`) Prefill / DSpark Decode** | Peak VRAM | Host Blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default Hard Floor: AUTO-VRAM `k8v4`** *(zero manual flags!)* | **`111,520 tok`** (`108.9K`) | `1,415.8 / 0.0 / 231.4 MiB` | `2` | `1,489.8` / `55.18 tok/s`* | **`1,318.9`** / **`58.32 tok/s`*** *(+67% prefill vs SQ-10)* | — | `15,891 MiB` | **`0` (ZERO spill)** |
| **Stretch Mode A (Recommended 150K): AUTO-VRAM `k4v4`** *(`--kv-quant k4v4 --dspark`)* | **`155,296 tok`** (`151.7K`) | **`1,364.9 / 0.0 / 322.3 MiB`** | `2` | `1,493.6` / `53.81 tok/s`* | `1,316.3` / `58.69 tok/s`* | **`1,136.0`** / **`43.58 tok/s`*** (`28.62` Needle) | **`15,893 MiB`** | **`0` (ZERO spill!)** |
| **Stretch Mode B: 150K Full-`k8v4` Two-Tier** *(`--slots 1 --host-kv-mib 600 --max-total-ctx 154624`)* | **`154,624 tok`** (`151.0K`) | `1,607.7 / 355.3 / 320.9 MiB` | `1` | *(100% VRAM up to 126.6K!)* | *(100% VRAM up to 126.6K!)* | **`982.7`** / **`37.28 tok/s`*** | `16,070 MiB` | `1,690` *(only >126.6K spills)* |

> \* **Honest Note on `--ctx-only` vs Realistic Non-Repetitive DSpark Decode**: `--ctx-only` feeds a structured synthetic benchmark prompt (`acc = 85–100%`, `5.8–7.7 tok/rnd`), which represents the upper bound on repetitive/boilerplate code. Realistic non-repetitive coding/reasoning acceptance with DSpark ON is `41–50%` on cold turns (`31–38 tok/s` at 16K–64K, `60.4 tok/s` on short code) and `50–77%` on warm multi-turn sessions (`45.7–54.5 tok/s` at 16K–64K), plus `61.6%` (`28.62 tok/s`) on 150K Needle Q&A below!

- **150K Needle-in-a-Haystack + PrefixCache Bit-Exactness (`--kv-quant k4v4 --dspark --test-needle 153600`, Vision preserved, 100% VRAM, `0` Host blocks)**:
  - `152,803 tok` (needle `"ALPHA-7392-QUARTZ"` buried ~137K tokens before query): Cold Prefill **`1,143.8 tok/s`** (`133.60s`), **DSpark Decode `28.62 tok/s`** (`61.6%` accept, `3.65 tok/rnd` over 17 rounds), `HostBlks = 0`, VRAM `15,914 / 16,379 MiB`, **`Recall = EXACT PASS`**.
  - PrefixCache (`152,752 tok` checkpoint saved in `23.7 ms` → warm TTFT **`266.3 ms`, `501.7×`**): **`logit_diff = 0.0000000`, `gen_exact = YES (BIT-EXACT)`**.

### 7.4 Step 7 Adversarial Hardening & Multimodal/DSpark Edge-Case Verification (RTX 4060 Ti 16 GB)
- **Live Multimodal Edge-Case Verification (`12g-tight + k4v4` 150K AUTO-VRAM = `155,296 tok`, Vision + DSpark ON)**:
  - **Multi-Image (`2` images in 1 turn: `A = 13` + `B = 29`) + Multi-Turn Follow-Up (`A * B = 377`)**: `77.3 tok/s` cold, `76.6 tok/s` warm (`128` reused tokens, `48/75` DSpark accept).
  - **4K (`3840×2160` JPEG, Lanczos3 downscale → `1,009` tok), Extreme Wide (`2400×80` PNG), & Tiny (`12×12` solid green PNG)**: all 3 accurately understood (`"CODE: FOUR-K-99"`, `"WIDE-BANNER-77"`, `"solid green square"`).
  - **Sampled DSpark (`temperature=0.7, top_p=0.9, draft=true`) + Vision**: HTTP 200, `61.9 tok/s` (`34/59` accept), exact answer `"A = 13"`.
  - **Corrupt / Invalid Inputs**: truncated PNG, invalid base64, `data:audio/wav`, image in `system` role, remote `http(s)://`, bare local path, and `file://` URI over HTTP all cleanly refused with **HTTP 400**.
- **Six Bugs Found & Fixed in Audit**:
  1. **Scratch-budget image token mismatch (`src/engine/vision.{hpp,cpp}`, `src/server/http_server.{hpp,cpp}`, `tools/ink4060_cli.cpp`)**: `HttpServer` hardcoded `max_image_tokens=1024` while `VisionEncoder::encode_image` silently clamped to a smaller count at `--chunk 512` (leaving trailing uninjected `<|unused_200054|>` tokens) and skipped clamping below `64 MiB` (`--chunk 256`, `52.10 MiB`), falling back to transient VRAM allocation. Unified via `VisionEncoder::max_tokens_for_scratch()` + `ContinuousScheduler::max_image_tokens()` + explicit `enc.num_tokens == pimg.expected_tokens` check (verified live at `--chunk 256` with `1920×1080` PNG: `prompt_tokens = 363`, 1-to-1 match, 0 extra scratch VRAM, exact OCR of both top and bottom lines).
  2. **Literal `<|unused_200054|>` placeholder hijacking (`src/tokenizer/bpe_tokenizer.{hpp,cpp}`, `src/server/http_server.cpp`, `tools/ink4060_cli.cpp`)**: Flat scanning for `<|unused_200054|>` let user text containing literal `<|unused_200054|>` hijack the visual embedding span. Added structural `BpeTokenizer::tokenize_chat_messages()` recording exact `ChatImageSpan` directly per image part and encoding user/system/tool bodies with `parse_special=false` (keeping `parse_special=true` for assistant turns for multi-turn PrefixCache parity); verified live via both HTTP and CLI (`VRAM delta = +0 MiB`, `61.35 tok/s`).
  3. **`DSparkPrefixCache` misaligned checkpoint guard (`src/engine/dspark.{hpp,cpp}`, `src/server/http_server.cpp`)**: `finish_job()` and `ensure_vram_headroom()` could save a `(N-1)`-token `DSparkSeqState` under an `N`-token hash when `rem_budget == 1` ended on plain `decode_step` at a 16-token boundary. Enforced `expected_ctx_len` validation in both `save_prefix_checkpoint()` and `restore_prefix_checkpoint()` and at all scheduler checkpoint call sites.
  4. **Preemption / cursor-rewind visual embedding retention (`src/server/http_server.{hpp,cpp}`)**: Replaced single `images_encoded` flag with per-image `encoded_image_flags` so images initially skipped due to a PrefixCache hit are still lazily encoded if preemption or cursor fallback later rewinds `prefill_cursor` to `0`.
  5. **HTTP local file-read restriction (`src/engine/vision.{hpp,cpp}`, `src/server/http_server.cpp`)**: Added `allow_local_files=false` on HTTP `/v1/chat/completions` so `file://` and bare local paths return HTTP 400 over HTTP while CLI `--image` continues to accept local paths.
  6. **Case-insensitive RFC 2397 `data:` URI parsing (`src/engine/vision.cpp`)**: Fixed `DATA:image/PNG;BASE64,...` rejection (now HTTP 200) and added explicit `data:audio/...` rejection (HTTP 400).
- **Post-Fix Regression Suite**: All 7 C++/CUDA test executables (`core_cache`, `cuda_cache`, `kernels`, `tokenizer`, `e2e_mini`, `server_http`, `test_inspect` on both `12g-tight` and `sq15-nvfp4`) + full `scripts/test_server_adversarial_win.ps1` (`16/16` saturation, `0` OOM, `0` leaks, `66.8–73.5 tok/s` sampled DSpark) **100% PASS**.

---

## Step 8 — 3-Tier Prompt Cache (`GPU VRAM <-> Auto-25% Host RAM <-> 200 GiB SSD Offload`) & Cross-Restart Persistence

Measured on RTX 4060 Ti 16 GB (`sm_89`, Windows, Ryzen 5 5600G, `15.87 GiB` usable DDR4 RAM, `465.76 GiB` NTFS SSD with `~340 GiB` free, CUDA 13.2.51, MSVC 19.44):

### 8.1 Architecture & Open-Source Defaults
- **3-Tier Prompt Cache (`src/cache/ssd_cache.{hpp,cpp}`, `src/cache/prefix_cache.{hpp,cpp}`, `src/engine/dspark.{hpp,cpp}`)**:
  - **Tier-0 GPU VRAM**: AUTO-VRAM dynamic paged pool (`113,584 tok` in `k8v4`, `156,576 tok` in `k4v4` with Vision preserved + DSpark ON).
  - **Tier-1 Host RAM (Dynamic Auto-25% System RAM)**: `compute_auto_ram_cache_budget()` automatically allocates **`25%` of total physical system RAM** (`GlobalMemoryStatusEx().ullTotalPhys / 4` on Windows, `sysctl hw.memsize` on macOS, `_SC_PHYS_PAGES` on Linux) with an available-RAM safety guard — e.g., **`4,062.0 MiB` (`3.97 GiB`) on this 16 GB PC** (`15.87 GiB` usable), `~8 GiB` on 32 GB, `~16 GiB` on 64 GB — overridable via `--ram-cache-mib auto|<M>`.
  - **Tier-2 SSD Offload (`200 GiB` default)**: `--ssd-cache-dir` (defaults to `<app_dir>\kv_cache` in `ink4060_server.exe` and `.\kv_cache` in `ink4060_cli.exe` on Windows; opt-in on POSIX; `"off"`/`"none"` or `--ssd-cache-gb 0` disables) + `--ssd-cache-gb 200` (plus `--ssd-cache-mib` override) on both `ink4060_server.exe` and `ink4060_cli.exe`, with automatic drive free-space headroom clamping.
- **Self-Describing Pack Format & Crash Safety**:
  - Contiguous 4096-byte-aligned pack files (`blk_<id>.bin`, capped at `256 MiB`/pack, `setvbuf(_IONBF)`, `16 MiB` bounded pinned staging buffer + batched async CUDA DMA eliminating per-block WDDM `cudaStreamSynchronize` stalls), Target HybridCheckpoints (`ckpt_<hash>.bin`), and **DSpark Prefix Checkpoints (`dspk_<hash>.bin`)** committed atomically via `*.tmp` → flush → `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` with 4-way unrolled 64-bit checksums and EOF footers.
  - **Namespace Isolation**: 128-bit `SsdNamespaceKey` binds `.ik4060` model file fingerprint (header + embedded `config.json` + full tensor table + file size + head/mid/tail weight samples) + exact `KvLayout` (`k4v4` vs `k8v4`, visits, heads, `sliding_window`, `conv_state_bytes`).
  - **Graceful Shutdown & Metrics**: Windows `SetConsoleCtrlHandler` + `SIGINT`/`SIGTERM` flush `SsdCacheStore` cleanly; `/metrics` exposes `ink4060_prefix_ram_budget_bytes`, `ink4060_prefix_ssd_{blocks_offloaded,blocks_stored,checkpoints_stored,dspark_checkpoints_stored,used_bytes,budget_bytes}`, `ink4060_prefix_ram_to_ssd_offloads_total`, `ink4060_prefix_ssd_{hits,promotions,dspark_hits,evictions,bytes_written,bytes_read}_total`; `/health` exposes `ssd_cache_{enabled,used_mib,budget_mib}`.

### 8.2 Real 26.4B SSD Cold-Restart Bit-Exactness & Throughput (`ink4060_cli.exe --test-needle`, `12g-tight` + Vision + DSpark ON)
Simulates a full cold-VRAM / cold-RAM restart by freeing all VRAM blocks from the writer `PrefixCache`, opening a fresh `SsdCacheStore` + empty `PrefixCache` on `.\kv_cache`, promoting 100% of blocks + HybridCheckpoint + DSpark directly from SSD, and comparing exact FP32 next-token logits against cold GPU prefill:

| Context & Format (Vision + DSpark ON) | Cold GPU Prefill | SSD Write (Blks + Ckpt + DSpark) | Startup Index Hydration | SSD Promote + Ckpt (Async DMA) | DSpark SSD Read | **Total SSD-Reload TTFT** | **Speedup vs Cold** | **Bit-Exactness (`ssd_logit_diff`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`16K` (`16,303 tok`, `k8v4`)** | `9.34s` (`1,746.4 tok/s`) | `233.3 ms` (`1.33 GB/s`, `316.6 MiB`) | `1.7 ms` | `157.0 ms` (`1.77 GB/s`) | `17.3 ms` (`HIT`) | **`345.4 ms`** | **`27.0×`** | **`0.0000000` (BIT-EXACT)** |
| **`64K` (`65,193 tok`, `k8v4`)** | `44.29s` (`1,471.9 tok/s`) | `873.0 ms` (`1.16 GB/s`, `1,039.1 MiB`) | `5.6 ms` | **`392.1 ms`** (**`2.24 GB/s`**) | `60.0 ms` (`HIT`) | **`658.7 ms`** | **`67.2×`** | **`0.0000000` (BIT-EXACT)** |
| **`150K` (`152,803 tok`, `k4v4`)** | `136.34s` (`1,120.8 tok/s`) | `3,000.3 ms` (`0.56 GB/s`, `1,717.1 MiB`) | `14.0 ms` | **`735.0 ms`** (**`1.92 GB/s`**) | `137.1 ms` (`HIT`) | **`1,317.7 ms`** | **`103.5×`** | **`0.0000000` (BIT-EXACT)** |

- *Batched Async-DMA impact*: replacing per-block synchronous `copy_d2h`/`copy_h2d` with 16 MiB batched `copy_{d2h,h2d}_async` + single `sync()` dropped 64K SSD promote from `512.7 ms → 392.1 ms` (`1.77 → 2.24 GB/s`) and 150K SSD promote from `1,039.0 ms → 735.0 ms` (`1.43 → 1.92 GB/s`).
- **Cross-Process CLI Reuse (2 separate `ink4060_cli.exe` processes, `680 tok` system + prompt, DSpark ON)**: Run 1 cold prefill `493.8 ms` (`42.40 tok/s`, `43.7%` accept) → Run 2 fresh OS process hydrated `42 blks + 1 ckpt + 1 dspark` in `2.7 ms`, reused `672/680` tokens from SSD, prefill **`149.3 ms` (`3.3×`)**, **`42.52 tok/s` (`43.7%` accept)**, character-for-character identical output.

### 8.3 Live `ink4060_server.exe` End-to-End Proofs (`scripts/test_ssd_cache_e2e_win.ps1`, RTX 4060 Ti 16 GB)
All 4 real live-server E2E scenarios + full `test_server_adversarial_win.ps1` + all 6 existing C++/CUDA regression binaries **100% PASS**:

1. **Scenario 1 — RAM → SSD Offload under Tight RAM Budget (`--ram-cache-mib 128 --max-total-ctx 20000`, `16K`, DSpark ON)**:
   - Prompt A (`14,841 tok`): cold wall `9,844.1 ms` (`ALPHA-9182-COBALT`, `927` blocks written to SSD).
   - Prompt B (`15,100 tok`): evicts Prompt A through VRAM → `128 MiB` RAM → SSD (`ram_used = 128.0 MiB`, `ram_to_ssd_offloads = 334`, `ssd_blocks_offloaded = 333`, `ssd_used = 595.4 MiB`).
   - Prompt A re-requested: **`wall = 1,434.6 ms` (`6.9×` faster)**, `reused = 14,832 / 14,841`, `ssd_hits = 1`, `ssd_promotions = 333`, DSpark ON (`dspark_rounds` `13 → 43`), **`exact = True`**!
2. **Scenario 2 — Full `ink4060_server.exe` Stop + Restart (`64K` `k8v4` + `3.1K` System Prompt, ZERO manual flags: AUTO-VRAM `113,584 tok` + AUTO-25%-RAM `4,062 MiB` + default `.\kv_cache` `200 GiB`)**:
   - Run 1 (Cold): `3,163`-tok system prompt `2,969.7 ms`; `63,741`-tok codebase **`45,187 ms`** (`4,180` blocks, `3` HybridCheckpoints, `3` DSpark checkpoints, `1,224.8 MiB` on `.\kv_cache`).
   - **Process killed completely (`PID 12116`) → fresh `ink4060_server.exe` started**: `[SSD-CACHE] Ready in 13.3 ms | Restored across restart: 4180 prefix blocks (6 packs), 3 HybridCheckpoints, 3 DSpark checkpoints`.
   - Run 2 (Post-Restart, cold OS page cache after reloading `13.71 GiB` model from SSD):
     - `3,161`-tok system prompt (new question): **`1,491.1 ms`**, `reused = 3,152`, `ssd_hits = 1`, **`ssd_dspark_hits = 1`**, **DSpark ON (`14` rounds, `47.1%` accept)**.
     - `63,741`-tok codebase (`48` gen tok): **`4,868.5 ms` total wall (`9.3×` faster than `45.19s` cold, incl. 64K BPE tokenization + ~1.5s decode + cold NAND read of `1,196 MiB`!)**, `reused = 63,728 / 63,741`, `ssd_promotions = 4,180`, **`ssd_dspark_hits = 2`**, **DSpark ON (`34` total rounds, `40.4%` accept)**, **`exact = True` (`OMEGA-6400-TITAN`)**!
3. **Scenario 3 — `kv_quant` Mismatch Isolation + Full `ink4060_server.exe` Stop + Restart at `150K` (`k4v4` AUTO-VRAM `156,576 tok`, DSpark ON)**:
   - Starting `--kv-quant k4v4` on the same `.\kv_cache` generated distinct NS `326b51953d21c0b0842435661b511cfa` (vs `k8v4` `5a627b5ae3599f430df3c00aab472f36`), restored **`0` incompatible `k8v4` blocks**, while counting `k8v4`'s `1,887.8 MiB` in global `200 GiB` usage.
   - Run 1 (`155,433` prompt tok, `102` gen tok): cold wall **`143,650.5 ms`** (`9,714` blocks, `1` HybridCheckpoint, `1` DSpark checkpoint, `1.75 GiB` added).
   - **Process killed completely (`PID 4144`) → fresh `ink4060_server.exe --kv-quant k4v4` started**: `[SSD-CACHE] Ready in 20.8 ms | Restored across restart: 9714 prefix blocks (6 packs), 1 HybridCheckpoints, 1 DSpark checkpoints`.
   - Run 2 (Post-Restart, cold NAND read of `1.75 GiB` + 155K BPE + 102 decode tok): **`9,179.2 ms` total wall (`15.6×` faster than `143.65s` cold!)**, **`reused = 155,424 / 155,433 (99.994%)`**, `ssd_promotions = 9,714`, **`ssd_dspark_hits = 1`**, **DSpark ON (`29` rounds, `53.6%` accept)**, **`exact = True` (`HYPER-150K-SAPPHIRE`)**!
4. **Scenario 4 — Model Mismatch Isolation (`sq15-nvfp4` vs `12g-tight`) + Disk Budget LRU Enforcement (`--ssd-cache-mib 400`)**:
   - `ink4060-sq15-nvfp4.ik4060` on `.\kv_cache` received distinct NS `d04d674a34c81f20bf77c36b934f3c82` and restored **`0` blocks** from `12g-tight`.
   - With `--ssd-cache-mib 400` and 3 distinct `16K` prompts (~900+ MiB cumulative): `ssd_evictions = 19`, **`ssd_used_mib = 388.3 MiB` == `actual_disk_mib = 388.3 MiB <= 400.0 MiB`** (0.0 MiB accounting drift), and re-running evicted Prompt 1 cleanly missed and re-prefilled with exact recall (`LRU1-1111`).
5. **Adversarial & Existing Regression Verification**:
   - All 6 existing Windows C++/CUDA test binaries (`core_cache`, `cuda_cache`, `server_http`, `tokenizer`, `e2e_mini`, `test_inspect`) + macOS ASan/UBSan `test_core_cache`: **100% PASS**.
   - `scripts/test_server_adversarial_win.ps1` with default SSD cache + AUTO-25%-RAM active: **100% PASS** (`16/16` simultaneous saturation, `0` OOM, `5/5` SSE TCP RST disconnects survived with `0` leaked slots/requests, `64–84 tok/s` sampled DSpark).
6. **Hardening & Fault-Injection E2E Verification (RTX 4060 Ti 16 GB Windows)**:
   - **Startup Budget Reduction (`>2×` over cap)**: seeded `977.1 MiB` on disk, started with `--ssd-cache-mib 400` → evicted down to `208.9 MiB` (`actual_disk = 208.9 MiB <= 400.0 MiB`, `evictions = 3`).
   - **Target KV Priority over Own DSpark Checkpoint**: under `--ssd-cache-mib 290` with a `15,622`-tok prompt (`198.3 MiB` Target pack + `68.7 MiB` HybridCheckpoint + `40.4 MiB` DSpark), Target pack + HybridCheckpoint stayed intact (`267.0 MiB`, `evictions = 0`) and hit SSD post-restart (`ssd_hits = 1`, `ssd_prom = 976`, `exact = True`).
   - **On-Disk Corruption Fault Injection**: injected leftover `.tmp`, truncated `blk_*.bin`, and 1-byte bit-flips in `blk_*.bin`, `ckpt_*.bin`, and `dspk_*.bin` → `.tmp`/truncated cleaned on startup; corrupt `dspk_*.bin` dropped while Target KV still hit SSD (`ssd_hits = 1`, `ssd_dspark_hits = 0`, `exact = True`); corrupt `blk_*.bin` / `ckpt_*.bin` detected via checksum, pruned, and cleanly fell back to cold prefill (`exact = True`).
   - **Zero-RAM Direct Offload + Unicode Windows Path (`.\kv_cache_中文测试`, `--ram-cache-mib 0`)**: `ram_used = 0`, direct `VRAM -> SSD` offload (`offloaded = 350`), post-restart `ssd_hits = 1`, `ssd_dspark_hits = 1`, `exact = True`.
   - **Real Win32 `SetConsoleCtrlHandler` (`CTRL_BREAK_EVENT`) Graceful Shutdown**: stopped accepting, woke scheduler cleanly, logged `[SHUTDOWN] SSD cache flushed: 8 blocks, 1 ckpts, 1 dspark ckpts (21.7 MiB used)`, exited with code `0`.



---

## Step 9 — v1.0 Personal Self-Deploy Release (OpenAI + Anthropic Protocols, Zero-Config Single-File `.ik4060`, Dual `sm_89;sm_120a` + Native Blackwell NVFP4 MMA, Built-In Dark Web UI, 500 MB Prefix-Dedup Logging, Portable Windows Release ZIP)

Measured on RTX 4060 Ti 16 GB (`sm_89`, Windows, CUDA 13.2.51, MSVC 19.44):

### 9.1 Self-Contained Single-File `.ik4060` & Zero-Config Golden Defaults
- **Regenerated `weights/ink4060-12g-tight.ik4060`** (`13.735 GiB`, `1,170` tensors): embeds `config.json` (`2,722 B`) + `tokenizer.json` (`26,178,678 B`) directly in the header (`tokenizer_json_offset` / `tokenizer_json_bytes`, backward-compatible with v1 `.ik4060` via `--tokenizer` fallback), with Vision preserved (`422` lazy tensors, `0 MiB` permanent VRAM) and DSpark Block-8 drafter (`54` tensors, `322.68 MiB`).
- **Zero-Config Launch (`ink4060_server.exe --model weights/ink4060-12g-tight.ik4060 --no-open`)**:
  - Auto-loads embedded tokenizer (`200,058` vocab, `eos=200006`) without `--tokenizer`.
  - Golden defaults active automatically: **`k4v4` AUTO-VRAM (`156,576` tokens dynamic context pool, `0` fixed `--parallel` cap)** + **AUTO-25% System RAM cache (`4,062 MiB` / `3.97 GiB`)** + **`200 GiB` SSD cache (`<app_dir>\kv_cache`)** + **`chunk=1024`** + **DSpark Block-8 ON** + **Vision ON (`0 MiB` permanent VRAM)** + **500 MB personal request logger (`<app_dir>\logs\`)** + browser auto-open to `http://127.0.0.1:18088/` (`--no-open` / `INK4060_NO_OPEN=1` for scripts).

### 9.2 Dual-GPU Build (`89;120a`) & Native Blackwell `sm_120a` NVFP4 Hardware MMA Verification
- **`CMakeLists.txt`**: `CMAKE_CUDA_ARCHITECTURES="89;120a"` compiles fatbins for both RTX 4060 Ti 16G (`sm_89`) and RTX 5060 Ti 16G (`sm_120a`).
- **Native Blackwell NVFP4 Branch (`kernels/ink4060_phase4_kernels.cu`)**:
  - Added `moe_nvfp4_w13_swiglu_prefill_sm120_kernel` and `moe_nvfp4_w2_prefill_sm120_kernel` using `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` + on-the-fly `cvt.rn.satfinite.e2m1x2.f32` / `cvt.rn.satfinite.e4m3x2.f32` activation quantization, runtime-dispatched for `CC >= 12.0` with `INK4060_DISABLE_SM120_FP4=1` fallback.
  - **`nvcc -O3 -arch=sm_120a -ptx` + `ptxas -O3 -arch=sm_120a -v` Verification** (note: minimal CUDA 13.2 install on host lacks `cuobjdump.exe`, so verified via PTX instruction count + `ptxas` assembly into `2,333,040 B` `sm_120a` cubin + binary symbol check):
    - PTX emissions: **`16×` `mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` MMA**, **`32×` `e2m1x2` CVT**, **`4×` `e4m3x2` CVT**.
    - `moe_nvfp4_w13_swiglu_prefill_sm120_kernel`: **`96` regs, `0 B` stack/spills, `8,448 B` smem**.
    - `moe_nvfp4_w2_prefill_sm120_kernel`: **`96` regs, `8 B` stack/spills, `8,192 B` smem**.
  - **Zero Regression on RTX 4060 Ti (`sm_89`)**: all **7 existing regression binaries** (`ink4060_test_core_cache`, `ink4060_test_cuda_cache`, `ink4060_test_inspect`, `ink4060_test_tokenizer`, `ink4060_test_server_http`, `ink4060_test_kernels`, `ink4060_test_e2e_mini`) **100% PASS** (NVFP4 decode `100.8 us / 237.0 GB/s`, `err=0.0000`).

### 9.3 Real Live-Server v1.0 E2E Suite (`scripts/test_v1_e2e_win.ps1`, RTX 4060 Ti 16 GB)
All 7 stages **100% PASS**:

| Stage | Verified Capability | Real Measured Result (RTX 4060 Ti 16 GB) |
|---|---|---|
| **1. Zero-Config Launch** | Single-file `.ik4060` + default golden profile | `156,576 tok` `k4v4` AUTO-VRAM (`15,812 / 16,379 MiB`), `4,062 MiB` RAM (25%), `200 GiB` SSD, DSpark ON, Vision READY (`0 MiB` perm) |
| **2a. OpenAI Thinking** | `<\|content_thinking\|>` / `<\|content_text\|>` split (non-stream + stream) + `stream_options.include_usage` | `reasoning_len=116`, `content="391"` (`17*23`), `0` leaked tags; SSE emitted `reasoning_content` + `content` + final `choices:[]` usage chunk w/ `cached_tokens` |
| **2b. OpenAI Tools** | `tools` / `tool_choice` / `tool_calls` / `role:"tool"` multi-turn + stream | Turn 1: `finish_reason="tool_calls"`, `get_weather({"city":"Tokyo"})`; Turn 2: `cached_tokens=128/199`, `"Tokyo is currently sunny with a temperature of 22°C."`; stream `delta.tool_calls` PASS |
| **2c. OpenAI Sampling** | `top_k=40`, `min_p=0.05`, `repetition_penalty=1.15`, `presence_penalty=0.2`, `frequency_penalty=0.2`, `seed=12345` | `60 tok`, `"Python, Java, C++, JavaScript, Rust"`, 100% deterministic across repeated runs (special control tokens excluded from penalties) |
| **2d. HTTP Keep-Alive** | HTTP/1.1 `Connection: keep-alive` socket reuse | 2 consecutive requests (`/health` + `/v1/models`) on 1 TCP socket, both `200 OK` |
| **2e. GPU Cancel + Prefix Retain** | Immediate abort on client TCP close mid-prefill while keeping prefix | Aborted mid-prefill (`8,893 tok` prompt) in **`328 ms`**, next request reused **`1,024 / 8,893`** preserved cached tokens |
| **3a. Anthropic Core + Thinking** | `POST /v1/messages/count_tokens` + `POST /v1/messages` (non-stream + SSE) + `system` array + `cache_control` | `count_tokens=48` == `in(16)+cc(32)+cr(0)`; `thinking` + `text` blocks; Turn 2 SSE emitted full `message_start` → `thinking_delta` → `text_delta` → `message_delta` → `message_stop` w/ `cache_read_input_tokens > 0` |
| **3b. Anthropic Tools & Vision** | `tools` / `tool_use` / `tool_result` + base64 PNG `image` | Turn 1: `read_file({"path":"src/main.cpp"})`; Turn 2: returned `int main() { return 42; }`; base64 80×80 red PNG → `"Red"` (`0-VRAM` VisionEncoder) |
| **3c. Anthropic `/compact` & Compaction** | Oversized prompt HTTP 400 + `context_management` ignore + `compaction` block drop | Oversized → HTTP 400 `"prompt is too long: 240014 tokens > 156560 maximum"`; compaction dropped 3K prior tokens (`input_tokens=54`), answered `"COMPACT-7777"` |
| **4. Built-In Web UI & Hot Config** | `GET /`, `GET /api/status`, `POST /api/config` persist + hot-rebind + API key + loopback guard | Hot-rebound `127.0.0.1:18088 → 0.0.0.0:18089` in **`6 ms`** (0 model reload!), persisted `ink4060.config.json`; `/v1/*` returned `401` without key, `200` with Bearer & `x-api-key`; LAN IP (`<LAN_IP>`) returned `/health=200`, `/=403`, `/api/config=403` |
| **5. Personal Prefix-Dedup Logging** | `<app_dir>\logs\` (`requests.jsonl`, `blobs\`, `images\`) + redaction | `15` reqs, `47` blobs, `1` raw PNG (`284 B`, bit-exact served at `/api/logs/images/...`), multi-turn `prefix_ref` dedup (`prefix_len=2, delta=2`, reconstructed `4` msgs), `0` API key leaks |
| **6. Strict Log Cap Pruning** | `--log-max-mb 1` with `6×` ~260 KB noisy PNG requests (`~1.5 MB` raw) | Strictly pruned to **`907.8 KiB` (`<= 1,024 KiB`)**, `3/6` surviving entries & images, newest entry reconstructed intact |

### 9.4 Portable Windows Release ZIP & Beginner Launcher (`scripts/package_release_win.ps1`, `start.bat`)
- **Static Portable Build (`-DINK4060_STATIC_RUNTIME=ON`: `/MT` + `CUDA::cudart_static` + `89;120a`)**:
  - `dumpbin /dependents ink4060.exe`: **ONLY 4 OS DLLs** (`WS2_32.dll`, `ole32.dll`, `SHELL32.dll`, `KERNEL32.dll`) — **ZERO `cudart64_*.dll`, ZERO `vcruntime140.dll`, ZERO `msvcp140.dll`**!
  - Release ZIP `dist/ink4060-v1.0.0-win-x64.zip` (**`5.67 MiB`**) contains ONLY `ink4060.exe` (`21.8 MB`), `start.bat` (`5.4 KB`, CRLF UTF-8), and `SHA256SUMS.txt`.
- **`start.bat` Real Download / Cross-Mirror Fallback / `.part` Resume / SHA-256 E2E**:
  - Tested against local mock HTTP server: measured `HuggingFace=0.033s` vs `hf-mirror.com=0.163s` → selected HuggingFace → simulated `503` mid-download → automatically switched to `hf-mirror.com` resuming pre-seeded `16 KiB` `.part` with `curl.exe -C -` → verified `certutil -hashfile ... SHA256` (`17bdd438...`) → renamed to `.ik4060` → launched `ink4060.exe`.
- **Portable Zero-CUDA-Toolkit Runtime Smoke Test**:
  - Extracted ZIP to clean temp directory with `CUDA` stripped from `PATH` + `INK4060_DISABLE_SM120_FP4=1` + hardlinked single-file `ink4060-12g-tight.ik4060`: auto-discovered model + embedded tokenizer, reached `READY` (`max_ctx=156,000`), and served live HTTP `/v1/chat/completions`.

### 9.5 Step 9 Adversarial Audit & Hardening Fixes (Verified on RTX 4060 Ti 16 GB)
- **Blackwell `sm_120a` NVFP4 MMA Spec & Weight-Scale Verification**:
  - Cross-checked `moe_nvfp4_*_prefill_sm120_kernel` (`a0..a3`, `b0..b1`, `sfa`, `sfb`, `bidA=tidA=bidB=tidB=0`, `e2m1x2` nibble order) line-by-line against NVIDIA CUTLASS `include/cute/atom/mma_traits_sm120.hpp` & `include/cute/arch/mma_sm120.hpp` (`SM120_16x8x64_TN_VS<float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 16>`): **100% exact register/lane match**.
  - Scanned all **`764,411,904`** NVFP4 scale bytes across all `24` NVFP4 tensors in `weights/ink4060-12g-tight.ik4060`: **`0` negative (`>=0x80`), `0` NaN (`0x7F`), `max=0x7E` (`448.0`)** — 100% safe for hardware `.ue4m3` MMA.
- **Eight Bugs Found & Fixed**:
  1. **Anthropic mixed `image` + `tool_result` image crash (`src/server/http_server.cpp`)**: pushing images into a single `decoded_imgs` vector before reordering `tool_result` messages ahead of `main_msg` caused `HTTP 500 VisionEncoder token count mismatch (4 vs expected 36)` when an `80×80` user image preceded a `240×240` `tool_result` image. Separated `tool_result_decoded_imgs` and `main_decoded_imgs` so image order matches emitted `msgs`/`img_spans` 1-to-1 → verified live **`HTTP 200` (`"The two solid colors are blue and red."`)**.
  2. **Anthropic `stop_sequences` metadata (`src/server/http_server.{hpp,cpp}`)**: previously returned `"stop_reason":"end_turn","stop_sequence":null` on stop-sequence hit. Now tracks `RequestTimings::matched_stop_sequence` and emits `"stop_reason":"stop_sequence","stop_sequence":"<matched>"` (streaming + non-streaming) → verified live (`stop_reason=stop_sequence, stop_sequence="4"`).
  3. **Data race on `sync->disconnected` (`src/server/http_server.cpp`)**: converted plain `bool disconnected` to `std::atomic<bool>` in both OpenAI and Anthropic sync states (accessed concurrently by client disconnect poller and scheduler worker thread).
  4. **Streaming SSE error emission, broken keep-alive socket teardown & chunked POST pipelining (`src/server/http_server.cpp`)**: handlers now return `bool` connection health to close broken/disconnected keep-alive sockets immediately; mid-stream scheduler errors emit proper OpenAI error chunk / Anthropic `event: error`; `read_http_request_keepalive` now consumes exact chunked request byte count instead of clearing `rx_buf`.
  5. **`ModelOutputParser` unframed `<` text deletion (`src/server/http_server.cpp`)**: tightened `SEEK_HEADER` tag check from `buf_[0] == '<'` to `buf_ == "<" || buf_.rfind("<|", 0) == 0` so unframed text starting with `<div...>` is never dropped on flush.
  6. **`RequestLogStore` JSONL restart parser, concurrent image GC race & O(N²) rewrite (`src/server/request_log.{hpp,cpp}`)**: replaced fragile substring `extract_json_*` scanners with a strict top-level JSON cursor (handles `\uXXXX` and ignores key-like substrings inside `error`/`preview`); added `pinned_images_` grace map preventing concurrent `enforce_cap_locked()` from deleting in-flight request images before `log_request()`; added pre-eviction orphan sweep and single post-loop JSONL rewrite → verified live across restart with JSON-key poison (`entries=21->21, dedup_reconstructed=2, poison_status=200, poison_prefix_ref=""`).
  7. **Web UI polish (`src/server/web_ui.hpp`)**: renders historical `reasoning_content` in expanded multi-turn logs and adds `execCommand('copy')` fallback + `"Copied!"` feedback.
  8. **Launcher & Portable Packaging (`scripts/package_release_win.ps1`, `start.bat`, `tools/ink4060_server.cpp`)**: included `ink4060-12g-tight.ik4060` SHA-256 (`702296d2...`) in Release ZIP `SHA256SUMS.txt` so `start.bat` auto-verifies real downloads out of the box; hardened `start.bat` mirror timing parser for locale `,` and variable fractional digits + `certutil` space-stripping; replaced UTF-8 em-dash in `--help` with ASCII `-` and added sibling `tokenizer.json` fallback for older `.ik4060` files.
- **Post-Fix Verification**: All **7 existing C++/CUDA regression binaries** (`tests/` untouched) + expanded **7-stage `scripts/test_v1_e2e_win.ps1`** (incl. 2 consecutive chunked SSE streams on 1 keep-alive socket, Anthropic streaming `tool_use` + `input_json_delta`, mixed user+`tool_result` images, `stop_sequences`, and log restart rehydration with JSON-key poison) + rebuilt Portable Release ZIP (`5.68 MiB`, 3 files, 4 OS DLLs) + `start.bat` mock mirror-fallback/resume/SHA-256 + zero-CUDA-PATH live smoke test: **100% PASS**.

## Step 10 — 300K Context (`k4v4-g3` + DSpark KV Window + Q6 Drafter) & Fused 4-Way Verify (`perf/integ` 2ca53d6)

Measured on RTX 4060 Ti 16 GB (`sm_89`, Windows, CUDA 13.2, MSVC 14.44), 2026-12-01/02. Build `<install dir>\build-integ`
(clean, `CMAKE_CUDA_ARCHITECTURES=89;120a`) from `perf/integ` 2ca53d6 = merge of `perf/s3-verify` (m16 tensor-core
verify kernels, batched drafter layers, fused per-stream ShortConv / rel table / local attention, m16 MoE table
decode, up to 9adfcb0), `perf/s4-server` (fused rounds during prefill, scheduler profile, shape-keyed multi graphs)
and `perf/s5-context` (3-bit Hadamard-rotated global KV with q/output rotation, `--dspark-kv-window`, Q6 drafter
quantizer, KLD tools). Exe SHA-256: server `93DC23E8...8155C`, cli `6C8209BB...5361C`.

**Final served configuration:** `--model weights\ink4060-12g-tight-dq6.ik4060 --kv-quant k4v4-g3 --chunk 512
--dspark-kv-window 8192`, environment `INK4060_MULTI_FUSE=0` (deterministic per-stream launches; see 10.3).
**Baseline today:** live `build-release` exe (pre-S3/S4/S5), `--model weights\ink4060-12g-tight.ik4060` (k4v4,
chunk 1024, Q8 drafter, full DSpark layer-1 KV).

### 10.1 Quality gate (definition from main, relative to the served baseline)
Gate: on >= 10K tokens of `tests/data/realistic_mixed_corpus.txt` vs the `sq15-lossless` reference dump:
KLD <= 0.0365, Top-1 >= 94.9%, Top-5 >= 99.8% (the first absolute gate KLD <= 0.030 / Top-1 >= 96.0% was replaced
after the served baseline itself measured 95.80% Top-1 on this corpus); long-context KLD at about 205K tokens
<= baseline 0.0088 + 0.0084; needle EXACT at >= 290K; drafted paths match plain decode within the documented
tie-flip behaviour (no token-for-token requirement).

| Check | Baseline (k4v4, served) | New (final config) | Gate |
|---|---:|---:|---|
| 10K corpus KLD / Top-1 / Top-5 | 0.0281 / 95.80% / 99.95% | **0.0336 / 95.80% / 99.92%** (p99 0.472, PPL 2.0912) | pass |
| 205K long context (205,315-token prefix, 512 scored) KLD / Top-1 / Top-5 | 0.0088 / 98.63% / 100.0% | **0.0112 / 98.63% / 99.80%** | pass (<= 0.0172) |
| Needle 293,483 tokens (DSpark on) | n/a (pool 201K) | **EXACT PASS**, cold prefill 807.7 tok/s, decode 16.0 tok/s, warm reuse logit_diff 0 (bit-exact) | pass |
| Multi-row (verify-path) forward vs plain decode, `--kld-chunk-rows R`, 4096 tokens, KLD / Top-1 | R=4: 0.0111 / 98.93%; R=12: 0.0203 / 98.24% (S3, k4v4) | R=4: **0.0150 / 98.34%**; R=12: **0.0107 / 99.41%**; R=16: **0.0248 / 99.22%** | within tie-flip range |

### 10.2 Context pool
| | Baseline | New |
|---|---:|---:|
| `/api/status` max_context_tokens | 199,072 - 201,536 | **327,616** (server), 326,976 (CLI) |
| Free VRAM after weights | 2,675 MiB | 2,741 MiB (Q6 drafter 260 MiB vs 323 MiB) |
| DSpark layer-1 KV | 221 MiB (full context) | 48.1 MiB (window 8192) |
| Global KV per token | 9.0 KiB (k4v4) | 6.5 KiB (k3v3 global, k4v4 local) |

### 10.3 Speed
CLI `--test-dspark --round-profile`, final config, 3 repeats each (all repeats within 0.1 tok/s; token-stream
hashes of every 2/3/4-way stream identical in all 6 runs and between the two modes):

| Path | Baseline bd26a10 (k4v4) | New, `MULTI_FUSE=0` | New, fused default |
|---|---:|---:|---:|
| 4-way mixed tok/s (ms/round) | 94.84 (111.4) | **140.4** (78.9) | 162.0 (68.3) |
| 4-way code tok/s (ms/round) | 105.63 (105.1) | **144.4** (74.2) | 166.5 (64.3) |
| 4-way emitted tokens mixed / code | 951 / 933 | 886 / 857 | 886 / 857 |

The fused default (`INK4060_MULTI_FUSE` bit mask = 31) has a rare run-to-run nondeterminism under investigation
(S3); `MULTI_FUSE=0` is the deploy setting.

Server `bench_realistic.py` on a test port (final config, `MULTI_FUSE=0`, greedy, 512 tokens unless noted):

| Bench | Baseline (live build, same script) | New `MULTI_FUSE=0` | New fused |
|---|---:|---:|---:|
| 4-way short, all-4-ways decode tok/s (>= 3 min run) | 66-69 (C3) | **92.4 / 92.8** (194 s / 196 s, SSD on) | 114.2 (166 s) |
| 4-way short 256 tok, same 20 prompts | 73.7 | **105.3** (new build + old flags: 106.5) | |
| 4-way server round (fused4 iter) / tok per round per stream | ~135 ms / 2.22 | 94.5 ms / 2.19 | |
| 4-way `--long` (4-8K prompts) all-4-ways | | 74.9 (round 156 ms, 2.92 tok/rnd/stream) | |
| 1-way, same 20 short prompts, per-request median | 50.9 | **51.2** (new build + old flags 53.9) | |
| 4 streams, contexts 60.9K+52.5K+54.7K+55.8K = 223.9K (cache hit), total decode | | **46.8 tok/s** (12.0-13.4 per stream), 0 failed, 0 evicted | |
| 1 stream, 288,345-token prompt | | decode **19.6 tok/s**, prefill 794 tok/s | |

Note: C3's earlier "1-way 67.9 tok/s" was a single prompt (`code-py-intervals`); on that prompt the new build gives
67.3 (old build 60.6). There is no single-stream regression (bisect: old flags, Q8 drafter, `INK4060_SCHED_LEGACY=1`
all within 50.8-53.9 tok/s on the 20 prompts).

### 10.4 Output text (greedy) vs the baseline
| Comparison (20 short prompts, 256 tokens) | Identical | Note |
|---|---:|---|
| 1-way, old exe vs new exe, both old flags (kernel change only) | 19/20 | 1 diff at ~token 33 |
| 1-way, new exe final config vs old flags | 0/20 | KV format change (judged by 10.1), first diff token 0-129 |
| 1-way, final config Q6 vs Q8 drafter | 10/20 | late diffs (token 66-247): verify row counts change numerics |
| 1-way, final config repeated | 20/20 | deterministic |
| 4-way server, same requests twice: old exe / new exe `MULTI_FUSE=0` | 1/17 / 5/20 | server 4-way output depends on batch composition in the old build too |
| 1-way vs 4-way, old exe | 0/20 | same cause |
Logit margins at the divergence points were not measured (the server API has no logprobs).

### 10.5 Stability and tests
- Soak, 4-way full load, final config + `MULTI_FUSE=0` + SSD cache on (exact deploy exe): 2 x ~16 min (946 s + 968 s),
  184/184 requests ok, server failed_requests 0, no OOM / illegal memory access; nvidia-smi peak 16,041 / 15,895 MiB.
- Restart-restore (exact exe, final config, `MULTI_FUSE=0`, own SSD dir): 10,866-token prompt; cold run wrote 679
  prefix blocks + 1 hybrid + 1 DSpark checkpoint; after a full process restart: restored 679 blocks / 1 / 1,
  cached_tokens 10,864, ssd_hits 1, ssd_dspark_hits 1, DSpark rounds 55, output text identical to the cold run.
- `scripts/test_v1_e2e_win.ps1` (exact exe, env `MULTI_FUSE=0`, script's own flags): phases 1-3 PASS, phase 4 stops at
  the stale LAN-403 assertion (LAN access is allowed since 1990e89; UI=200, cfg=200). A temporary copy with only that
  assertion turned into a report line: `[7/7] ALL v1.0 E2E CHECKS PASSED`. `scripts/test_server_adversarial_win.ps1`:
  ALL ADVERSARIAL SERVER TESTS PASSED (16-way saturation 16/16, 0 OOM).
- Test suites (build-integ): test_kernels_sm89 ALL PASS (incl. small-M bit identity and 4-way fusion bit identity),
  test_cuda_cache, test_tokenizer, test_server_http, test_protocols PASS; test_e2e_mini GATE 4a and test_core_cache
  `legacy.max_active_requests` fail with the same values as the base commit (pre-existing); the S5 unit test
  `test_k4v4_g3_layout_and_windowed_dspark_ckpt` runs after that check, so its CPU run on a second host (S5) is the accepted evidence.
- The live old build stalled 3 of 20 streams in one 4-way run during this work (client timeout, server counted them
  as completed); the new build had 0 failed or stalled requests in all runs.

### 10.6 Live server after the deploy (2026-12-02 04:31Z, port 18080)
Deployed with `deploy.ps1` (one-shot SYSTEM task, backup `<install dir>\backup-deploy-20261202T042958Z\`): the
build-integ exes above, `run-18080.cmd` with `INK4060_MULTI_FUSE=0` and the final flags. Read-back: status ok,
max_context_tokens **327,616**, kv_quant k4v4-g3, prefill_chunk 512; log `[ENV] INK4060_MULTI_FUSE=0`,
`DSpark KV=48.1 MiB`, `Drafter=260.2` MiB. Post-deploy check (`postcheck.sh`, RC8 criteria): OK.

| Live bench (`bench_realistic.py`, greedy) | Before (old live build) | After deploy |
|---|---:|---:|
| 4-way short, 512 tok, 195 s: all-4-ways decode tok/s (dashboard median) | 66-69 (C3); 73.7 on the 256-tok text set | **93.9** (95.9), 32/32 ok |
| 4-way `--long` (4-8K prompts): all-4-ways tok/s | | **75.4** (dashboard 73.8), 8/8 ok |
| 1-way, 20 short prompts, per-request median (server timings) | 50.9 (50.6) | **50.2** (51.0), 20/20 ok |
| server failed_requests during the benches | | 0 |
Target status: context >= 300K met (327,616); quality gate met; 4-way >= 150 tok/s NOT met live (93.9 at
`MULTI_FUSE=0`; the fused default reaches 162-167 tok/s only in the fixed-batch CLI test and 114 tok/s on the server).

## Step 11 (T2) — pi-adapted LoRA merged into the served dq6 weights

Measured on the same host and exes as Step 10 (server `93DC23E8...8155C`, cli `6C8209BB...5361C`), 2026-12-02.
Adapter: HF `harness-hub/Inkling-2-Mini-pi-adapted` @ `4e7750385d9c` (PEFT LoRA, r=32, alpha=64, attention q/k/v/o
of all 24 language-model layers only; no expert, router, embedding or unembed weights).

**Method.**
1. Merge in the bf16 source: W' = bf16_rne(W + 2*B@A) (scale alpha/r = 2) for 96 tensors, 24 layers x
   `attn.wq_du` / `wk_dv` / `wv_dv` / `wo_ud`. The sum is in float64 and rounds once to bf16 (round to nearest even).
   Two independent implementations (numpy, C#) gave bit-identical output. The new source directory
   `<install dir>\weights\pi-merged-src` is `unbound-src` with only these 96 byte ranges replaced.
2. Re-quantize with the same converter that made the dq6 file (`build-s5-context\ink4060_quantize.exe`, SHA-256
   `A0A60FE4...6A55`, `--profile 12g-tight --drafter-q6`). The 96 tensors stay Q6_G32.
3. Result `ink4060-12g-tight-dq6-pi.ik4060`: 14,682,033,040 B (same size as dq6), SHA-256 `601C1198...670B`.
   Against `ink4060-12g-tight-dq6.ik4060`: only the 96 merged payloads and their table fields sqnr_db / cosine_sim
   differ. The other 1074 payloads, the header, the config and the tokenizer are byte-identical. A numpy emulation of
   `quantize_rows_q6_g32` on the merged bf16 gives the same Q6 bytes (8 of 8 sampled tensors).
4. Reference: `ink4060-sq15-lossless-pi.ik4060` (same source, `--profile sq15-lossless`) and its 10K-token logits
   dump `<install dir>\swarm-eval\t2\ref_sq15lpi_mixed10k.bin` (KV k8v4, no DSpark; avg NLL 0.71551, PPL 2.0452).

Note: the base is the local `unbound-src` copy of `nokeepai/Inkling-2-Mini-Unbound` (revision not recorded). The
adapter was trained on `thinkingmachines/Inkling-2-Mini`. In 6 sampled attention tensors the two bases differ by more
than the adapter delta, so the trained adapter behaviour can be different on this base.

Note (T2 owner): the metric in `vercheck2.out` is ||X - Y||_F / ||W_official||_F per tensor. The local source differs from the
official weights in `wq_du`/`wk_dv` of layer 0 and 11 and in `wo_ud` of layer 2. The Unbound v1.0 edit changes only `wo_ud` of
layers 4..23 (its MANIFEST), so the local source is NOT v1.0; it is a later (fine-tuned) Unbound version, close to but not equal to HEAD 6966abf.

### 11.1 Quality gate (relative, 10K tokens of `tests/data/realistic_mixed_corpus.txt`, KV k4v4-g3, DSpark on, `INK4060_MULTI_FUSE=0`)
Limits: T1 served result (Step 10.1: KLD 0.0336, Top-1 95.80%) + 0.0084 KLD / - 0.9 pp Top-1; Top-5 as Step 10.1.

| Check | KLD (p99) | Top-1 | Top-5 | Limit |
|---|---:|---:|---:|---|
| A2: dq6-pi vs pi reference (sq15-lossless-pi) | **0.032229** (0.4218) | **95.65%** | **99.95%** | <= 0.0420 / >= 94.90% / >= 99.8%: pass |
| B1: dq6-pi vs base reference (sq15-lossless) | 0.034371 (0.4451) | 95.41% | 99.88% | adapter check |
| B2: old dq6 vs pi reference | 0.036019 (0.4792) | 95.63% | 99.96% | adapter check |
| B3: old dq6 vs base reference | 0.033384 (0.4685) | 95.77% | 99.93% | T1 measured 0.033610 / 95.80% / 99.92% |

- The adapter changes the output: for each reference, the matching file is closer (pi reference: A2 < B2; base
  reference: B3 < B1).
- B3 vs T1 (0.033384 vs 0.033610) is run-to-run variation. B2 and B3 use the same model and flags, but their avg NLL
  is different (0.73774 vs 0.73740). This setup is not bit-identical to T1 (build-integ, `MULTI_FUSE=0` set).
- Needle, dq6-pi, 293,483-token prompt (`--test-needle 295000`, DSpark on): **EXACT PASS**; cold prefill 790.0 tok/s,
  decode 20.33 tok/s, DSpark accept 49.3%; warm reuse of 293,424 tokens: logit_diff 0, output bit-exact.
- CLI `--test-dspark` (build-integ, fused default, `MULTI_FUSE` not set):

| `--test-dspark` | old dq6 | dq6-pi |
|---|---:|---:|
| code Adapt-K: DSpark tok/s / accept | 66.76 / 47.8% | 67.28 / 49.3% |
| math Adapt-K: DSpark tok/s / accept | 56.43 / 38.0% | 65.64 / 47.1% |
| 4-way mixed x4, fused tok/s | 159.40 | 161.31 |

- Staging server (port 18081, final flags): max_context_tokens 319,216. Tool call through the API parses:
  OpenAI `tool_calls` (finish_reason `tool_calls`) and Anthropic `tool_use` (stop_reason `tool_use`).

### 11.2 Live server after the deploy (2026-12-02 11:05-11:16Z, port 18080)
Deployed with the T2 `deploy.ps1` (one-shot SYSTEM task, backup `<install dir>\backup-deploy-t2-20261202T110527Z\`).
Only `--model` changed in `run-18080.cmd`. The exes, the flags (`--kv-quant k4v4-g3 --chunk 512 --dspark-kv-window
8192`) and `INK4060_MULTI_FUSE=0` stay as Step 10. Result: `DEPLOY RESULT: SUCCESS`, post-deploy check OK.
Read-back: status ok, kv_quant k4v4-g3, prefill_chunk 512, process command line `--model ...dq6-pi.ik4060`,
max_context_tokens **312,224**. The old dq6 read 312,336 just before the deploy, and T1 read 327,616 after its
deploy. The pool is sized from the free VRAM at server start, so this value changes with the desktop VRAM use.
The SSD prompt-cache namespace changed (`c911217b...` to `21bbb656...`), so no KV entry of the base model is reused.

| Live bench (`bench_realistic.py`, greedy) | dq6 (Step 10.6, n=1) | dq6-pi |
|---|---:|---:|
| 4-way short, 512 tok: all-4-ways decode tok/s (dashboard median) | 93.9 (95.9) | **92.2** (93.1); repeats 93.0 / 92.0 |
| 4-way `--long`: all-4-ways tok/s | 75.4 | **78.1** |
| 1-way, 20 short prompts, per-request median | 50.2 | **50.8** |
| DSpark accept rate, 4-way short / long | 0.393 / 0.631 | 0.394 / 0.672 |
| failed requests | 0 | 0 (32 + 8 + 20 ok) |
| tool call (OpenAI tools, Anthropic tool_use) | | both parse |
The three 4-way short runs are 0.9-1.9 tok/s (1.0-2.0%) below the single T1 run. The spread of dq6 is not known (one run).
