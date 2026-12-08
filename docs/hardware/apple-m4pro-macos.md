# Apple M4 Pro (Apple9) Hardware Characteristics & Optimization Guide

This document records the empirically measured micro-architectural ceilings, compiler behaviors, and confirmed dead ends on **Apple M4 Pro (20-core GPU, Apple9 architecture, 48 GiB LPDDR5X unified memory @ 273 GB/s nominal, macOS 26.4, Metal 3.1 + Metal 4.0)** that directly shaped `qwen4-metal`.

All numbers below were measured on an idle M4 Pro GPU (`0` competing GPU processes) using standalone Metal micro-benchmarks and profiled `Qwen4-35B-A3B-oQ4e-mtp` runs.

---

## 1. True Silicon Compute Ceiling: `8.00 TFLOPS` (Not 14-16 TFLOPS)

Independent micro-benchmarks across ALU FMA, Metal 3.1 `simdgroup_matrix`, Apple `MPSMatrixMultiplication`, and Metal 4.0 `mpp::tensor_ops::matmul2d` converge on **`8.00 TFLOPS`** as M4 Pro's true silicon compute ceiling (`20 cores x 128 ALUs x 2 FLOPs/FMA x ~1.56 GHz`):

| Compute Path | Kernel / API | Measured Peak | Takeaway |
| :--- | :--- | :---: | :--- |
| Raw FP32 FMA | `float4 x 8` | `7.32 TFLOPS` | 91.5% of 8.00 TF |
| Raw FP16 FMA | `half4 x 16` | `7.86 TFLOPS` | **1x rate on Apple9 (not 2x FP32)** |
| Metal 3.1 `simdgroup_matrix` (`half*half->float`) | `4x4` (4sg) / `8x2` (8sg) | `7.96 / 7.99 TFLOPS` | True MMA silicon peak |
| Metal 3.1 `simdgroup_matrix` (`bfloat*bfloat->float`) | `4x4` (8sg) | **`8.00 TFLOPS`** | **Zero penalty vs FP16; safe for BF16 QSA** |
| Metal 3.1 `simdgroup_matrix` (`float*float->float`) | `2x4` (8sg) | `7.83 TFLOPS` | **Cliff at `4x4`: drops to `1.39 TF` (spill)** |
| Metal 3.1 `simdgroup_matrix` (`half*half->half`) | `4x4` (4sg) | `1.74 TFLOPS` | **No 2x FP16-accumulator path on M4 Pro** |
| Apple `MPSMatrixMultiplication` | FP16->FP16 / FP16->FP32 | `6.82 - 7.19 TFLOPS` | Apple Metal 3 dense GEMM baseline |
| Custom Metal 3.1 Dense GEMM (`64x64 BK=32`) | FP16->FP32 / FP16->FP16 | `7.22 / 7.40 TFLOPS` | Matches/beats Apple MPS |
| **Metal 4.0 `mpp::tensor_ops::matmul2d`** | `mpp_h_h_f` / `mpp_bf_bf_f` (`-std=metal4.0`) | **`7.68 / 7.67 TFLOPS`** | **96% of silicon ceiling; fastest GEMM on M4 Pro** |
| **Metal 4.0 MPP Raw Quantized** | `uint8_t` / `uint4b_format` | `7.39 / 7.38 TFLOPS` | `uint4b_format` uses lo-nibble=even (MLX native) |
| Metal 4.0 MPP Group-64 Affine (`tilek=64`) | `cooperative_tensor` scale/bias loop | `4.12 - 4.16 TFLOPS` | **Dead end for group-64 quantized GEMMs** |

**Design consequence**:
- Use **Metal 4.0 `mpp::tensor_ops::matmul2d`** (`kernels/metal/qwen4_m4_mpp.metal`) for unquantized BF16 GEMMs (`300K qsa_indexer` hits `7.25 TF` = 95.8% of MPP peak; `moe_router` cuts `6.4 -> 4.45 ms`).
- Keep **custom Metal 3.1 kernels** for group-64 affine Q4/Q8 GEMMs (`gdn_in_proj` already hits `6.85 TF` = 95.3% of MPS).
- For fixed-FLOP 512-token Qwen4 prefill (`3,098 GF`), `3,098 GF / 8.00 TF = 387 ms` is the hard physical floor (`~427 ms` at MPS-class real GEMM speed).

---

## 2. True DRAM Bandwidth Ceiling (`265.4 GB/s`) & Small-M Verify Scaling

### 2.1 Streaming Bandwidth & `StorageModeShared` vs `StorageModePrivate`

- **True read-only DRAM peak**: **`265.4 GB/s`** (`97.2%` of 273 GB/s nominal LPDDR5X).
- **Optimal dispatch geometry**: `TG = 64, grid = 80` (4 TGs/core x 20 cores) achieves `265.4 GB/s`; over-subscribing to `grid = 640, TG = 256` drops to `234.0 GB/s` due to DRAM bank/row thrashing.
- **`MTLResourceStorageModeShared` vs `StorageModePrivate` audit**:
  - On `25 MB` (`~1x` of the 24 MiB SLC), `Private` looks `+11.7%` faster due to SLC residency.
  - On **`104.3 MB` (`> 4x` SLC, true 20 GiB LLM weight streaming regime)**, `Shared` reaches **`262.5 GB/s`** vs `Private` **`265.1 GB/s`** (`< 1%` delta at `M=1`, `0.0%` at `M=4/6`).
  - **Takeaway**: Do not duplicate memory or rewrite `StorageModeShared` weight buffers to `Private`. The real `262+ GB/s` unlock is **`2 rows/sg` + `uint4` (16B) coalesced loads**.

### 2.2 Small-M (`M = 1..16`) Verify Latency Curve (`104.3 MB > 4x SLC`, Q8_g64)

| Batch `M` | `q8_gemv` (`2 rows/sg, uint4`) | Ratio vs `M=1` | Eff. BW | `q8_mma` (`BM=8/16, BN=64`) | Ratio vs `M=1` | Winner |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M = 1`** | `0.418 ms` | `1.00x` | `257.4 GB/s` | -- | -- | `q8_gemv_m1` |
| **`M = 2`** | `0.406 ms` | **`0.97x`** | **`265.0 GB/s`** | -- | -- | `q8_gemv_m2` |
| **`M = 4`** | `0.408 ms` | **`0.98x`** | **`263.5 GB/s`** | `0.519 ms` | `1.24x` | `q8_gemv_m4` |
| **`M = 6`** | `0.438 ms` | **`1.05x`** | `245.3 GB/s` | `0.518 ms` | `1.24x` | `q8_gemv_m6` |
| **`M = 8`** | `0.545 ms` | `1.31x` | `197.2 GB/s` | **`0.524 ms`** | **`1.26x`** | `q8_mma_bm8` |
| **`M = 12`** | `0.783 ms` | `1.87x` | `137.3 GB/s` | **`0.585 ms`** | **`1.40x`** | `q8_mma_bm16` |
| **`M = 16`** | `2.366 ms` (spill) | `5.66x` | `45.4 GB/s` | **`0.595 ms`** | **`1.42x`** | `q8_mma_bm16` |

**Design consequence**: Because verifying `M = 4..6` tokens costs **`0.98x - 1.05x`** of `M = 1` and verifying `M = 8..16` tokens costs only **`1.26x - 1.42x`** of `M = 1`, zero-loss hybrid speculative decoding (Suffix-Lookup + active-chunk MTP + 4-node Top-2 Tree MTP + multi-way `W=4` Suffix-K) turns a `~59 tok/s` memory-bandwidth ceiling into **`76.5 - 217.1 tok/s`** (1-way) and **`194 - 241 tok/s`** (4-way).

---

## 3. Critical Apple9 Micro-Architectural & Compiler Cliffs

1. **`16 KiB` Threadgroup SRAM Occupancy Cliff**:
   - High-TG prefill kernels exceeding `16 KiB` threadgroup SRAM drop from **2 TGs/core -> 1 TG/core**, causing **`+16% to +23%`** slowdown (`BK=64` MoE at `26.6 KiB`, `BKV=32` QSA at `24.7 KiB`).
   - Every high-TG prefill kernel in `qwen4-metal` is budgeted strictly `<= 16 KiB` SRAM (e.g., `15.5 KiB` Q8 `64x32`, `<= 15 KiB` MoE & QSA).
2. **`24 MiB` SLC & MoE Prefill Chunk Sweet Spot (`T = 1024`)**:
   - With `256` routed experts (Top-8), `T = 512` gives `avg cnt = 512 * 8 / 256 = 16` tokens/expert (half-empty `BM=32` MMA tiles) and streams **18.1 GB** of Q4 MoE weights per 512 tokens (`~75 ms` DRAM floor).
   - Raising idle prefill chunks to **`T = 1024`** halves MoE weight bytes/token and fills full `BM=32` tiles (`avg cnt = 32`).
   - Going further to `T = 2048` slightly regresses (`922.3 vs 925.4 tok/s`) because scratch activations spill past the `24 MiB` SLC while doubling scratch RAM. **`T = 1024` is the measured sweet spot.**
3. **Exact Apple9 `simdgroup_matrix` 8x8 Lane Map**:
   - Identical for `simdgroup_half8x8`, `simdgroup_bfloat8x8`, and `simdgroup_float8x8`: each lane `l in [0..31]` owns 2 adjacent elements `(r, c0)` and `(r, c1 = c0 + 1)` via `mat.thread_elements()[0..1]`:
     ```metal
     int r  = ((l >> 4) << 2) | ((l >> 1) & 3);          // 0..7
     int c0 = (((l >> 3) & 1) << 2) | ((l & 1) << 1);    // 0, 2, 4, 6
     int c1 = c0 + 1;                                    // 1, 3, 5, 7
     ```
   - Enables zero-`sB` / zero-`sC` direct-register load-time weight repacking (e.g., narrow-N Q8 `hc.down_and_inject` `1.48x` faster, bit-exact `0.000000`, keeping `TN <= 2` to prevent register spill).
4. **Apple9 Metal Compiler Traps**:
   - **C-array accumulator lowering**: Declaring `simdgroup_float8x8 a[4][4]` as a C array causes the Apple9 backend to lower accumulators to local/stack memory (`+22 ms` prefill regression). Always declare named scalar accumulators (`acc00, acc01, ...`).
   - **`simdgroup_float8x8` `4x4` register spill**: Cap FP32xFP32 MMA tiles at `2x4` or `4x2` (`7.83 TF`); `4x4` collapses to `1.39 TF`.
   - **Undocumented `simdgroup_async_copy` AIR asm**: Rejected by Xcode 26 / Metal 4 compiler (`metalfe-32023.883`).
5. **Precision Discipline (`bfloat` vs `half` vs `float`)**:
   - **QSA Attention**: Always use `simdgroup_bfloat8x8` (`8.00 TF`, zero speed penalty vs FP16). FP16 (`half`) MMA in QSA causes attention-sink underflow/overflow (`ppl` regression `16.71 -> 18.48`).
   - **Q8 Quantized Weights (`8-bit`)**: Never cast Q8 weights to `bfloat` (7-bit mantissa truncates the 8th bit, causing `0.14-0.22` max error). Use `half` (10-bit mantissa, exact for Q8) or `float`.
   - **MoE `use_mma` threshold**: Keep `M <= 16` on zero-SRAM `moe_grouped_decode_*` (`use_mma = M >= 17`). Routing `M = 13..16` (e.g., `W=4, K=3` batched suffix verify) to 32-row prefill MMA tiles wastes compute on 1-token-per-expert rows.

---

## 4. Confirmed Dead Ends (Do Not Repeat)

| Tested Idea | Measured Outcome on M4 Pro | Root Cause |
| :--- | :--- | :--- |
| `> 16 KiB` SRAM tiles (`BK=64` MoE `26.6 KiB`, `BKV=32` QSA `24.7 KiB`) | `+16%` to `+23%` slower | Apple9 2-TG -> 1-TG/core occupancy cliff |
| FP16 (`half`) MMA in QSA attention | `ppl 16.71 -> 18.48` | Attention-sink dynamic range overflow/underflow |
| Metal 4 `mpp::matmul2d<tilek=64>` for group-64 affine Q4/Q8 | `4.12 - 4.16 TF` | Per-group `cooperative_tensor` scaling loop overhead |
| Sparse QSA Multi-Query (`BM_Q=4` union across 4 queries) | `45.6 -> 79.4 ms` | Real top-512 block overlap across adjacent queries is ~30% (2.5x union bloat); keep `MQ4` dense-only (`pos < 2048`) |
| Chunkwise Parallel WY GDN (SRAM/MMA) & SRAM-tiled GDN | `32.5 - 35.8 ms` vs `20.1 ms` | Added SRAM + barriers drop occupancy vs zero-SRAM/zero-barrier recurrence |
| Repacking MoE Q4 weights globally | Broke `W=4/6` decode (`57.5 ms`) | Real prefill `cnt ~ 16` and decode `cnt = 1..2` prefer raw coalesced Q4 + `uchar4` unpack on `down` |
| `2 rows/sg` Q8 GEMV at `M >= 4` & `P4_GEMV_SRAM` | `+2.0 - 2.9 ms` / FP16 drift `0.07` | 60-reg live footprint at `M >= 4` (keep `2r` strictly for `M=2..3`) |
| `moe_dec_gu_fast` `uint4` 2-iter & `gemv_splitk` | `34.7 -> 36.2 ms` / `+0.31 ms` | Worse pipelining than `uint2` 4-iter; Split-K reduction barrier overhead |
| `T = 2048` prefill chunking | `922.3 vs 925.4 tok/s` (`2x` scratch RAM) | Exceeds 24 MiB SLC working set |
| `Q8_V3` weight-prefetch GEMM | `+3.5 - 4.8 ms` at `T=1024` | Higher register pressure vs `q8_v2` |
