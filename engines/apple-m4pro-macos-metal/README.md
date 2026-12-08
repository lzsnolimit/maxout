# Apple M4 Pro 48 GiB (macOS 26.4, Apple9 Metal 3.1 + Metal 4.0)

Hardware optimization handbook and verified model engines for **Apple M4 Pro (20-core GPU, Apple9 architecture, 48 GiB LPDDR5X unified memory, 273 GB/s nominal, macOS 26.4, Metal 3.1 + Metal 4.0)**.

## Models on This Hardware

| Model Engine | Quant / KV Pool | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Speculative 1-Way | Multi-Way / HTTP SSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [**`qwen4-35b-a3b`**](qwen4-35b-a3b/README.md) | `oQ4e + Q8 KV (500K)` | **`950 -> 905 tok/s`** (`797` @ `300K`) | **`59.2 -> 57.3 tok/s`** | **`76.5 - 150.0`** (`217.1` @ `66K`) | **`138.7 - 148.2`** HTTP / **`194 - 241`** W=4 |
| [**`inkling2-mini`**](inkling2-mini/README.md) | `12g-tight-dq6 + k8v4 (484K)` | **`566 -> 412 tok/s`** | **`46.7 -> 31.7 tok/s`** | **`53.4 - 77.3`** (`40.1` @ `64K`) | **`91.3 - 101.1`** HTTP (`337 ms` 28.8K warm) |

---

## 1. Empirically Measured Hardware Characteristics

Every number below was measured on an idle M4 Pro (20 GPU cores, 48 GiB unified RAM) using standalone Metal micro-benchmarks:

### 1.1 True Compute Ceiling: `8.00 TFLOPS` (NOT 14-16 TFLOPS)
Apple9 executes FP16, BF16, and FP32 at **1x rate** (`20 cores x 128 ALUs x 2 FLOPs/FMA x ~1.56 GHz = 8.00 TFLOPS`):

| Compute Path | Kernel / API | Measured Peak | Engineering Implication |
| :--- | :--- | :---: | :--- |
| Raw FP32 / FP16 FMA | `float4 x 8` / `half4 x 16` | `7.32 / 7.86 TF` | FP16 is 1x rate, not 2x |
| Metal 3.1 `simdgroup_matrix` (`half*half->float`) | `4x4` / `8x2` | `7.96 / 7.99 TF` | True MMA silicon peak |
| Metal 3.1 `simdgroup_matrix` (`bfloat*bfloat->float`) | `4x4` (8sg) | **`8.00 TF`** | **Zero speed penalty vs FP16; safe for BF16 attention** |
| Metal 3.1 `simdgroup_matrix` (`float*float->float`) | `2x4` (8sg) | `7.83 TF` | **Spill cliff at `4x4`: collapses to `1.39 TF`** |
| Metal 3.1 `simdgroup_matrix` (`half*half->half`) | `4x4` (4sg) | `1.74 TF` | Never use `half` accumulators |
| Apple `MPSMatrixMultiplication` | FP16->FP16 / FP16->FP32 | `6.82 - 7.19 TF` | Metal 3 dense GEMM baseline |
| **Metal 4.0 `mpp::tensor_ops::matmul2d`** | `mpp_h_h_f` / `mpp_bf_bf_f` (`-std=metal4.0`) | **`7.68 / 7.67 TF`** | **96% of silicon peak; fastest GEMM on M4 Pro** |
| Metal 4.0 MPP Raw Quantized | `uint8_t` / `uint4b_format` | `7.39 / 7.38 TF` | Lo-nibble=even (MLX native layout) |
| Metal 4.0 MPP Group-64 Affine (`tilek=64`) | `cooperative_tensor` scale/bias loop | `4.12 - 4.16 TF` | **Dead end for group-quantized GEMMs** |

### 1.2 True Memory Bandwidth Ceiling (`265.4 GB/s`) & Small-M Verify Curve
- **Read-only DRAM peak**: **`265.4 GB/s`** (`97.2%` of 273 GB/s nominal LPDDR5X).
- **Optimal streaming geometry**: `TG = 64, grid = 80` (4 TGs/core x 20 cores) hits `265.4 GB/s`; over-subscribing (`grid = 640, TG = 256`) drops to `234.0 GB/s`.
- **`StorageModeShared` vs `StorageModePrivate`**: Beyond `4x` SLC (`104.3 MB`), `Shared` hits **`262.5 GB/s`** vs `Private` **`265.1 GB/s`** (`< 1%` delta). Keep weights `StorageModeShared` (zero copy / zero memory duplication) and achieve `262+ GB/s` via **`2 rows/sg` + `uint4` (16B) coalesced loads**.
- **Small-M (`M = 1..16`) Verify Latency (`104.3 MB > 4x SLC`, Q8_g64)**:

| Batch `M` | `q8_gemv` (`2r/sg, uint4`) | Ratio vs `M=1` | `q8_mma` (`BM=8/16, BN=64`) | Ratio vs `M=1` | Optimal Kernel |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`M = 1`** | `0.418 ms` (`257 GB/s`) | `1.00x` | -- | -- | `gemv_m1` |
| **`M = 2..4`** | `0.406 - 0.408 ms` (`264 GB/s`) | **`0.97x - 0.98x`** | `0.519 ms` | `1.24x` | `gemv_m2..m4` |
| **`M = 6`** | `0.438 ms` (`245 GB/s`) | **`1.05x`** | `0.518 ms` | `1.24x` | `gemv_m6` |
| **`M = 8`** | `0.545 ms` | `1.31x` | **`0.524 ms`** | **`1.26x`** | `mma_bm8` |
| **`M = 12..16`** | `0.783 - 2.366 ms` (spill) | `1.87x - 5.66x` | **`0.585 - 0.595 ms`** | **`1.40x - 1.42x`** | `mma_bm16` |

### 1.3 Key Architectural Cliffs & Exact Apple9 Lane Map
- **`16 KiB` Threadgroup SRAM Occupancy Cliff**: High-TG prefill kernels exceeding `16 KiB` SRAM drop from **2 TGs/core -> 1 TG/core**, regressing **`+16% to +23%`**.
- **`24 MiB` SLC (System-Level Cache)**: Working sets that fit inside `24 MiB` stay hot; oversized prefill chunks (`T = 2048`) spill SLC and double scratch RAM with worse throughput than `T = 1024`.
- **Exact Apple9 `simdgroup_matrix` 8x8 Lane Map** (`half8x8`, `bfloat8x8`, `float8x8`):
  Each lane `l in [0..31]` owns 2 adjacent elements `(r, c0)` and `(r, c1 = c0 + 1)` via `mat.thread_elements()[0..1]`:
  ```metal
  int r  = ((l >> 4) << 2) | ((l >> 1) & 3);          // 0..7
  int c0 = (((l >> 3) & 1) << 2) | ((l & 1) << 1);    // 0, 2, 4, 6
  int c1 = c0 + 1;                                    // 1, 3, 5, 7
  ```

---

## 2. How to Optimize Any LLM Engine on Apple M4 Pro (Playbook)

1. **Prefill Compute & MoE Bandwidth**:
   - Budget **every** high-TG prefill kernel strictly **`<= 16 KiB` threadgroup SRAM** so 2+ TGs/core hide memory latency.
   - For high-expert-count MoE (e.g., 256 experts Top-8), raise idle prefill chunk size to **`T = 1024`** (sweet spot for the `24 MiB` SLC) to halve MoE weight DRAM bytes/token and fill full `BM = 32` MMA tiles; drop back to `T = 256` when interleaving with active decode streams.
   - Use **Metal 4.0 `mpp::tensor_ops::matmul2d`** (`-std=metal4.0`, linked cleanly alongside Metal 3.1 `.air` files) for **pure BF16/FP16** large GEMMs (sparse indexers, routers), and keep **custom Metal 3.1 kernels** for group-32/64 quantized GEMMs.
   - Use the **Apple9 8x8 lane map** for load-time direct-register weight repacking on narrow-N Q8 projections (`TN <= 2` to avoid register spill), eliminating `sB` and `sC` SRAM roundtrips (`1.48x` speedup).
   - Eliminate glue copies (`split4`, transposes) with strided views and fuse non-GEMM elementwise ops with `bfloat4` loads (using exact non-FMA arithmetic where needed for strict PPL parity).
2. **Decode & 2x-3.5x Lossless Speculative Acceleration**:
   - Plain 1-way decode is strictly DRAM-bound (`active_weight_gb / 265.4 GB/s`). Do not chase compute tricks at `M = 1`; instead maximize coalesced bandwidth (`uint4` loads, zero-barrier GEMV) and exploit the **`M = 4..6` = `0.98x-1.05x`**, **`M = 8..16` = `1.26x-1.42x`** flat verify curve!
   - Stack **Zero-Cost Suffix/N-gram drafting + Active-Chunk Draft `lm_head` + 4-node Top-2 Tree verify + Multi-Way Suffix-K (`M <= 16`)**, keeping `M <= 16` on zero-SRAM `moe_grouped_decode_*` (`use_mma >= 17`).
   - Always use **zero-backup verify kernels** for recurrent/SWA states and **Split-K attention** for `2 <= T <= 16` verify batches (avoiding 14 idle GPU cores).
3. **Precision & Compiler Safety Rules**:
   - **Attention**: Always use **`simdgroup_bfloat8x8`** (`8.00 TF`, zero speed penalty vs FP16). Never use FP16 (`half`) MMA in attention (attention-sink overflow/underflow).
   - **Q8 weights**: Use `half` (10-bit mantissa) or `float` inside MMA; never cast Q8 to 7-bit `bfloat`.
   - **Apple9 C-array trap**: Never declare `simdgroup_float8x8 a[4][4]` as an indexed C array (triggers local/stack spill, `+22 ms`); always use named scalar accumulators (`acc00, acc01, ...`).
   - **FP32 MMA cap**: Never exceed `2x4` / `4x2` `simdgroup_float8x8` accumulators per simdgroup (`4x4` drops `7.83 -> 1.39 TF`).
   - **Xcode 26 / Metal 4**: Undocumented `simdgroup_async_copy` inline AIR asm is rejected by `metalfe`.

---

## 3. Confirmed Dead Ends on M4 Pro (Do Not Repeat)

| Tested Approach | Measured Outcome | Root Cause |
| :--- | :--- | :--- |
| `> 16 KiB` SRAM tiles (`BK=64` MoE `26.6 KiB`, `BKV=32` QSA `24.7 KiB`) | `+16% to +23%` slower | Apple9 2-TG -> 1-TG/core occupancy cliff |
| FP16 (`half`) MMA in QSA attention | `ppl 16.71 -> 18.48` | Attention-sink dynamic range overflow |
| Metal 4 `mpp::matmul2d<tilek=64>` on group-64 affine Q4/Q8 | `4.12 - 4.16 TF` | Per-group `cooperative_tensor` scaling loop overhead |
| Rewriting 20 GiB `StorageModeShared` weights to `StorageModePrivate` | `< 1%` delta at `> 4x` SLC | `262.5 vs 265.1 GB/s` -- not worth doubling RAM |
| Sparse QSA Multi-Query (`BM_Q=4` union across 4 queries) | `45.6 -> 79.4 ms` | Real adjacent top-512 overlap is ~30% (2.5x union bloat) |
| Chunkwise WY GDN / SRAM-tiled GDN vs zero-SRAM recurrence | `32.5 - 35.8 ms` vs `20.1 ms` | Added SRAM + barriers drop occupancy |
| `2 rows/sg` Q8 GEMV at `M >= 4` / `P4_GEMV_SRAM` | `+2.0 - 2.9 ms` / FP16 drift | 60-reg live footprint at `M >= 4` (keep `2r` strictly for `M=2..3`) |
| `T = 2048` prefill chunking | `922.3 vs 925.4 tok/s`, `2x` RAM | Spills past `24 MiB` SLC |
| `use_mma >= 13` on `M=16` multi-way verify MoE | `170 vs 241 tok/s` | Pads 1-token-per-expert decode rows into 32-row MMA tiles |
