# maxout / nvidia-rtx4060ti-win-cuda / qwen4-35b-a3b

Dedicated C++20 / CUDA `sm_89` (Ada Lovelace) inference engine for **Qwen4-35B-A3B (EXL3 `2.65bpw_h4_ng8`)** on **Windows 10/11 + NVIDIA GeForce RTX 4060 Ti 16 GB**, built under the Hardware-Limit Optimization (HLO) contract in [CONTRACT.md](CONTRACT.md).

## Why This Exists (vs Generic ExLlamaV3 v1.7.1)

On a 16 GB WDDM RTX 4060 Ti host with only `15.9 GB [M]` system RAM, generic ExLlamaV3 v1.7.1 tops out at `65,536` (`64K`) `k4v4` KV tokens (`14,805 MiB [M]` VRAM; `300K` projects to `~17,550 MiB [C]` and cannot fit without OOM or WDDM host paging).

`maxout` runs **100% of Transformer + `1207` MTP weights (`12,369.6 MiB [M]`) AND a `300,032`-token full-VRAM Paged KV pool (`+4,096` MTP ring buffer = `1,833.8 MiB [M]`) inside `15,450 MiB [M]` VRAM** with **`0 MiB` host-RAM weight offload** and **`0 MiB` WDDM spill**, while beating ExLlamaV3 v1.7.1 on both plain and `1207` MTP speculative decode:

| Benchmark (`tg128`, 3-prompt suite, strict `A B B A A B` on RTX 4060 Ti 16 GB) | ExLlamaV3 v1.7.1 (`65,536` KV max) | **maxout `sm_89` (`300,032` KV)** | **Advantage** |
|---|---:|---:|---:|
| **Full-VRAM KV Pool (`0 MiB` offload)** | `65,536` tokens `[M]` | **`300,032` + `4,096` MTP `[M]`** | **`4.58x` capacity** |
| **Plain 1-way Decode (ABBAAB mean / median)** | `78.27` / `78.25 tok/s [M]` | **`81.47` / `81.49 tok/s [M]`** | **`+4.1%` faster** |
| **`1207` MTP `K=4` Decode (ABBAAB mean / median)** | `128.98` / `129.17 tok/s [M]` | **`137.76` / `138.00 tok/s [M]`** | **`+6.8%` faster** |
| **`1207` MTP `K=4` Peak (`json_tool`)** | `154.65 tok/s [M]` | **`170.46 tok/s [M]`** | **`+10.2%` faster** |
| **VRAM Used / Host RSS (load)** | `14,805 MiB` (`64K`) `[M]` | **`15,450 MiB` (`300K`) / `258 MiB` `[M]`** | **Zero spill (`< 15,639 MiB` cliff)** |

> Evidence tags: `[M]` = measured on real target RTX 4060 Ti 16 GB; `[C]` = computed from hardware specs or layout; `[E]` = estimated.

## Key Hardware-Specific Optimizations

1. **Zero-Offload, Zero-Spill 16 GB WDDM Budget (`15,450.5 / 16,379.4 MiB [M]`)**:
   - Single flat CUDA weight slab (`12,369.6 MiB [M]`), Vision encoder (`533.6 MiB [M]`) skipped at load (`0 MiB` permanent VRAM).
   - PLE `19.37 GiB` NG8 N-gram table streamed directly from NVMe SSD via Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (`0 MiB` VRAM, `0 MiB` OS RAM cache), overlapped asynchronously behind Layer 0 GPU execution.
   - Zero historical `raw_k` pool: only a `1 KiB`/layer 4-token raw tail is kept; completed 4-token blocks are pooled immediately into lossless BF16 `PK_pool` (`18.3 MiB/100K`).
   - Exact H32-rotated 16-level midpoint `k4v4` group-32 Paged KV (`144 B/head/token`), matching ExLlamaV3 `CacheLayer_quant(4,4)` math.
   - Dedicated `2 MiB` cuBLAS workspace (`cublasSetWorkspace`) to eliminate hidden `32-64 MiB` cuBLAS allocations and stay `~189 MiB` safely below the `15,639 MiB [C]` WDDM eviction cliff.
2. **4x4 Coalesced Burst EXL3 `sm_89` Kernels (`K = 2, 2.5, 4, 6`)**:
   - Four warps cooperatively load `4 K-tiles x 4 contiguous N-tiles` in single coalesced `uint4 __ldcs` bursts (`320 B` for `K=2.5`, `512 B` for `K=4.0`, `768 B` for `K=6.0`), eliminating unaligned cross-line fetches and cross-warp reductions.
   - Fused `WHT128_post * svh` epilogue for wide projections (`lm_head` achieves `0.963 ms` = `253 GB/s [M]`, `88%` of RTX 4060 Ti's `288 GB/s [C]` GDDR6 peak for both `M=1` and `T=5`!).
   - Split-K (`2x`/`4x`) on `N <= 4096` to saturate all `34` Ada SMs.
3. **CUDA-Graphed Unique-Expert Deduplicated Top-8 MoE**:
   - 100% static CUDA Graph deduplication (`moe_build_unique_experts_kernel` + `moe_gemv_4x4_grouped_kernel`) reads each unique expert trellis **once** across all `T = K+1` speculative verify tokens, cutting `T=5` `moe_routed` from `10.24 ms` down to `6.14 ms [M]`.
   - Zero cuBLAS calls and zero D2D `cudaMemcpyAsync` copies inside the Verify-K graph (`gdn_proj_ab_m_fast`, `moe_router_m_fast`, `hc_down_inject_gemv_m`, `hc_up_collapse_gemv_m`, `moe_shared_4x4_k6`).
4. **3-Graph Native `1207` MTP Speculative Decoding**:
   - Zero-sync chained `mtp_draft_graph` (`4` draft steps in `5.38 ms [M]`), 2-graph `verify_graph_a`/`b` (`T=5` in `20.03 ms [M]`, overlapping NVMe PLE behind Layer 0), batched trunk-state MTP KV refresh (`0.31 ms [M]`, zero `mtp_seq_pos_` drift), and 2-launch all-30-layer GDN commit (`0.48 ms [M]`).
   - Full `QWEN4_CUDA_REF=1` fallback switch and live kernel launch counters (`gemv_fast`, `moe_fused`, `ref_fallbacks`).

## Build & Run (Windows, CUDA 13.x + VS2022 + Ninja)

```cmd
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 6

:: 1. Unit EXL3 parity + 300K KV pool + Direct-NVMe PLE test
build\test_exl3_dq_parity.exe C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw

:: 2. Full 3-prompt benchmark suite (Plain 1W + 1207 MTP K=3 & K=4) at 300,032 KV
build\qwen4_cuda_bench.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --kv-tokens 300032 --gen 128 --suite

:: 3. Verify reference fallback path
set QWEN4_CUDA_REF=1
build\qwen4_cuda_bench.exe --model C:\qwen4\weights\Qwen4-35B-A3B-exl3-2.65bpw --kv-tokens 300032 --debug-layers
```

See [BENCHMARKS.md](BENCHMARKS.md) for the full wave-by-wave HLO progression, per-node GPU profiles, parity verification, and raw `A B B A A B` trial logs.
