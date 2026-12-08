# `ink4060` Engineering Plan — RTX 4060 Ti 16 GB Inkling-2-Mini Engine

Target Hardware: **NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89`)** on Windows WDDM (`~14.1 GiB` usable CUDA VRAM), 32 MB L2 cache, 288 GB/s GDDR6, AMD Ryzen 5 5600G, PCIe 3.0 x8, 16 GB System RAM.
Source Model: `nokeepai/Inkling-2-Mini-Unbound` (Apache-2.0 derived uncensored checkpoint + bundled DSpark Block-8 drafter `mtp.safetensors`).
Toolchain: **Native CUDA C++20 + C++20 HTTP/SSE server** (zero Python in serving path).

## Design Principles & Priorities

1. **Priority B First (Architectural Capabilities Strata Lacks), Then Priority A (Peak `sm_89` Speed)**:
   - **B.1 Dynamic Total KV Pool (PagedAttention, No Fixed `--parallel`)**: Global KV (`8` virtual visits across physical layers `5, 11, 17, 23`) stored in 16-token `k8v4` paged blocks (`~13.3 KiB/token` total across all 8 visits → `128K` context fits in `~1.66 GiB`). Pool dynamically serves 1×128K or N×(128K/N) concurrent sequences without restart.
   - **B.2 RAM Multi-Session Prompt Cache Parking**: Evicted or idle session KV pages + SWA-1024 rings + ShortConv 3-tap FP32 states (`3.83 MiB/checkpoint`) demote to pinned host RAM (`4–6 GiB` configurable budget) and promote back asynchronously on turn return.
   - **B.3 Cross-Request System Prompt Checkpoint Reuse**: Radix/block-hash prefix tree shares immutable global KV pages (CoW refcounted) and clones hybrid checkpoints (40× SWA-1024 ring tails + 48×4 ShortConv FP32 states + AttnRes blocks + DSpark KV) across *independent* requests sharing a prefix (fixing Strata's `reused=0`).
   - **B.4 Windows-16GB Zero-Spill Quantization (`IK4060-12G`)**: Loop-Core-aware asymmetric quantization:
     - Drop Vision tower (`model.visual.*`, saves `0.64 GB`) in v1.
     - Keep `embed.weight` (`0.92 GB` BF16) in **pinned host RAM** (only `4.6 KB/token` lookup per decode step → `<1 us` over PCIe 3.0 x8, `0.00 GB` VRAM, zero quality loss!).
     - Keep **Loop-Core MoE experts (`layers 6..17`, executed 3×/token)** in **100% lossless source NVFP4** (`6.88 GB`) so 3-pass compounding error is zero vs source!
     - Quantize **Outer MoE experts (`layers 0..5, 18..23`, executed 1×/token)** to calibrated **`Q3_G32`** (3-bit + E4M3/FP16 per-32 scale, `~4.14–4.30 GB`) — re-quantizing MXFP8 `layers 20..23` (`4.20 GB → ~1.40 GB`) saves `2.8 GB` alone!
     - Quantize Dense Attention linear projections (`Q/K/V/O/Gate/Rel`), `unembed`, and `DSpark` linear weights to `Q8_G32` (`~1.65 GB` total, ~2× decode bandwidth speedup, `<0.0002` KLD impact).
     - Keep Loop Controllers (`56.6 MB`), Norms, ShortConv, Router, AttnRes, RelProj in native `BF16`/`FP32` (`<100 MB`).
     - **Total GPU Weight + Drafter Footprint: ~12.0–12.4 GB** → zero PCIe expert spill + `~1.7–2.1 GiB` VRAM headroom for dynamic `k8v4` Paged KV (up to 128K) + CUDA Graphs.
   - **A.1 32 MB L2 Persistent Pinning (`sm_89`)**: Pin Loop-Core controllers, norms, router weights, and hot KV/activation workspaces in the 32 MB L2 cache (`cudaStreamAttributeAccessPolicyWindow` + `cudaLimitPersistingL2CacheSize`) across the 3 loop passes.
   - **A.2 WDDM CUDA Graph Capture**: Capture decode step graphs (token-in → 48 visits → logits → DSpark Block-8 draft/verify) to eliminate Windows WDDM kernel launch overhead (~500–1000 launches/step).
   - **A.3 Fused `sm_89` Dequant-GEMV & MMA Kernels**: Register-level NVFP4 & Q3_G32 decode fused with SwiGLU softcap (`gate=4.0, up=25.0`), vectorized 128-bit `ld.global.nc.L2::256B` streaming, warp-specialized Top-8 expert grouping.
   - **A.4 DSpark Block-8 Speculative Decoding**: Native 3-layer drafter tapping visits `5, 23, 41, 48`, tree/block-8 verification with exact ShortConv + SWA + Paged KV rewind on rejection.

2. **Operational Guardrails**:
   - Keep separate ports (default `18088`) when benchmarking alongside another local inference server.
   - Every phase produces a recorded, reproducible baseline in `docs/BASELINES.md`.

---

## Phased Execution Roadmap & Baselines

### Phase 0 — Environment, Weights & Hardware Baseline (`sm_89`)
- **Deliverables**:
  - Windows native build toolchain: MSVC 2022 Build Tools (`cl`), CUDA 13.2.0 (`nvcc`), CMake 3.31.6, Ninja 1.12.1.
  - Complete verified `Inkling-2-Mini-Unbound` source weights (`model-00001-of-00001.safetensors`, `mtp.safetensors`, `tokenizer.json`, `chat_template.jinja`, `config.json`).
  - Compiled & executed `ink4060_probe` on RTX 4060 Ti (`sm_89`).
- **Baseline Recorded**:
  - Peak GDDR6 streaming bandwidth (GB/s vs 288 GB/s theoretical).
  - 32 MB L2 persistent pinning speedup (16 MiB / 24 MiB × 3 passes).
  - WDDM 500-kernel launch latency: normal stream vs CUDA Graph (ms/step saved).

### Phase 1 — Core Model Plan & Priority B Cache Engine (CPU + Pinned Host/Device Memory Manager)
- **Deliverables**:
  - `src/core/config.{hpp,cpp}`: Strict `inkling2_loop` parser, `is_varloop` refusal, 48-visit plan generator, DSpark tap mapping (`5, 23, 41, 48`).
  - `src/cache/kv_pool.{hpp,cpp}`: Dynamic `k8v4` paged global KV block allocator (zero fixed `--parallel`), on-demand SWA-1024 ring & ShortConv 3-tap FP32 state allocator, exact VRAM/RAM accounting.
  - `src/cache/prefix_cache.{hpp,cpp}`: Block-hash radix prefix tree, CoW shared global KV pages, full hybrid checkpoint snapshot/restore (SWA + ShortConv + AttnRes), LRU host-RAM parking & promotion.
  - `tests/test_core_cache.cpp`: Comprehensive unit + stress test suite verifying:
    - 48-visit topology & pass boundaries.
    - Dynamic pool sharing (1×128K, 4×32K, 16×8K) without reallocation/OOM.
    - Cross-request independent System Prompt reuse (`reused_tokens == sys_len`, exact state restoration).
    - Multi-session RAM parking eviction & promotion roundtrip bit-exactness.
    - ShortConv + KV rewind on speculative draft rejection.
- **Baseline Recorded**:
  - Cache engine microbenchmark: prefix lookup latency (µs), checkpoint snapshot/restore throughput (GB/s), dynamic concurrency stress test (1..16 streams), memory budget exactness (`128K` in `<= 1.75 GiB`).

### Phase 2 — `IK4060-12G` Quantizer & Weight Format
- **Deliverables**:
  - `src/format/ik4060_format.hpp`: 64-byte aligned memory-mappable binary format for quantized weights + embedded DSpark drafter.
  - `tools/quantize_ik4060.cpp` (fast C++20 multithreaded converter reading safetensors directly): converts `Inkling-2-Mini-Unbound` into `weights/ink4060-12g-tight.ik4060`.
  - Per-tensor & per-layer quantization quality report (RMSE, SQNR dB, max abs err, cosine similarity) + exact VRAM budget report.
- **Baseline Recorded**:
  - Exact `.ik4060` file size, GPU VRAM weight footprint (`target <= 12.4 GB`), conversion speed (s), per-layer SQNR/Cosine baseline (Loop-Core NVFP4 = `∞ dB` lossless vs source; Outer `Q3_G32` SQNR; Dense `Q8_G32` SQNR).

### Phase 3 — Core `sm_89` CUDA Kernels & Kernel Contract Tests
- **Deliverables**:
  - `kernels/ink4060_loop.cu`: AttnRes `ar`, two-bank cross-pass `messages`, rank-64 `gate_down`/`gate_up`.
  - `kernels/ink4060_conv.cu`: Static & dynamic global ShortConv (4-tap causal) with exact checkpoint save/restore/rewind.
  - `kernels/ink4060_kv_attn.cu`: `k8v4` Paged KV quantize/write + GQA 24Q/8KV Paged Attention (L2 clip, value RMSNorm, rel bias table, log scaling, sink, sigmoid gate).
  - `kernels/ink4060_moe.cu`: Top-8 router, expert grouping, fused register-dequant `NVFP4` & `Q3_G32` GEMV (decode) and MMA (prefill) + softcapped SwiGLU + sorted combine.
  - `kernels/ink4060_dense.cu`: `Q8_G32` GEMV/GEMM (`Q/K/V/O/Gate/Rel/Unembed`), BF16 RMSNorm, logit softcap `30.0`, Top-1 / Gumbel sampling.
  - `tests/test_kernels_sm89.cu`: Bit-level / tolerance-gated verification against CPU FP64/FP32 reference + RTX 4060 Ti microbenchmarks (GB/s, µs/call).
- **Baseline Recorded**:
  - Per-kernel latency (µs) and achieved memory bandwidth (GB/s) at `batch=1` (decode) and `batch=1024` (prefill) on RTX 4060 Ti, plus projected full-model 48-visit decode time (ms/tok) and L2-pinning delta.

### Phase 4 — Full-Model Text Inference, Fidelity Gate & CUDA Graph Integration
- **Deliverables**:
  - `src/engine/model_runner.{hpp,cpp}`: End-to-end 48-visit forward pass (prefill chunking + decode), pinned-RAM embedding lookup, integrated Paged KV + Prefix Cache + RAM Parking.
  - `src/engine/cuda_graph.{hpp,cpp}`: WDDM CUDA Graph capture/replay for decode step + L2 persistent pinning setup.
  - Native C++20 BPE Tokenizer (`tokenizer.json` + `chat_template.jinja` renderer).
  - Standalone CLI runner (`ink4060_cli`) + teacher-forced perplexity / KLD / output-quality verification.
- **Baseline Recorded**:
  - Decode & prefill tok/s WITHOUT DSpark vs WITH CUDA Graph vs WITH L2 pinning.
  - Exact VRAM footprint at idle, 2K, 16K, 32K, 64K, 100K, 128K contexts.
  - PCIe RX/TX bytes per request (confirming zero expert spill).
  - Cross-request System Prompt reuse TTFT & exactness vs cold prefill.
  - Multi-session RAM parking T2 latency & exactness.

### Phase 5 — DSpark Block-8 Speculative Decoding & Native C++20 Server (`18088`)
- **Deliverables**:
  - `src/engine/dspark.{hpp,cpp}`: 3-layer DSpark drafter tapping visits `5, 23, 41, 48`, Block-8 draft + single-step verify + exact ShortConv/SWA/KV rewind.
  - `src/server/http_server.{hpp,cpp}`: Native C++20 OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`) on port `18088` with continuous dynamic batching.
  - Head-to-head benchmark suite + 16K/32K/64K/100K Python codebase suite + multi-session & shared-system-prompt suite.
- **Baseline Recorded**:
  - Full comparison table against Strata `SQ-10` & `SQ-15` across every metric (decode tok/s, prefill tok/s, DSpark accept rate, VRAM, PCIe spill, KLD, multi-session RAM cache hit, cross-request system prompt reuse).
