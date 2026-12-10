# NVIDIA GeForce RTX 4060 Ti 16 GB (Windows 11 x64 WDDM, Ada `sm_89` CUDA)

Hardware optimization handbook and verified model engines for **NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89` Ada Lovelace, 16 GiB GDDR6 @ 288 GB/s nominal / ~255 GB/s effective, 32 MiB L2 cache, Windows 11 x64 WDDM)**.

*(Experimental compiled fatbin support for RTX 5060 Ti 16 GB `sm_120a` Blackwell native NVFP4 MMA is also included; untested on physical 5060 Ti hardware.)*

## Models on This Hardware

| Model Engine | Quant / KV Pool | Prefill (`2K -> 64K -> 150K`) | Plain 1-Way | Speculative 1-Way | Multi-Way / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [**`inkling2-mini`**](inkling2-mini/README.md) | `12g-tight-dq6-pi + k4v4-g3 (297K)` | **`2,995 -> 2,379 tok/s`** (`150K`: to be measured with the standard) | `51.9 -> 40.8 tok/s` | **`49.6 - 70.3 tok/s`** (`70.3` code; not exact) | **`110`** HTTP `C=4` / **`208 - 233`** CLI |
| [**`qwen4-35b-a3b`**](qwen4-35b-a3b/README.md) | `EXL3 2.65bpw + H32-k4v4 (300K + 4K MTP)` | **`3,513 -> 3,418 tok/s`** (`pp2048` / `pp16384`; `+32%` / `+9%` vs ExLlamaV3; `4,576` pure GPU) | **`86.36 tok/s`** (`+10.9%` vs ExLlamaV3 `77.80`) | **`192.62 tok/s`** avg / **`229.22`** JSON (`ADAPT-TREE`, `+54.8%` vs ExL3 MTP `124.46`, `exact=129/129`) | **`4.58x` KV vs ExLlamaV3 (`300K` vs `64K`), `0 MiB` offload, `0/0` spills** |

Basis of `qwen4-35b-a3b` row: [`qwen4-35b-a3b/BENCHMARKS.md`](qwen4-35b-a3b/BENCHMARKS.md), strict interleaved `A B B A A B` on 2026-12-10 vs ExLlamaV3 `v1.7.1` (`64K` max safe KV) across `pp2048`, `pp16384`, and `code_edit`/`json_tool`/`prose_tech` (`tg128`), `15,502 MiB` VRAM (`0 MiB` offload, `Host RSS 258.5 MiB`), unit parity `[PASS]`, 40-layer `top1 MATCH`, `cos_sim=0.9827`, `KL_div=0.0374`, `greedy32=32/32`, `exact=129/129` on all speculative modes.

Basis of this row: [`scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json`](../../scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json), measured on 2026-12-09 with `eval/bench_speed.py` on copies of the production binaries (built from `014f040`), code defaults (no `INK4060_*` variable), one run each.
- Prefill and plain decode: CLI `--ctx-only`, 1 stream, prefill from position 0 (no cache), `2K -> 64K`; 128 plain decode steps at depth `512 -> 64K`.
- DSpark 1-way: CLI `--test-dspark`, built-in prompts `code` and `math`, `Adapt-K` and `Fixed-8`. The speculative tokens are not the plain greedy tokens in the 4 cases (`parity_exact: false`), so quality level L2 of the standard fails for this engine.
- 4-way: HTTP SSE, `C = 4`, `max_tokens 128`, cold, aggregate with TTFT (`C = 1`: `43.9`; `C = 6`: `93.2`, 2 requests wait); CLI fused 4-way rounds with a fixed schedule (`mixed x4` / `code x4`).
- Roofline of the harness formula (`active_weight_gb x tg128 / peak bandwidth` = `5.5 x 51.86 / 255`): `111.9 %`. A value above `100 %` shows that the `5.5 GB` active weight or the `255 GB/s` ceiling is not exact for this engine; the two inputs are to be measured again.
- KV pool: `297,264` tokens on the production server after the deploy of 2026-12-08 (the pool is sized from the free VRAM at each start).

---

## 1. Empirically Measured Hardware Characteristics

- **Compute vs. Bandwidth Asymmetry**: Ada `sm_89` has large BF16 Tensor Core compute (`48.6 TFLOPS` measured mma peak with FP32 accumulate at an SM clock of `2.80 GHz`) paired with a relatively narrow `128-bit` GDDR6 memory bus (`288 GB/s` nominal, `~255 GB/s` effective streaming), bridged by a large **`32 MiB` L2 cache**.
  - **Prefill** flies (`2,379 - 2,995 tok/s` at `64K - 2K`) as long as GEMMs stay Tensor Core-bound and avoid PCIe weight spilling.
  - **Decode** is strictly GDDR6-bandwidth-bound (`~5.5 GB / 255 GB/s = ~21.5 ms/step`), making **speculative batching (`M <= 16`)** and **L2 residency** the primary throughput levers.
- **Hard `16 GiB` Discrete VRAM Wall (Windows WDDM)**:
  - Windows DWM + WDDM overhead consumes `~0.6 - 1.0 GiB` VRAM, leaving `~15.0 GiB` usable.
  - Even a single MiB of expert spilling across PCIe Gen4 x8/x16 craters decode speed (`39.5` vs `68+ tok/s`). Zero-spill weight fitting is mandatory.
- **High Windows WDDM Launch Latency**:
  - Eager per-kernel launches across 48 layer visits incur massive CPU/WDDM submission overhead (`10-20 us` per launch). Capturing entire decode / draft / verify rounds into **shape-keyed CUDA Graphs (`cudaGraphExec_t`)** is non-negotiable on Windows.

---

## 2. How to Optimize Any LLM Engine on RTX 4060 Ti 16 GB (Playbook)

1. **Zero-Spill Mixed-Precision VRAM Budget (`<= 12.6 GiB` Weights + Drafter)**:
   - Keep loop-critical or hot layers lossless/high-precision (`Loop-Core L6..17` in native `NVFP4`, dense attention + unembed in `Q6_G32`) and compress cold outer experts (`NF3_G32_E4M3`, 3.25 bpw).
   - Keep multimodal encoders (`Vision`) at **`0 MiB` permanent VRAM** (lazy-load on demand, `~200 ms` warm).
   - Use **disjoint phase-union scratch aliasing** (`ModelRunner` + `DSparkDrafter`) and compressed paged KV (`k4v4` / `k4v4-g3`) to fit **`201K - 297K` full-VRAM context tokens** in the remaining `~2.4 - 3.0 GiB` VRAM.
2. **Full-Loop WDDM CUDA Graphs (`M = 1..16`)**:
   - Capture single-stream decode, multi-stream draft, and `1..4`-way joint speculative verify (`N x 4 <= 16` rows) into shape-keyed CUDA Graphs so the GPU executes 48 visits with near-zero WDDM host overhead.
   - Use `cudaStreamAttrValue` **L2 persistence pinning** (within the `32 MiB` L2 budget) for hot norms, routers, and small recurrent/conv buffers.
3. **Table-Decode `m16` MoE & Small-M Tensor Core Verify**:
   - Use lookup-table decode in `m16` MoE kernels (`NVFP4`: `215 -> 236 GB/s`, `NF3`: `150 -> 198 GB/s`) and small-M Tensor Core verify kernels so verifying `4 x 4 = 16` speculative rows amortizes all 48 visits of dense Q6 + MoE weights (`208 - 233 tok/s` CLI fused 4-way, `110 tok/s` HTTP `C = 4` with TTFT).
   - Fuse per-stream `ShortConv`, relative-position table, and local SWA attention inside 4-way verify; keep fused decode rounds running concurrently while new requests prefill (`prefill_pairing` + `stream_outbox`).
4. **3-Tier Prefix Cache (`VRAM <-> 25% Host RAM <-> 200 GiB SSD`)**:
   - Persist quantized KV blocks + checkpoints across RAM and NVMe SSD (`99%+` prefix reuse; `4.9 s` restore for `64K`, `9.2 s` for `150K`, bit-exact warm vs cold).
5. **Supply-Chain & Static Distribution Hygiene**:
   - Single-file `.ik4060` container audited for overlapping spans and trailing bytes past EOF, zero Python/Pickle/Jinja2, statically linked `/MT` + `cudart_static` so Windows users need only a recent NVIDIA driver.

---

## 3. Confirmed Dead Ends on RTX 4060 Ti 16 GB WDDM

- **Spilling MoE experts over PCIe**: Immediately drops throughput below `40 tok/s`; always tighten outer-layer quantization (`NF3_G32`) before spilling a single expert.
- **Uncaptured eager kernel dispatch on Windows WDDM**: Wastes `~8-15 ms/step` in driver submission overhead; keep `INK4060_SINGLE_GRAPH=0` strictly as a diagnostic switch.
- **Holding Vision tower permanently in VRAM**: Costs `~534-600 MiB` (~40K-90K KV tokens) for zero gain on text/code turns.
- **Exceeding the `~15,639 MiB` WDDM eviction cliff or hidden cuBLAS workspace**: Crossing `~15.64 GiB` triggers immediate `~6.5 GB` WDDM host paging (`20x` slowdown). Always bind `cublasSetWorkspace` to a small dedicated buffer (`2 MiB`) and keep steady-state VRAM `<= 15,450 MiB`.
- **Large static shared-memory `s_x` caches (`20-32 KiB`) or runtime-indexed local accumulator arrays in `sm_89` GEMV/MoE**: `32 KiB` static smem caps Ada to 1 block/SM (`8.3%` occupancy), and runtime-indexed `acc[c]` triggers `64 B` local-memory stack-frame spills. Use L1 `__ldg` half2 loads, compile-time unrolled scalar accumulators, and `4x4` coalesced `uint4 __ldcs` bursts (`320B/512B/768B`).
