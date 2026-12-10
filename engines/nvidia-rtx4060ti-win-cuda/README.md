# NVIDIA GeForce RTX 4060 Ti 16 GB (Windows 11 x64 WDDM, Ada `sm_89` CUDA)

Hardware optimization handbook and verified model engines for **NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89` Ada Lovelace, 16 GiB GDDR6 @ 288 GB/s nominal / ~255 GB/s effective, 32 MiB L2 cache, Windows 11 x64 WDDM)**.

*(Experimental compiled fatbin support for RTX 5060 Ti 16 GB `sm_120a` Blackwell native NVFP4 MMA is also included; untested on physical 5060 Ti hardware.)*

## Models on This Hardware

| Model Engine | Quant / KV Pool | Prefill (`2K -> 64K -> 150K`) | Plain 1-Way | Speculative 1-Way | Multi-Way / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [**`inkling2-mini`**](inkling2-mini/README.md) | `12g-tight-dq6-pi + k4v4-g3 (~304K-308K)` | `2,604 -> 2,106 tok/s` (prefill, 3.3K -> 100K cold, 1 stream, HTTP; `150K`: not measured) | `64.74 tok/s` (1 stream, `"draft": false`, hit, 256 out, end to end, HTTP) | `72.31` (cold, 128 out) / `96.37 tok/s` (hit, 256 out); 1 stream, end to end, HTTP | 4 streams, end to end, HTTP: cold `133.81 - 191.00`, hit `149.26 - 198.33 tok/s` (128 / 256 out); pi `sub` `266.33 / 266.45 s`, `sub-long` `432.76 / 433.16 s` wall |
| [**`qwen4-35b-a3b`**](qwen4-35b-a3b/README.md) | `EXL3 2.65bpw + H32-k4v4 (300K 1W / 268K 4W + 200G SSD)` | **`3,513` cold / `4,553` Hot-PLE (`pp2048`), `3,527` (`pp16384`)** | **`86.36 tok/s`** (`+10.9%` vs ExLlamaV3 `77.80`) | **`192.62 tok/s`** avg / **`229.22`** JSON (`ADAPT-TREE`, `+54.8%` vs ExL3 MTP `124.46`, `exact=129/129`) | **`357.6` CLI `W=4` (`296.8` `W=2`, `exact=516/516`) / `309.4` HTTP SSE `C=4` (`33.1 ms` RAM / `483 ms` SSD restart `99.9%` hit, shared `200 GiB` pool with `inkling2-mini`, `0` offload, `0/0` spills)** |

Basis of `qwen4-35b-a3b` row: [`qwen4-35b-a3b/BENCHMARKS.md`](qwen4-35b-a3b/BENCHMARKS.md), strict interleaved `A B B A A B` on 2026-12-10 vs ExLlamaV3 `v1.7.1` (`64K` max safe KV) across `pp2048`, `pp16384`, and `code_edit`/`json_tool`/`prose_tech` (`tg128`), plus Wave S2/S3 dynamic `W*(K+1)<=16` + per-stream Suffix CLI (`296.82` `W=2`, `340.45` `W=3`, `357.56 tok/s` `W=4`, `exact=516/516`, `>2K` sparse QSA `plain_w2=25/25` & `mtp_w2=25/25`), `544 MiB` Hot-PLE RAM cache (`3,958 -> 4,553 tok/s` `pp2048`, `0.01 ms` NVMe wait; `3,481` cold with `QWEN4_PLE_RAM_MIB=0`), and live Win32 OpenAI HTTP SSE server with 3-tier `VRAM <-> RAM <-> Shared 200 GiB SSD` prefix cache (compatible with `inkling2-mini`'s `kv_cache` pool, IEEE CRC32 + model fingerprint, `exact_vs_ram=True` across full restart) + async `StreamOutbox` (`168.54 tok/s` `C=1`, `309.36 tok/s` `C=4` decode, `274.99` e2e, `33.1 ms` warm TTFT, `15,492 MiB` VRAM, `0` offload, `0/0` spills).

Basis of the `inkling2-mini` row: [`scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json`](../../scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json) (`speed.http_measure`), measured on 2026-12-10 with the HTTP measure (Protocol H of [`docs/BENCHMARK_STANDARD.md`](../../docs/BENCHMARK_STANDARD.md)) on the final exe `737E4EB3` (build `nl-integ9-h2` of `c9485b7`) with the production start configuration, one run for each cell.
- Measure: a new test server and a new SSD cache directory for each run, client on the server host (loopback), streamed `POST /v1/chat/completions`, greedy. End to end = all output tokens / client wall time (prefill included). Prefill tok/s = new prompt tokens / server prefill time.
- Session cells: pi `sub` (67 requests, contexts 12K..50K) and pi `sub-long` (contexts up to 176K active), wall time of the session, two runs; the same text as the exe before in 67 of 67 turns.
- Quality gate of the final exe: PASS (partial); L0 ctest 27 of 27, L1 NLL delta `-0.00136` on 1,024 tokens (limit `0.015`), L2 exact greedy match 4 of 4, L3 pass (partial).
- KV pool: `303,616..307,984` tokens at the start of the test servers of 2026-12-10 (the pool is sized from the free VRAM at each start).
- The CLI numbers of before 2026-12-10 are history (`history_cli_measure` of the scorecard and the last section of the engine README), not comparable with the HTTP measure.

---

## 1. Empirically Measured Hardware Characteristics

- **Compute vs. Bandwidth Asymmetry**: Ada `sm_89` has large BF16 Tensor Core compute (`48.6 TFLOPS` measured mma peak with FP32 accumulate at an SM clock of `2.80 GHz`) paired with a relatively narrow `128-bit` GDDR6 memory bus (`288 GB/s` nominal, `~255 GB/s` effective streaming), bridged by a large **`32 MiB` L2 cache**.
  - **Prefill** flies (`2,106 - 2,706 tok/s` at `100K - 15K`, `inkling2-mini`, HTTP measure, cold) as long as GEMMs stay Tensor Core-bound and avoid PCIe weight spilling.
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
   - Use lookup-table decode in `m16` MoE kernels (`NVFP4`: `215 -> 236 GB/s`, `NF3`: `150 -> 198 GB/s`) and small-M Tensor Core verify kernels so verifying `4 x 4 = 16` speculative rows amortizes all 48 visits of dense Q6 + MoE weights (`inkling2-mini`: `191.00` cold / `198.33 tok/s` hit, 4 streams, end to end with prefill, HTTP measure).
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
