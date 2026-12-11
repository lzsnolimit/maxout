# Benchmarks: Qwen4-35B-A3B on RTX 4060 Ti 16 GB (Windows CUDA `sm_89`)

All `[M]` measurements below were collected on the target host:
- **GPU**: NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89`, `34` SMs, `288 GB/s [C]` GDDR6 nominal / `~250-255 GB/s [M]` sustained streaming, `48.6 TFLOPS [C]` FP16->FP32 MMA / `97.2 TFLOPS [C]` FP16->FP16 MMA, `32 MiB` L2, `16,379.4 MiB [M]` total VRAM, WDDM eviction cliff `~15,639 MiB [C]`)
- **Host**: Windows 10/11, `15.9 GB [M]` system RAM, local NVMe SSD (`C:\`, `~64K` random 4KB IOPS ceiling)
- **Model**: `turboderp/Qwen4-35B-A3B-exl3 @ 2.65bpw_h4_ng8` (40 layers = 30 GDN + 10 QSA, 256 MoE experts Top-8, `1207` MTP head, `19.37 GiB` NG8 PLE N-gram table)
- **Toolchain**: CUDA `13.2`, MSVC VS2022 `17.14`, Ninja, `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89`

---

## 1. Strict Interleaved `A B B A A B` End-to-End A/B (Single GPU Window)

- **A**: Generic ExLlamaV3 `v1.7.1` with `EXL3_NGRAM_STREAM=1` and its maximum safe full-VRAM `k4v4` KV pool (**`65,536` tokens**, `14,753.0 MiB [M]`).
- **B**: `maxout` native CUDA `sm_89` Wave P20 with **`300,032` trunk + `4,096` MTP full-VRAM `k4v4` KV pool** (`15,502.4-15,504.5 MiB [M]`, `0 MiB` weight offload, `0 MiB` PLE RAM/VRAM cache, `Host RSS = 258.5 MiB [M]` at load).
- **Workloads**:
  - **Prefill (`pp2048`, `pp16384`)**: Identical synthetic prompt IDs `2610 + (i % 500)` after a 256-token warmup.
  - **Decode (`tg128`)**: Identical 3-prompt greedy suite (`code_edit`, `json_tool`, `prose_tech`) comparing Plain 1-way, `1207` MTP `K=4`, and `maxout` lossless `ADAPT-TREE` (`T in {5, 7, 9}`).

### Raw Interleaved Trials (`[M]`)

| Trial | Engine (KV Pool) | `pp2048` (`tok/s`) | `pp16384` (`tok/s`) | Plain AVG (`tok/s`) | MTP `K=4` AVG (`tok/s`) | Lossless `ADAPT-TREE` (`code` / `json` / `prose` -> **AVG**) |
|---|---|---:|---:|---:|---:|---:|
| `A1` | ExLlamaV3 (`64K`) | `2,662.16` (`wall 2,473`) | `3,136.35` | `78.26` | `125.47` (`126.2 / 154.0 / 96.2`) | - |
| `B1` | maxout (`300K`) | **`3,536.91`** (`prof 3,578.9`) | **`3,417.92`** | **`86.36`** | **`182.83`** (`171.4 / 215.1 / 162.0`) | **`181.77 / 229.22 / 167.94` -> `192.98`** (`exact=129/129`) |
| `B2` | maxout (`300K`) | **`3,512.96`** | **`3,415.74`** | **`86.47`** | **`182.23`** (`170.9 / 214.8 / 161.0`) | **`181.23 / 228.22 / 167.77` -> `192.41`** (`exact=129/129`) |
| `A2` | ExLlamaV3 (`64K`) | `2,686.96` (`wall 2,491`) | `3,130.24` | `77.46` | `124.26` (`124.9 / 152.8 / 95.1`) | - |
| `A3` | ExLlamaV3 (`64K`) | `2,581.62` (`wall 2,398`) | `3,128.63` | `77.69` | `123.64` (`123.2 / 151.9 / 95.8`) | - |
| `B3` | maxout (`300K`) | **`3,427.77`** | **`3,418.10`** | **`86.06`** | **`182.49`** (`170.7 / 215.1 / 161.7`) | **`180.73 / 228.72 / 167.99` -> `192.48`** (`exact=129/129`) |

### Summary (`[M]`)

| Mode | ExLlamaV3 (`64K` KV) Mean / Median | **maxout (`300K` KV) Mean / Median** | Delta (Mean / Median) | Overlap? |
|---|---:|---:|---:|---|
| **Prefill `pp2048` (wall)** | `2,643.58` / `2,662.16 tok/s` (`wall 2,454`) | **`3,492.55` / `3,512.96 tok/s`** (profile `3,578.9`, pure GPU `4,575.5`) | **`+32.1%` / `+32.0%`** (`1.42x` wall) | None (`min B = 3,428 > max A = 2,687`) |
| **Prefill `pp16384` (wall)** | `3,131.74` / `3,130.24 tok/s` | **`3,417.25` / `3,417.92 tok/s`** | **`+9.1%` / `+9.2%`** | None (`min B = 3,416 > max A = 3,136`) |
| **Plain 1W (`tg128` avg)** | `77.80` / `77.69 tok/s` | **`86.30` / `86.36 tok/s`** | **`+10.9%` / `+11.2%`** | None (`min B = 86.06 > max A = 78.26`) |
| **`1207` MTP `K=4` (`tg128` avg)** | `124.46` / `124.26 tok/s` | **`182.52` / `182.49 tok/s`** | **`+46.6%` / `+46.9%`** | None (`min B = 182.23 > max A = 125.47`) |
| **Lossless Best (`ADAPT-TREE` `T in {5,7,9}`)** | `124.46` / `124.26 tok/s` (ExL3 MTP4) | **`192.62` / `192.48 tok/s`** (`229.2` JSON peak) | **`+54.8%` / `+54.9%`** (`2.48x` vs ExL3 Plain) | None (`min B = 192.41 > max A = 125.47`) |
| **Full-VRAM KV Capacity** | `65,536` tokens (`14,753 MiB`) | **`300,032 + 4,096` (`15,502 MiB`)** | **`4.58x` larger** | ExLlamaV3 cannot fit `300K` |

---

## 2. Wave-by-Wave HLO Progression (`[M]`, `300,032` Full-VRAM KV, `0 MiB` Offload)

| Wave | Key Architectural / Kernel Change | `pp2048` (`tok/s`) | Plain 1W (`tok/s`) | Best Lossless Decode (`tok/s`) | 40L `cos_sim` / `KL_div` | VRAM (`MiB`) |
|---|---|---:|---:|---:|---:|---:|
| `v0` | Initial native CUDA port | - | `40.44` | - | - | `15,450` |
| `Wave 4i` | 4x4 coalesced burst EXL3 + unique-expert MoE + 3-graph MTP `K=4` | `150.6` (`step=8`) | `81.47` | `137.76` (`K=4`) | `0.951` / `0.110` | `15,450` |
| `Wave P1-P13` | Native `sm_89` EXL3 `128x128` TC GEMM + `NC=4` Batched-128 WY-GDN + `BQ=8` QSA FA2 + `C=1024` MoE MMA + async NVMe PLE | `3,493` (prof `3,576`) | `85.8` | `164.0` (`K=4`) | `0.983` / `0.040` | `15,511` |
| `Wave P14+D7b` | Lossless Dynamic Tree Verify (`TREE T=9`) + 3-stage overlapped Direct-NVMe PLE prefetch | `3,493` (prof `3,576`) | `86.2` | `172.32` (`TREE T=9`) | `0.983` / `0.040` | `15,511` |
| `Wave P15+D8` | Alias `d_spec_gdn_qkv/conv` into `d_pf_streams_` (`-8.4 MiB`) + unified `m16` TC HC/Router + masked `lm_head` + `M=2/3` batched MTP beam | `3,539` (prof `3,620`*) | `86.4` | `175.55` (`TREE T=9`) | `0.983` / `0.040` | `15,502` |
| `Wave P17-P19` | `128x128` exact FP32 on `K=4096` + QSA `ldmatrix` & Split-K + GDN WY `ldmatrix` + `ADAPT-TREE` (`T in {5,7,9}`) | `3,433` (prof `3,582`) | `86.28` | `185.58 - 193.31` | **`0.985` / `0.016`** | `15,502` |
| **`Wave P20`** | **Hierarchical `K=128` FP16->FP32 fused `hc_down_silu_mma_prefill_kernel` + full `A B B A A B` verification** | **`3,513` (prof `3,579`, GPU `4,576`)** | **`86.36`** | **`192.62` (`229.2` JSON, `exact=129/129`)** | **`0.983` / `0.037`** (`greedy32=32/32`) | **`15,502`** |

---

## 3. Final Per-Node Prefill & Decode Roofline Profiles (`[M]`, Wave P20)

### 3.1 `pp2048` Per-Node Prefill Profile (`1024 + 1024` Chunks, `B1 [M]`)

| Node | Measured `ms [M]` | Share | Notes |
|---|---:|---:|---|
| `moe_routed` | `144.83 ms` | `25.3%` | 40 layers, `C=1024` grouped EXL3 `K=2.5` Tensor Core MMA |
| `ple_nvme` (wait) | `124.64 ms` | `21.8%` | Exposed Chunk-0 NVMe read (budget GALAX C: SSD `64K` IOPS ceiling); Chunk-1+ `100%` hidden |
| `hc` | `85.11 ms` | `14.9%` | 81 mixers: `hc_down_silu_mma_prefill` (hierarchical `K=128` FP16->FP32) + `hc_up_collapse_mma_prefill` (FP32) |
| `gdn_proj` | `82.91 ms` | `14.5%` | 30 layers: `128x128` EXL3 TC GEMM (FP16 `K<=2048`, exact FP32 `K=4096`) |
| `gdn_rec` | `52.98 ms` | `9.3%` | 30 layers: `NC=4` Batched-128 WY-GDN + `ldmatrix.x4` FP32 state loop |
| `qsa_attn` | `30.15 ms` | `5.3%` | 10 layers: `BQ=8` GQA 8:1 dense FA2 (`ldmatrix.x4` + Split-K across `dh=0/1`) |
| `qsa_proj` | `26.27 ms` | `4.6%` | 10 layers: `128x128` EXL3 TC GEMM + fused Q/K/V prep & H32 `k4v4` KV write |
| `moe_shared` | `17.00 ms` | `3.0%` | 40 layers `K=6.0` `C=1024` EXL3 TC GEMM |
| `moe_router` + `ple_gpu` + `lm_head` + `embed` | `8.34 ms` | `1.5%` | `3.62 + 3.49 + 0.91 + 0.32 ms` |
| **TOTAL (`pp2048` incl. Chunk-0 NVMe)** | **`572.24 ms`** | **`100%`** | **`3,578.92 tok/s [M]`** (Pure GPU **`447.60 ms = 4,575.5 tok/s [M]`**) |

### 3.2 Lossless `ADAPT-TREE` (`T in {5,7,9}`) Phase Breakdown & GDDR6 Roofline (`B1 [M]`)

| Phase / Metric | Measured `ms/round [M]` | Hardware Roofline Notes |
|---|---:|---|
| `draft (adapt MTP, active-vocab masked)` | `2.651 ms` | `L1=3` primary + confidence-gated Phase-2 (`T=5`: `0` steps, `T=7`: `1x M=2` beam, `T=9`: `4-5` linear) |
| `verify (T in {5, 7, 9}, 2-Graph + async PLE)` | `16.635 ms` | Real GDDR6 traffic: `T=5` `3.53 GB` (`14.1 ms` @ `250 GB/s`), `T=7` `3.96 GB` (`15.8 ms`), `T=9` `4.35 GB` (`17.4 ms`) -> **`~99%` of sustained GDDR6 peak [C]** |
| `mtp_kv refresh` | `0.195 ms` | Batched trunk-state refresh (`index_qk_proj` elided for 4K MTP ring) |
| `commit (GDN + PLE)` | `0.414 ms` | 3-launch all-30-layer GDN + PLE state commit |
| **TOTAL / round (`code_edit` profile)** | **`19.896 ms`** | **3-prompt suite mean: `192.62 tok/s [M]` (`json_tool` `229.22 tok/s [M]`, `exact = 129/129`)** |

*Roofline note*: With Verify already at `~99%` of RTX 4060 Ti's sustained `250 GB/s` GDDR6 bandwidth (`288 GB/s` nominal), `192.62 tok/s` AVG (`229.22 tok/s` JSON) is bounded by the physical GDDR6 weight traffic (`~4.0 GB/round`) and the lossless acceptance entropy of the `1207` MTP drafter (`3.20 - 4.85 tok/rd`).

---

## 4. Quality, Parity, Spill & Fallback Verification (`[M]`)

1. **Zero Register Spills (`ptxas_check.cmd`)**: **`0 bytes spill stores, 0 bytes spill loads`** across every kernel in `exl3_gemv_gemm.cu` and `qwen4_ops.cu` (`hc_down_silu_mma_prefill_kernel`: `68 regs`, `27,648 B` smem -> `3 blocks/SM`; `gdn_wy_state_loop_chunks_kernel`: `168 regs`, `31,744 B` smem -> `3 blocks/SM`).
2. **Unit Parity Suite (`test_exl3_dq_parity.exe`)**: **`[PASS]`**
   - EXL3 `M=1..128` (`K=2.5, 4.0, 6.0`): `max_abs <= 9.77e-4`, `rel_rms <= 2.38e-3`
   - EXL3 `K=4096` (`layer0.gdn.out_proj`, `layer3.qsa.o_proj`, `M=128, 207`): `max_abs = 2.44e-4`, `rel_rms = 4.35e-4`
   - Hyper-Connection (`M=1, 5, 40, 207`, incl. Wave P20 `hc_down_silu`): `mixed_max_abs <= 3.91e-3`, `post_max_abs <= 8.87e-4`
   - Dense QSA Prefill TC (`T=207` vs exact `T=1` scalar): `max_abs = 4.88e-4`
   - MoE Prefill (`T=40`) & Verify Grouped (`M=5`) vs `M=1`: `prefill_max_abs = 2.43e-5`, `verify_max_abs = 0`
   - Direct-NVMe PLE (`FILE_FLAG_NO_BUFFERING`) & `300,032`-token `k4v4` KV pool (`1,841 MiB`): `[OK]`
3. **40-Layer End-to-End Parity vs ExLlamaV3 (`exl3_ref_code_edit.bin`, `T=207`)**:
   - `top1`: `ref = 760 (18.406)`, `ours = 760 (18.156)` (**MATCH**)
   - Logits: **`cos_sim = 0.982715 [M]`**, **`KL_div = 0.037442 [M]`**, `max_abs = 2.1504`
   - Greedy 32-token rollout: **`greedy32 = 32/32 [M]`** (`ref[:10] == ours[:10]`)
   - Lossless Speculative Parity: **`exact = 129/129 [M]`** vs Plain 1W on ALL 3 prompts across ALL modes (`K=4, 5, 6, 8`, `TREE T=9`, `ADAPT-TREE`)
4. **Runtime Kernel Counters (`B1` full suite + prefill)**:
   - `gemv_fast = 40,771`, `gemm_recon_cublas = 0`, `moe_fused = 2,457`, `ref_fallbacks = 0` (`100%` native EXL3 kernels, zero fallback).

---

## 5. Wave S1: 4-Way Fused Concurrent Serving, Win32 OpenAI HTTP SSE Server & CoW Prefix Cache (`[M]`)

Measured on the exact same fixed hardware (`RTX 4060 Ti 16 GB`, `15.9 GB` RAM, `C:` GALAX 250 GB NVMe, `0 MiB` weight offload) with `max_slots = 4` (auto-sized full-VRAM KV pool `267,776` trunk + `4,096` = `4 x 1,024` isolated MTP rings -> `total_vram_used = 15,492.4 - 15,494.5 MiB [M]`, `0/0` register spills across all 9 new multi-slot kernels):

### 5.1 4-Way CLI Exactness & Aggregate Throughput (`qwen4_cuda_bench.exe --bench-4way --gen 128`, `[M]`)

| Mode (`max_slots=4`, `267,776 + 4,096` KV) | Aggregate (`tok/s`) | Per-Stream (`tok/s`) | Avg `tok/rd/stream` | Exact Parity vs 1-Way Ref | Notes |
|---|---:|---:|---:|---|---|
| **Fused Plain `W=2` (`M=2`)** | `147.84` | `73.92` | `1.00` | **`258/258` (`100%`)** | `13.53 ms/step`, 2-Graph CUDA Graph |
| **Fused Plain `W=4` (`M=4`)** | **`233.26`** | `58.31` | `1.00` | **`516/516` (`100%`)** | `17.15 ms/step`, `2.70x` Plain 1W |
| **Fused Lossless `1207` MTP `K=3` (`W=1`, `M=4`)** | `176.72` | `176.72` | `2.91` (`63.6%`) | **`129/129` (`100%`)** | Single-slot multi-W path |
| **Fused Lossless `1207` MTP `K=3` (`W=2`, `M=8`)** | **`286.60`** | **`143.30`** | `3.19` (`73.1%`) | **`258/258` (`100%`)** | 3-Graph (`draft` + `verify_a/b`) |
| **Fused Lossless `1207` MTP `K=3` (`W=3`, `M=12`)** | **`328.24`** | `109.41` | `3.06` (`68.8%`) | **`387/387` (`100%`)** | Zero-spill `m16` TC verify |
| **Fused Lossless `1207` MTP `K=3` (`W=4`, `M=16`)** | **`342.53`** | **`85.63`** | `2.83` (`61.0%`) | **`516/516` (`100%`)** | **`3.97x` Plain 1W** (`2.75x` ExL3 MTP4) |
| **CoW Hybrid Prefix Checkpoint (`59` tok prefix)** | `export 20.20 ms` | `restore 13.31 ms` | `61.6 MiB/ckpt` | **`49/49` (`100%`)** | `free_pages = 16,736/16,736` (`0` leak) |

### 5.2 Live Win32 OpenAI HTTP SSE Server (`qwen4_cuda_server.exe --max-slots 4 --prefix-ram-mib 1536`, `[M]`)

- **Memory Footprint**: Startup `VRAM = 15,492.4 / 16,379.4 MiB`, `Host RSS = 290.3 MiB`; after 14 requests & 5 cached checkpoints (`307.9 MiB` prefix RAM), steady `VRAM = 15,572.4 MiB` (`< 15,639 MiB` WDDM cliff), `Host RSS = 1,017.3 MiB` (`< 1.0 GiB` on 16 GB host).
- **`C=1` Streaming SSE (`ADAPT-TREE` + Warm CoW Prefix Hit `125/130`)**: **`TTFT = 34.0 ms [M]`**, `decode = 145.95 tok/s [M]`, `e2e = 140.51 tok/s [M]`, `finish = length`.
- **`C=4` Concurrent Streaming SSE (Fused `4x4` MTP `K=3` + Warm Prefix Hits `[125, 125, 131, 121]`)**: **`agg_decode = 282.82 tok/s [M]`**, **`agg_e2e = 253.53 tok/s [M]`** (`512` tok in `2.019 s`), **`avg_ttft = 132.3 ms [M]`**, **`stream0_exact_vs_c1 = True`** (bit-exact parity between `C=1` ADAPT-TREE and `C=4` Fused MTP `K=3`).
- **`C=4` Concurrent Sampled SSE (`temperature = 0.7`, `32` tok x 4)**: **`agg_e2e = 158.06 tok/s [M]`** (`128` tok in `0.810 s`, `14/14` completed, `0` failed).

---

## 6. Wave S2: Hot-PLE RAM Cache, Dynamic `W*(K+1)<=16` + Per-Stream Suffix, Warm-MTP Checkpoints & Async `StreamOutbox` (`[M]`)

Measured on the exact same fixed hardware (`RTX 4060 Ti 16 GB`, `15.9 GB` RAM, `C:` GALAX 250 GB NVMe, `0 MiB` weight offload, `0 MiB` extra VRAM, `0/0` register spills):

### 6.1 Cold vs Bounded-RAM Hot-PLE Prefill (`300,032 + 4,096` KV, `15,502.4 MiB [M]` VRAM, `[M]`)

| Prefill Workload (`1024`-tok chunks) | Mode (`QWEN4_PLE_RAM_MIB`) | First-Pass Wall (`tok/s`) | Warm Profiled (`tok/s`) | `ple_nvme` Wait | PLE Cache Hits / NVMe Reads | Host RSS (`MiB`) |
|---|---|---:|---:|---:|---|---:|
| **`pp2048`** | Cold (`=0`, `0 MiB` RAM) | `3,481.49` (`0.588 s`) | `3,616.23` (`566.33 ms`) | `124.19 ms` | `0 / 20,117` | `258.6` -> `589.1` |
| **`pp2048`** | **Hot-PLE (default `544 MiB` RAM)** | **`3,957.77`** (`0.517 s`) | **`4,553.44`** (`449.77 ms`) | **`0.01 ms`** | **`12,089 / 8,028`** (`60.1%` 1st pass) | `802.4` -> `1,132.5` |
| **`pp16384`** | **Hot-PLE (default `544 MiB` RAM)** | **`3,472.64`** (`4.718 s`) | **`3,527.17`** (`4,645.08 ms`) | **`0.06 ms`** | **`124,019 / 8,084`** (`93.9%` hits!) | `802.8` -> `1,132.6` |

*Transparency note*: Warm `pp2048` (`4,553.44 tok/s [M]`) reaches **`99.5%`** of the `4,575.5 tok/s [M]` pure-GPU roofline (`1.72x` ExLlamaV3 `2,643.6 tok/s [M]`). Setting `QWEN4_PLE_RAM_MIB=0` disables the `544 MiB` direct-mapped cache and reproduces the `0 MiB`-PLE cold baseline (`3,481.49 tok/s [M]`).

### 6.2 Dynamic `W*(K+1)<=16` + Per-Stream Suffix CLI (`qwen4_cuda_bench.exe --bench-4way --gen 128`, `[M]`)

| Mode (`max_slots=4`, `267,776 + 4,096` KV) | Wave S1 (`tok/s`) | **Wave S2 (`tok/s`)** | Per-Stream (`tok/s`) | Avg `tok/rd/stream` | Exact Parity vs 1W Ref | Delta vs S1 |
|---|---:|---:|---:|---:|---|---:|
| **Fused Plain `W=2` (`M=2`)** | `147.84` | **`152.67`** | `76.34` | `1.00` | **`258/258` (`100%`)** | `+3.3%` |
| **Fused Plain `W=4` (`M=4`)** | `233.26` | **`246.58`** | `61.64` | `1.00` | **`516/516` (`100%`)** | `+5.7%` |
| **Dynamic `MTP W=1 K=4` (+Suffix, `M=5`)** | `176.72` (`K=3`) | **`181.32`** | `181.32` | `3.15` (`53.7%`) | **`129/129` (`100%`)** | `+2.6%` |
| **Dynamic `MTP W=2 K=5` (+Suffix, `M=12`)** | `286.60` (`K=3`) | **`296.82`** | **`148.41`** | `3.82` (`56.3%`) | **`258/258` (`100%`)** | **`+3.6%`** (`+19.6%` vs `1207` S1 `K=3` `tok/rd`) |
| **Dynamic `MTP W=3 K=4` (+Suffix, `M=15`)** | `328.24` (`K=3`) | **`340.45`** | `113.48` | `3.36` (`58.9%`) | **`387/387` (`100%`)** | **`+3.7%`** |
| **Dynamic `MTP W=4 K=3` (+Suffix, `M=16`)** | `342.53` (`K=3`) | **`357.56`** | **`89.39`** | `2.73` (`57.8%`) | **`516/516` (`100%`)** | **`+4.4%` (`4.14x` Plain 1W)** |
| **Warm-MTP CoW Prefix Ckpt (`59` tok)** | `61.60 MiB`, `mtp_pos=0` | **`61.62 MiB`, `mtp_pos=58`** | `restore 13.36 ms` | `export 22.16 ms` | **`49/49` (`100%` via ADAPT-TREE)** | `free_pages = 16,736/16,736` (`0` leak) |

### 6.3 Live Win32 OpenAI HTTP SSE Server (`Warm-MTP Checkpoints + Async StreamOutbox`, `[M]`)

- **Memory Footprint**: Ready `VRAM = 15,492.4 / 16,379.4 MiB`, `Host RSS = 834.1 MiB` (incl. `544 MiB` Hot-PLE cache); after 14 requests & 5 warm-MTP checkpoints (`308.3 MiB` prefix RAM, `11,718` PLE RAM hits vs `14,618` NVMe reads), steady `VRAM = 15,578.4 MiB` (`< 15,639 MiB` WDDM cliff), `Host RSS = 1,565.0 MiB` (`< 1.53 GiB` on `15.9 GB` host).
- **`C=1` Streaming SSE (`ADAPT-TREE` + Warm-MTP Prefix Hit `125/130`)**: **`TTFT = 33.1 ms [M]`**, **`decode = 168.54 tok/s [M]`** (`+15.5%` vs Wave S1 `145.95`), **`e2e = 161.50 tok/s [M]`**, `finish = length`.
- **`C=4` Concurrent Streaming SSE (`Fused 4x4 MTP + Async StreamOutbox + Warm-MTP Prefix Hits [125, 125, 131, 121]`)**: **`agg_decode = 309.36 tok/s [M]`** (`+9.4%` vs Wave S1 `282.82`), **`agg_e2e = 274.99 tok/s [M]`** (`512` tok in `1.862 s`, `+8.5%` vs `253.53`), **`avg_ttft = 129.6 ms [M]`**, **`stream0_exact_vs_c1 = True`**.
- **`C=4` Concurrent Sampled SSE (`temperature = 0.7`, `32` tok x 4)**: **`agg_e2e = 164.44 tok/s [M]`** (`128` tok in `0.778 s`, `14/14` completed, `0` failed).

---

## 7. Wave S3: 3-Tier `VRAM <-> RAM <-> Shared 200 GiB NVMe SSD` Prefix Cache & Claude Code Multi-Turn Persistence (`[M]`)

Designed for multi-turn agentic workloads (Claude Code / pi) and **100% compatible with `inkling2-mini`'s shared `200 GiB` `kv_cache` pool** (`--ssd-cache-dir <root> --ssd-cache-gb 200`):
- **Namespace & Interop**: Qwen4 writes atomic `.bin` checkpoints under `<root>/q4_<hex16(model_fp)>/q4_<hex16(tok_hash)>_<len>.bin` (preserving all 10 trunk QSA `k4v4` + BF16 `PK` pages at `6.25 KiB/tok`, exact FP32/FP16 GDN/PLE recurrent states at `61.6 MiB`, and warm MTP KV ring), while scanning sibling `<other_ns>/*.bin` files as `FOREIGN` entries in the shared global LRU budget (with a `>= 4 GiB` drive free-space reserve).
- **Zero-Stall Async Writer + Integrity**: Dedicated background `ssd_writer_thread` (bounded queue `<= 2`, pre-write budget check & LRU eviction, atomic `MoveFileExW` replace, full IEEE 802.3 CRC32 + model/quant/KV-layout fingerprint validation); queue mutex is released during SSD restore.
- **Multi-Chunk Prefill Stability Fix**: Double-buffered `PleBatch` (`ple_hold[2]` + `cudaEvent_t`) eliminates async H2D host-buffer lifetime races on multi-chunk `> 1024`-token prefills (`> 2K` sparse QSA parity jumped to **`plain_w2 = 25/25`**, **`mtp_w2 = 25/25 [M]`**).

### Real RTX 4060 Ti 16 GB Verification (`[M]`)

| Verification Test (`[M]`) | Result | Key Metrics |
|---|---|---|
| **CLI `[SSD-CKPT]` Round-Trip (`59` tok -> wipe RAM/VRAM -> reload -> `ADAPT-TREE`)** | **`PASS`** | `file = 62.01 MiB`, `write = 184-213 ms`, `load = 193-248 ms`, `mtp_pos = 58`, **`exact = 49/49` (`100%`)**, **`crc_reject = PASS`**, `free_pages = 16,736/16,736` (`0` leak) |
| **CLI `>2K` Sparse QSA Multi-Way Parity (`pos = 2,858`)** | **`PASS`** | **`plain_w2 exact = 25/25`**, **`mtp_w2 exact = 25/25`**, `free_pages = 16,736/16,736` |
| **Live Server Full Kill & Restart (`1,279`-tok Claude Code Multi-Turn, `180 MiB` Shared Pool)** | **`PASS`** | Discovered & globally LRU-evicted older `60 MiB` sibling `inkling2` `.bin` (`foreign_files: 1 -> 0`); after full server kill & restart: **`ssd_cache.hits = 1`**, `cached = 1,252/1,279` (`97.9%`), **`exact_vs_ram = True`**, `VRAM = 15,522.4 MiB`, `RSS = 1,385.2 MiB` |
| **Live Server Full Kill & Restart (`3,613`-tok Claude Code Multi-Turn, `180 MiB` Shared Pool)** | **`PASS`** | Cold `TTFT = 1,629.2 ms` -> RAM-hit `41.5 ms` -> **full restart SSD-hit `483.3 ms`** (`cached = 3,608/3,613 = 99.86%`, `VRAM = 15,492.4 MiB`, `RSS = 928.2 MiB`) |

---

## 8. Wave S4: Full `> 2,048` Long-Context CUDA Graphs + Unlocked `ADAPT-TREE` + Deterministic Top-512 & Exact Lossless Stochastic Rejection Sampling (`[M]`)

Measured on the exact same fixed hardware (`RTX 4060 Ti 16 GB`, `15.9 GB` RAM, `C:` GALAX 250 GB NVMe, `0 MiB` weight offload, `0 MiB` extra VRAM, **`0/0` register spills across all `208` kernels** via `ptxas_check.cmd`):
- **Graph-Safe Deterministic `> 2,048` Sparse QSA**: Replaced `atomicAdd` Top-512 selection with exact 32-bit ordered-`uint32` binary search + warp-ballot prefix-sum emission (`qsa_select_topk_det_block`, strictly ascending `b_0 < ... < b_511`, lowest-index tie breaking, zero `atomicAdd`), added persistent static-grid device-position indexer kernels (`qsa_indexer_score/select_topk_{devpos,tree_devpos,multi_w}_kernel`, early-exit when `kv_len <= 2048`), unified warp-striped sparse attention, fixed `kind < 22` `__syncthreads()` divergence UB across all QSA Q-prep kernels, and unlocked static CUDA Graphs + `C=1` `ADAPT-TREE` across `0..268K/300K` contexts.
- **Exact Lossless Stochastic Speculative Rejection Sampling (`temperature > 0`)**: Implemented Leviathan et al. 2023 acceptance `min(1, p(x)/q(x))` + exact residual resampling `norm(max(0, p - q))` directly on GPU (`compute_sampling_probs_f16_kernel` 38 regs, `mtp_sample_draft_step_multi_w_kernel` 56 regs, `spec_verify_reject_multi_w_kernel` 102 regs, 256 threads/block, `0/0` spills) using zero-extra-VRAM phase-aliased views in `d_pf_streams_ [17..32 MiB)` and `d_pf_union_ [0..12 MiB)`. Supports `C=1` and `C=2..4` fused `1207` MTP + per-stream Suffix delta drafting with zero host logit copies.

### 8.1 Unit Parity, Deterministic Top-512 & Monte Carlo Rejection-Sampling TVD (`test_exl3_dq_parity.exe`, `[M]`)

| Test (`test_exl3_dq_parity.exe`, `0/0` spills across `208` kernels) | Result | Measured Metric (`[M]`) |
|---|---|---|
| **Deterministic QSA Top-512 (`valid_blocks=4096` with ties)** | **`PASS`** | `ascending=OK`, `cpu_exact=OK`, `devpos_10x_det=OK` |
| **GPU vs CPU `compute_sampling_probs` (`V=248,320`, `t=0.7, top_p=0.95`)** | **`PASS`** | `max_abs = 7.451e-09`, `L1 = 3.586e-08`, `sum = 1.000000` |
| **GPU vs CPU `compute_sampling_probs` (`top_k=40, min_p, top_p`)** | **`PASS`** | `max_abs = 1.490e-08`, `L1 = 4.470e-08`, `sum = 1.000000` |
| **GPU vs CPU `compute_sampling_probs` (rep/pres/freq penalties)** | **`PASS`** | `max_abs = 1.490e-08`, `L1 = 4.703e-08`, `sum = 1.000000` |
| **GPU vs CPU `compute_sampling_probs` (`temp=3.5`, `>2048`-cand fallback)** | **`PASS`** | `max_abs = 1.616e-06`, `L1 = 3.167e-04`, `sum = 1.000000` |
| **GPU vs CPU `compute_sampling_probs` (`pen_5000`, `5,000` distinct IDs)** | **`PASS`** | `max_abs = 7.451e-09`, `L1 = 4.377e-08`, `sum = 1.000000` |
| **Runner `>4096` Distinct Penalized IDs Exact Fallback (`5,035` IDs)** | **`PASS`** | `exact = 8/8` vs host `sample_logits_host`, `fallback_acc = 0`, `free_pages = 16,736/16,736` |
| **Monte Carlo Rejection Sampling TVD (Stochastic `200K` trials)** | **`PASS`** | `TVD = 0.00158`, `max_diff = 0.00116`, `acc = 0.7894` (exact `0.7900`) |
| **Monte Carlo Rejection Sampling TVD (Suffix-Delta `200K` trials)** | **`PASS`** | `TVD = 0.00220`, `max_diff = 0.00089`, `acc = 0.3505` (exact `0.3500`) |
| **End-to-End Production Kernels MC-TVD (`W=4`, `8,000` samples)** | **`PASS`** | `TVD = 0.00782`, `max_diff = 0.00509`, `acc = 0.7040` (exact `0.7018`), `cuda_ok = 1` |

### 8.2 Long-Context Eager (`QWEN4_CUDA_GRAPH=0`) vs Wave S4 Full CUDA Graph (`--bench-long-ctx`, `max_slots=4`, `gen=64`, `[M]`)

All decode modes start from a shared prefilled `SlotCheckpoint` at each context length (`2,800`, `8,192`, `16,384` tokens; `267,776` trunk + `4,096` MTP full-VRAM KV, `free_pages = 16,736/16,736` (`0` leaks), `VRAM = 15,560.4 MiB < 15,639 MiB` WDDM cliff):

| Context | Decode Mode | Eager (`GRAPH=0`, `[M]`) | **Wave S4 Graph (`GRAPH=1`, `[M]`)** | Speedup | Parity / Determinism (`GRAPH=1`) |
|---|---|---:|---:|---:|---|
| **`2,800` tok** | Plain 1W | `43.07 tok/s` (`23.22 ms`) | **`76.46 tok/s`** (`13.08 ms`) | **`+77.5%`** | Reference |
| **`2,800` tok** | `1207` MTP `K=4` | `64.12 tok/s` (`2.29/rd`) | **`121.03 tok/s`** (`2.31/rd`) | **`+88.8%`** | **`exact = 65/65`** |
| **`2,800` tok** | `ADAPT-TREE` (`C=1`) | `65.43 tok/s` (fallback) | **`116.36 tok/s`** (`2.31/rd`) | **`+77.8%`** | **`exact = 65/65`, `run1 == run2` (`68/68`)** |
| **`2,800` tok** | Sampled `C=1` (`temp=0.7`) | `93.33 tok/s` (`2.54/rd`) | **`98.48 tok/s`** (`2.37/rd`) | **`2.29x` vs eager plain** | Exact GPU rejection sampling |
| **`2,800` tok** | Fused MTP `W=4` (`K=3`) | `305.91 agg tok/s` | **`370.27 agg tok/s`** (`92.57/s`) | **`+21.0%`** | **`exact_s0 = 65/65`** |
| **`2,800` tok** | Sampled `W=4` (`temp=0.7`) | `203.87 agg tok/s` | **`233.33 agg tok/s`** (`58.33/s`) | **`+14.5%`** | Exact GPU rejection sampling |
| **`8,192` tok** | Plain 1W | `42.76 tok/s` (`23.38 ms`) | **`75.75 tok/s`** (`13.20 ms`) | **`+77.2%`** | Reference |
| **`8,192` tok** | `1207` MTP `K=4` | `52.37 tok/s` (`1.88/rd`) | **`112.94 tok/s`** (`2.13/rd`) | **`+115.7%` (`2.16x`)** | **`exact = 65/65`** |
| **`8,192` tok** | `ADAPT-TREE` (`C=1`) | `54.25 tok/s` (fallback) | **`110.07 tok/s`** (`2.13/rd`) | **`+102.9%` (`2.03x`)** | **`exact = 65/65`, `run1 == run2` (`65/65`)** |
| **`8,192` tok** | Sampled `C=1` (`temp=0.7`) | `86.02 tok/s` (`2.37/rd`) | **`102.31 tok/s`** (`2.54/rd`) | **`2.39x` vs eager plain** | Exact GPU rejection sampling |
| **`8,192` tok** | Fused MTP `W=4` (`K=3`) | `293.15 agg tok/s` | **`343.31 agg tok/s`** (`85.83/s`) | **`+17.1%`** | **`exact_s0 = 65/65`** |
| **`8,192` tok** | Sampled `W=4` (`temp=0.7`) | `197.77 agg tok/s` | **`220.31 agg tok/s`** (`55.08/s`) | **`+11.4%`** | Exact GPU rejection sampling |
| **`16,384` tok** | Plain 1W | `42.56 tok/s` (`23.50 ms`) | **`75.24 tok/s`** (`13.29 ms`) | **`+76.8%`** | Reference |
| **`16,384` tok** | `1207` MTP `K=4` | `51.31 tok/s` (`1.86/rd`) | **`118.58 tok/s`** (`2.29/rd`) | **`+131.1%` (`2.31x`)** | **`exact = 65/65`** |
| **`16,384` tok** | `ADAPT-TREE` (`C=1`) | `53.08 tok/s` (fallback) | **`132.65 tok/s`** (`2.60/rd`) | **`+149.9%` (`2.50x`)** | **`exact = 65/65`, `run1 == run2` (`66/66`)** |
| **`16,384` tok** | Sampled `C=1` (`temp=0.7`) | `68.39 tok/s` (`1.91/rd`) | **`113.55 tok/s`** (`2.78/rd`) | **`2.67x` vs eager plain** | Exact GPU rejection sampling |
| **`16,384` tok** | Fused MTP `W=4` (`K=3`) | `269.78 agg tok/s` | **`356.97 agg tok/s`** (`89.24/s`) | **`+32.3%`** | **`exact_s0 = 65/65`** |
| **`16,384` tok** | Sampled `W=4` (`temp=0.7`) | `195.50 agg tok/s` | **`242.20 agg tok/s`** (`60.55/s`) | **`+23.9%`** | Exact GPU rejection sampling |

*Short-context regression check (`--bench-4way --gen 128` + `--suite --kv-tokens 300032 --gen 128 --no-profile`, `[M]`)*:
- **`--suite` (`300,032` KV, `VRAM = 15,504.5 MiB`)**: Plain AVG = **`87.33 tok/s`**, MTP `K=4` AVG = **`192.60 tok/s`**, MTP `K=5` AVG = **`193.58 tok/s`**, **`ADAPT-TREE` AVG = `203.43 tok/s`** (`code_edit=190.46`, `json_tool=241.30`, `prose_tech=178.52`, all `exact=129/129`, `gemm_recon_cublas=0`, `ref_fallbacks=0`).
- **`--bench-4way` (`267,776` KV, `VRAM = 15,494.5 MiB` load / `15,608.4 MiB` peak, `free_pages = 16,736/16,736`)**: `MTP-DYN W=4 K=3 = 357.68 agg tok/s` (`exact=516/516`), `[LONG-CTX >2K SPARSE QSA] pos=2858`: `plain_w2=25/25`, `mtp_w2=25/25`, `adapt_c1=25/25`; **`[4WAY SAMPLED-MTP W=1 temp=0.7] = 145.94 tok/s`** (`3.15 tok/rd`); **`[4WAY SAMPLED-MTP W=4 temp=0.7] = 310.00 agg tok/s`** (`77.50/stream`, `2.79 tok/rd/stream`).

### 8.3 Live Win32 OpenAI HTTP SSE Server (`qwen4_cuda_server.exe --max-slots 4 --prefix-ram-mib 1536`, `[M]`)

| Workload (`POST /v1/chat/completions`, `stream: true`, `pi` / OpenAI protocol) | Context (`cached/prompt`) | `temp` | Avg TTFT (`ms`) | Agg Decode (`tok/s`) | Agg E2E (`tok/s`) | Parity / Checks |
|---|---|---:|---:|---:|---:|---|
| **`bench_http_4way.py` `C=1` (`128` tok)** | `125 / 130` | `0.0` | `31.8` | **`168.16`** | **`161.42`** | `finish=length` |
| **`bench_http_4way.py` `C=4` (`128` tok x 4)** | `[125,125,131,121]` | `0.0` | `135.7` | **`305.57`** | **`270.24`** | **`stream0_exact_vs_c1 = True`** |
| **`bench_http_4way.py` `C=4` (`32` tok x 4, cold graph)** | `[125,125,131,121]` | `0.7` | - | - | **`218.38`** (`+32.8%` vs S2/S3 `164.44`) | `4/4 length`, `0` failed |
| **Short `C=1` (`128` tok, warm)** | `125 / 130` | `0.0` | `31.8` | **`173.76`** | **`166.46`** | `nonempty=1/1` |
| **Short `C=1` (`128` tok, warm, GPU rejection MTP)** | `125 / 130` | `0.7` | `33.3` | **`131.41`** | **`127.02`** | Exact rejection sampling |
| **Short `C=4` (`128` tok x 4, warm)** | `[125,125,131,121]` | `0.0` | `136.9` | **`320.39`** | **`282.88`** | **`C=4 stream0 == C=1: True`** |
| **Short `C=4` (`128` tok x 4, warm, GPU rejection MTP)** | `[125,125,131,121]` | `0.7` | `128.8` | **`279.16`** | **`256.67`** (`+56.1%` vs S2/S3) | `nonempty=4/4` |
| **`>8K` (`8,696` tok) `C=1` (`64` tok, `ADAPT-TREE` Graph)** | `8,691 / 8,696` | `0.0` | `42.7` | **`135.05 / 140.48`** | **`123.76 / 128.34`** | **`r1 == r2: True`** (deterministic) |
| **`>8K` (`8,696` tok) `C=1` (`64` tok, GPU rejection MTP)** | `8,691 / 8,696` | `0.7` | `42.5` | **`159.99`** | **`144.47`** | `nonempty=1/1` |
| **`>8K` (`8,696` tok) `C=4` (`64` tok x 4, Fused MTP Graph)** | `[8691,8689,8696,8690]` | `0.0` | `165.1` | **`263.60`** | **`207.49`** | **`C=4 stream0 == C=1: True`** |
| **`>8K` (`8,696` tok) `C=4` (`64` tok x 4, GPU rejection MTP)** | `[8691,8689,8696,8690]` | `0.7` | `160.6` | **`213.46`** | **`186.69`** | `nonempty=4/4` |

- **Server Health & Memory**: `56/56` requests completed (`failed_requests = 0`), `pi` `enable_thinking=True` smoke passed (`comp=96`, `reasoning_len=411`, `finish=length`), steady `VRAM = 15,590.4 / 16,379.4 MiB` (`< 15,639 MiB` WDDM eviction cliff; `nvidia-smi = 14,892 MiB`), `Host RSS = 1,955.96 MiB` (holding `11` cached prefix checkpoints = `680.2 MiB` RAM and `2,175` cached KV pages; `0` active-slot leaks).

---

## 9. Wave S5: `> 2,048` Long-Context Tensor-Core QSA Prefill (`4,000+ tok/s` at `32K`) & `pi` `reasoning_effort` Soft Thinking Budget (`[M]`)

Measured on the exact same RTX 4060 Ti 16 GB host (`300,032` trunk + `4,096` MTP full-VRAM KV, `total_vram_used = 15,502.4 MiB [M]`, `0 MiB` extra VRAM, `0/0` register spills across all kernels via `ptxas_check.cmd`, `gemm_recon_cublas = 0`, `ref_fallbacks = 0`).

### 9.1 Architecture & Honest Dead-End Hygiene
- **Batched `sm_89` Tensor-Core QSA Indexer (`qsa_indexer_score_tc_kernel`)**: Replaces scalar per-token `IdxQ @ PK^T` scoring for `T >= 16` with `BM=64` queries x `BN=64` PK blocks (`256` threads, `126` regs, `34.8 KiB` smem -> `2` blocks/SM, `0/0` spills), loading each paged BF16 `PK` tile ONCE and reusing it across all 4 indexer heads x 64 queries (`256x` PK reuse, exact FP32 MMA accumulation, early-exiting upper-triangular causally masked tiles) before feeding the deterministic zero-`atomicAdd` Top-512 selector.
- **High-Occupancy `128`-Thread `BN=32` Sparse QSA FlashAttention-2 v2 (`qsa_attn_k4v4_prefill_tc_sparse_v2_kernel`)**: Replaces the `64`-thread `BN=16` sparse kernel (`2x` duplicate `Q@K^T`, scalar transposed `s_v`) with `4`-warp Split-D (`64` dims/warp, `4x` fewer `Q@K^T` MMAs/warp, `2x` fewer `P@V` MMAs/warp), coalesced 4-threads/KV-token nibble dequant into reused `s_u.kv[32][264]` (`21.25 KiB` union smem -> `4` blocks/SM = `16` warps/SM, `128` regs, `0/0` spills), and hardware `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` for zero-transpose `P@V` while keeping exact per-query Top-512 selection.
- **`pi` `reasoning_effort` Soft Thinking-Token Budget (`tools/qwen4_cuda_server.cpp`)**: Adds `--default-reasoning-effort <off|minimal|low|medium|high|xhigh>` and `--max-thinking-tokens <N>` CLI flags plus full request precedence (server default -> model suffix `:off`/`:low`/`:high`/`:xhigh` -> `enable_thinking` -> `chat_template_kwargs.{enable_thinking,reasoning_effort}` -> `reasoning_effort` -> `reasoning.effort`, with soft defaults `minimal=256`, `low=512`, `medium=2048`, `high/xhigh=0` and explicit `max_thinking_tokens` / `reasoning.max_tokens` override). When a thinking request approaches its budget (`rem_think <= 4`), the scheduler transitions cleanly to single-step plain decode, injects `</think>` (`end_id=248069`) with zero speculative overshoot, and immediately resumes full-speed `ADAPT-TREE` / `1207` MTP for the answer phase.
- **Honest Dead-End Hygiene (Tested & Reverted on Real GPU)**:
  - `hc_up_collapse_mma_prefill_kernel` hierarchical `K=128` FP16->FP32 MMA: failed the strict 40L parity gate (`cos_sim` dropped `0.9827 -> 0.9510`, `KL_div` rose `0.0374 -> 0.1986`) because HC stream-collapse mixing gates amplify tiny FP16 rounding shifts across 80 sites -> **reverted** to exact FP32 MMA.
  - Single-pass `BM=32 x BN=256` (`BK=32`) `hc_down_silu_mma_prefill_kernel`: regressed `pp2048` `hc` node from `84.64 ms -> 103.53 ms [M]` due to `2x` more `BK=32` iterations and lower wave occupancy (`32` blocks on `34` SMs) -> **reverted** to Wave P20 `BM=64 x BN=64` (`84.64 ms`).

### 9.2 Long-Context & Short Prefill Before/After (`300,032` KV, `544 MiB` Hot-PLE, `0` Extra VRAM, `[M]`)

| Prefill Benchmark | Before Wave S5 (`[M]`) | **After Wave S5 (`[M]`)** | Speedup / Delta | `qsa_attn` Node Before -> After (`[M]`) | `next_tok` Parity |
|---|---:|---:|---:|---:|---|
| **`pp16384` Wall** (`16,384` tok) | `3,458.10 tok/s` (`4.738 s`) | **`4,028.77 tok/s`** (`4.067 s`) | **`+16.5%`** (`-671 ms`) | `1,322.57 -> 636.81 ms` (**`2.08x`**) | `2994` (exact) |
| **`pp16384` Profiled** (`16,384` tok) | `3,522.78 tok/s` (`4,650.87 ms`) | **`4,126.04 tok/s`** (`3,970.88 ms`) | **`+17.1%`** (`-680 ms`) | `28.4% -> 16.0%` of prefill | `gemm_recon=0` |
| **`pp32768` Wall** (`32,768` tok) | `3,149.27 tok/s` (`10.405 s`) | **`4,000.27 tok/s`** (`8.191 s`) | **`+27.0%`** (`-2,214 ms`) | `3,642.31 -> 1,405.43 ms` (**`2.59x`**) | `2878` (exact) |
| **`pp32768` Profiled** (`32,768` tok) | `3,175.18 tok/s` (`10,320.03 ms`) | **`4,053.75 tok/s`** (`8,083.39 ms`) | **`+27.7%`** (`-2,237 ms`) | `35.3% -> 17.4%` of prefill | `ref_fallbacks=0` |
| **`pp2048` Warm** (`544 MiB` Hot-PLE) | `3,954.81` wall / `4,564.74` prof | `3,927.05` wall / `4,550.66` prof | Neutral (`-0.3%`, dense path) | `29.98 -> 30.01 ms` | `2658` (exact) |
| **`pp2048` Cold** (`QWEN4_PLE_RAM_MIB=0`) | `3,481.49` wall / `3,616.23` prof (S2) | `3,360.74` wall / `3,498.34` prof | `ple_nvme = 136.41 ms` | `30.44 ms` | `2658` (exact) |

### 9.3 Parity, Decode Non-Regression & Live HTTP `reasoning_effort` Verification (`[M]`)

| Verification Check | Result | Measured Evidence (`[M]`) |
|---|---|---|
| **PTXAS Register Spills (`ptxas_check.cmd`)** | **`PASS` (`0/0`)** | `nonzero_spills = 0`; `qsa_indexer_score_tc` (`126` regs, `34,816 B` smem), `qsa_attn_k4v4_prefill_tc_sparse_v2` (`128` regs, `21,248 B` smem) |
| **Unit Parity (`test_exl3_dq_parity.exe`, Tests 1-11)** | **`PASS`** | `IDX-TC` (`T=128, pos=4096`): `max_abs = 0.000001`, `masked_mis = 0`, `topk_exact = 1.0000`; `SPARSE-QSA-V2` (`T=64, pos=4096`): `max_abs = 0.000015`, `rmse = 0.000002` |
| **40-Layer ExLlamaV3 Parity (`--parity`)** | **`PASS`** | `top1 = 760` (`MATCH`), `cos_sim = 0.982715`, `KL_div = 0.037442`, `max_abs = 2.1504`, `greedy32 = 32/32` |
| **Decode Non-Regression (`--suite`, `--bench-4way`, `--bench-long-ctx 16384`)** | **`PASS`** | `ADAPT-TREE` AVG `212.89 tok/s` (`exact=129/129`), `MTP-DYN W=4 = 364.55 agg tok/s` (`exact=516/516`), `W=4 temp=0.7 = 282.63 agg tok/s`, `ctx=16384` `ADAPT-TREE = 117.77 tok/s` (`exact=65/65`, `67/67` det) & `W=4 = 334.25 agg tok/s` (`free_pages=16,736/16,736`) |
| **Live HTTP SSE & Non-Stream `reasoning_effort` (`6/6` cases)** | **`PASS`** | `off_default` (`r=0, c='391'`), `low_budget_32` (`r=143, c=287`, clean `</think>`), `nested_reasoning_low_sampled` (`temp=0.7`, `r=119, c=345`), `suffix_low` (`:low`, `r=110, c=282`), `high_unlimited` (`r=61, c=155`), `NON-STREAM ctk_low_24` (`r=85, c=271`), `VRAM = 15,492.4 MiB`, `HEALTH = ok` |
