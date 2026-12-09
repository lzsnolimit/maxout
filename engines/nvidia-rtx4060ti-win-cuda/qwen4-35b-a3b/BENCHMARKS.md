# Benchmarks: Qwen4-35B-A3B on RTX 4060 Ti 16 GB (Windows CUDA `sm_89`)

All `[M]` measurements below were collected on the target host:
- **GPU**: NVIDIA GeForce RTX 4060 Ti 16 GB (`sm_89`, `34` SMs, `288 GB/s [C]` GDDR6, `32 MiB` L2, `16,379.4 MiB [M]` total VRAM, WDDM eviction cliff `~15,639 MiB [C]`)
- **Host**: Windows 10/11, `15.9 GB [M]` system RAM, local NVMe SSD (`C:\`)
- **Model**: `turboderp/Qwen4-35B-A3B-exl3 @ 2.65bpw_h4_ng8` (40 layers = 30 GDN + 10 QSA, 256 MoE experts Top-8, `1207` MTP head, `19.37 GiB` NG8 PLE N-gram table)
- **Toolchain**: CUDA `13.2`, MSVC VS2022 `17.14`, Ninja, `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89`

---

## 1. Strict Interleaved `A B B A A B` End-to-End A/B (Single GPU Window)

- **A**: Generic ExLlamaV3 `v1.7.1` with `EXL3_NGRAM_STREAM=1` and its maximum safe full-VRAM `k4v4` KV pool (**`65,536` tokens**, `14,805.0 MiB [M]`).
- **B**: `maxout` native CUDA `sm_89` Wave 4i with **`300,032` trunk + `4,096` MTP full-VRAM `k4v4` KV pool** (`15,448.4-15,450.5 MiB [M]`, `0 MiB` weight offload, `Host RSS = 257.8 MiB [M]` at load).
- **Workload**: Identical 3-prompt greedy suite (`code_edit`, `json_tool`, `prose_tech`, `tg128` each) in both Plain 1-way Decode and `1207` MTP `K=4` Decode.

### Raw Interleaved Trials (`[M]`)

| Trial | Engine (KV Pool) | Plain `code_edit` | Plain `json_tool` | Plain `prose_tech` | **Plain AVG** | MTP4 `code_edit` | MTP4 `json_tool` | MTP4 `prose_tech` | **MTP4 AVG** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1` | ExLlamaV3 (`64K`) | `77.76` | `78.15` | `78.85` | **`78.25`** | `122.72` | `154.18` | `110.61` | **`129.17`** |
| `B1` | maxout (`300K`) | `81.06` | `81.62` | `81.78` | **`81.49`** | `120.11` | `168.40` | `118.27` | **`135.59`** |
| `B2` | maxout (`300K`) | `81.15` | `81.59` | `81.78` | **`81.51`** | `134.64` | `168.40` | `110.94` | **`138.00`** |
| `A2` | ExLlamaV3 (`64K`) | `77.78` | `78.33` | `78.91` | **`78.34`** | `122.43` | `154.65` | `110.46` | **`129.18`** |
| `A3` | ExLlamaV3 (`64K`) | `77.86` | `78.19` | `78.62` | **`78.22`** | `122.53` | `152.73` | `110.52` | **`128.59`** |
| `B3` | maxout (`300K`) | `81.13` | `81.46` | `81.67` | **`81.42`** | `137.80` | `168.35` | `112.91` | **`139.69`** |

### Summary (`[M]`)

| Mode | ExLlamaV3 (`64K` KV) Mean / Median | **maxout (`300K` KV) Mean / Median** | Delta (Mean / Median) | Overlap? |
|---|---:|---:|---:|---|
| **Plain 1W (`tg128` avg)** | `78.27` / `78.25 tok/s` | **`81.47` / `81.49 tok/s`** | **`+4.09%` / `+4.14%`** | None (`min B = 81.42 > max A = 78.34`) |
| **`1207` MTP `K=4` (`tg128` avg)** | `128.98` / `129.17 tok/s` | **`137.76` / `138.00 tok/s`** | **`+6.81%` / `+6.84%`** | None (`min B = 135.59 > max A = 129.18`) |
| **Full-VRAM KV Capacity** | `65,536` tokens (`14,805 MiB`) | **`300,032 + 4,096` (`15,450 MiB`)** | **`4.58x` larger** | ExLlamaV3 cannot fit `300K` |

Notes on additional standalone measurements (`[M]`):
- **Wave 4i standalone `--suite` peak**: `MTP K=4` avg `140.80 tok/s [M]` (`code_edit 137.95`, `json_tool 170.46` `exact=129/129`, `prose_tech 113.99`).
- **Prefill (`pp2048`)**: Currently `150.64 tok/s [M]` (uses `step=8` chunking, unoptimized for prefill; ExLlamaV3 `chunk=2048` achieves `1,886.3 tok/s [M]`). High-throughput Tensor-Core chunked prefill (`chunk=64+`) is tracked as a future optimization wave without increasing decode peak VRAM.

---

## 2. Wave-by-Wave HLO Progression (`[M]`, `300,032` Full-VRAM KV)

| Wave | Key Change | Plain 1W (`tok/s`) | `1207` MTP `K=4` (`tok/s`) | `T=5` Verify (`ms/rd`) | VRAM (`MiB`) |
|---|---|---:|---:|---:|---:|
| `v0` | Initial native CUDA port | `40.44` | - | - | `15,450` |
| `Wave 1` | Streaming `__ldcs` EXL3 GEMV + custom HC | `65.70` | - | - | `15,450` |
| `Wave 2` | 2-Graph WDDM CUDA Graph + async NVMe PLE overlap | `72.29` | - | - | `15,450` |
| `Wave 3b` | Exact midpoint `H32-k4v4` parity + `lm_head` fused WHT128 | `73.37` | - | - | `15,450` |
| `Wave 4a` | 5-launch fused `M=1` MoE & Shared + MTP prompt KV prefill | `79.81` | `78.69` (`K=3` eager) | - | `15,451` |
| `Wave 4b` | 1024-thread `float4` GDN + 3-Graph CUDA-Graphed MTP | `80.20` | `92.25` (`K=3`) | `~26.0` | `15,451` |
| `Wave 4c` | Multi-row `M=1..5` fused MoE/Shared/HC/batched `lm_head` | `79.31` | `102.99` | `~28.5` | `15,453` |
| `Wave 4d` | Remove `32 KiB` `s_x` bloat + unique-expert dedup + 2-launch GDN commit + drift-free MTP KV | `78.89` | `112.57` | `24.86` | `15,453` |
| `Wave 4e` | Fix `64 B` stack-frame spill in grouped MoE + `N<=1024` split-K + `N>=8192` fused WHT | `78.89` | `125.45` | `22.11` | `15,451` |
| `Wave 4g` | 4x4 Coalesced `320 B` burst grouped MoE (`M=1` & `M=2..5`, zero `atomicAdd`) | `79.71` | `134.51` | `20.40` | `15,448` |
| **`Wave 4i`** | **4x4 Coalesced `512 B`/`768 B` burst EXL3 (`gdn_proj`/`qsa_proj`/`moe_shared`) + Wave 4g MoE** | **`81.47`** | **`137.76` (peak `140.80`)** | **`20.03`** | **`15,450`** |

---

## 3. Final Per-Phase & Per-Node GPU Profile (`[M]`, Wave 4i)

### `1207` MTP `K=4` Per-Phase Breakdown (16-round avg, `3.69 tok/rd`)

| Phase | Measured `ms/round [M]` | Share |
|---|---:|---:|
| `draft (4x MTP, CUDA Graph)` | `5.375 ms` | `20.5%` (`~3.85 ms` is 4x `lm_head` GDDR6 floor!) |
| `verify (T=5, 2-Graph + async PLE)` | `20.031 ms` | `76.5%` |
| `mtp_kv refresh (batched trunk states)` | `0.311 ms` | `1.2%` |
| `commit (PLE + all 30 GDN layers, 3 launches)` | `0.475 ms` | `1.8%` |
| **TOTAL / round** | **`26.192 ms`** | **`140.79 tok/s [M]`** |

### Per-Node `T=5` Verify Profile (Eager CUDA Events, 8-step avg `[M]`)

| Node | `T=5` Eager `ms [M]` | Notes |
|---|---:|---|
| `moe_routed` | `6.147 ms` | 40 layers, unique-expert deduplicated 4x4 `320 B` burst (`K=2.5`) |
| `gdn_proj` | `4.260 ms` | 30 layers, 4x4 `512 B`/`768 B` burst + `N>=8192` fused WHT + `gdn_proj_ab_m_fast` |
| `hc` | `3.559 ms` | 81 dense FP16 mixers (`654 MiB` -> `184 GB/s [C]`) |
| `ple_nvme` | `1.710 ms` | Hidden asynchronously behind Layer 0 inside Verify CUDA Graph (`~0 ms` stall) |
| `moe_shared` | `1.450 ms` | 40 layers `K=6.0`, 4x4 `768 B` burst (`91 MiB`) |
| `qsa_proj` | `1.344 ms` | 10 layers, 4x4 burst + `N<=1024` split-K=4 |
| `gdn_rec` | `1.293 ms` | 30 layers, 1024-thread `float4` FP32 SSM recurrence (`0` register spill) |
| `qsa_attn` | `1.154 ms` | 10 layers, 8-warp split-KV H32 `k4v4` FlashAttention |
| `lm_head` | `0.963 ms` | `243 MiB` `K=4.0` fused WHT128 -> **`253 GB/s [C]` (`88%` of `288 GB/s` peak!)** |
| `moe_router` | `0.418 ms` | 40 layers, custom FP32 GEMV + warp-parallel Top-8 (zero cuBLAS) |
| `ple_gpu` + `embed` | `0.191 ms` | NG8 dequant + dilated causal Conv1D (`d=3`) |
| **TOTAL (`T=5` eager)** | **`22.489 ms`** | **(`20.031 ms` inside CUDA Graph with hidden `ple_nvme`!)** |

---

## 4. Quality, Parity & Fallback Verification (`[M]`)

1. **Unit EXL3 Parity (`test_exl3_dq_parity.exe`)**: `[PASS]`
   - `layer0.in_proj_qkv (K=6.0, 2048x8192)`: `max_abs = 6.10e-5`, `rel_rms = 5.95e-5`
   - `layer3.q_proj (K=6.0, 2048x8192)`: `max_abs = 6.10e-5`, `rel_rms = 6.82e-5`
   - `mtp.fc_hidden (K=4.0, 2048x2048)`: `max_abs = 6.10e-5`, `rel_rms = 3.31e-4`
   - `layer0.expert0.gate_proj (K=2.5, 2048x512)`: `max_abs = 1.22e-4`, `rel_rms = 3.36e-4`
2. **40-Layer End-to-End Parity vs ExLlamaV3 (`exl3_ref_code_edit.bin`)**:
   - `top1`: `ref = 760`, `ours = 760` (**MATCH**)
   - First 10 greedy tokens: **`ref[:10] == ours[:10]`** (`760 1156 6587 264 1985 519 2922 351 992 9761`)
   - Logits: `cos_sim = 0.951360`, `KL_div = 0.109766` (layer-by-layer `L3_qsa_out` vs ExLlamaV3 `sim_kvq=(4,4)` matches to `0.00004` RMS!)
3. **Kernel Counters & Fallback Switch**:
   - Fast path (`--suite`): `gemv_fast=68946`, `gemm_recon_cublas=125`, `moe_fused=9367`, `ref_fallbacks=0`
   - Reference fallback (`QWEN4_CUDA_REF=1`): `gemv_fast=0`, `gemm_recon_cublas=0`, `ref_fallbacks=261`
