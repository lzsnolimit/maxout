<div align="center">

# ink4060ti

**Zero-config single-GPU C++20 engine (Metal on Apple Silicon + CUDA on Windows RTX 4060 Ti / 5060 Ti) for Inkling-2-Mini-Unbound (26.4B Looped MoE + Vision + DSpark)**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0969da?style=flat-square&logo=github)](https://github.com/lzsnolimit/ink4060ti/releases/tag/v1.0.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-nv4060ti%2013.7%20GiB-ffcc00?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti)
[![Apple M4 Pro](https://img.shields.io/badge/Apple%20M4%20Pro%2048GB-Metal%20Verified-1f883d?style=flat-square&logo=apple)](#2-performance-apple-m4-pro-48-gib-macos-metal)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-Verified-1f883d?style=flat-square&logo=nvidia)](#25-performance-rtx-4060-ti-16-gb-windows-cuda)
[![RTX 5060 Ti](https://img.shields.io/badge/RTX%205060%20Ti%2016GB-Untested%20%2F%20Theoretical-d97706?style=flat-square&logo=nvidia)](#1-supported-devices)
[![Platforms](https://img.shields.io/badge/macOS%20Metal%20%7C%20Windows%20CUDA-C%2B%2B20-2563eb?style=flat-square)](#5-quick-start)
[![License](https://img.shields.io/badge/License-Apache--2.0-6b7280?style=flat-square)](LICENSE)

[English](README.md) | [Quick Start](#5-quick-start) | [Devices](#1-supported-devices) | [Apple M4 Pro Benchmarks](#2-performance-apple-m4-pro-48-gib-macos-metal) | [RTX 4060 Ti Benchmarks](#25-performance-rtx-4060-ti-16-gb-windows-cuda) | [Quantization Loss](#3-quantization-precision--loss-vs-original) | [Security](#4-security--supply-chain-integrity)

</div>

| `483,952 tok` M4 Pro Pool | `566 -> 412 tok/s` M4 Pro Prefill | `58.4 -> 101.1 tok/s` M4 Pro HTTP SSE | `337 ms` Warm `28.8K` TTFT (`178.6x`) |
| :---: | :---: | :---: | :---: |
| `bf16swa+k8v4` (`6 GiB` KV), `0` spill | Beats M4 Pro MLX/oMLX (`380-450 tok/s`) | `46.7` plain / `53-77` DSpark / `93.5` 4-way fused | `204K` pool + `89-111.6 tok/s` on RTX 4060 Ti |

<div align="center">
  <img src="docs/assets/dashboard_4way_204k.jpg" alt="ink4060 Web UI Dashboard — 204,560 tok Full-VRAM Context Pool & 89.1 tok/s 4-Way Fused DSpark Decode on RTX 4060 Ti 16GB" width="100%" />
</div>

> [!WARNING]
> **Hardware Test Status**
> - **Apple M4 Pro 48 GB (`Apple9` 20-core GPU, macOS 26.4 Metal)**: **Fully tested and verified end-to-end on physical hardware (`feat/metal-m4-pro`).**
> - **RTX 4060 Ti 16 GB (`sm_89`, Windows CUDA)**: **Fully tested and verified end-to-end on physical hardware.**
> - **RTX 5060 Ti 16 GB (`sm_120a`, Blackwell native NVFP4 MMA)**: **NOT yet tested on a physical card — theoretical / compiled-only support (`Experimental`).** Verified against NVIDIA CUTLASS `SM120_16x8x64_TN_VS` specs and full model scale bounds. Set `INK4060_DISABLE_SM120_FP4=1` before launch to fall back to BF16 Tensor Core if needed.

---

## 1. Supported Devices

| Item | Status | Details |
| :--- | :---: | :--- |
| **Apple M4 Pro 48 GB** (Metal) | Verified | Physical hardware tested (`12,490 MiB` weights + DSpark, `483,952 tok` `bf16swa+k8v4` pool, `0` spill) |
| **RTX 4060 Ti 16 GB** (`sm_89`) | ✅ Verified | Physical hardware tested (`12,553 MiB` weights + drafter, `0` expert spill) |
| **RTX 5060 Ti 16 GB** (`sm_120a`) | 🧪 Theoretical | Compiled fatbin (`89;120a`), **untested on real 5060 Ti** |
| **macOS Apple Silicon / Windows x64** | Verified | Native C++20 Metal backend (`-DINK4060_BACKEND=METAL`) or zero-dependency Windows CUDA binary |
| **Single-File Weight** | [`nv4060ti`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) | `ink4060-12g-tight*.ik4060` (`~13.7 GiB`, embeds tokenizer + Vision + DSpark) |

---

## 2. Performance (Apple M4 Pro 48 GiB, macOS Metal)

Measured on **Apple M4 Pro (20-core GPU, 48 GiB Unified Memory, 273 GB/s nominal, macOS 26.4)** with `ink4060-12g-tight-dq6-pi.ik4060` (`--kv-mib 6144 --chunk 2048`, `KV=bf16swa+k8v4`, `483,952 tok` GPU pool, `0` host spill) across all three standard community methodologies:

### 2.1 `llama-bench` Style: Prompt Processing (`pp`) & Token Generation (`tg128`, Plain vs DSpark)

Measured via single-load CLI (`ink4060_cli --ctx-only ... --ctx-gen 128`) on an idle GPU:

| Context Length | `pp` Prefill (tok/s) | `pp` Time | `tg128` Plain (No DSpark) | Plain TPOT | `tg128` DSpark Block-8 | DSpark TPOT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pp512`** (`d = 512`, cold first) | `322.8 - 394.3` | `1.30 - 1.59 s` | **`46.74 tok/s`** | `21.39 ms/tok` | **`77.26 tok/s`** (`3.00/rnd`) | `12.94 ms/tok` |
| **`pp2048`** (`d = 2K`) | **`566.4`** | `3.62 s` | **`45.19 tok/s`** | `22.13 ms/tok` | -- | -- |
| **`pp4096`** (`d = 4K`) | **`555.3`** | `7.38 s` | **`44.58 tok/s`** | `22.43 ms/tok` | **`62.81 tok/s`** (`2.58/rnd`) | `15.92 ms/tok` |
| **`pp8192`** (`d = 8K`) | **`539.2`** | `15.19 s` | **`43.50 tok/s`** | `22.99 ms/tok` | -- | -- |
| **`pp16384`** (`d = 16K`) | **`515.4`** | `31.79 s` | **`41.30 tok/s`** | `24.22 ms/tok` | **`47.72 tok/s`** (`2.19/rnd`) | `20.96 ms/tok` |
| **`pp32768`** (`d = 32K`) | **`462.9`** | `70.79 s` | **`37.13 tok/s`** | `26.93 ms/tok` | -- | -- |
| **`pp65536`** (`d = 64K`) | **`411.7`** | `159.19 s` | **`31.69 tok/s`** | `31.55 ms/tok` | **`40.13 tok/s`** (`+26.6%`) | `24.92 ms/tok` |

### 2.2 Real-Workload DSpark & Adaptive 1-4 Way Joint Speculative Batching (`--test-dspark`)

| Workload | Plain 1-Way | Fused DSpark Output | Per-Stream Speed | Tokens / Round |
| :--- | :---: | :---: | :---: | :---: |
| **1-Way `code` (Adapt-K)** | `46.66 tok/s` | **`53.39 tok/s`** (`1.14x`) | `53.39 tok/s` | `3.01` |
| **1-Way `math` (Adapt-K)** | `46.50 tok/s` | **`53.72 tok/s`** (`1.16x`) | `53.72 tok/s` | `3.08` |
| **2-Way Joint (`code+math` / `code x2`)** | -- | **`63.59 - 66.43 tok/s`** | `31.8 - 33.2 tok/s` | `4.85 - 4.93` |
| **3-Way Joint (`mixed` / `code x3`)** | -- | **`76.30 - 77.49 tok/s`** | `25.4 - 25.8 tok/s` | `7.56 - 7.99` |
| **4-Way Joint (`mixed x4` / `code x4`)** | -- | **`82.72 - 93.52 tok/s`** | `20.7 - 23.4 tok/s` | `10.12 - 11.09` |

### 2.3 OpenAI HTTP SSE Serving (`POST /v1/chat/completions`, `stream: true`)

Measured end-to-end against live `ink4060_server` on `127.0.0.1:18080` (`--kv-mib 6144 --chunk 2048 --max-active 8`, `128` output tokens/request):

| Scenario | Prompt Tokens | Cached Tokens | TTFT (p50) | TPOT / ITL (p50) | Per-Stream Decode | Aggregate Output (E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C=1` Short Coding** | `~40` | `0` | **`358.9 ms`** | **`17.13 ms/tok`** | **`58.36 tok/s`** | `50.40 tok/s` |
| **`C=4` Concurrent HTTP SSE** | `4 x ~40` | shared sys | **`441.4 ms`** | `40.41 ms/tok` | `24.74 tok/s` | **`91.30 tok/s`** |
| **`C=6` Concurrent HTTP SSE** | `6 x ~40` | shared sys | **`628.0 ms`** | `54.86 ms/tok` | `18.23 tok/s` | **`101.09 tok/s`** |
| **`C=1` Cold -> Warm `1.6K` Multi-Turn** | `1,622` | **`1,584` (`97.7%`)** | `3,090 ->` **`275.4 ms` (`11.2x`)** | `17.29 ms/tok` | `57.82 tok/s` | -- |
| **`C=1` Cold -> Warm `12.2K` Multi-Turn** | `12,198` | **`12,160` (`99.7%`)** | `23,434 ->` **`301.5 ms` (`77.7x`)** | `20.49 ms/tok` | `48.82 tok/s` | -- |
| **`C=1` Cold -> Warm `28.8K` Multi-Turn** | `28,838` | **`28,800` (`99.9%`)** | `60,205 ->` **`337.1 ms` (`178.6x`)** | `23.93 ms/tok` | `41.79 tok/s` | -- |

### 2.4 Engine Comparison on Apple Silicon (Inkling-2-Mini 26.4B Looped MoE, 48 Visits/Token)

Community reference numbers for Inkling-2-Mini (48 effective layer visits per token via 3x middle-core looping) on Apple M4 Pro / M4 Max:

| Engine | Target Hardware | Prefill (`2K - 64K`) | 1-Way Decode (Plain -> Spec) | Multi-Way / Prefix Cache |
| :--- | :--- | :---: | :---: | :--- |
| **`ink4060-metal` (This Branch)** | **Apple M4 Pro (20-core, 48 GB)** | **`566 -> 412 tok/s`** (`555` @ `4K`) | **`46.7`** plain / **`53.4 - 77.3`** DSpark (`58.4` HTTP SSE) | **`91.3 - 101.1 tok/s`** (`C=4/6` HTTP SSE); **`337 ms`** warm `28.8K` TTFT (`178.6x`); `484K` GPU pool |
| **`oMLX` / `MLX` / `MTPLX`** (Community) | Apple M4 Pro (24-48 GB) | `~380 - 450 tok/s` (`~407` @ `4K`) | `~20 - 40 tok/s` | Single-stream focused; no 4-way fused DSpark batching |
| **`llama.cpp` / `Ollama`** (Community) | Apple Silicon / Consumer GPU | `~350 - 500 tok/s` (Mac) | `~20 - 35 tok/s` (Mac) | Rel-pos bias & 48-visit looped routing overhead |
| *Reference: `oMLX` / `MLX` on M4 Max* | *Apple M4 Max (32-40 core, 2x BW)* | *`~500 - 840 tok/s`* | *`~60 - 95 tok/s`* | *2x GPU cores & 2x memory bandwidth vs M4 Pro* |

---

## 2.5 Performance (RTX 4060 Ti 16 GB, Windows CUDA)

Default profile on **Windows 11 WDDM**: `k4v4` AUTO-VRAM + DSpark Block-8 ON + `0 MiB`-permanent-VRAM Vision + 3-tier `VRAM ↔ 25% RAM ↔ 200 GiB SSD` cache (no fixed `--parallel` cap).

| Metric | `ink4060` (`12g-tight + k4v4`) | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) |
| :--- | :---: | :---: | :---: |
| **GPU Weights + Drafter** | **`12,553 MiB`** (`0` spill) | `13,322 MiB` | Spills 189 experts (`942 MB` PCIe) |
| **Max Full-VRAM Context** | **`201,536–204,560 tok`** (auto, `0` spill) | `100K` (manual `--ctx-size`) | `16K` (OOM beyond) |
| **Prefill (`2K / 16K / 64K / 100K / 150K`)** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136`** tok/s | `1,563 / 1,378 / 970 / 790 / —` | `962` / OOM |
| **1-Stream Decode (DSpark ON)** | `53–68` short · `46–55` (`16K–64K`) · `28.6` (`150K`) | **`79–95`** short · `56.8` (`64K`) | `39.5–42.0` tok/s |
| **Adaptive 1–4 Way Fused Decode** | **`80–87` (2-Way) · `90–96` (3-Way) · `89–111.6 tok/s` (4-Way)** | Single-stream or non-spec batch | — |
| **Prefix Reuse & SSD Restart** | **`99%+` reuse · `4.9s` (`64K`) / `9.2s` (`150K`)** | Unsupported (`reused=0`) | Unsupported |
| **Vision (Screenshots / 4K)** | **`0 MiB` permanent VRAM (`~200 ms` warm)** | Permanent VRAM | Supported |

> [!NOTE]
> **What's New (Adaptive 4-Way Joint Speculative Batching + 204K Pure-VRAM Context Pool)**:
> - **1–4 Way Adaptive Fused Speculative Decoding (`N × 4 <= 16` verify rows)**: Dynamically fuses `1`, `2`, `3`, or `4` concurrent requests into a single WDDM CUDA Graph for both `DSparkDrafter::draft_block_multi` (sharing the `340 MiB` unembed & `3 × 51 MiB` folded Markov Q8 head reads across all active streams) and `ModelRunner::verify_block_multi` (amortizing all 48 visits of dense Q6 attention & NVFP4/NF3 MoE experts across up to 16 rows), pushing aggregate decode throughput to **`89.1–111.6 tok/s`** on a single RTX 4060 Ti 16 GB.
> - **204,560-Token Pure-VRAM Context Pool (`0` Host Offload)**: Disjoint phase-union scratch aliasing (`ModelRunner` + `DSparkDrafter`), early reclamation of `18.6 MiB` init-only drafter weights, and `Q4_0` group-32 quantization of DSpark Layer-1 Global KV (`18.0 KiB/block`) expand the zero-spill VRAM KV capacity from `152.9K` to **`201.5K–204.5K tokens` (`12,596–12,785 blocks`)**. Full measurements: [`docs/BASELINES.md`](docs/BASELINES.md).

---

## 3. Quantization Precision & Loss vs Original

Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (Apache-2.0, uncensored / abliterated). Loop-critical layers (`L6..17`, executed `3×/token`) stay **100% lossless in native NVFP4**:

| Component | Format & Placement | Size | Fidelity vs Source |
| :--- | :--- | :---: | :--- |
| **Loop-Core MoE (`L6..17`, `3×/token`)** | **Lossless Native NVFP4** (VRAM) | `6.407 GiB` | **`SQNR = ∞ dB` · `cos = 1.000000`** |
| **Outer MoE (`L0..5, L18..23`, `1×/token`)** | `NF3_G32_E4M3` 3.25 bpw (VRAM) | `4.627 GiB` | `SQNR ≈ 15.8 dB` · `cos ≈ 0.987` |
| **Dense Attention + Unembed** | `Q6_G32` (VRAM) | `0.836 GiB` | `SQNR ≈ 33.0 dB` · `cos = 0.9997` |
| **DSpark Block-8 Drafter (`mtp`)** | `Q8_G32` (VRAM) | `0.315 GiB` | `SQNR = 45.8 dB` · `cos = 0.99999` |
| **Embed + Vision + Control/Norms** | **Lossless BF16/FP32** (RAM / Lazy) | `1.525 GiB` | **Lossless** |

| Profile vs Lossless Native (`sq15-lossless`, 420-tok mixed suite) | Context Pool | KLD ↓ | Top-1 ↑ | Top-5 ↑ | 150K Needle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ink4060` Default (`12g-tight + k4v4`)** | **`156,576 tok`** | **`0.0216`** | **`96.90%`** | **`100.00%`** | `EXACT PASS` |
| **`ink4060` High-KV (`--kv-quant k8v4`)** | `113,584 tok` | **`0.0138`** | **`97.38%`** | **`100.00%`** | `EXACT PASS` |
| *Reference: Strata `SQ-10` / `SQ-15`* | `100K` / `16K` | `0.0720` / `0.0107` | `92.35%` / `96.68%` | — | — |

---

## 4. Security & Supply-Chain Integrity

Designed against recent GGUF supply-chain attacks (appended trailing malware payloads & poisoned Jinja2 `chat_template` prompts targeting Coding Agents):

- **No `chat_template` / No Jinja2 Interpreter**: `.ik4060` stores only tensors, numeric `config.json`, and BPE vocab (`tokenizer.json`). Chat formatting is hardcoded in pure C++ ([`bpe_tokenizer.cpp`](src/tokenizer/bpe_tokenizer.cpp)) — weight files cannot inject prompt templates or shell commands.
- **Strict Anti-Trailing-Payload Loader**: [`ik4060_loader.cpp`](src/format/ik4060_loader.cpp) audits all binary spans at load time and rejects overlapping sections, unmapped gaps (`>= 64 B`), out-of-bounds offsets, or **any trailing bytes past EOF**.
- **Zero Pickle / Zero Python**: Quantized in pure C++ strictly from `safetensors` (`edit.pt` and Python scripts are never loaded).
- **Pinned SHA-256 Verification**: [`start.bat`](start.bat) verifies the full SHA-256 of `ink4060-12g-tight.ik4060` (`702296d234255fdcc64f8439d806037c683a3d69be1fb1479e94f91e6faca6ac`) before launch.

---

## 5. Quick Start

1. Download **`ink4060-v1.0.0-win-x64.zip`** (`~5.6 MiB`) from [Releases](https://github.com/lzsnolimit/ink4060ti/releases).
2. Extract to an SSD folder with `≥ 30 GB` free space (e.g. `D:\ink4060\`).
3. Double-click **`start.bat`** — auto-picks the faster mirror ([HuggingFace](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) vs `hf-mirror.com`), downloads `ink4060-12g-tight.ik4060` with resume + SHA-256 check, and opens **`http://127.0.0.1:18088/`**.

<details>
<summary><b>Connect Claude Code / Cursor / Cline / Roo Code</b> (Model ID: <code>ink4060-inkling-2-mini</code>)</summary>

- **Claude Code** (Anthropic `/v1/messages` + `count_tokens` + `thinking` + `tools` + `vision`):
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:18088"
  $env:ANTHROPIC_AUTH_TOKEN = "ink4060"
  $env:ANTHROPIC_MODEL = "ink4060-inkling-2-mini"
  $env:ANTHROPIC_SMALL_FAST_MODEL = "ink4060-inkling-2-mini"
  claude
  ```
- **Cursor / Cline / Roo Code** (OpenAI compatible): Base URL `http://127.0.0.1:18088/v1`, API Key `ink4060` (or the custom key saved in the Web UI).

</details>

<details>
<summary><b>Build & Run on macOS Apple Silicon (Metal)</b></summary>

```bash
cmake -S . -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release -DINK4060_BACKEND=METAL
cmake --build build-metal -j

# Start OpenAI + Anthropic server (:18080, 484K bf16swa+k8v4 pool)
./build-metal/ink4060_server \
  --model ./weights/ink4060-12g-tight-dq6-pi.ik4060 \
  --host 127.0.0.1 --port 18080 \
  --kv-mib 6144 --chunk 2048 --max-active 8 --resident-slots 8

# Reproduce llama-bench style context sweep (plain & DSpark) + multi-way DSpark
./build-metal/ink4060_cli --model ./weights/ink4060-12g-tight-dq6-pi.ik4060 \
  --kv-mib 6144 --chunk 2048 --ctx-only 512,2048,4096,8192,16384,32768,65536 --ctx-gen 128
./build-metal/ink4060_cli --model ./weights/ink4060-12g-tight-dq6-pi.ik4060 \
  --kv-mib 6144 --chunk 2048 --dspark --ctx-only 512,4096,16384,65536 --ctx-gen 128
./build-metal/ink4060_cli --model ./weights/ink4060-12g-tight-dq6-pi.ik4060 \
  --kv-mib 6144 --chunk 2048 --test-dspark --max-tokens 128
```

</details>

<details>
<summary><b>Build Portable Release from Source (Windows)</b></summary>

```powershell
.\scripts\build_win.ps1
ctest --test-dir build --output-on-failure
.\scripts\package_release_win.ps1 -Version v1.0.0
```

</details>

---

<div align="center">

[Apache License 2.0](LICENSE) · Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)

</div>
