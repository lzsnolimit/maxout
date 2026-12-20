<div align="center">

# ink4060ti

**Zero-config single-GPU CUDA C++20 engine for Inkling-2-Mini-Unbound (26.4B MoE + Vision + DSpark) on 16 GB RTX 4060 Ti / 5060 Ti**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0969da?style=flat-square&logo=github)](https://github.com/lzsnolimit/ink4060ti/releases/tag/v1.0.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-nv4060ti%2013.7%20GiB-ffcc00?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-Verified-1f883d?style=flat-square&logo=nvidia)](docs/BASELINES.md)
[![RTX 5060 Ti](https://img.shields.io/badge/RTX%205060%20Ti%2016GB-Untested%20%2F%20Theoretical-d97706?style=flat-square&logo=nvidia)](#1-supported-devices)
[![Windows x64](https://img.shields.io/badge/Windows%20x64-CUDA%20C%2B%2B20-2563eb?style=flat-square)](#8-build-quick-start--cli-reference)
[![License](https://img.shields.io/badge/License-MITNC--1.0-6b7280?style=flat-square)](../../../LICENSE)

[English](README.md) · [简体中文](README_ZH.md) | [Devices](#1-supported-devices) · [Performance](#2-performance-rtx-4060-ti-16-gb) · [Known Issues](#3-known-issues) · [Architecture](#4-architecture-overview) · [Branches](#5-branch-layout) · [Quantization](#6-quantization-precision--loss-vs-original) · [Security](#7-security--supply-chain-integrity) · [Build & CLI](#8-build-quick-start--cli-reference)

</div>

| `303,616..307,984 tok` KV Pool | `191.00` / `198.33 tok/s` 4-Stream Decode | `2,604 -> 2,106 tok/s` Prefill (3.3K -> 100K) | `KLD 0.0322 / 95.65%` Weights vs Unquantised |
| :---: | :---: | :---: | :---: |
| Test servers of 2026-12-10 with the production start arguments (`k4v4-g3`, `--chunk 1024`, `--dspark-kv-window 16384`, `--vram-headroom-mib 152`), pool at start; the pool follows the free VRAM at each start; `0` expert spill | HTTP measure ([section 2.0](#20-http-measure-of-the-deployed-build-2026-12-10)), final exe, 4 streams, end to end (prefill included), 256 output tokens for each stream, cold / hit, one run each. `4 x 72K` cold + `4 x 1,024` output tokens: 4 of 4 complete, wall `143.9 s` | HTTP measure, 1 stream, cold, new prompt tokens / server prefill time: `2,604` (3.3K), `2,706` (15K), `2,407` (54K), `2,106 tok/s` (100K), one run each; 100K hit: time to first token `279 ms` | Production weights file `12g-tight-dq6-pi` + `k4v4-g3` against the unquantised reference `sq15-lossless-pi`, 10K corpus tokens: KLD `0.0322`, top-1 `95.65 %`, top-5 `99.95 %` ([`docs/BASELINES.md`](docs/BASELINES.md) 11.1). Default kernels against the reference kernels on the same weights, 11,861 tokens: NLL `+0.0016`, KLD `0.0239`, top-1 `96.05 %` ([section 2.0.1](#201-build-of-2026-12-09-integ8-history)). Quality gate of the final exe: PASS (partial), L1 NLL delta `-0.00136` on 1,024 tokens, L2 exact `4 of 4`. The loop core (`L6..17`) is a bit copy of the NVFP4 codes of the checkpoint ([section 6](#6-quantization-precision--loss-vs-original)) |

<div align="center">
  <img src="docs/assets/dashboard_4way_204k.jpg" alt="ink4060 Web UI Dashboard — Full-VRAM Context Pool & 4-Way Fused DSpark Decode on RTX 4060 Ti 16GB" width="100%" />
</div>

> [!WARNING]
> **Hardware Test Status**
> - **RTX 4060 Ti 16 GB (`sm_89`)**: **Fully tested and verified end-to-end on physical hardware.**
> - **RTX 5060 Ti 16 GB (`sm_120a`, Blackwell native NVFP4 MMA)**: **NOT yet tested on a physical card — theoretical / compiled-only support (`Experimental`).** Verified against NVIDIA CUTLASS `SM120_16x8x64_TN_VS` specs and full model scale bounds. Set `INK4060_DISABLE_SM120_FP4=1` before launch to fall back to BF16 Tensor Core if needed.

---

## 1. Supported Devices

| Item | Status | Details |
| :--- | :---: | :--- |
| **RTX 4060 Ti 16 GB** (`sm_89`) | ✅ Verified | Physical hardware tested (`12,553 MiB` weights + drafter, `0` expert spill) |
| **RTX 5060 Ti 16 GB** (`sm_120a`) | 🧪 Theoretical | Compiled fatbin (`89;120a`), **untested on real 5060 Ti** |
| **Windows 10 / 11 x64** | ✅ Verified | Recent NVIDIA driver only for portable release — **no CUDA Toolkit, Python, or VC++ redist needed** |
| **Linux x64 (CUDA `sm_89`)** | ✅ Build/Dev | CMake C++20 + CUDA Toolkit (`CMAKE_CUDA_ARCHITECTURES=89`) |
| **Single-File Weight** | 📦 [`nv4060ti`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) | `ink4060-12g-tight.ik4060` (`13.735 GiB`, uncensored/abliterated, embeds tokenizer + Vision + DSpark) |

---

## 2. Performance (RTX 4060 Ti 16 GB)

**Current state (2026-12-10).** Production runs the build `nl-integ9-h2` of commit `c9485b7` after the integ9 deploy of 2026-12-10 (deployment block in section 2.0). Since 2026-12-10 all speed numbers of this file come from one HTTP measure (Protocol H of [`docs/BENCHMARK_STANDARD.md`](../../../docs/BENCHMARK_STANDARD.md), stated below). This file gives no CLI speed number outside the last section, ["History: CLI measure (before 2026-12-10), not comparable with the HTTP measure"](#history-cli-measure-before-2026-12-10-not-comparable-with-the-http-measure). Section 2.0.1 is the state of 2026-12-09. Sections 2.1 to 2.5 are earlier results; they are kept as history.

**The measure (all numbers of section 2.0).** HTTP replay. Server: test port `18081` on the host, a new server process and a new SSD cache directory for each run (cold), production start arguments (`--kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 16384 --vram-headroom-mib 152`, SSD prefix cache on, 40 GB) and the production environment. Client: `i5cli2` on the server host, loopback (`127.0.0.1`), streamed `POST /v1/chat/completions`, greedy. Two values for each cell: **end to end** = all output tokens that the client got / client wall time (prefill included); **server decode-phase** = all output tokens / decode GPU time of the scheduler trace. SM clock under load `2,775 MHz` in the session runs. "Hit" = the same request again on the same server (prefix cache hit). Prefill tok/s = new prompt tokens / server prefill ms.

- **A** = production exe before this deploy: server `48CF926F...8D46` (build `nl-integ8` of `0721365`), environment of its start command (`INK4060_MULTI_FUSE=31 INK4060_MOE_PF_BATCH=1 INK4060_ADMIT_WARMUP=0 INK4060_ATTN_TC_DECODE=7 INK4060_GRAPH_CACHE_MIB=120 INK4060_ROWCLASS16=1`).
- **B** = final exe: server `737E4EB3...74F0DB`, CLI `F7C9E3B9...0A09`, build `nl-integ9-h2` of commit `c9485b7`; environment of the new start command = the environment of A + `INK4060_SPEC_SMALL=1 INK4060_DRAFT_CONF_RULE=3` (these two are also the code defaults of B when the row class is in force).

### 2.0 HTTP Measure of the Deployed Build (2026-12-10)

**Standard HTTP cells** (window w3, 2026-12-10 12:29..12:54 UTC, one server for each side, cells in this order, **one run each**, so no spread):

| Cell | Streams | Prompt tokens (cached) | Output tokens for each stream | B: end to end tok/s | B: server decode tok/s | B: TTFT ms | B: server prefill ms (tok/s) | A: end to end | A: server decode | A: TTFT ms | A: prefill ms (tok/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 stream, cold, short context (`pc1`) | 1 | 64 (0) | 128 | **`72.31`** | `82.91` | `369` | `192` | `67.19` | `76.86` | `376` | `201` |
| decode 4 streams, cold (`pc4a` / `pc4b` / `pc4c`: three prefixes) | 4 | 56..64 (0) | 128 | **`133.81` / `138.33` / `140.87`** | `158.52` / `164.30` / `168.26` | `769` / `748` / `756` | `580` / `569` / `575` | `133.18` / `137.88` / `140.24` | `157.88` / `164.36` / `168.51` | `772` / `758` / `770` | `580` / `578` / `592` |
| decode 4 streams, hit (`pc4aw`) | 4 | 56..64 (48) | 128 | **`149.26`** | `159.02` | `378` | `179` | `150.16` | `160.06` | `375` | `180` |
| decode 4 streams, cold, code prompts (`m4`) | 4 | 38..46 (0) | 256 | **`191.00`** | `206.35` | `558` | `381` | `188.66` | `204.25` | `580` | `392` |
| decode 4 streams, hit (`m4w`) | 4 | 38..46 (32) | 256 | **`198.33`** | `205.48` | `333` | `146` | `197.76` | `204.85` | `338` | `147` |
| decode 1 stream, hit (`m1`) | 1 | 38 (32) | 256 | **`96.37`** | `98.92` | `212` | `30` | `88.54` | `90.70` | `206` | `31` |
| plain decode 1 stream, speculation off (`"draft": false`), hit (`m1p`) | 1 | 38 (32) | 256 | **`64.74`** | `65.86` | `209` | `30` | `63.12` | `64.18` | `203` | `30` |
| prefill 3.3K cold | 1 | 3,341 (0) | 64 | `33.31` | `106.79` | `1,459` | **`1,283` (`2,604`)** | `31.75` | `94.31` | `1,474` | `1,294` (`2,582`) |
| prefill 15K cold | 1 | 15,140 (0) | 64 | `10.29` | `112.36` | `5,784` | **`5,594` (`2,706`)** | `10.12` | `100.11` | `5,820` | `5,623` (`2,692`) |
| prefill 54K cold | 1 | 53,863 (0) | 64 | `2.74` | `73.13` | `22,593` | **`22,381` (`2,407`)** | `2.73` | `67.14` | `22,628` | `22,410` (`2,403`) |
| prefill 100K cold | 1 | 100,440 (0) | 64 | `1.30` | `53.74` | `47,923` | **`47,691` (`2,106`)** | `1.30` | `50.98` | `47,962` | `47,738` (`2,104`) |
| prefill 100K hit | 1 | 100,440 (100,432) | 64 | `51.23` | `57.63` | **`279`** | `63` | `45.78` | `52.31` | `315` | `63` |

- The prefill prompts are the public text `tests/data/long_context_source.txt`. The planned sizes were 2K / 8K / 32K / 64K tokens by an estimate of 4 characters for each token; the true counts are those in the table.
- The 4-stream rounds have the same shape in A and B (the two draft rules act on 1-stream steps and on rounds of 2 and 3 streams), so the 4-stream cells are equal within the run spread; the 1-stream cells gain.
- **Not measured** on the final exe: decode 1 stream, hit, 128 output tokens; any cell with more than one run (no spread); C = 6; `1 x 200K + 3 x 28K`; warm (cache-hit) pi sessions; Monte Carlo L2; ASan / UBSan; a capability test.

**Capacity cell** (B with the new start command, window w1): 4 streams x `71.8K..72.0K` prompt tokens cold + 4 x 1,024 output tokens: 4 of 4 HTTP 200; 0 failed; `rr_reason_blocks` 0; `victim_pauses` 0; 0 fallbacks; KV pool `303,616` tokens (floor `292,096`); wall `143.9 s`; first token after `118.3..118.4 s`; lowest free VRAM `491 MiB`; 16 decode graphs alive (budget 120 MiB), 5 evictions. End to end 4,096 tokens / `143.9 s` = `28.5 tok/s` (computed); prefill of 287,540 tokens in `118.3 s` = `2,430 tok/s` to the first token (computed). The A side was not measured.

**Owner's primary scene: pi `sub`** (one pi main session with concurrent subagents, 67 requests, contexts 12K..50K; window w1, 2026-12-10 11:17..11:42 UTC, order A B B):

| Value | A | B run 1 | B run 2 | B against A |
|---|---|---|---|---|
| Wall s | `281.73` | **`266.33`** | **`266.45`** | **`-5.4 %`** |
| Output tokens | `26,624` | `26,624` | `26,624` | same text |
| Prefill s (server sum) | `51.18` | `49.47` | `49.45` | `-3.4 %` |
| Decode s (server sum) | `165.98` | `152.41` | `152.59` | `-8.1 %` |
| Decode s on the fixed token mix 10,562 / 5,596 / 7,631 / 3,320 (computed) | `166.50` | `153.36` | `153.32` | `-7.9 %` |
| Step or round GPU ms, 1 / 2 / 3 / 4 streams | `39.17` / `42.30` / `51.77` / `57.79` | `37.06` / `48.49` / `55.89` / `57.63` | `37.19` / `48.44` / `55.73` / `57.40` | rounds of 2 and 3 streams have more rows |
| Tokens for each step or round | `5.24` / `6.67` / `10.35` / `13.33` | `5.41` / `8.92` / `11.56` / `13.52` | `5.42` / `8.92` / `11.54` / `13.58` | |
| ms for each token (computed) | `7.428` / `6.343` / `5.000` / `4.336` | `6.807` / `5.434` / `4.835` / `4.264` | `6.823` / `5.430` / `4.829` / `4.226` | `-8.3` / `-14.4` / `-3.4` / `-2.1 %` |
| Admission s (server sum) | `2.58` | `1.42` | `1.39` | |
| First-token sum s; largest queue wait s; longest turn s | `83.81`; `1.88`; `29.52` | `78.14`; `1.45`; `25.74` | `79.15`; `1.52`; `25.47` | |
| Turns with another text than A | - | `0 of 67` | `0 of 67` | |
| Failed requests; `rr_reason_blocks`; `victim_pauses`; pair and restore fallbacks | `0`; `0`; `0`; `0` | `0`; `0`; `0`; `0` | `0`; `0`; `0`; `0` | |
| Decode graph captures; capture ms | `182`; `631` | `462`; `1,654` | `474`; `1,758` | |
| Lowest free VRAM MiB; KV pool tokens at start | `475`; `304,192` | `447`; `307,984` | `469`; `304,672` | |
| Finish reasons tool calls / stop / token limit | `53` / `12` / `2` | `53` / `12` / `2` | `53` / `12` / `2` | |

**pi `sub-long`** (derived from `sub`: main context 55K..69K, subagents 37K..56K, largest active context 176K; window w2, 2026-12-10 11:53..12:18 UTC, order A B B):

| Value | A | B run 1 | B run 2 | B against A |
|---|---|---|---|---|
| Wall s | `448.39` | **`432.76`** | **`433.16`** | **`-3.4 %`** |
| Output tokens | `27,231` | `27,231` | `27,231` | same text |
| Prefill s (server sum) | `184.50` | `182.61` | `182.78` | `-1.0 %` |
| Decode s (server sum) | `197.86` | `186.18` | `186.63` | `-5.8 %` |
| Step or round GPU ms, 1 / 2 / 3 / 4 streams | `39.97` / `44.45` / `54.83` / `62.27` | `38.13` / `45.82` / `58.25` / `62.16` | `38.25` / `45.86` / `58.47` / `62.13` | |
| Tokens for each step or round | `4.80` / `5.46` / `9.83` / `12.85` | `4.94` / `6.23` / `10.86` / `12.47` | `4.95` / `6.16` / `10.91` / `12.73` | |
| First-token sum s; largest queue wait s; longest turn s; slowest turn tok/s | `439.61`; `25.79`; `75.73`; `7.62` | `435.08`; `21.93`; `72.55`; `8.65` | `435.34`; `21.93`; `72.62`; `8.64` | |
| Turns with another text than A | - | `0 of 67` | `0 of 67` | |
| Failed; `rr_reason_blocks`; `victim_pauses`; fallbacks | `0`; `0`; `0`; `0` | `0`; `0`; `0`; `0` | `0`; `0`; `0`; `0` | |
| Decode graph captures; capture ms | `164`; `581` | `445`; `1,653` | `444`; `1,615` | |
| Lowest free VRAM MiB; KV pool tokens at start | `477`; `305,248` | `437`; `307,984` | `465`; `303,616` | |

**Parts of the gain** (other exes, exploration, one or two runs; HTTP replay, same measure):

- pi `sub`, exe of `c754201` (agent `w4-integ`, 2 runs each): production `281.8` / `281.7 s`; candidate with the two draft rules off `274.5` / `274.1 s`; with the rules on `267.1` / `267.3 s`.
- pi `sub-long`, exe of `6c9774e` (integ9 window e1, 1 run each, A from an earlier batch): `449.5` / `448.9 s`; rules off `438.5 s`; rules on `432.9 s`.

**Quality gate of the final exe** (`eval/check_quality.py`, code defaults, window w1 + one ctest run): **`QUALITY GATE: PASS (partial: 6 parts not supported by this engine)`**.

| Level | Result | Detail |
|---|---|---|
| L0 unit tests | PASS (partial) | ctest 27 of 27 (one run, 320 s, beside the live server). Not supported: tests with `INK4060_REFERENCE_KERNELS=1`, sanitizer builds, zero-warning build |
| L1 NLL parity | PASS | teacher-forced NLL `0.25798` (ppl `1.2943`) against `0.25934` with the reference kernels, 1,024 tokens, delta `-0.00136` (limit `0.015`) |
| L2 speculative exact match | PASS (partial) | exact greedy match 4 of 4, wrap rewind exact. Not supported: Monte Carlo test for sampling |
| L3 server | PASS (partial) | health, OpenAI SSE, Anthropic SSE, tool call, warm = cold 4 of 4; not supported: 4 streams at the same time, leak check |

The server with no `INK4060` variable prints `[SCHED] draft rules in force: INK4060_SPEC_SMALL=16 INK4060_DRAFT_CONF_RULE=3 | one row class for decode launches of 1..16 rows: yes`. The default kernels are not bit-identical to the reference kernels (Known Issues). In the pi sessions above, B gave the text of A in 67 of 67 turns.

**New default paths of this merge** (code defaults of the build `nl-integ9-h2`; details in [`docs/PERF_SWITCHES.md`](docs/PERF_SWITCHES.md)):

- `INK4060_LOCAL_NARROW` = `3`: narrow kernel of the local verify attention (same output bits).
- `INK4060_SOLO_FUSED` (on): single-stream verify blocks of 2..8 rows run the body of the fused round with one stream (same output bits).
- `INK4060_ROW1` = `2`: the unembed of a 1-row decode launch on the m16 shared-memory kernel (same bits).
- `INK4060_TURN_FAST` = `7`: less host work at the start of a turn with a cached prefix (the same checkpoint bytes).
- The two draft rules `INK4060_SPEC_SMALL` (not set = `16`) and `INK4060_DRAFT_CONF_RULE` (not set = `3`), only while one row class for decode launches of 1..16 rows is in force (the row class guard). Same output tokens as plain greedy decode. Cost: about 3.9 MiB of row buffers = 624 KV pool tokens.
- `INK4060_GRAPH_CACHE_MIB`: a graph byte budget of 120 MiB by default while a draft rule is in force.
- Off by default (not in the start command): `INK4060_SCHED_PF_WIDTH`, `INK4060_SCHED_QUEUE_ROUNDS`.

**Options measured and not turned on:**

- `INK4060_SCHED_PF_WIDTH=2` on pi `sub-long` (final exe, window w3, one run, against the two B runs of w2): wall `432.85 s` (`432.76` / `433.16`); first-token sum `388.6 s` (`435.1` / `435.3`: `-10.7 %`); first token of the 14 cold requests, mean `24.3 s` (`27.4`); largest queue wait `19.7 s` (`21.9`); longest turn `72.2 s` (`72.6`); slowest turn `4.67 tok/s` (`8.65`); 4-stream round `63.10 ms` (`62.16` / `62.13`); 0 of 67 turns differ. Not run on `sub` with the final exe. Stays off (code default 0, not in the start command).
- `INK4060_ADMIT_WARMUP=1` against `=0` on pi `sub` (final exe, window w3, one pair): wall `266.73` against `266.74 s`; prefill `49.23` against `49.76 s`; 0 of 67 turns differ. No net gain: stays `0`.
- `INK4060_SCHED_QUEUE_ROUNDS`: not measured in this task (owner decision of before: off). Numbers of agent `w4-sched` on its own build: `sub-long` with `8`: largest queue wait `27.0` / `25.8` -> `3.7 s`, slowest turn `7.5` -> `18.9 tok/s`, first-token sum `+22 s`, wall equal.

**Deployment** (state after the integ9 deploy of 2026-12-10; [`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md)):

| Item | Value |
|---|---|
| Commit / build | `c9485b7380f1726da26ff8ed0b9f64500432c1ac` / `nl-integ9-h2` |
| Server exe SHA-256 | `737E4EB38CBDDECE77FA3CD79193602685E8EAE5F3018DAC5C271BDB7D74F0DB` |
| CLI exe SHA-256 | `F7C9E3B93B793D40C6CF9079A746855F61C3F875C4064D237452C14BC0DB0A09` |
| Start command SHA-256 | `1D3C3C1779F435BEDDCD7C9D885BA652C3737821A4C0F51DBC856A16419B43B8` (the command of before + `set INK4060_SPEC_SMALL=1`, `set INK4060_DRAFT_CONF_RULE=3` and their two `[ENV]` log lines) |
| Environment | `INK4060_MULTI_FUSE=31 INK4060_MOE_PF_BATCH=1 INK4060_ADMIT_WARMUP=0 INK4060_ATTN_TC_DECODE=7 INK4060_GRAPH_CACHE_MIB=120 INK4060_ROWCLASS16=1 INK4060_SPEC_SMALL=1 INK4060_DRAFT_CONF_RULE=3` |
| Rollback target | server exe `48CF926F...8D46`, CLI `A734ACFF...4638`, start command `1EE3E7FE...ADF4` (build `nl-integ8` of `0721365`) |

Machine-readable record: [`scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json`](../../../scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json) (`speed.http_measure`, `pi_session`, `quality`, `deployment`; the old CLI and tunnel values are under `history_cli_measure`).

### 2.0.1 Build of 2026-12-09 (integ8), History

**State of 2026-12-09.** Production ran the build `nl-integ8` of commit `0721365` (server exe `48CF926F...8D46`, CLI `A734ACFF...4638`, start command `1EE3E7FE...ADF4`) from the deploy of 2026-12-09 to the integ9 deploy of 2026-12-10. In this build `INK4060_ROWCLASS16` (on) and `INK4060_ATTN_TC_DECODE=7` are the code defaults, so the code defaults and the production configuration give the same decode arithmetic, and speculative output is equal to plain greedy output (quality gate L2: 4 of 4 cases exact).

**Owner's primary scene: pi main session with concurrent subagents** (suite `sub`, 67 requests, cold, production configuration, test port, client on the server host, new server and SSD directory for each run, order A B B, 2026-12-09 18:52..19:09 UTC). A = the build of before (exe `2ADF5397`, row class off), B = the deployed exe `48CF926F` (row class on). The A run agrees within 1 % with the two runs of the same exe in the A/B of the morning (`40.15` / `40.43 ms` for the 1-stream step).

| Metric | A (1 run) | B, deployed (2 runs) | B against A |
|---|---|---|---|
| Wall time of the session | `288.3 s` | **`280.0` / `282.0 s`** | `-2.5 %` |
| Decode time on one fixed token mix (modelled) | `174.7 s` | **`167.4` / `167.3 s`** | `-4.2 %` |
| Server decode time for each 1,000 output tokens | `6.31 s` | **`6.23` / `6.24 s`** | `-1.2 %` |
| 1-stream decode step | `40.53 ms` | **`39.28` / `39.18 ms`** | `-3.2 %` |
| 2-stream / 3-stream round (GPU) | `44.34` / `54.96 ms` | **`42.42` / `51.90 ms`** | `-4.5 %` / `-5.6 %` |
| 4-stream round (GPU) | `59.24 ms` | `58.00` / `57.98 ms` | `-2.1 %` |
| Turn wall time, median / p90 | `4.28` / `21.8 s` | `4.42` / `18.9 s` | |
| Prefill, server sum | `50.73 s` | `51.04` / `51.44 s` | not changed |
| Turns that end at the token limit | `3` | `2` / `2` | |
| Turns with another text in the second run of the same exe | `17 of 67` (A/B of the morning) | **`0 of 67`** | the output repeats |
| Failed requests; lowest free VRAM | `0`; `484 MiB` | `0`; `482` / `488 MiB` | |

Capacity cell on B (4 x 72K cold + 4 x 1,024 output tokens): 4 of 4 complete, `rr_reason_blocks` 0, `victim_pauses` 0, 0 failed, pool `308,592` tokens, wall `144.0 s`.

**Quality gate** (`eval/check_quality.py`, code defaults): **PASS (partial: 6 parts are not supported by this engine)**; the same verdict with the production environment.

| Level | Result | Detail |
|---|---|---|
| L0 unit tests | PASS (partial) | 25 of 25 pass (CTest output of the same build `nl-integ8`, 2026-12-09). `e2e_mini` GATE 4a / 4b now assert a bound on the cold logits across two chunk splits, not bit equality (Known Issues). Not supported: tests with `INK4060_REFERENCE_KERNELS=1`, sanitizer builds, zero-warning build |
| L1 NLL parity | PASS | 1,024 corpus tokens: defaults `0.25798` against reference kernels `0.25934` (delta `-0.00136`, limit `0.015`); the production environment gives the same value. Full corpus (11,861 tokens, one run each, CLI of the build of before with the switches set): reference `0.78536`; row class on `0.78695` (delta `+0.00159`, KLD `0.0239`, top-1 equal `96.05 %`, top-5 `99.92 %`); row class off (production up to 2026-12-09) `0.78729` (delta `+0.00193`, KLD `0.0200`, top-1 `96.25 %`, top-5 `99.95 %`) |
| L2 speculative exact match | PASS (partial) | 4 of 4 cases exact (defaults and production); wrap rewind of the local window exact. Not supported: Monte Carlo test for sampling. The 4 cases compare plain decode with single-stream verify blocks; fused rounds are covered by the pi session above (2 runs, 0 of 67 turns different) and by the unit tests `rowclass` and `e2e_mini` GATE 3d |
| L3 server | PASS (partial) | health, OpenAI SSE, Anthropic SSE, tool call, warm = cold 4/4 (one stream at a time); not supported: 4 streams at the same time, leak check |

**Decisions of 2026-12-09** (the owner gave the open decisions of the measurement of the morning to the main agent): (1) the row class and the tensor-core decode attention are the code defaults and the production setting, so L2 passes on the defaults; (2) the words "lossless" and "zero quality loss" and the header cell `KLD 0.0216 / 96.9%` are replaced by the measured statements of this file; (3) L2 stays the exact greedy match; (4) the top level of the scorecard is the code defaults, which now give the production arithmetic.

**History: state of 2026-12-08.** The table below is the batch of 2026-12-07, [section 2.4](#24-bit-identical-batch-of-2026-12-07-strict-end-to-end-ab): strict HTTP A/B, 4 streams, loopback client, production-equivalent flags (cache on):

| Metric (HTTP, 4 streams) | Before the batch | `main` (production configuration) |
|---|---|---|
| `4 x 72K` cold prefill, RAM tier full (first request start .. first token of the last stream; 5 runs per side) | `181.34 s` | **`130.76 s`** (`-27.9 %`) |
| `4 x 72K` fused-4 decode round (server loop iteration) | `102.63 ms` | **`96.32 ms`** (`-6.1 %`) |
| `4 x 72K` decode, sum of all streams, same prompts (3 pairs) | `126.3..129.2 tok/s` | **`135.3..138.7 tok/s`** (`+7.2..+7.4 %`) |
| `4 short` (4 x 1.2K prompt tokens) fused-4 decode round | `63.85 ms` | **`57.28 ms`** (`-10.3 %`) |

These numbers were measured with `INK4060_ATTN_TC_DECODE` off. Production start configuration of the A/B: [`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md). Since 2026-12-08 01:21 UTC, by owner decision, the production start configuration also enables the tensor-core decode global attention (`INK4060_ATTN_TC_DECODE=7`). This switch was off by default up to 2026-12-09 (it is `7` by default since then) in the code and is not bit-identical to the single-precision path. The capability A/B that compares it with the default path is paused and incomplete (no verdict, no quality claim). Perf gate of the production configuration (`scripts/perf_gate.py`, HTTP, tunnel client, new server process for each side, **one run each**, GPU power limit 175 W):

| Metric (HTTP perf gate) | Switch off | `INK4060_ATTN_TC_DECODE=7` (production) |
|---|---|---|
| `4 x 72K` cold fused-4 decode round (server loop iteration) | `93.82 ms` | **`63.10 ms`** (`-32.7 %`) |
| `4 x 72K` cold decode, sum of all streams (client) | `137.9 tok/s` | **`203.3 tok/s`** (`+47.4 %`) |
| `4 x 72K` cold prefill (first request start .. first token of the last stream) | `128.70 s` | `128.46 s` (not changed) |
| `4 short` fused-4 decode round / decode, sum of all streams | `57.01 ms` / `198.3 tok/s` | `55.95 ms` / `215.2 tok/s` |
| `1 short` decode | `48.1 tok/s` | `49.1 tok/s` |

A second run of the production configuration (same process, RAM tier partly used) gave `63.47 ms` and `203.0 tok/s`. The CLI numbers of the switch are in the last section (History: CLI measure). Sections 2.1 to 2.3 are earlier results; they are kept as history.

### 2.1 Kernel & Multi-Stream Benchmarks, History (2026-12-05, RTX 4060 Ti)

All kernel speedups below are **bit-identical** to their reference kernels (verified by FNV-1a logit/token hashes and unit test suites):

| Benchmark | Branch / Harness | Before (Ref / Baseline) | After (Optimized) | Speedup / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Staged Global Attention Microbench** (`rows=512`, `P=75K / 131K / 299K`) | `perf/prefill` / `perf/integ` (`pf_bench`) | `23.60 / 41.20 / 93.14 ms` (`~20.1 TF`) | **`15.31 / 26.72 / 60.16 ms`** (`30.9–31.3 TF`) | **`1.54×–1.55×`**, bit-identical (`diff=0`, hash equal) |
| **HTTP Server 4-Way × `~74.1K` (`296,487` prompt tok, `k4v4-g3`)** | `perf/integ` (`integ3` A/B, `0` host KV) | Prefill `245.0–245.7 s` · Decode `77.4–77.6 tok/s` (`~74.6` earlier baseline) | Prefill **`210.6–210.8 s`** · Decode **`95.2–95.3 tok/s`** | `170.2 → 137.7 ms/round`, bit-identical 4-stream SHA |
| **HTTP Server 4-Way × `72K` / `74.1K`, Prefix Cache ON** (live flags, warm cache, strict A/B `A B B A A B`) | `perf/fusefix` / `main` (same exe, `INK4060_FUSE_EVICT=0` vs default) | Decode `51.9 / 51.9 tok/s` (`47.1–55.4`) | Decode **`118.3 / 116.1 tok/s`** (`104.6–125.2`) | Aggregate decode tok/s, mean of 3 runs per side; `rr_reason_blocks` `169–199 → 0`; prefill unchanged (`208.7 → 208.1 s`, `220.6 → 220.1 s`). Scheduler fix, no kernel change |
| **HTTP Server 4-Way × `72K`, Cold Prompts, RAM Cache Tier Full** (`287,858..287,870` prompt tok, live flags, cache on, strict A/B `A B B A A B`) | `perf/evictwalk` / `main` (exe of `38404c5` against the exe with the eviction fix) | Prefill `220.9 s` (`220.6..221.3`), of it `43.2 s` outside the prefill steps | Prefill **`182.9 s`** (`182.4..183.3`), of it `5.4 s` outside the prefill steps | **`-38.0 s` (`-17.2%`)** prefill time (first request start .. first token of the last stream), 3 runs per side. Timed prefill steps `177.6 → 177.5 s`, aggregate decode `124.3 → 127.2 tok/s` (ranges overlap), fused-4 round `102.7 → 102.9 ms`: not changed. CPU bookkeeping only, same blocks evicted in the same order |
| **HTTP Server 4-Way × `~74.1K`, All Kernels** (`296,487` prompt tok, `k4v4-g3`) | `perf/final` / `main` (A/B against the deployed exe, order A B B A A B) | Prefill `245.9 s` · Decode `77.4 tok/s` | Prefill **`211.1 s`** · Decode **`124.6 tok/s`** | `170.8 → 104.7 ms/round` (**`+61.0%`** decode, **`-14.2%`** prefill time), bit-identical |
| **HTTP Server 4-Way × `~74.1K`, Global Verify Rows Kernel** (`296,487` prompt tok) | `perf/attn2` / `main` (A/B against the `perf/integ` build, order A B B A) | Prefill `210.6–211.4 s` · Decode `95.1–95.2 tok/s` | Prefill `211.0–211.2 s` · Decode **`106.6 tok/s`** | `137.8 → 122.4 ms/round` (**`+12.0%`** decode, prefill unchanged), bit-identical 4-stream SHA |
| **Global Verify Attention Microbench** (`rows=4`, 8-visit slab, `P=75K / 299K`) | `perf/attn2` / `perf/integ` (`ink4060_test_attn_fast --bench 8`) | `2.769 / 10.677 ms` (reference) · `1.724 / 6.619 ms` (first fast rows kernel) | **`1.233 / 4.392 ms`** | **`2.25× / 2.43×`** vs reference (`1.40× / 1.51×` vs first fast kernel), bit-identical (`quick` / `--full` / `--big`: `0` mismatching words) |

### 2.2 Baseline Comparison, History (Release v1.0 / former production branch `perf/300k-150tps`)

Default profile on **Windows 11 WDDM**: `k4v4` AUTO-VRAM + DSpark Block-8 ON + `0 MiB`-permanent-VRAM Vision + 3-tier `VRAM ↔ 25% RAM ↔ 200 GiB SSD` cache (no fixed `--parallel` cap).

| Metric | `ink4060` (`12g-tight + k4v4`) | Strata `SQ-10` (`0.1.67`) | Strata `SQ-15` (`0.1.67`) |
| :--- | :---: | :---: | :---: |
| **GPU Weights + Drafter** | **`12,553 MiB`** (`0` spill) | `13,322 MiB` | Spills 189 experts (`942 MB` PCIe) |
| **Max Full-VRAM Context** | **`201,536–204,560 tok`** (`~322K` w/ `k4v4-g3`, `0` spill) | `100K` (manual `--ctx-size`) | `16K` (OOM beyond) |
| **Prefill (`2K / 16K / 64K / 100K / 150K`)** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136`** tok/s | `1,563 / 1,378 / 970 / 790 / —` | `962` / OOM |
| **1-Stream Decode (DSpark ON)** | `53–68` short · `46–55` (`16K–64K`) · `28.6` (`150K`) | **`79–95`** short · `56.8` (`64K`) | `39.5–42.0` tok/s |
| **Adaptive 1–4 Way Fused Decode** | **`80–87` (2-Way) · `90–96` (3-Way) · `89–111.6 tok/s` (4-Way)** | Single-stream or non-spec batch | — |
| **Prefix Reuse & SSD Restart** | **`99%+` reuse · `4.9s` (`64K`) / `9.2s` (`150K`)** | Unsupported (`reused=0`) | Unsupported |
| **Vision (Screenshots / 4K)** | **`0 MiB` permanent VRAM (`~200 ms` warm)** | Permanent VRAM | Supported |

Full historical measurements: [`docs/BASELINES.md`](docs/BASELINES.md).

### 2.3 Regression Guards (2026-12-06)

A silent fallback (fused DSpark rounds -> single-stream steps, fast kernels -> reference kernels) is now visible in three places:

- **Server counters** (`/api/status` `sched`, `/metrics`): `multi_decode_tokens_fused`, `multi_decode_tokens_single`, `single_decode_steps_multi`, `rr_reason_*`, `rr_prefill_no_decoder`, `jobs_no_fused`, `victim_pauses`, `headroom_evict_*`, `fused_evict_*`. Fused coverage = fused tokens / (fused tokens + single-step tokens while two or more streams decode). Measured cost of the counters: 4 x 72K fused-4 round `102.12 ms` without (2 runs: 101.92, 102.32) against `102.52 ms` with the counters (4 runs: 101.49..103.96); the difference is inside the run-to-run range.
- **Performance gate** `scripts/perf_gate.py` (limits in `scripts/perf_gate_baseline.json`; no other traffic on the server; about 10 minutes): `4 x short`, `1 x short`, `4 x 72K`, `4 x 74.1K` with other prompts while the prefix cache holds the pool, and the same prompts again (cache hit). Each gate run uses new prompts (random first line). One `PASS`/`FAIL` line per check, then `PERF GATE: PASS|FAIL`. `scripts/perf_gate_postcheck.sh` prints `POSTCHECK: ROLLBACK NEEDED` on a FAIL; `scripts/perf_gate_hook.py` puts this step into a deploy postcheck script.
- **Production watch** `scripts/fused_watch.py`: one `/api/status` read per call (cron), a log line when the coverage is low, a fused round was refused for KV blocks, a stream was paused, or a request failed. It creates no load and restarts nothing.
- **Scheduler stall guards** (`tests/test_sched_stall.cpp`, CPU only): (1) A prefix-cache hit that needs SSD data is read and checksum-verified by an I/O thread; the scheduler thread keeps the rounds of the active streams, answers `/api/status`, accepts new requests and copies each verified run into its reserved VRAM blocks between rounds. The blocks become visible to the cache only when the full prefix is verified and copied. Admission order is unchanged and one restore runs at a time; the requests of one admission pass start together when the pass ends. (2) Response streams go through a per-stream output queue that the connection thread sends, so the scheduler thread makes no socket call. A client socket has a `30 s` send timeout (per `64 KiB`) and a stream queue holds at most `4 MiB`; at either limit only that stream is cancelled (its slot and KV are freed, its prefix stays in the cache) and `ink4060_stream_slow_client_cancels_total` in `/metrics` counts it.

Baseline (test port, `--chunk 1024`, live-equivalent flags, new server process and empty SSD cache per gate run; decode = client-side aggregate tok/s over the window first token .. last token of all streams; round = server loop iteration of a fused-4 round):

| Scenario | Decode tok/s | Fused-4 round | Prefill (all streams) | Fused coverage |
|---|---|---|---|---|
| `4 x 1K` (4 runs) | `179.1..183.9` | `61.7..64.7 ms` | `3.85..3.98 s` | `0.995..1.000` |
| `4 x 72K` cold (4 runs) | `123.1..130.6` | `101.5..104.0 ms` | `179.4..181.6 s` | `0.998..1.000` |
| `4 x 74.1K` cold, the cache holds the KV pool, RAM tier has space (2 runs) | `101.4`, `121.3` | `104.5`, `104.6 ms` | `193.2`, `194.1 s` | `0.999`, `1.000` |
| `4 x 74.1K` same prompts again (2 runs) | `121.4`, `128.1` | `103.7`, `104.3 ms` | `2.2`, `2.6 s` (297,280 cached tokens) | `1.000` |

**Cache state and cold prefill time (2026-12-06).** The cold prefill numbers above, and all earlier cold prefill numbers in this file, were measured with an empty cache: a new server process, so the RAM tier of the prefix cache had free space. A server with traffic has a full RAM tier most of the time. In that state each eviction call of the scheduler (one per prefill chunk) walked from every block of the protected parent chain to the root (`d * (d + 1) / 2` map lookups, about 10 million for a 72K-token prefix), on the scheduler thread, outside the timed prefill steps. `main` now reads each node one time per call and makes the ancestor set only when it is necessary. Same eviction decisions: the test `prefix_evict` compares the new walk with the replaced logic, and a random state-machine driver gave equal traces for the old and the new build (2,000 seeds, about 1.46 million trace lines, MSVC and clang).

Strict HTTP A/B (test port, live-equivalent flags, `--chunk 1024`, cache on; A = exe of `38404c5`, B = exe with the fix; order `A B B A A B`; each segment = new server process on a copy of the same SSD cache directory, three 4 x 72K cache-hit requests to fill the RAM tier to 100 %, then one cold 4 x 72K run with new prompts, 0 cached tokens). Prefill = first request start .. first token of the last stream; step sum = server `prefill_ms_sum`; decode = client-side aggregate tok/s:

| 4 x 72K cold, state of the RAM tier | Exe | Prefill (all streams) | Timed prefill steps | Outside the steps | Decode tok/s | Fused-4 round |
|---|---|---|---|---|---|---|
| Full (3 runs) | A | `220.70`, `220.60`, `221.31 s` | `177.4..178.1 s` | `43.19..43.33 s` | `121.3..129.7` | `102.3..102.9 ms` |
| Full (3 runs) | B | `182.87`, `182.43`, `183.33 s` | `177.0..177.9 s` | `5.41..5.43 s` | `125.2..128.4` | `102.2..104.0 ms` |
| Has space, VRAM blocks go to RAM (1 run) | A / B | `186.47` / `179.89 s` | `178.97` / `176.53 s` | `7.51` / `3.36 s` | `126.7` / `126.9` | `102.5` / `102.5 ms` |
| Empty cache, no eviction (1 run) | A / B | `179.81` / `178.33 s` | `178.12` / `176.65 s` | `1.69` / `1.69 s` | `123.3` / `124.4` | `102.5` / `102.6 ms` |

Fused coverage `0.998..1.000` and `rr_reason_blocks` `0` in all runs. The two single-run rows are one sample per side: an indication, not a result. The same prompts gave the same output hashes with A and B (2 cold prompt sets, 1 cache-hit set in 13 runs). A 4 x 72K cache hit that must move 18K idle VRAM blocks to RAM (16 new tokens per stream): prefill `17.6..20.3 s` with A (37 requests) against `6.4..9.2 s` with B (65 requests); a cache hit from SSD on a new server (no eviction): `7.8..8.0 s` with both. CPU-only benchmark of the eviction calls (`ink4060_test_prefix_evict --bench`, same block counts as the server, Ryzen 5 5600G, MSVC): RAM tier full `30.1..47.2 s` -> `2.2..2.9 s` per cold 4 x 72K run (`87..136` -> `6.3..8.4 ms` per call); RAM tier with space `4.25` -> `0.29 s`; the 8 checkpoint inserts of a run `2.4..6.2` -> `0.08..0.17 s`. On 2026-12-06 the gate limits for cold prefill (`scripts/perf_gate_baseline.json`) were still the empty-cache values; they were recorded again on 2026-12-07 (section 2.4).

### 2.4 Bit-Identical Batch of 2026-12-07: Strict End-to-End A/B

This batch merges the single-node kernel work (MoE prefill wide kernel and two-pair fragment decode, interleaved global and staged local prefill attention, relative bias inside the local attention kernel, wide-tile dense GEMM, decode small-kernel chain, drafter kernels), the batched MoE prefill of two streams, the asynchronous SSD restore and the per-stream output queue. With the default switches every kernel path gives the output bits of `INK4060_REFERENCE_KERNELS=1` (CLI, fixed schedule: 8 of 8 token hashes at `4 x 72K` and at `4 x 1.2K`, also with `INK4060_MOE_PF_BATCH=1`; `--chunk-scan`, 29 lengths, `differ=0`). The path that changes output bits (`INK4060_ATTN_TC_DECODE`) is off and is not part of these numbers.

**End to end (HTTP).** Test port, live-equivalent flags (`--kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 8192`, `INK4060_MULTI_FUSE=31`, prefix cache on, RAM tier automatic). A = server of the previous `main` with the previous start configuration. B = server of this batch with `INK4060_MOE_PF_BATCH=1` and `--vram-headroom-mib 152` (KV pool equal to A at an equal VRAM budget). Order `A B B A A B B A A B`. Each run: a new server process on a copy of an SSD cache directory that the same exe made (three cold `4 x 72K` runs), `4 short` and `1 short` with new prompts, `4 x 72K` cache hits until the RAM tier is 100 % full, then the measured cold `4 x 72K` run with prompts that no server has seen (0 cached tokens, 1,024 new tokens per stream). **Client on the server host (loopback)**, 4 streams started 50 ms apart. Prefill = first request start .. first token of the last stream; step sum = server `prefill_ms_sum`; decode = client-side aggregate tok/s (first token of any stream .. last token of any stream); round = server loop iteration of a fused-4 round. Values: mean (min..max).

| Scenario (HTTP, 4 streams unless stated) | Metric | A | B | Result |
|---|---|---|---|---|
| `4 x 72K` cold (287,842 prompt tokens), RAM tier full, 5 runs per side | Prefill (all streams) | `181.34 s` (`180.58..182.01`) | **`130.76 s`** (`130.15..131.22`) | **`-27.9 %`**, ranges do not overlap |
| | Timed prefill steps / outside the steps | `177.23 s` / `4.12 s` | `127.92 s` / `2.84 s` | |
| | Fused-4 round | `102.63 ms` (`101.32..103.62`) | **`96.32 ms`** (`94.80..98.82`) | **`-6.1 %`**, ranges do not overlap |
| | Decode tok/s, all streams | `127.1` (`120.5..132.9`) | `130.8` (`116.2..140.9`) | ranges overlap; each run has its own prompts (a stream that ends late decodes alone). With the same prompts (the three runs of the next two rows): `+7.2..+7.4 %` |
| | Fused coverage, `rr_reason_blocks`, pair steps / fallbacks | `0.998..1.000`, `0`, - | `0.999..1.000`, `0`, `140` / `0` | |
| `4 x 72K` cold, empty cache (1 run per side) | Prefill / round | `176.45 s` / `102.22 ms` | `129.06 s` / `95.21 ms` | one run per side: indication |
| `4 x 72K` cold, RAM tier has space (2 runs per side) | Prefill / round | `179.38 s` / `103.45 ms` | `130.70 s` / `96.27 ms` | `-27.1 %` |
| `4 x 72K` cache hit from SSD on a new server (6 runs per side, 64 new tokens) | First token of the last stream | `6.38 s` (`6.35..6.43`) | `5.67 s` (`5.61..5.71`) | `-11.1 %`; scheduler-thread admission time `5.45 s -> 0.08 s` |
| `4 x 72K` cache hit from VRAM (6 runs per side) | First token of the last stream | `0.774 s` (`0.762..0.783`) | `0.625 s` (`0.621..0.634`) | `-19.2 %` |
| `4 short` (4 x 1.2K prompt tokens, 256 new), new server, 6 runs per side | Fused-4 round | `63.85 ms` (`62.85..64.48`) | `57.28 ms` (`56.88..57.69`) | `-10.3 %` |
| | First token of the last stream | `3.39 s` (`3.23..3.50`) | `2.55 s` (`2.51..2.64`) | `-24.7 %` |
| | Decode tok/s, all streams | `183.8` (`168.6..200.9`) | `204.3` (`196.7..213.2`) | ranges overlap, prompts differ per run. Same prompts, 1 pair: `193.3` -> `216.5` |
| `1 short` (1.2K prompt tokens, 256 new), 6 runs per side | First token / decode tok/s | `0.955 s` / `49.9` (`45.6..56.8`) | `0.794 s` / `51.9` (`47.7..55.2`) | first token `-16.9 %`; decode: prompts differ per run, no provable change (same prompt, 1 pair: `45.6` -> `46.6`) |
| 3 streams decode, 1 cold 72K request arrives (2 runs per side) | First token of the new request | `49.5`, `50.4 s` | `39.3`, `39.1 s` | `-21.6 %` |
| | Decode of the 3 streams during that prefill, per stream | `4.3..5.3 tok/s` | `5.8..6.8 tok/s` | one prefill chunk runs after each decode round in both servers |

- **Loopback against a network client.** One pair of the main scenario was driven by `scripts/perf_gate.py` over a tunnel (round trip 322 ms): prefill `186.08 s` (A) and `133.60 s` (B), decode `119.5` and `108.9 tok/s`, round `103.59` and `96.82 ms`. The uploads of the four prompts end at different times, so the prefill is 3..5 s longer and the client-side decode tok/s is lower and noisier; the server-side values are the same. In the tunnel run of B the first stream had its first token about 5.7 s before the last one, so the client-side aggregate decode value is lower although the round is faster and all streams end 55 s earlier. The numbers of sections 2.1 and 2.3 were measured over that tunnel.
- **Stress on B** (30 minutes, 256 requests: long decoders, `4 x 20K`, 72K cache hits, cold 72K, client cancels, clients that stop reading): no request without an end, `restore_sync_fallbacks` 0 of 194 restores, `rr_reason_blocks` 0. A client that stops reading is cancelled after 50 s (TCP buffers full, then the 30 s send timeout); the three other streams kept `84.7..87.2 tok/s` per stream in that time. An SSD restore of a 72K prefix while three streams decode: first token after `1.51`, `1.54 s` (`1.82 s` on an idle server); `/api/status` answered in 6 ms or less during the restore.
- **GPU clock warm-up at admission (`INK4060_ADMIT_WARMUP`, code default on).** Measured on B, single requests after 5 s / 60 s of idle: a 72K SSD hit is `0.21..0.39 s` faster with it (`1.59` against `1.80 s`), a short prompt is equal, a 72K hit from the RAM tier is `0.05 s` slower (`1.412 s`, `1.398..1.446`, against `1.363 s`, `1.327..1.380`; 8 hits each). The production start command sets `INK4060_ADMIT_WARMUP=0`. The A/B table above was measured with the switch on; with it off the short scenarios are equal (`4 short` first token `2.54 s`, round `56.98 ms`, 2 runs) and the `4 x 72K` SSD hit is `5.96 s`.
- **Output over HTTP.** Cold `4 x 72K` runs with the same prompts gave the same 12 output hashes with A and B. In a burst of four cache-hit requests on an idle server the first stream (in the VRAM-hit burst up to three streams) has another output than with A, and B gave two output sets for the VRAM-hit burst: the asynchronous restore admits the four requests in one pass, so the first stream no longer runs single-stream steps before the others join. The bits of a stream depend on the fused width of its rounds (see Known Issues); no kernel differs.
- **VRAM.** The pair prefill uses 63 MiB of scratch; the headroom of the pool sizing is lower by the same amount, so the KV pool is equal (315,296 tokens for both configurations at the same budget in one session). Physical free VRAM of B: `541..575 MiB` when the server is ready, `293..353 MiB` after a cold `4 x 72K` run with the RAM tier full, `113 MiB` in the worst state of the stress (54 CUDA graph captures).

The CLI numbers of this batch (full model, fixed schedule) are in the last section (History: CLI measure).

Isolated kernel numbers of the single nodes (micro-benchmarks, each against its own baseline in the same batch) are in the node reports and in `docs/PERF_SWITCHES.md`; they are not end-to-end numbers.

**Gate limits (`scripts/perf_gate_baseline.json`), re-recorded for this server:** `short4` decode `150 -> 165 tok/s`, prefill `6 -> 5 s`, round `72 -> 63 ms`; `short1` decode `39 -> 40 tok/s`, prefill `3 s` (not changed); `long72` decode `86 -> 92 tok/s`, prefill `196 -> 147 s`, round `112 -> 107 ms`. The `4 x 74.1K` limits are those of 2026-12-06 (not measured in this A/B). The gate client runs over the tunnel. Production gate after the deploy of this batch (start command with `INK4060_ADMIT_WARMUP=0`; new server process, then again with the RAM tier full): `long72` (cold `4 x 72K`) prefill `129.05 s` and `132.75 s`, round `97.15` and `96.94 ms`, decode `113.0` and `110.6 tok/s`; `short4` prefill `3.39` and `3.24 s`, round `57.44` and `56.79 ms`; `long74_full` (cold `4 x 74.1K`, RAM tier full) prefill `138.21 s`, round `96.08 ms`, decode `110.0 tok/s` (limits of 2026-12-06 for the server before: `193.2..194.1 s`, `104.5..104.6 ms`). Since 2026-12-08 the `long72` limits are for `INK4060_ATTN_TC_DECODE=7`: decode `92 -> 150 tok/s`, round `107 -> 75 ms` (from 2 runs, so with wider margins than the other limits); the global attention counter check accepts the FP32 fast kernel or the tensor-core kernel (`docs/PROD_CANDIDATE_CONFIG.md`).

---

### 2.5 Batch of 2026-12-08 (`perf/integ5`): Strict End-to-End A/B

This batch merges the prefill work (fused controller, messages and RMSNorm launch; relative table without the stack
copy; split of the global attention tail; embed double buffer), the decode work (n-tile tensor-core attention kernel,
two-row MoE launch, fast local attention of single-stream verify launches), the scheduler host work, and one
configuration change: `--dspark-kv-window 16384` (was `8192`).

**Method.** Test port, production flags (`--kv-quant k4v4-g3 --chunk 1024 --vram-headroom-mib 152`,
`INK4060_MULTI_FUSE=31 INK4060_MOE_PF_BATCH=1 INK4060_ADMIT_WARMUP=0 INK4060_ATTN_TC_DECODE=7`), prefix cache on, a new
server process for each pass, loopback client, temperature 0, the same prompts for A and B (source code text, 1,024 new
tokens for each stream at 72K). A = production exe with `--dspark-kv-window 8192`. B = exe of this batch with
`--dspark-kv-window 16384`. First token = start of the first request to the first token of the last stream (client).
Decode tok/s = sum of (completion tokens - 1) / (last token - first token), client. Round = full scheduler iteration
(server). One run for each side is an indication, not a result.

| Cell | Metric | A | B |
|---|---|---|---|
| `4 x 72K` cold, 3 runs for each side | First token | `129.08 s` (`128.09..130.10`) | **`120.24 s`** (`119.50..120.62`), `-6.8 %` |
| | Decode tok/s, all streams | `147.8` (`143.4..150.6`) | `153.1` (`150.5..156.3`), ranges overlap |
| | Fused-4 round | `68.04 ms` | `67.68 ms` |
| `4 x 72K` cold, RAM tier full, 1 pair | First token / decode | `131.53 s` / `147.9` | `119.48 s` / `153.7` |
| `4 x 72K` cold over a network tunnel (`scripts/perf_gate.py` `long72`), 1 pair | First token / decode / round | `127.70 s` / `197.1` / `65.09 ms` | `121.13 s` / `198.7` / `63.90 ms` |
| `1 x 200K + 3 x 28K` cold, 1 pair (B with the window 8192, 2 pairs: `170.49 s` -> `163.01 s`, `26.9` -> `28.3`) | First token / decode | `170.04 s` / `26.5` | `162.89 s` / `28.1` |
| `4 x 72K` from the SSD cache / from VRAM, 1 pair | Decode | `145.9` / `127.1` | `156.7` / `143.9` |
| `2 x 72K` from VRAM, 3 runs for each side | First token / decode | `0.36 s` / `74.4` | `0.34 s` / `80.1` |
| `4 x 20K`, 1 pair | First token / decode | `29.91 s` / `166.2` | `28.42 s` / `169.3` |
| `4 x 8K`, 1 pair | First token / decode | `11.76 s` / `186.9` | `11.15 s` / `200.0` |
| `4 short` (1.2K), 1 pair | First token / decode / round | `2.57 s` / `163.3` / `57.52 ms` | `2.44 s` / `172.5` / `56.09 ms` |
| `4 x 72K` prose, 1 pair | First token / decode | `128.05 s` / `134.8` | `119.37 s` / `136.7` |

Measured with exe B and the window 8192 (one pair each, output identical to A in every stream): `1 short` decode
`50.9` -> `69.9 tok/s` (single-stream step `66.84` -> `49.16 ms`), `1 x 8K` `53.1` -> `72.0`, `2 x 8K` `93.7` -> `95.2`,
`3 x 8K` `118.4` -> `124.1`, `3 x 72K` cold first token `98.59` -> `91.83 s`, `72K + 36K + 8K + 1.2K` first token
`54.72` -> `52.01 s`.

- **Drafter window.** A stream whose text repeats a passage that lies more than 8,192 tokens back had a low draft
  acceptance. The CLI numbers of this choice (fixed schedule) are in the last section (History: CLI measure).
- **Pool cost.** The drafter KV grows from 50.9 to 95.9 MiB: about 7,090 tokens of the KV pool at equal free VRAM
  (12288: about 3,545). The production pool becomes about `295,100..296,200` tokens (calculated). `4 x 74.1K` + 1,024 new
  tokens for each stream (300,583 tokens) fitted the pool of the window 8192 and does not fit this pool: the capacity
  floor is `4 x 72K`.
- **Capacity.** Server with a pool of 299,072 tokens: cold `4 x 72K` + 1,024 new tokens for each stream completes with
  `rr_reason_blocks` 0 (291,000 tokens in use). With 4,096 new tokens for each stream the pool fills: the server pauses
  one stream (`victim_pauses` 1, `rr_reason_blocks` 2) and all four requests complete; no error.
- **Known item: HTTP text can differ after a stream-count change; fixed-schedule tokens are equal.** With the window 8192 exe B gave the same text as A in all 78 stream pairs. With the window 16384 a
  stream ends in another round, so over HTTP the text of the other streams can differ from that point (the bits of a
  token depend on the number of streams in its round): 43 of 67 stream pairs of the temperature 0 cells are equal
  to the end, the others have the same text up to a point at or after the first change of the stream count.
- **Stress** (21 minutes for each side, the same request order: long decoders, `4 x 1.2K`, 72K cache hits, cold 72K,
  client cancels, clients that stop reading): no request without an end, `restore_sync_fallbacks` 0,
  `rr_reason_blocks` 0 on both sides. The physical free VRAM goes down with each new CUDA graph on both sides
  (A: `439.9` -> `141.8 MiB` with 56 graphs after 12 rounds; B: `429.9` -> `121.7 MiB` with 65 graphs after 12 rounds,
  no change in 3 more rounds). This graph memory is outside the reserve of the pool; a limit by bytes is planned.
- **Second batch of 2026-12-08: byte budget of the decode CUDA graphs.** The start command has
  `INK4060_GRAPH_CACHE_MIB=120`: the lowest physical free VRAM in recorded coding-agent sessions goes from
  `105..183 MiB` to `405..427 MiB`; tokens and speed do not change (`docs/PROD_CANDIDATE_CONFIG.md`).
- **Measured in the second batch, off by default:** prompt-lookup drafts (`INK4060_SPEC_LOOKUP=1`) with the bounded
  depth rule (`INK4060_SPEC_DEPTH=7`): `+13 .. +71 %` decode for 4 streams that print long parts of the prompt again;
  no change for new code, for 1 stream and for recorded coding-agent sessions (lookup drafts gave about 1 % of their
  output tokens). Not in the start command.
- **Where the time of a coding-agent session goes** (production, recorded session with subagents, 67 requests,
  350 s): decode about 68 % of the wall time (45 % of it in single-stream steps, 47 % in rounds of 2 and 3
  streams, 8 % in rounds of 4), prefill 15 %, the rest is tool time of the client and idle time. With 4 unrelated
  sessions at the same time (55 requests, 268 s): prefill 37 %, decode 58 %. The performance gate has this
  session as scenario `pisub` (`scripts/perf_gate.py`).
- **Not in this batch (measured, off by default):** `INK4060_SPEC_DEPTH=7` over HTTP at `4 x 72K`: decode
  `147.8` -> `139.4 tok/s` and physical free VRAM down to `61.8 MiB` (many graph shapes); see `docs/PERF_SWITCHES.md`.

## 3. Known Issues

- **The Default Kernels Are Not Bit-Identical to the Reference Kernels (measured, no capability test)**: since 2026-12-09 `INK4060_ATTN_TC_DECODE=7` (tensor-core decode global attention; in production since 2026-12-08 01:21 UTC) and `INK4060_ROWCLASS16` (one arithmetic class for decode launches of 1..16 rows) are the code defaults (see [`docs/PERF_SWITCHES.md`](docs/PERF_SWITCHES.md), "Paths that change output bits against the reference kernels"). Measured difference against `INK4060_REFERENCE_KERNELS=1`, teacher-forced on the full corpus (11,861 tokens, one run): NLL `0.78695` against `0.78536` (`+0.0016`; gate limit `0.015`), KLD mean `0.0239`, top-1 token equal in `96.05 %`, top-5 `99.92 %` (section 2.0.1). The capability A/B (task suite) is paused and has no verdict, so there is no claim on task quality; output texts differ from those of the reference kernels for the same prompts. `INK4060_ROWCLASS16=0` and `INK4060_ATTN_TC_DECODE=0` give the paths of before. Speed only: HTTP perf gate (ssh tunnel client), one run each, `4 x 72K` fused-4 round `93.82 -> 63.10 ms`, decode `137.9 -> 203.3 tok/s` (section 2.0.1); the CLI numbers are in the last section (History: CLI measure). All numbers of section 2.4 were measured with the switch off. To turn the tensor-core attention off, set `INK4060_ATTN_TC_DECODE=0` in the start command (the variable must be set: no variable now means `7`) and use the `long72` gate limits of commit `fe713ae`.
- **Small Physical VRAM Margin in the Production Configuration**: the MoE pair prefill (`INK4060_MOE_PF_BATCH=1`) holds 63 MiB more scratch; `--vram-headroom-mib 152` keeps the KV pool equal, so this VRAM comes from the free margin. Physical free VRAM: `113 MiB` in the worst state of the 30-minute stress (54 CUDA graph captures), `160.5 MiB` on the production server after the deploy check (RAM tier full, 63 graph captures); both were measured with `INK4060_ATTN_TC_DECODE` off. With the switch on: `436.6 MiB` lowest under load in the perf gate check (the worst state was not measured). With the final exe of 2026-12-10 (draft rules on, graph budget 120 MiB): lowest free VRAM `437..469 MiB` in the pi sessions and `491 MiB` in the capacity cell (section 2.0). One measurement saw the first WDDM demotion when free VRAM would fall below about 90 MiB. If a demotion occurs (process shared memory rises while dedicated memory falls), remove `INK4060_MOE_PF_BATCH=1` and `--vram-headroom-mib 152` together ([`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md), "Back to today").
- **`INK4060_ADMIT_WARMUP` Code Default Differs from Production**: the code default is on; the production start command sets `INK4060_ADMIT_WARMUP=0` (section 2.4). A server started without the variable runs the warm-up.
- **HTTP Multi-Stream Output and Arrival Timing (changed 2026-12-09)**: up to 2026-12-09 the per-stream output of multi-stream HTTP runs could differ between runs, because the composition of the fused rounds depends on when the requests arrive and the bits of a decode token depended on the row count of its launch. With the defaults of 2026-12-09 (row class on, tensor-core decode attention `7`) a greedy decode token has the same bits in each launch shape: two runs of the pi session `sub` (67 requests, up to 4 streams) gave the same text in 67 of 67 turns (before: 17..24 turns different). Not covered: the first token of a request follows the chunk split of its prefill (cache state, pair prefill), and requests with a temperature above 0 depend on the round structure through the draft acceptance test. With `INK4060_ROWCLASS16=0` the behaviour of before returns. Since the 2026-12-07 batch a burst of cache-hit requests is admitted in one pass, so the output of such a burst can differ from that of the server before.
- **200K Needle-in-Haystack Retrieval Failure (2026-12-05, Old Binary, Not Re-Tested)**: in the 2026-12-05 stress test (`208,062`-token prompt run concurrently with 3-way short requests on the pre-integ production binary), 200K needle retrieval **failed** (`ok=false`, empty answer after 64 completion tokens, `278.3 s` wall time). The test was not run again on the current production binary.
- **Chunk 1024 Is Not Bit-Identical to Chunk 512 for Some Prompt Lengths (accepted by the owner 2026-12-06)**: for a prefill segment whose length modulo 1024 is `513..528`, `--chunk 1024` gives other logits than `--chunk 512` (all other lengths `513..1023` are bit-identical). With chunk 512 the last 1..16 rows are a separate launch on the small-row kernel path; with chunk 1024 they are part of one larger launch. Measured on 22 such lengths (0.5K, 1.5K and 33K context, real text): largest logit difference `5.47`, largest probability difference `0.134`, argmax the same in 22 of 22, top-5 order different in 10 of 22; the first token after the prefill was the same in 22 of 22, and the 16 greedy tokens after it were the same in 21 of 22 (different at length `1545`), so the greedy output can change. The two kernel paths were not compared with a full-precision reference, so it is not known which one is closer. Strict HTTP A/B (same exe, cache on, cold prompts, `A B B A A B`, 4 x 72K): prefill `207.30 s` (207.18..207.47) with chunk 512 against `179.48 s` (178.55..180.08) with chunk 1024; aggregate decode `120.2` (113.5..127.0) against `127.5` (126.5..129.5) tok/s, ranges overlap; 4 x 2K TTFT of the slowest stream `6.49 s` against `5.69 s`. Chunk 1024 uses about 12K to 17.5K tokens of the KV pool (test port, three A/B pairs; the pool also moves by about 4K between starts with the same chunk; live pool read-back `315,184` -> `303,280` tokens).
- **Prompt Bits Depend on the Chunk Split (`e2e_mini` GATE 4a / 4b, gate changed 2026-12-09)**: up to 2026-12-09 `e2e_mini` failed in the full CTest run with 2 assertions of GATE 4a / 4b (`logit_diff=0.0918742, gen_match=1`; the same values on the baseline `8a7708e`). The engine does not promise equal prompt bits for two chunk splits, so the gate now asserts what is promised: warm = the same split with no cache, bit for bit (GATE 4a2), the tokens, and a bound on the cold-logit difference (`0.30` when the first launch has 13 rows or more, `3.5` below; 2 times the largest value of all 43 splits of the 44-token prompt, GATE 4a3: `0.1465` and `1.7059` on logits that span `-7.0 .. 5.6`; bit-equal when both launches have 17 rows or more). CTest: 25 of 25 pass. The gate compares the last-token logits of one prefill launch of 44 rows with those of 32 cached rows + one launch of 12 rows; the tokens are equal. GATE 4a2 shows that the prefix cache is not the cause (the same two launches with no cache give the logits of the cache run bit for bit): the bits of a prompt row depend on the row count of its launch. With `INK4060_MOE_M16_MIN_ROWS=12` the difference is 0.0937357, so the MoE kernels of prefill tails take part and are not the only cause. `core_cache` stopped at `tests/test_core_cache.cpp:1658` (`legacy.max_active_requests == 0`) up to 2026-12-09: the test had the old default; the default of `AppSettings` is `4`. The test now requires the default, and the 9 tests after it in the same program (among them all SSD cache tests) run and pass.

---

## 4. Architecture Overview

### Model Target (Inkling-2-Mini, 26.4B MoE)
Verified in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md):
- **Recurrent Loop-Core Transformer**: `hidden_size = 2304`, `24` physical layers executed across `48` virtual visits (`L0..5` outer once, `L6..17` loop core × `3` passes with rank-64 loop controllers, `L18..23` outer once), `AttnRes` every 6 layers, and `ShortConv` (`k=4`) on attention/MLP/KV paths.
- **Hybrid GQA Attention**: `24` query heads / `8` KV heads (3:1 GQA), `head_dim = 128`, relative bias (`d_rel = 16`, `rel_extent = 1024`), `4` global physical layers (`8` visits: `[5, 11, 17, 23]`) and `20` local SWA-1024 layers (`40` visits).
- **Sparse MoE**: `128` routed experts per layer, `Top-8`, `intermediate_size = 1152` (loop core in lossless native NVFP4; outer layers in `NF3_G32_E4M3`).
- **Embedded DSpark Block-8 Drafter (`mtp`)**: `3` layers (`L0/L2` SWA-1024, `L1` global KV) + rank-256 Markov RNN head, tapping visits `[5, 23, 41, 48]`.
- **Lazy Vision Encoder**: BF16 visual weights loaded on demand (`0 MiB` permanent VRAM).

### Codebase Layout
- **`kernels/`** — Custom CUDA C++20 kernels (`sm_89;120a`, strict IEEE-754 — no `--use_fast_math`):
  - `ink4060_kernels.cu` / `ink4060_kernels.cuh`: Core Q6/Q8/NVFP4/NF3 GEMV/GEMM, paged KV read/write, norms, ShortConv, AttnRes, and kernel dispatch headers.
  - `ink4060_phase4_kernels.cu`: High-throughput prefill, verify, and decode kernels — `cp.async`-staged global `k3v3` prefill attention, table-decode (LUT) NVFP4/NF3 MoE prefill, shared-memory staged Q6 `m16` dense linears, bit-identical fast global `k3v3` decode/verify attention, and tile-pipelined local SWA verify attention (`INK4060_DECFIX`).
  - `ink4060_dspark_kernels.cu`, `ink4060_vision_kernels.cu`, `probe_sm89.cu`: DSpark drafter kernels, Vision kernels, and SM89 hardware probe.
- **`src/engine/`** — Execution runtime: `ModelRunner` (48-visit prefill/decode/verify, WDDM CUDA Graph capture/replay, L2 persistence pinning, fused 1–4 way `verify_block_multi`), `DSparkDrafter` (`draft_block_multi`, `speculative_step_multi`), `CudaGraphCache`, `VisionEncoder` (`vision.cpp` / `vision_cpu.cpp`), `RoundProfiler`.
- **`src/cache/`** — 3-tier KV & prefix memory hierarchy: `DynamicKvPool` (paged `k8v4` / `k4v4` / `k4v4-g3` / `k8v4-g3` VRAM slabs + optional GPU-mapped pinned Host RAM), `PrefixCache`, `SsdCacheStore`, `cuda_backend.cu`.
- **`src/format/` & `src/tokenizer/`** — `.ik4060` single-file loader with strict EOF/span checks (`ik4060_loader.cpp`) and pure C++20 BPE tokenizer + hardcoded chat templates (`bpe_tokenizer.cpp`).
- **`src/server/`** — OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) HTTP/SSE server with embedded Management Web UI (`web_ui.hpp`), protocol adapters, and request logging.
- **`tools/`** — Binaries: `ink4060_cli` (inference, profiling, KLD, needle & multi-ctx benchmarks), `ink4060_server`, and `quantize_ik4060`.

---

## 5. Branch Layout

On GitHub this project publishes `main` (and `feat/*` branches that this README does not describe). The other names below are internal working branches. Their work is in the history of `main` (merge commits and commit messages name them); they are not published as separate branches.

| Branch | Role / Contents |
| :--- | :--- |
| **`main`** | **Deployed production head since 2026-12-07.** Contains the bit-identical batch of section 2.4 on top of all earlier integrations. Production start configuration: [`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md); since 2026-12-08 01:21 UTC production also sets `INK4060_ATTN_TC_DECODE=7` (owner decision, see Known Issues). |
| **`perf/integ2`..`perf/integ4`** (internal) | Integration rounds of the 2026-12-07 batch. `integ2`: the node branches `perf/node-p1`..`p4`, `perf/node-d6`, `perf/node-d10`, `perf/node-d11` and `fix/sched-stall` (asynchronous SSD restore, per-stream output queue). `integ3`: adds `perf/node-mb` (batched MoE prefill of two streams, `INK4060_MOE_PF_BATCH`, off by default) and `perf/node-d1` (tensor-core decode global attention, `INK4060_ATTN_TC_DECODE`, off by default). `integ4`: adds `perf/node-p1b`, `perf/node-p6`, `perf/node-d1b`, the memory report, the GPU clock warm-up at admission and client keepalive. Merged into `main` with the end-to-end A/B documents. |
| **`perf/node-*`, `fix/sched-stall`** (internal) | Single-node work branches: each one changes one kernel or scheduler node and is A/B tested on that node only. Merged through `perf/integ2`..`perf/integ4`. |
| **`perf/final`** (internal) | Second integration round: merges `perf/decfix`, `perf/attn2` and `perf/prefill2`; adds the master switch `INK4060_REFERENCE_KERNELS=1`, launch counters for the decfix and transposed-tile paths, and sets the transposed MoE tile off by default. In `main`. |
| **`perf/300k-150tps`** (internal) | Former production branch (v1.0 line). An ancestor of `main`. |
| **`perf/integ`** (internal) | First integration branch: `perf/prefill` + `perf/longctx` attention + warp-barrier (`__syncwarp`) fix + prefill/fast-attn launch counters + CLI A/B diagnostics (`--profile-at`, `--multi-ctx`, token hashes) + the `perf/attn2` global verify rows kernel. In `main`. |
| **`perf/decfix`** (internal) | Bit-identical tile-pipelined local SWA verify attention (`INK4060_DECFIX`), `tests/test_decfix_round.cu`, and expanded `MultiProf` per-class 4-way draft/verify diagnostics. Merged into `main` through `perf/final` (two later commits of this branch are not in `main`). |
| **`perf/prefill`** (internal) | `cp.async`-staged global `k3v3` prefill attention, table-decode NVFP4/NF3 MoE prefill, and `--profile-at` CLI diagnostics. |
| **`perf/longctx`** (internal) | Bit-identical fast kernels for global `k3v3` decode and verify attention + CLI diagnostics (`--profile-at`, `[CTX-HASH]`). |
| **`perf/attn2`** (internal) | Bit-identical global `k3v3` verify attention kernel for `2..8` rows: 4 rows per dot warp, softmax / fetch / decode in the row warps, exact per-row launch bounds (`NT=128..384`). Merged into `perf/integ`. |
| **`perf/prefill2`** (internal) | Transposed remainder tile (`1..8` trailing rows) for table-decode NVFP4/NF3 MoE prefill (`INK4060_MOE_PF_TR`, off by default). |
| **`perf/dense-q6-smem`** (internal) | Shared-memory staged Q6 `m16` dense linears and grouped `q/k/v/rel/gate` launch. |
| **`perf/moe-m16-cfg`** (internal) | Per-shape UF/NT defaults for `m16` verify MoE kernels. |
| **`perf/s3-verify`** (internal) | Scratch guards, verify-graph replay compare, and multi-only diagnostic switches. |
| **`t2/pi-adapter`** (internal) | Step 11 / 11.1 (T2) pi-adapted LoRA weight evaluation and `moe_plan_kernel` `__syncwarp` fix. |

---

## 6. Quantization Precision & Loss vs Original

Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (Apache-2.0, uncensored / abliterated). Loop-critical layers (`L6..17`, executed `3x/token`) are a **bit copy of the native NVFP4 codes of the checkpoint** (no second quantisation; this is a statement about the stored weights, not about the kernels: see Known Issues for the measured difference of the default kernels against the reference kernels):

| Component | Format & Placement | Size | Fidelity vs Source |
| :--- | :--- | :---: | :--- |
| **Loop-Core MoE (`L6..17`, `3x/token`)** | **Native NVFP4, bit copy** (VRAM) | `6.407 GiB` | **`SQNR = inf dB`, `cos = 1.000000`** |
| **Outer MoE (`L0..5, L18..23`, `1×/token`)** | `NF3_G32_E4M3` 3.25 bpw (VRAM) | `4.627 GiB` | `SQNR ≈ 15.8 dB` · `cos ≈ 0.987` |
| **Dense Attention + Unembed** | `Q6_G32` (VRAM) | `0.836 GiB` | `SQNR ≈ 33.0 dB` · `cos = 0.9997` |
| **DSpark Block-8 Drafter (`mtp`)** | `Q8_G32` (VRAM) | `0.315 GiB` | `SQNR = 45.8 dB` · `cos = 0.99999` |
| **Embed + Vision + Control/Norms** | **BF16/FP32 copy of the source tensors** (RAM / Lazy) | `1.525 GiB` | **Bit copy** |

| Profile vs Unquantised Native (`sq15-lossless`) | Context Pool | KLD (lower is better) | Top-1 (higher is better) | Top-5 (higher is better) | Needle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Production file: `12g-tight-dq6-pi` + `k4v4-g3`** against `sq15-lossless-pi`, 10K tokens of `tests/data/realistic_mixed_corpus.txt` (2026-12-02, [`docs/BASELINES.md`](docs/BASELINES.md) 11.1) | `~296K tok` | **`0.0322`** | **`95.65%`** | **`99.95%`** | `293K` needle: exact pass (BASELINES 11.1) |
| Earlier profile, 420-token mixed suite (not the production file): `12g-tight + k4v4` | **`156,576 tok`** | **`0.0216`** | **`96.90%`** | **`100.00%`** | `EXACT PASS` |
| Earlier profile, 420-token mixed suite: High-KV (`--kv-quant k8v4`) | `113,584 tok` | **`0.0138`** | **`97.38%`** | **`100.00%`** | `EXACT PASS` |
| *Reference: Strata `SQ-10` / `SQ-15`* | `100K` / `16K` | `0.0720` / `0.0107` | `92.35%` / `96.68%` | — | — |

---

## 7. Security & Supply-Chain Integrity

Designed against GGUF supply-chain attacks (appended trailing malware payloads & poisoned Jinja2 `chat_template` prompts targeting Coding Agents):

- **No `chat_template` / No Jinja2 Interpreter**: `.ik4060` stores only tensors, numeric `config.json`, and BPE vocab (`tokenizer.json`). Chat formatting is hardcoded in pure C++ ([`bpe_tokenizer.cpp`](src/tokenizer/bpe_tokenizer.cpp)) — weight files cannot inject prompt templates or shell commands.
- **Strict Anti-Trailing-Payload Loader**: [`ik4060_loader.cpp`](src/format/ik4060_loader.cpp) audits all binary spans at load time and rejects overlapping sections, unmapped gaps (`>= 64 B`), out-of-bounds offsets, or **any trailing bytes past EOF**.
- **Zero Pickle / Zero Python**: Quantized in pure C++ strictly from `safetensors` (`edit.pt` and Python scripts are never loaded).
- **Pinned SHA-256 Verification**: [`start.bat`](start.bat) verifies the full SHA-256 of `ink4060-12g-tight.ik4060` (`702296d234255fdcc64f8439d806037c683a3d69be1fb1479e94f91e6faca6ac`) before launch.

---

## 8. Build, Quick Start & CLI Reference

### Quick Start (Portable Windows Release)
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

### Build from Source (CMake + CUDA `sm_89`)
Requires CMake ≥ 3.24, C++20 compiler (MSVC / GCC), and CUDA Toolkit (`CMAKE_CUDA_ARCHITECTURES` defaults to `89;120a`; pass `89` for RTX 4060 Ti only):

- **Windows (Visual Studio / Portable Release)**:
  ```powershell
  .\scripts\build_win.ps1
  ctest --test-dir build --output-on-failure
  .\scripts\package_release_win.ps1 -Version v1.0.0
  ```
- **Linux / Generic CMake (`sm_89`)**:
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
  cmake --build build -j
  ctest --test-dir build --output-on-failure
  ```
  Key built executables: `ink4060_server`, `ink4060_cli`, `ink4060_quantize`, `ink4060_probe`, and test suites (`ink4060_test_kernels`, `ink4060_test_attn_fast`, `ink4060_test_core_cache`, `ink4060_test_cuda_cache`, `ink4060_test_tokenizer`, `ink4060_test_server_http`, `ink4060_test_e2e_mini`; `ink4060_test_decfix`, `ink4060_test_prefix_evict`, `ink4060_test_sched_stall`, `ink4060_test_prefill_pairing`, `ink4060_test_gpu_warmup`).

### CLI Flags (`ink4060_cli`)
Common runtime, profiling, and A/B verification flags (see [`tools/ink4060_cli.cpp`](tools/ink4060_cli.cpp)):

| Flag | Description |
| :--- | :--- |
| `--model <path.ik4060>` | Model file path (embedded tokenizer used unless `--tokenizer` is set). |
| `--kv-quant <mode>` | KV cache quantization: `k8v4`, `k4v4`, `k4v4-g3`, or `k8v4-g3` (`-g3` enables 3-bit global KV). |
| `--max-total-ctx N` / `--kv-mib M` | KV pool size (`0` = auto-VRAM). Optional `--host-kv-mib`, `--ram-cache-mib`, `--ssd-cache-dir`, `--ssd-cache-gb`. |
| `--chunk B` | Prefill chunk size (default `1024`, also the value of the live server since 2026-12-06; `--chunk 512` stays valid). `--no-graph` / `--no-l2-pin` disable CUDA Graphs / L2 persistence. |
| `--dspark` / `--test-dspark` | Enable DSpark Block-8 speculative decoding / run DSpark parity & speed gate. |
| `--profile-at N` | Prefill `N` synthetic tokens, print `[HASH]` (wall time + FNV-1a of last prefill row raw logits), run `ModelRunner::profile_forward` for `chunk` rows and `1` decode row at position `N` (splitting local vs global KV+Attn), then decode 32 greedy tokens and print `[HASH]` + `[LAUNCH-COUNT]`. |
| `--multi-ctx N` | Used with `--test-dspark`: runs a fixed-schedule fused 4-way benchmark where each of 4 streams is prefilled sequentially to `N` tokens (4 windows from `--ctx-file` if large enough, else phase-shifted synthetic text) with DSpark tap ingestion, then executes synchronized 4-way `speculative_step_multi` rounds until the first stream reaches `--ctx-gen` tokens or EOS, printing per-stream `[MULTI-CTX-HASH]` and `[LAUNCH-COUNT]`. |
| `--ctx-file <path>` / `--ctx-gen N` | Text corpus and generation target length for `--multi-ctx` / `--ctx-only`. |
| `--test-needle N` | Run needle-in-haystack + prefix/SSD cache exactness test at context length `N`. |
| `--eval-kld-dump` / `--eval-kld-ref` | Dump or compare token log-probs (supports `--kld-corpus`, `--kld-prefix`, `--kld-tokens`, `--kld-chunk-rows R`). |
| `--round-profile` | Enable per-round DSpark timing breakdown. |

Kernel A/B environment switches: `INK4060_REFERENCE_KERNELS=1` (master switch: all paths use the reference kernels), `INK4060_FUSE_EVICT=0` (scheduler: fused rounds do not free prefix-cache blocks; A/B only), `INK4060_PREFILL_REFERENCE=1` (force reference prefill kernels), `INK4060_ATTN_FAST=0` (disable fast global `k3v3` decode/verify kernels), `INK4060_DECFIX=<mask>` (decode-round fast paths, default all on), `INK4060_MOE_PF_TR=<mask>` (transposed MoE prefill tile, default off), `INK4060_DISABLE_SM120_FP4=1` (disable SM120 FP4 path). The complete table of switches and launch counters is in [`docs/PERF_SWITCHES.md`](docs/PERF_SWITCHES.md).

### Server Start Options of the Production Configuration (`ink4060_server`)

Production start command ([`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md)):

```
set INK4060_MULTI_FUSE=31
set INK4060_MOE_PF_BATCH=1
set INK4060_ADMIT_WARMUP=0
set INK4060_ATTN_TC_DECODE=7
set INK4060_GRAPH_CACHE_MIB=120
set INK4060_ROWCLASS16=1
set INK4060_SPEC_SMALL=1
set INK4060_DRAFT_CONF_RULE=3
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 16384 --vram-headroom-mib 152 --port 18080 --no-open --log-dir off --log-max-mb 0
```

`set INK4060_ATTN_TC_DECODE=7` is in production since 2026-12-08 01:21 UTC and `set INK4060_ROWCLASS16=1` since the deploy of 2026-12-09; both are also the code defaults since 2026-12-09 and are kept explicit in the start command (not bit-identical to the reference kernels; see Known Issues). `set INK4060_SPEC_SMALL=1` and `set INK4060_DRAFT_CONF_RULE=3` are in production since the integ9 deploy of 2026-12-10 (start command SHA-256 `1D3C3C17...43B8`); with the row class in force they are also the code defaults (`INK4060_SPEC_SMALL` not set = `16`; `1` has the shapes of `16` there) and are kept explicit. They do not change the output tokens. Back to the draft rules of before on this exe: set both to `0` (with no line, the code defaults `16` and `3` are in force). Rollback target of the deploy: server exe `48CF926F`, CLI `A734ACFF`, start command `1EE3E7FE`. Without this line and with `--dspark-kv-window 8192` the command is that of the 2026-12-07 batch.

| Option / variable | Default | Description |
| :--- | :--- | :--- |
| `--vram-headroom-mib N` (server and CLI) | `512` (means a headroom of `215 MiB` in the pool sizing) | VRAM headroom of the KV pool sizing; also part of the weight-load limit (`free VRAM - (N + 512) MiB`). Production gives `152`, so that the pool stays equal with the extra pair-prefill scratch. `/api/status` `vram_config` and the `[VRAM-CFG]` start lines show the value in force. |
| `INK4060_MOE_PF_BATCH=1` | off | One MoE call for the prefill chunks of two prefilling streams; bit-identical; adds 63 MiB of scratch VRAM, which the sizing takes from the KV pool unless the headroom is lowered. Ignored under `INK4060_REFERENCE_KERNELS` and with a non-zero `INK4060_MOE_PF_TR`. Counters: `/api/status` `sched.prefill_pair_steps`, `sched.prefill_pair_fallbacks`. |
| `INK4060_ADMIT_WARMUP=0` | on | `0` turns off the GPU clock warm-up at admission (no effect on output bits). Production sets `0`. |
| `INK4060_ROWCLASS16=0\|1` | on (since 2026-12-09) | One arithmetic class (the kernels of the 16-row round) for every decode launch of 1..16 rows. **Changes output bits against the reference kernels.** With `INK4060_ATTN_TC_DECODE=7`: speculative output = plain greedy output. `0`: the row rules of before. Counter: `rowclass16`. |
| `INK4060_SPEC_SMALL`, `INK4060_DRAFT_CONF_RULE` | `16`, `3` with the row class guard (since 2026-12-10); else off | The two draft rules: verify rows of rounds of 2 and 3 streams inside the 16-row budget, and verify rows from the confidence of the drafter. Same output tokens as plain greedy decode while one row class for decode launches of 1..16 rows is in force. Cost: about 3.9 MiB of row buffers = 624 KV pool tokens. `0` = off. Production sets `1` and `3`. Counters: `ink4060_spec_small_mode`, `ink4060_draft_conf_rule`. |
| `INK4060_ATTN_TC_DECODE=0\|1\|3\|5\|7` | `7` (since 2026-12-09; off before) | Tensor-core global verify attention for decode rounds of 1..8 rows and the single-token decode step. **Changes output bits against the reference kernels.** `0` = off. Bit 0 = on, bit 1 = Q as a BF16 pair, bit 2 = P as a BF16 pair (`1` fastest, `7` smallest deviation). Counter: `attn_tc_decode`. |
| `INK4060_MULTI_FUSE=<mask>` | `31` | Fused launches of a multi-stream round; production sets `31`. |
| `INK4060_RESTORE_ASYNC=0` | on | `0`: synchronous SSD restore on the scheduler thread (A/B only). |

---

## History: CLI measure (before 2026-12-10), not comparable with the HTTP measure

All numbers of this section were measured before 2026-12-10 with the CLI (`ink4060_cli`), or with an HTTP client through an ssh tunnel. They are not comparable with the HTTP measure of section 2.0. No CLI speed number was measured on the final exe `737E4EB3` / CLI `F7C9E3B9`. The numbers are kept here only as history.

### Build of 2026-12-09 (integ8): CLI and ssh tunnel cells

Exe `48CF926F` / CLI `A734ACFF` (build `nl-integ8` of `0721365`), integ8 window w3.

**Method.** Copies of the binaries of the build `nl-integ8` (same SHA-256 as the production binaries; measured before the deploy), live server stopped, one stream or one test server at a time, test port `18081`, a new SSD cache directory for each server, temperature 0, greedy. Two configurations: **production** = the environment of the start command (`INK4060_MULTI_FUSE=31 INK4060_MOE_PF_BATCH=1 INK4060_ADMIT_WARMUP=0 INK4060_ATTN_TC_DECODE=7 INK4060_GRAPH_CACHE_MIB=120 INK4060_ROWCLASS16=1`), and **defaults** = no `INK4060_*` variable (the configuration of the quality gate; the row class and the tensor-core decode attention are on by default). Neither configuration is bit-identical to the reference kernels (`INK4060_REFERENCE_KERNELS=1`); the measured difference is in the quality gate table of section 2.0.1. Server options of the start command: `--kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 16384 --vram-headroom-mib 152`. One window of 877 s on 2026-12-09 19:28..19:43 UTC. Every cell is 1 run, but the `pp512` and public HTTP cells (5 runs). Machine-readable record: `history_cli_measure` of [`scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json`](../../../scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json), and the integ8 line of `history.jsonl`.

**Common public conventions** (defaults; the production configuration gave the same server-side values, see below). Decode tok/s excludes the time to first token (TTFT): `(output tokens - 1) / (last token - first token)` (vLLM `1/TPOT`, AIPerf per-user, llama.cpp `predicted_per_second`). End-to-end tok/s includes it: `output tokens / (last token - request sent)` (Artificial Analysis v3, OpenRouter). System tok/s = output tokens of all requests / wall time of the level. Every HTTP request has a new prefix at token 0 (cold, `cached_tokens` 0); the prompt is book text with the instruction to continue it.

| Convention | Value | Form |
|---|---|---|
| `pp512` (llama-bench form) | **`2,557 +/- 5 tok/s`** | CLI, 1 stream, 512 synthetic tokens from position 0, 5 runs after 1 warm-up run |
| `tg128` (llama-bench form, plain decode) | **`59.6 +/- 0.2 tok/s`** | same runs: 128 plain greedy steps at depth 512 (depth 0 is not supported by the CLI). Before the row class: `66.4 +/- 0.3` (a 1-row launch is slower on the kernels of the 16-row class) |
| Decode, 1 stream, speculative decoding on (server default) | **`73.8 +/- 6.1 tok/s`** (client `75.4 +/- 6.3`) | HTTP, `425..564` prompt tokens, 128 output tokens, 5 runs after 1 warm-up; server `timings.predicted_per_second`. Before the row class: `72.1 +/- 3.6` |
| Decode, 1 stream, plain (`"draft": false`) | **`58.2 +/- 0.5 tok/s`** (client `59.2 +/- 0.5`) | HTTP, `595..736` prompt tokens of the next part of the book, 5 runs, same form. Before the row class: `65.8 +/- 0.3` |
| TTFT, 1 stream, cold | **`273 +/- 15 ms`** server; `752 +/- 14 ms` client | the speculative requests above; server = `timings.prompt_ms` (prefill to first token, no network); client = request sent to first token, with about `0.45 s` of network (see below) |
| End-to-end output speed, 1 stream | `52.5 +/- 3.0 tok/s` | client, the same requests (128 output tokens, so TTFT with the network time is a large part) |
| Prompt rate, server side | `1,795 +/- 156 tok/s` | llama.cpp-style `timings.prompt_per_second`, the same requests (about 490 prompt tokens; `2,217 +/- 50 tok/s` at about 690 tokens) |
| System throughput, 4 streams | **`101.1 tok/s`** | HTTP, 4 streams closed loop, 12 requests of about 1,050 prompt tokens and 128 output tokens, client through the tunnel; decode per stream `42.0` (client) / `39.3 tok/s` (server); TTFT p50 `2,004 ms` client, server prompt time mean `1,131 ms` (prefill waits for decode rounds of the other streams) |
| System throughput, 2 / 1 streams | `73.1` / `50.8 tok/s` | same, 8 and 4 requests |

The HTTP client ran on another machine through an ssh tunnel: each request has about `0.45 s` of network time (`/health` round trip p50 `444 ms`). This time is in each client TTFT and end-to-end value and lowers the system values of short requests; the server-side values (`timings` of the last SSE event) do not have it. The same cells with the production environment, server side: decode `73.9 +/- 6.2` (speculative) and `58.5 +/- 0.4 tok/s` (plain), prompt time `268 +/- 15 ms`. The client side of the production run had network stalls in several requests (one client TTFT of `4,263 ms` with a server prompt time of `544 ms`), so its client values are not valid as engine numbers: system throughput `94.4` / `68.3` / `30.6 tok/s` at 4 / 2 / 1 streams. The cells were not run again.

**Protocol A** (CLI `--ctx-only`, 1 stream, synthetic context, prefill from position 0 with no cache, then 128 plain greedy decode steps at that depth, 1 run):

| Length | Prefill tok/s, defaults | Prefill tok/s, production | `tg128` tok/s, defaults | `tg128` tok/s, production |
|---|---|---|---|---|
| 512 | `2,511.2` (first prefill after load; repeats `2,557 +/- 5`) | `2,523.4` (repeats `2,546 +/- 8`) | `59.93` | `60.06` |
| 2K | `3,012.2` | `3,003.8` | `55.95` | `56.05` |
| 4K | `2,968.9` | `2,956.4` | `55.78` | `55.38` |
| 8K | `2,909.5` | `2,900.5` | `54.97` | `55.45` |
| 16K | `2,813.2` | `2,809.1` | `54.71` | `54.40` |
| 32K | `2,655.9` | `2,651.0` | `53.11` | `53.18` |
| 64K | `2,389.7` | `2,380.8` | `51.39` | `51.47` |

Plain 1-row decode is slower than with the row class off: the build of before gave `66.29` (512) and `58.79 tok/s` (64K, production) in the same cells, so the cost is `9.6 %` to `12.5 %`. It is the price of one arithmetic class: a 1-row launch now runs on the kernels of the 16-row round. Speculative decoding, which the server uses by default, is not slower (tables above and below). Not run: max-context prefill; not supported: `tg` at depth 0. Harness roofline: `3.23 GB x 59.93 / 255 GB/s` = `75.9 %` of the measured memory bandwidth; `active_weight_gb` of `engine.json` is now derived from the tensor table of the weights file (the bytes that one plain decode step of one row reads: experts 8 of 128 `1.600`, Q6 attention linears `1.047`, unembed `0.375`, small tensors `0.212 GB`; KV reads are not in it).

**Protocol B** (CLI `--test-dspark`, built-in prompts `code` and `math`, 256 tokens, 1 run). Speculative output is equal to plain greedy output in 4 of 4 cases (it was 0 of 4 before the row class).

| Cell | Defaults | Production |
|---|---|---|
| 1 stream, plain (code / math) | `64.01` / `64.42 tok/s` | `63.88` / `64.17 tok/s` |
| 1 stream, Adapt-K (code / math) | `77.92` / `92.62 tok/s` (`1.22x` / `1.44x`) | `78.01` / `92.66 tok/s` |
| 1 stream, Fixed-8 (code / math) | `65.88` / `83.75 tok/s` | `65.95` / `84.42 tok/s` |
| Fused 2 / 3 / 4 streams, sum of all streams (mixed; code) | `124.5`; `138.5` / `165.0`; `178.5` / `193.6`; `208.1 tok/s` | `124.9`; `138.8` / `164.6`; `178.9` / `193.5`; `208.2 tok/s` |

**Protocol C** (harness, HTTP SSE, `max_tokens` 128, short prompts of 65 tokens for each stream, cold pass then warm pass, 1 run; client through the ssh tunnel, so each TTFT holds about `0.45 s` of network time):

| Level | Sum of all streams (TTFT included), defaults / production | Decode per stream | TTFT p50 cold / warm |
|---|---|---|---|
| C = 1 | `53.61` / `57.44 tok/s` | `75.72` / `82.35 tok/s` | `689` / `497 ms`; `682` / `501 ms` |
| C = 4 | `113.32` / `116.50 tok/s` | `42.19` / `41.25 tok/s` | `1,242` / `658 ms`; `1,059` / `661 ms` |
| C = 6 (2 requests wait: 4 streams) | `112.27` / `114.17 tok/s` | `45.12` / `42.71 tok/s` | `1,238` / `656 ms`; `1,076` / `671 ms` |
| Prefix cache, 15,139-token prompt | TTFT cold `6,546` / `6,564 ms`, warm `1,032` / `1,020 ms` (15,136 tokens from the cache) | | |

### Tensor-core decode attention (2026-12-08): CLI numbers

Earlier CLI numbers of the switch (full model, fixed schedule, `4 x 72K`, 4 streams, one run each): fused-4 round `99.65 -> 70.90 ms`, decode `146.75 -> 194.20 tok/s` (sum of all streams).

### Section 2.1 (2026-12-05): CLI rows

| Benchmark | Branch / Harness | Before (Ref / Baseline) | After (Optimized) | Speedup / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **End-to-End Prefill (`75K` tokens)** | `perf/prefill2` / `perf/integ` (`--profile-at 75000`) | `60.35 s` (`1,242.7 tok/s`) | **`51.53 s`** (`1,455.5 tok/s`) | **`1.17×`**, bit-identical logit FNV (`integ3` verify: `60.47s → 51.72s`) |
| **End-to-End Prefill (`299K` tokens)** | `perf/prefill2` / `perf/integ` (`--profile-at 299000`) | `403.20 s` (`741.6 tok/s`) | **`310.78 s`** (`962.1 tok/s`) | **`1.30×`**, bit-identical logit FNV |
| **CLI Fused 4-Way × `74K`, All Kernels** (`--multi-ctx 74000`) | `perf/final` / `main` (all fast vs `INK4060_REFERENCE_KERNELS=1`) | `85.2 tok/s` (`174.69 ms/round`) | **`136.7 tok/s`** (`108.91 ms/round`) | Prefill `241.2 → 206.6 s`, bit-identical 4-stream token hashes |
| **CLI Fused 4-Way × `74K`, Global Verify Rows Kernel** (`--multi-ctx 74000`) | `perf/attn2` / `perf/integ` (same exe, `INK4060_ATTN_FAST=0` vs default) | `85.20 tok/s` (`174.67 ms/round`; `105.0 tok/s`, `141.8 ms/round` before `perf/attn2`) | **`117.04 tok/s`** (`127.16 ms/round`) | `14.88 tok/round`, bit-identical 4-stream token hashes |
| **CLI Fused 4-Way × `74K` (`--multi-ctx 74000`)** | `perf/decfix` p3 (`--test-dspark --multi-ctx 74000`) | `105.00 tok/s` (`decfix` p1 CLI; `~75 tok/s` pre-integ server S4) | Prefill **`204.80 s`** (`1,445.3 tok/s`) · Decode **`115.40 tok/s`** | `128.96 ms/round`, `14.88 tok/round`, bit-identical |
| **CLI Fused 4-Way × `2K` (`--multi-ctx 2000`)** | `perf/decfix` p3 (`INK4060_DECFIX=0` vs all) | `149.13 tok/s` (`87.99 ms/round`) | **`175.83 tok/s`** (`74.62 ms/round`) | **`1.18×`** (`177.04 tok/s` local-attn-only), bit-identical |

### Section 2.4 (batch of 2026-12-07): CLI table

**CLI, full model, fixed schedule (one run each; the CLI prefills one stream after the other, or two pairs).**

| Measurement | `fe4eb9b` (before the batch) | This batch | With `INK4060_MOE_PF_BATCH=1` |
|---|---|---|---|
| Prefill of `4 x 72K` | `173.40 s` (1,660.9 tok/s) | `131.35 s` (2,192.6 tok/s) | `124.86 s` (2,306.6 tok/s) |
| Fused-4 decode round, `4 x 72K` / `4 x 1.2K` | `106.43` / `68.19 ms` | `99.53` / `62.59 ms` | `99.82` / `62.00 ms` |
| One 1024-row prefill chunk, 1 stream, at position 0 / 36K / 72K (component profile) | `458.8` / `605.2` / `723.1 ms` | `349.3` / `460.2` / `559.5 ms` | not applicable (one stream) |
| Reference kernels in the same build (`INK4060_REFERENCE_KERNELS=1`) | | prefill `201.09 s`, round `171.37 ms` | |

### Section 2.5 (batch of 2026-12-08): drafter window, CLI numbers

- **Drafter window.** A stream whose text repeats a passage that lies more than 8,192 tokens back had a low draft
  acceptance. CLI, 4 equal prompts of 20,005 tokens (the copy source about 9,930 tokens back): accepted drafts for each
  round `1.463` of 3 (window 8192), `2.874` (12288), `2.869` (16384), `2.869` (24576); `245.1` -> `377.0 tok/s`. CLI,
  `4 x 72K` code: stream 3 `1.270` -> `2.714` of 3, all streams `186.6` -> `205.4 tok/s` (12288: `206.7`; 24576:
  `204.2`). Drafter time for each round `5.08` (8192), `5.44`, `5.74`, `6.51 ms`. Prefill time does not change
  (`118.44` -> `118.24 s`). The tokens are the same for all windows over the common length of each stream (577..890
  tokens, fixed 4-stream schedule).

---

<div align="center">

[MIT + NO CLAUDE License (MITNC-1.0)](../../../LICENSE) · Derived from [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)

</div>
