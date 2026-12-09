<div align="center">

# ink4060ti

**专为 16 GB 甜品卡（RTX 4060 Ti / 5060 Ti）打造的零配置本地 CUDA C++20 推理引擎（Inkling-2-Mini-Unbound 26.4B MoE + 视觉 + DSpark）**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0969da?style=flat-square&logo=github)](https://github.com/lzsnolimit/ink4060ti/releases/tag/v1.0.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-nv4060ti%2013.7%20GiB-ffcc00?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-已实测通过-1f883d?style=flat-square&logo=nvidia)](docs/BASELINES.md)
[![RTX 5060 Ti](https://img.shields.io/badge/RTX%205060%20Ti%2016GB-仅理论支持%20未实测-d97706?style=flat-square&logo=nvidia)](#1-支持设备)
[![Windows x64](https://img.shields.io/badge/Windows%20x64-CUDA%20C%2B%2B20-2563eb?style=flat-square)](#8-编译快速上手与-cli-参考)
[![License](https://img.shields.io/badge/License-Apache--2.0-6b7280?style=flat-square)](LICENSE)

[English](README.md) · [简体中文](README_ZH.md) | [支持设备](#1-支持设备) · [性能实测](#2-性能表现rtx-4060-ti-16-gb) · [已知问题](#3-已知问题) · [架构概览](#4-架构概览) · [分支说明](#5-分支布局) · [量化损失](#6-量化精度与原版损失对比) · [安全防投毒](#7-安全与供应链防投毒) · [编译与 CLI](#8-编译快速上手与-cli-参考)

</div>

| `~295K tok` KV 池 | `203.3 tok/s` 4 × 72K Decode | `130.8 s` 4 × 72K 冷 Prefill（`-27.9%`） | `KLD 0.0216 / 96.9%` 保真度 |
| :---: | :---: | :---: | :---: |
| 线上服务，`k4v4-g3`，`--chunk 1024`（`--dspark-kv-window 16384` 时线上池约 `295,100..296,200` token；`8192` 时为 `302,160..303,280`），`0` 专家溢出 | 线上配置（`INK4060_ATTN_TC_DECODE=7`，不逐位一致）的 HTTP 性能门禁，冷 `4 x 72K`，4 路，全部流之和（客户端），各跑 1 次：开关关闭时为 `137.9 tok/s`；fused-4 轮 `93.82 -> 63.10 ms` | HTTP，4 路，`287,842` 个 prompt token，RAM 层已满（之前为 `181.3 s`）；内核逐比特一致，开关关闭（性能门禁，各跑 1 次：关 `128.70 s`，开 `128.46 s`） | 循环核心层 **100% 无损原生 NVFP4**（`k4v4` 默认配置，见[第 6 节](#6-量化精度与原版损失对比)） |

<div align="center">
  <img src="docs/assets/dashboard_4way_204k.jpg" alt="ink4060 Web UI 管理页 — 全显存上下文池 & 4 路联合投机解码实测" width="100%" />
</div>

> [!WARNING]
> **硬件测试状态声明**
> - **RTX 4060 Ti 16 GB（`sm_89`）**：**已在实体物理显卡上完成全量端到端实测。**
> - **RTX 5060 Ti 16 GB（`sm_120a` 原生 NVFP4 MMA）**：**尚未在实体 5060 Ti 上测试，目前仅为理论/编译级支持（`Experimental`）。** 已编入双架构 fatbin 并通过 NVIDIA CUTLASS `SM120_16x8x64_TN_VS` 规范与全量缩放因子校验；如遇兼容异常可设置 `set INK4060_DISABLE_SM120_FP4=1` 回退 BF16 Tensor Core 路径。

---

## 1. 支持设备

| 项目 | 状态 | 说明 |
| :--- | :---: | :--- |
| **RTX 4060 Ti 16 GB**（`sm_89`） | ✅ 已实测 | 物理显卡全量跑通（权重+草稿占 `12,553 MiB`，`0` 专家溢出） |
| **RTX 5060 Ti 16 GB**（`sm_120a`） | 🧪 仅理论支持 | 已编入双架构 fatbin（`89;120a`），**尚未在实体 5060 Ti 显卡测试** |
| **Windows 10 / 11（64 位）** | ✅ 已实测 | 便携发布包仅需新版 NVIDIA 驱动 — **无需安装 CUDA Toolkit、Python 或 VC++ 运行库** |
| **Linux x64（CUDA `sm_89`）** | ✅ 编译/开发 | CMake C++20 + CUDA Toolkit（`CMAKE_CUDA_ARCHITECTURES=89`） |
| **单文件一体化权重** | 📦 [`nv4060ti`](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) | `ink4060-12g-tight.ik4060`（`13.735 GiB`，无审查版，内置分词器 + 视觉 + DSpark） |

---

## 2. 性能表现（RTX 4060 Ti 16 GB）

> Note (2026-12-09): the English README ([README.md](README.md)) has the state and the measurement of the build that production runs since 2026-12-09 (row class and tensor-core decode attention on by default; speculative output = plain greedy output; quality gate PASS (partial)). This Chinese file still has the text of the build of before, with the words "lossless" and the header cell `KLD 0.0216 / 96.9%`; the English file replaced them by measured statements. The Chinese update is prepared and is not committed yet.

**当前状态（2026-12-09）。** 线上运行 `main` `4833664` 的构建（服务 exe `2ADF5397...15A2`，CLI `DC8B2095...9F19`，启动命令 `796B6EB7...9D03`）。2.0 节是按仓库标准（[`docs/BENCHMARK_STANDARD.md`](../../../docs/BENCHMARK_STANDARD.md)）和网上常见口径对这个构建的测量。2.1 至 2.5 节是更早的结果，作为历史保留。

### 2.0 线上构建的标准测量（2026-12-09）

**方法。** 使用线上二进制的副本（SHA-256 相同），停下线上服务，每次只跑一个流程或一个测试服务，测试端口 `18081`，每个服务用新的 SSD 缓存目录，温度 0，贪心解码。两种配置：**线上** = 启动命令的环境变量（`INK4060_MULTI_FUSE=31 INK4060_MOE_PF_BATCH=1 INK4060_ADMIT_WARMUP=0 INK4060_ATTN_TC_DECODE=7 INK4060_GRAPH_CACHE_MIB=120`；`ATTN_TC_DECODE=7` 与默认路径不逐位一致）；**默认** = 不设任何 `INK4060_*` 变量（质量门禁使用的配置）。服务参数与启动命令相同：`--kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 16384 --vram-headroom-mib 152`。GPU：负载下 SM 频率 `2,775..2,790 MHz`，默认功率上限。没有写重复次数的值都只跑 1 次。原始数据：`scorecards/nvidia-rtx4060ti-win-cuda/inkling2-mini/latest.json`（键 `speed`、`production`、`public`、`pi_session`）。

**网上常见口径**（线上配置）。decode tok/s 不含首 token 时间（TTFT）：`(输出 token - 1) / (最后 token - 首 token)`（vLLM `1/TPOT`、AIPerf 单用户、llama.cpp `predicted_per_second`）。端到端 tok/s 含 TTFT：`输出 token / (最后 token - 发出请求)`（Artificial Analysis v3、OpenRouter）。系统 tok/s = 该档全部请求的输出 token / 该档墙钟时间。每个 HTTP 请求在第 0 个 token 处有新前缀（冷，`cached_tokens` 为 0）；prompt 是书籍文本，并要求模型续写。

| 口径 | 值 | 测法 |
|---|---|---|
| `pp512`（llama-bench 形式） | **`2,546 ± 10 tok/s`** | CLI，1 路，从位置 0 预填 512 个合成 token，1 次预热后跑 5 次 |
| `tg128`（llama-bench 形式，普通 decode） | **`66.4 ± 0.3 tok/s`** | 同一批运行：在深度 512 处 128 步普通贪心 decode（CLI 不支持深度 0） |
| decode，1 路，投机解码开（服务默认） | **`72.1 ± 3.6 tok/s`**（客户端 `73.6 ± 4.1`） | HTTP，`429..564` 个 prompt token，128 个输出 token，1 次预热后 5 次；服务端 `timings.predicted_per_second`；这段书籍文本的草稿接受率 `35 %` |
| decode，1 路，普通（`"draft": false`） | **`65.8 ± 0.3 tok/s`**（客户端 `67.2 ± 0.2`） | HTTP，书中下一段的 `600..736` 个 prompt token，5 次，测法相同 |
| TTFT，1 路，冷 | 服务端 **`273 ± 9 ms`**；客户端 `840 ± 36 ms` | 上面的投机请求；服务端 = `timings.prompt_ms`（prefill 到首 token，不含网络）；客户端 = 发出请求到首 token，含约 `0.6 s` 网络时间（见下） |
| 端到端输出速度，1 路 | `49.9 ± 1.6 tok/s` | 客户端，同上请求（只有 128 个输出 token，所以含网络时间的 TTFT 占比大） |
| prompt 速率，服务端 | `1,802 ± 137 tok/s` | llama.cpp 风格 `timings.prompt_per_second`，同上请求（约 490 个 prompt token；约 690 个 token 时为 `2,173 ± 94 tok/s`） |
| 系统吞吐，4 路 | **`99.9 tok/s`** | HTTP，4 路闭环，12 个请求，每个约 1,050 个 prompt token、128 个输出 token，客户端经隧道；每路 decode `43.8`（客户端）/ `40.5 tok/s`（服务端）；TTFT p50 客户端 `2,200 ms`，服务端 prompt 时间均值 `1,220 ms`（prefill 要等其他路的 decode 轮） |
| 系统吞吐，2 路 / 1 路 | `68.2` / `44.4 tok/s` | 同上，8 个和 4 个请求 |

HTTP 客户端在另一台机器上，经 ssh 隧道访问：每个请求含约 `0.6 s` 网络时间（`/health` 往返 p50 `588 ms`）。这段时间包含在每个客户端 TTFT 和端到端值中，也降低短请求的系统吞吐；服务端值（最后一个 SSE 事件的 `timings`）不含它。原计划第二个窗口把客户端放在服务主机上，但没有运行（另一个任务反复重启线上服务，停机之间 600 s 的规则一直不满足）。代码默认配置下的同一组测量：decode `71.6 ± 5.8`（投机）和 `65.7 ± 0.3 tok/s`（普通），服务端 prompt 时间 `266 ± 16 ms`，4 / 2 / 1 路系统吞吐 `95.8` / `65.1` / `40.3 tok/s`（`latest.json`，`public.default`）。

**所有者的主要场景：pi 主会话加并发 subagent**（套件 `sub`，67 个请求，冷，线上配置，测试端口，客户端在服务主机上，每次运行用新服务和新 SSD 目录，顺序 A B B A）。2026-12-09 部署前的 A/B（`integ7`）测得，本次没有重测。A = 同输出 decode 内核之前的 `main`（exe `DA242AEF`），B = 线上 exe `2ADF5397`。

| 指标 | A（2 次） | B，线上（2 次） | B 相对 A |
|---|---|---|---|
| 会话墙钟时间 | `347.8` / `345.9 s` | **`305.0` / `290.2 s`** | `-14.2 %` |
| 每 1,000 个输出 token 的服务端 decode 时间 | `8.40` / `8.53 s` | **`6.65` / `6.74 s`** | `-20.9 %` |
| 1 路 decode 步 | `56.07` / `56.52 ms` | **`40.15` / `40.43 ms`** | `-28.4 %` |
| 2 路 / 3 路轮（GPU） | `63.01` / `71.77 ms` | **`44.49` / `54.93 ms`** | `-29.2 %` / `-23.2 %` |
| 4 路轮（GPU） | `59.02` / `59.57 ms` | `58.61` / `59.04 ms` | `-0.8 %`（范围相接） |
| 每轮对话墙钟时间，中位数 / p90 | `5.05` / `27.7 s` | `4.23` / `21.3 s` | |
| Prefill，服务端合计 | `52.46` / `52.34 s` | `51.89` / `50.84 s` | 不变 |
| 失败请求 | `0` | `0` | |

**Protocol A**（CLI `--ctx-only`，1 路，合成上下文，从位置 0 预填且无缓存，然后在该深度做 128 步普通贪心 decode，1 次）：

| 长度 | Prefill tok/s，默认 | Prefill tok/s，线上 | `tg128` tok/s，默认 | `tg128` tok/s，线上 |
|---|---|---|---|---|
| 512 | `1,747.2`（加载后第一次 prefill；重复测量 `2,544 ± 16`） | `2,350.4`（重复测量 `2,546 ± 10`） | `66.29` | `66.30` |
| 2K | `3,006.0` | `2,997.1` | `63.77` | `64.19` |
| 4K | `2,958.5` | `2,952.5` | `62.95` | `64.61` |
| 8K | `2,899.2` | `2,893.7` | `61.71` | `64.17` |
| 16K | `2,807.8` | `2,802.7` | `59.35` | `62.88` |
| 32K | `2,650.1` | `2,643.8` | `55.54` | `61.15` |
| 64K | `2,383.5` | `2,378.2` | `49.13` | `58.79` |

未运行：最大上下文 prefill；不支持：深度 0 的 `tg`。工具算出的 roofline（`5.5 GB x 66.29 / 255 GB/s` = `143 %`）超过 100 %，说明 `engine.json` 的 `active_weight_gb` 不是一个 decode 步真实读取的字节数；不要把它当作利用率。

**Protocol B**（CLI `--test-dspark`，内置 prompt `code` 和 `math`，256 个 token，1 次）。投机输出与普通贪心输出**不**相同（4 个用例 0 个完全一致；第一个差异在第 5..65 个 token），所以这些不是无损投机解码的数字。

| 用例 | 默认 | 线上 |
|---|---|---|
| 1 路，普通 | `68.23` / `68.69 tok/s` | `68.66` / `68.17 tok/s` |
| 1 路，Adapt-K（code / math） | `95.03` / `95.82 tok/s`（`1.39x`） | `87.95` / `88.91 tok/s`（`1.28x` / `1.30x`） |
| 1 路，Fixed-8（code / math） | `79.75` / `73.67 tok/s` | `72.99` / `79.99 tok/s` |
| 融合 2 / 3 / 4 路，全部流之和（混合；code） | `133.8`；`142.5` / `153.6`；`156.6` / `207.3`；`232.9 tok/s` | `124.1`；`130.2` / `153.5`；`164.1` / `192.8`；`207.4 tok/s` |

**Protocol C**（工具，HTTP SSE，`max_tokens` 128，每路 65 个 token 的短 prompt，先冷后热，1 次；客户端经 ssh 隧道，所以每个 TTFT 含约 `0.6 s` 网络时间）：

| 档位 | 全部流之和（含 TTFT），默认 / 线上 | 每路 decode | TTFT p50 冷 / 热 |
|---|---|---|---|
| C = 1 | `52.95` / `51.34 tok/s` | `77.97` / `76.34 tok/s` | `760` / `616 ms`；`826` / `689 ms` |
| C = 4 | `110.16` / `114.22 tok/s` | `42.28` / `40.71 tok/s` | `1,317` / `760 ms`；`1,326` / `823 ms` |
| C = 6（2 个请求等待：服务只跑 4 路） | `107.08` / `108.58 tok/s` | `40.74` / `42.18 tok/s` | `1,478` / `784 ms`；`1,236` / `863 ms` |
| 前缀缓存，15,139 token 的 prompt | TTFT 冷 `6,982` / `7,597 ms`，热 `1,307` / `1,513 ms`（15,136 个 token 来自缓存） | | |

**质量门禁**（`eval/check_quality.py`，代码默认）：**FAIL（L0、L2）**；线上环境的结论相同。

| 级别 | 结果 | 说明 |
|---|---|---|
| L0 单元测试 | FAIL | 25 个通过 24 个；`e2e_mini` 在 2 个已知断言上失败（GATE 4a / 4b：冷 logits 对比前缀复用）。同一构建（`nl-integ7b`）的 CTest 输出，2026-12-09。不支持：`INK4060_REFERENCE_KERNELS=1` 下的测试、sanitizer 构建、零警告构建 |
| L1 NLL 一致 | PASS | 1,024 个语料 token：默认 `0.25934` = 参考 `0.25934`（差 `0.000000`）；线上环境 `0.25339`（差 `-0.005950`，在限值 `0.015` 内；线上环境与参考不逐位一致） |
| L2 投机完全一致 | FAIL | 默认和线上都是 4 个用例 0 个完全一致；局部窗口回绕完全一致。引擎文档已说明：一个 token 是其启动的行类别的 token |
| L3 服务 | PASS（部分） | health、OpenAI SSE、Anthropic SSE、工具调用、热 = 冷 4/4（一次一路）；不支持：4 路同时、泄漏检查 |

**待所有者决定（本次没有修改）：** (1) 页首表和第 6 节的 "100% 无损" 措辞；(2) 页首格 `KLD 0.0216 / 96.9%`（记分卡中此权重文件为 `KLD 0.0322 / Top-1 95.65 %`，见 `docs/BASELINES.md` 11.1）；(3) 本引擎的 L2 定义（贪心完全一致，本引擎按设计不满足；或与同一行类别的验证路径一致）；(4) 记分卡顶层显示哪种配置（现在：默认，与门禁相同；线上数值在 `production`）。

**历史：2026-12-08 的状态。** 下表为 2026-12-07 批次，见 [2.4 节](#24-2026-12-07-逐位一致优化批次严格端到端-ab)：严格 HTTP A/B，4 路，回环客户端，与线上等价的参数（缓存开）：

| 指标（HTTP，4 路） | 批次之前 | `main`（线上配置） |
|---|---|---|
| `4 x 72K` 冷 prefill，RAM 层已满（首个请求开始 .. 最后一路的首 token；每边 5 次） | `181.34 s` | **`130.76 s`**（`-27.9 %`） |
| `4 x 72K` fused-4 decode 轮（服务器循环一次） | `102.63 ms` | **`96.32 ms`**（`-6.1 %`） |
| `4 x 72K` decode，全部流之和，相同 prompt（3 对） | `126.3..129.2 tok/s` | **`135.3..138.7 tok/s`**（`+7.2..+7.4 %`） |
| `4 路短`（4 x 1.2K prompt token）fused-4 decode 轮 | `63.85 ms` | **`57.28 ms`**（`-10.3 %`） |

以上数字均在 `INK4060_ATTN_TC_DECODE` 关闭时测得。A/B 的线上启动配置见 [`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md)。自 2026-12-08 01:21 UTC 起，按所有者决定，线上启动配置另外开启张量核 decode 全局注意力（`INK4060_ATTN_TC_DECODE=7`）。该开关在代码中默认关闭，与单精度路径不逐位一致。对比它与默认路径的能力 A/B 已暂停且未完成（没有结论，不做质量结论）。线上配置的性能门禁（`scripts/perf_gate.py`，HTTP，隧道客户端，每边新启动服务进程，**各跑 1 次**，GPU 功率上限 175 W）：

| 指标（HTTP 性能门禁） | 开关关闭 | `INK4060_ATTN_TC_DECODE=7`（线上） |
|---|---|---|
| `4 x 72K` 冷 fused-4 decode 轮（服务器循环一次） | `93.82 ms` | **`63.10 ms`**（`-32.7 %`） |
| `4 x 72K` 冷 decode，全部流之和（客户端） | `137.9 tok/s` | **`203.3 tok/s`**（`+47.4 %`） |
| `4 x 72K` 冷 prefill（首个请求开始 .. 最后一路的首 token） | `128.70 s` | `128.46 s`（不变） |
| `4 路短` fused-4 decode 轮 / decode，全部流之和 | `57.01 ms` / `198.3 tok/s` | `55.95 ms` / `215.2 tok/s` |
| `1 路短` decode | `48.1 tok/s` | `49.1 tok/s` |

线上配置的第二次运行（同一进程，RAM 层部分占用）为 `63.47 ms` 与 `203.0 tok/s`。该开关更早的 CLI 数字（完整模型、固定调度、`4 x 72K`、4 路、各跑 1 次）：fused-4 轮 `99.65 -> 70.90 ms`，decode `146.75 -> 194.20 tok/s`（全部流之和）。2.1 至 2.3 节是更早的结果，作为历史保留。

### 2.1 内核与多路并发实测，历史（2026-12-05，RTX 4060 Ti）

以下所有内核加速均与参考内核保持**逐比特一致（bit-identical）**（通过 FNV-1a logits/token 哈希及单元测试验证）：

| 测试项目 | 分支 / 测试入口 | 优化前（参考 / 基线） | 优化后 | 加速比 / 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **分级全局注意力微基准**（`rows=512`，`P=75K / 131K / 299K`） | `perf/prefill` / `perf/integ`（`pf_bench`） | `23.60 / 41.20 / 93.14 ms`（`~20.1 TF`） | **`15.31 / 26.72 / 60.16 ms`**（`30.9–31.3 TF`） | **`1.54×–1.55×`**，逐比特一致（`diff=0`，哈希相同） |
| **端到端 Prefill（`75K` tokens）** | `perf/prefill2` / `perf/integ`（`--profile-at 75000`） | `60.35 s`（`1,242.7 tok/s`） | **`51.53 s`**（`1,455.5 tok/s`） | **`1.17×`**，logits FNV 逐比特一致（`integ3` 复测：`60.47s → 51.72s`） |
| **端到端 Prefill（`299K` tokens）** | `perf/prefill2` / `perf/integ`（`--profile-at 299000`） | `403.20 s`（`741.6 tok/s`） | **`310.78 s`**（`962.1 tok/s`） | **`1.30×`**，logits FNV 逐比特一致 |
| **HTTP 服务 4 路 × `~74.1K`**（总 prompt `296,487 tok`，`k4v4-g3`） | `perf/integ`（`integ3` A/B，`0` 主机 KV 溢出） | Prefill `245.0–245.7 s` · Decode `77.4–77.6 tok/s`（早期基线 `~74.6`） | Prefill **`210.6–210.8 s`** · Decode **`95.2–95.3 tok/s`** | `170.2 → 137.7 ms/轮`，4 路输出 SHA 逐比特一致 |
| **HTTP 服务 4 路 × `72K` / `74.1K`，前缀缓存开启**（线上参数、缓存已预热，严格 A/B `A B B A A B`） | `perf/fusefix` / `main`（同一 exe，`INK4060_FUSE_EVICT=0` 对默认） | Decode `51.9 / 51.9 tok/s`（`47.1–55.4`） | Decode **`118.3 / 116.1 tok/s`**（`104.6–125.2`） | 总 Decode tok/s，每边 3 次均值；`rr_reason_blocks` `169–199 → 0`；Prefill 不变（`208.7 → 208.1 s`、`220.6 → 220.1 s`）。调度器修复，内核未改 |
| **HTTP 服务 4 路 × `72K`，冷 prompt，RAM 缓存层已满**（总 prompt `287,858..287,870 tok`，线上参数，缓存开启，严格 A/B `A B B A A B`） | `perf/evictwalk` / `main`（`38404c5` 的 exe 对带淘汰修复的 exe） | Prefill `220.9 s`（`220.6..221.3`），其中 `43.2 s` 在 prefill 步之外 | Prefill **`182.9 s`**（`182.4..183.3`），其中 `5.4 s` 在 prefill 步之外 | Prefill 时间 **`-38.0 s`（`-17.2%`）**（首个请求开始 .. 最后一路的首 token），每边 3 次。计时的 prefill 步 `177.6 → 177.5 s`、总 Decode `124.3 → 127.2 tok/s`（范围重叠）、fused-4 轮次 `102.7 → 102.9 ms`：不变。只改 CPU 记账，淘汰的块及顺序相同 |
| **HTTP 服务 4 路 × `~74.1K`，全部内核**（总 prompt `296,487 tok`，`k4v4-g3`） | `perf/final` / `main`（与已部署 exe A/B，顺序 A B B A A B） | Prefill `245.9 s` · Decode `77.4 tok/s` | Prefill **`211.1 s`** · Decode **`124.6 tok/s`** | `170.8 → 104.7 ms/轮`（Decode **`+61.0%`**，Prefill 时间 **`-14.2%`**），逐比特一致 |
| **CLI 联合 4 路 × `74K`，全部内核**（`--multi-ctx 74000`） | `perf/final` / `main`（全部快速内核对 `INK4060_REFERENCE_KERNELS=1`） | `85.2 tok/s`（`174.69 ms/轮`） | **`136.7 tok/s`**（`108.91 ms/轮`） | Prefill `241.2 → 206.6 s`，4 路 token 哈希逐比特一致 |
| **HTTP 服务 4 路 × `~74.1K`，全局 Verify 多行内核**（总 prompt `296,487 tok`） | `perf/attn2` / `main`（与 `perf/integ` 构建 A/B，顺序 A B B A） | Prefill `210.6–211.4 s` · Decode `95.1–95.2 tok/s` | Prefill `211.0–211.2 s` · Decode **`106.6 tok/s`** | `137.8 → 122.4 ms/轮`（Decode **`+12.0%`**，Prefill 不变），4 路输出 SHA 逐比特一致 |
| **全局 Verify 注意力微基准**（`rows=4`，8-visit slab，`P=75K / 299K`） | `perf/attn2` / `perf/integ`（`ink4060_test_attn_fast --bench 8`） | `2.769 / 10.677 ms`（参考内核）· `1.724 / 6.619 ms`（第一版快速多行内核） | **`1.233 / 4.392 ms`** | 相对参考 **`2.25× / 2.43×`**（相对第一版快速内核 `1.40× / 1.51×`），逐比特一致（`quick` / `--full` / `--big`：`0` 个不同字） |
| **CLI 联合 4 路 × `74K`，全局 Verify 多行内核**（`--multi-ctx 74000`） | `perf/attn2` / `perf/integ`（同一 exe，`INK4060_ATTN_FAST=0` 对默认） | `85.20 tok/s`（`174.67 ms/轮`；合入 `perf/attn2` 前为 `105.0 tok/s`、`141.8 ms/轮`） | **`117.04 tok/s`**（`127.16 ms/轮`） | `14.88 tok/轮`，4 路 token 哈希逐比特一致 |
| **CLI 联合 4 路 × `74K`**（`--multi-ctx 74000`） | `perf/decfix` p3（`--test-dspark --multi-ctx 74000`） | `105.00 tok/s`（`decfix` p1 CLI；旧版服务 S4 约 `~75 tok/s`） | Prefill **`204.80 s`**（`1,445.3 tok/s`）· Decode **`115.40 tok/s`** | `128.96 ms/轮`，`14.88 tok/轮`，逐比特一致 |
| **CLI 联合 4 路 × `2K`**（`--multi-ctx 2000`） | `perf/decfix` p3（`INK4060_DECFIX=0` vs 全开） | `149.13 tok/s`（`87.99 ms/轮`） | **`175.83 tok/s`**（`74.62 ms/轮`） | **`1.18×`**（仅开 local-attn 为 `177.04 tok/s`），逐比特一致 |

### 2.2 基线对比，历史（v1.0 发布版 / 原生产分支 `perf/300k-150tps`）

**Windows 11 WDDM** 默认配置：`k4v4` 全显存自适应 + DSpark Block-8 投机解码 + 视觉 `0 MiB` 常驻显存 + `显存 ↔ 25% 内存 ↔ 200 GiB SSD` 三级缓存。

| 指标 | `ink4060`（`12g-tight + k4v4`） | Strata `SQ-10`（`0.1.67`） | Strata `SQ-15`（`0.1.67`） |
| :--- | :---: | :---: | :---: |
| **显卡权重+草稿占用** | **`12,553 MiB`**（`0` 溢出） | `13,322 MiB` | 溢出 189 个专家（`942 MB` 走 PCIe） |
| **最大纯显存上下文** | **`201,536–204,560 tok`**（`k4v4-g3` 下 `~322K`，`0` 溢出） | `100K`（需手动 `--ctx-size`） | `16K`（再大即 OOM） |
| **Prefill（`2K / 16K / 64K / 100K / 150K`）** | **`1,956 / 1,810 / 1,497 / 1,316 / 1,136`** tok/s | `1,563 / 1,378 / 970 / 790 / —` | `962` / OOM |
| **单路 Decode（DSpark 开）** | 短文本 `53–68` · `16K–64K` 跑 `46–55` · `150K` 跑 `28.6` | **短文本 `79–95`** · `64K` 跑 `56.8` | `39.5–42.0` tok/s |
| **1–4 路自适应联合 Decode** | **2 路 `80–87` · 3 路 `90–96` · 4 路 `89–111.6 tok/s`** | 单路或非投机批处理 | — |
| **前缀复用与重启秒恢复** | **`99%+` 命中 · `64K` 仅 `4.9s` / `150K` 仅 `9.2s`** | 不支持（`reused=0`） | 不支持 |
| **多模态识图（截图 / 4K）** | **`0 MiB` 常驻显存（热态 `~200 ms`）** | 常驻显存 | 支持 |

完整历史基线见 [`docs/BASELINES.md`](docs/BASELINES.md)。

### 2.3 回退防护（2026-12-06）

静默回退（融合 DSpark 轮次 -> 单流步进，快速内核 -> 参考内核）现在在三处可见：

- **服务器计数器**（`/api/status` 的 `sched`、`/metrics`）：`multi_decode_tokens_fused`、`multi_decode_tokens_single`、`single_decode_steps_multi`、`rr_reason_*`、`rr_prefill_no_decoder`、`jobs_no_fused`、`victim_pauses`、`headroom_evict_*`、`fused_evict_*`。融合覆盖率 = 融合轮次的 token 数 / (融合 token 数 + 两路及以上同时解码时单流步进的 token 数)。计数器开销实测：4 x 72K 的 fused-4 轮次，无计数器 `102.12 ms`（2 次：101.92、102.32），有计数器 `102.52 ms`（4 次：101.49..103.96），差值在运行间波动范围内。
- **性能门禁** `scripts/perf_gate.py`（阈值在 `scripts/perf_gate_baseline.json`；运行时服务器不能有其他流量；约 10 分钟）：`4 x 短`、`1 x 短`、`4 x 72K`、前缀缓存占满显存池时的另一组 `4 x 74.1K`、同一组提示再跑一次（缓存命中）。每次门禁运行使用新的提示（随机首行）。每项检查输出一行 `PASS`/`FAIL`，最后输出 `PERF GATE: PASS|FAIL`。`scripts/perf_gate_postcheck.sh` 在 FAIL 时输出 `POSTCHECK: ROLLBACK NEEDED`；`scripts/perf_gate_hook.py` 把这一步插入部署 postcheck 脚本。
- **生产监控** `scripts/fused_watch.py`：每次调用只读一次 `/api/status`（cron），在覆盖率低、融合轮次因 KV 块不足被拒、流被暂停或请求失败时写一行日志。不产生负载，不重启任何进程。
- **调度线程防停顿**（`tests/test_sched_stall.cpp`，仅 CPU）：(1) 需要 SSD 数据的前缀缓存命中改由 I/O 线程读取并校验；调度线程继续执行活动流的轮次、应答 `/api/status`、接收新请求，并在轮次之间把每段已校验的数据拷入预留的 VRAM 块。整个前缀校验并拷贝完成后，这些块才对缓存可见。准入顺序不变，同一时刻只有一个恢复；同一准入批次的请求在批次结束时一起开始。(2) 响应流经每流输出队列由连接线程发送，调度线程不做任何 socket 调用。客户端 socket 有 `30 s` 发送超时（每 `64 KiB`），每流队列上限 `4 MiB`；达到任一上限时只取消该流（释放其 slot 和 KV，前缀保留在缓存中），并计入 `/metrics` 的 `ink4060_stream_slow_client_cancels_total`。

基线（测试端口，`--chunk 1024`，与线上等价的参数，每次门禁运行使用新的服务器进程和空的 SSD 缓存；解码 = 客户端聚合 tok/s，窗口为所有流的首 token 到末 token；轮次 = fused-4 轮次的服务器循环迭代时间）：

| 场景 | 解码 tok/s | Fused-4 轮次 | Prefill（全部流） | 融合覆盖率 |
|---|---|---|---|---|
| `4 x 1K`（4 次） | `179.1..183.9` | `61.7..64.7 ms` | `3.85..3.98 s` | `0.995..1.000` |
| `4 x 72K` 冷启动（4 次） | `123.1..130.6` | `101.5..104.0 ms` | `179.4..181.6 s` | `0.998..1.000` |
| `4 x 74.1K` 冷启动，缓存占住 KV 池，RAM 层有空位（2 次） | `101.4`、`121.3` | `104.5`、`104.6 ms` | `193.2`、`194.1 s` | `0.999`、`1.000` |
| `4 x 74.1K` 同一组提示再跑（2 次） | `121.4`、`128.1` | `103.7`、`104.3 ms` | `2.2`、`2.6 s`（297,280 个缓存 token） | `1.000` |

**缓存状态与冷 prefill 时间（2026-12-06）。** 上表以及本文件此前所有冷 prefill 数字都是在空缓存下测的：新的服务器进程，前缀缓存的 RAM 层有空位。有流量的服务器大部分时间 RAM 层是满的。在这个状态下，调度器的每次淘汰调用（每个 prefill chunk 一次）会从受保护父链的每个块各走一遍到根（`d * (d + 1) / 2` 次哈希查找，72K token 的前缀约 1000 万次），在调度线程上执行，且不计入 prefill 步的计时。`main` 现在每次调用每个节点只读一次，并且只在需要时才建祖先集合。淘汰决策不变：测试 `prefix_evict` 把新遍历与被替换的逻辑逐一比较；随机状态机驱动在新旧两个构建上给出相同的轨迹（2,000 个种子，约 146 万行轨迹，MSVC 与 clang）。

严格 HTTP A/B（测试端口，与线上等价的参数，`--chunk 1024`，缓存开启；A = `38404c5` 的 exe，B = 带修复的 exe；顺序 `A B B A A B`；每段 = 在同一份 SSD 缓存目录的副本上启动新的服务器进程，用三次 4 x 72K 缓存命中请求把 RAM 层填到 100 %，然后用新 prompt 跑一次冷 4 x 72K，缓存 token 为 0）。Prefill = 首个请求开始 .. 最后一路的首 token；步合计 = 服务器 `prefill_ms_sum`；解码 = 客户端聚合 tok/s：

| 4 x 72K 冷启动，RAM 层状态 | Exe | Prefill（全部流） | 计时的 prefill 步 | 步之外 | 解码 tok/s | Fused-4 轮次 |
|---|---|---|---|---|---|---|
| 已满（3 次） | A | `220.70`、`220.60`、`221.31 s` | `177.4..178.1 s` | `43.19..43.33 s` | `121.3..129.7` | `102.3..102.9 ms` |
| 已满（3 次） | B | `182.87`、`182.43`、`183.33 s` | `177.0..177.9 s` | `5.41..5.43 s` | `125.2..128.4` | `102.2..104.0 ms` |
| 有空位，VRAM 块转入 RAM（1 次） | A / B | `186.47` / `179.89 s` | `178.97` / `176.53 s` | `7.51` / `3.36 s` | `126.7` / `126.9` | `102.5` / `102.5 ms` |
| 空缓存，无淘汰（1 次） | A / B | `179.81` / `178.33 s` | `178.12` / `176.65 s` | `1.69` / `1.69 s` | `123.3` / `124.4` | `102.5` / `102.6 ms` |

所有运行的融合覆盖率为 `0.998..1.000`，`rr_reason_blocks` 为 `0`。后两行每边只有一个样本，只是迹象，不算结论。相同 prompt 在 A 和 B 上输出哈希相同（2 组冷 prompt，1 组缓存命中共 13 次）。需要把 1.8 万个空闲 VRAM 块转入 RAM 的 4 x 72K 缓存命中（每路 16 个新 token）：A 的 prefill 为 `17.6..20.3 s`（37 次请求），B 为 `6.4..9.2 s`（65 次请求）；新服务器上从 SSD 命中（无淘汰）：两者都是 `7.8..8.0 s`。淘汰调用的纯 CPU 基准（`ink4060_test_prefix_evict --bench`，块数与服务器相同，Ryzen 5 5600G，MSVC）：RAM 层已满时每次冷 4 x 72K 为 `30.1..47.2 s` -> `2.2..2.9 s`（每次调用 `87..136` -> `6.3..8.4 ms`）；RAM 层有空位时 `4.25` -> `0.29 s`；一次运行的 8 次 checkpoint 写入 `2.4..6.2` -> `0.08..0.17 s`。2026-12-06 时冷 prefill 的门禁限值（`scripts/perf_gate_baseline.json`）仍是空缓存下的值；2026-12-07 已重新记录（见 2.4 节）。

### 2.4 2026-12-07 逐位一致优化批次：严格端到端 A/B

本批次合入：单节点内核优化（MoE prefill 宽内核与双对片段解码、交错式全局与分段式局部 prefill 注意力、局部注意力内核内计算相对偏置、宽 tile 稠密 GEMM、decode 小内核链、drafter 内核）、两路流的 MoE prefill 合批、SSD 异步恢复、每路流的输出队列。默认开关下，每条内核路径的输出位与 `INK4060_REFERENCE_KERNELS=1` 相同（CLI、固定调度：`4 x 72K` 与 `4 x 1.2K` 的 8 个 token 哈希全部相同，加 `INK4060_MOE_PF_BATCH=1` 也相同；`--chunk-scan` 29 个长度 `differ=0`）。会改变输出位的路径（`INK4060_ATTN_TC_DECODE`）保持关闭，不在下列数字内。

**端到端（HTTP）。** 测试端口，与线上等价的参数（`--kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 8192`、`INK4060_MULTI_FUSE=31`、前缀缓存开、RAM 层自动）。A = 上一版 `main` 的服务器与上一版启动配置。B = 本批次服务器，加 `INK4060_MOE_PF_BATCH=1` 与 `--vram-headroom-mib 152`（同一 VRAM 预算下 KV 池与 A 相同）。顺序 `A B B A A B B A A B`。每次运行：新服务器进程，使用同一 exe 自己生成的 SSD 缓存目录的副本（三次冷 `4 x 72K`）；先跑新提示词的 `4 路短`、`1 路短`；再用 `4 x 72K` 缓存命中把 RAM 层填到 100 %；然后才是被测的冷 `4 x 72K`（提示词任何服务器都没见过，缓存 token 为 0，每路新生成 1,024 token）。**客户端在服务器主机上（回环）**，4 路流相隔 50 ms 启动。prefill = 第一个请求发出到最后一路流的首 token；步内合计 = 服务器 `prefill_ms_sum`；decode = 客户端合计 tok/s（任一路首 token 到任一路末 token）；轮 = 服务器一次 fused-4 循环。数值为均值（最小..最大）。

| 场景（HTTP，未注明均为 4 路） | 指标 | A | B | 结果 |
|---|---|---|---|---|
| `4 x 72K` 冷（287,842 提示 token），RAM 层满，每侧 5 次 | prefill（全部流） | `181.34 s`（`180.58..182.01`） | **`130.76 s`**（`130.15..131.22`） | **`-27.9 %`**，区间不重叠 |
| | prefill 步内合计 / 步外 | `177.23 s` / `4.12 s` | `127.92 s` / `2.84 s` | |
| | fused-4 轮 | `102.63 ms`（`101.32..103.62`） | **`96.32 ms`**（`94.80..98.82`） | **`-6.1 %`**，区间不重叠 |
| | decode tok/s，全部流 | `127.1`（`120.5..132.9`） | `130.8`（`116.2..140.9`） | 区间重叠；每次运行用各自的提示（结束较晚的流在尾部单独解码）。相同提示（下面两行的三次运行）：`+7.2..+7.4 %` |
| | fused 覆盖率、`rr_reason_blocks`、成对步数 / 回退 | `0.998..1.000`、`0`、- | `0.999..1.000`、`0`、`140` / `0` | |
| `4 x 72K` 冷，空缓存（每侧 1 次） | prefill / 轮 | `176.45 s` / `102.22 ms` | `129.06 s` / `95.21 ms` | 每侧 1 次：仅作参考 |
| `4 x 72K` 冷，RAM 层有空位（每侧 2 次） | prefill / 轮 | `179.38 s` / `103.45 ms` | `130.70 s` / `96.27 ms` | `-27.1 %` |
| `4 x 72K` 缓存命中，新服务器从 SSD 恢复（每侧 6 次，新生成 64 token） | 最后一路流的首 token | `6.38 s`（`6.35..6.43`） | `5.67 s`（`5.61..5.71`） | `-11.1 %`；调度线程上的准入时间 `5.45 s -> 0.08 s` |
| `4 x 72K` 缓存命中，来自 VRAM（每侧 6 次） | 最后一路流的首 token | `0.774 s`（`0.762..0.783`） | `0.625 s`（`0.621..0.634`） | `-19.2 %` |
| `4 路短`（4 x 1.2K 提示 token，新生成 256），新服务器，每侧 6 次 | fused-4 轮 | `63.85 ms`（`62.85..64.48`） | `57.28 ms`（`56.88..57.69`） | `-10.3 %` |
| | 最后一路流的首 token | `3.39 s`（`3.23..3.50`） | `2.55 s`（`2.51..2.64`） | `-24.7 %` |
| | decode tok/s，全部流 | `183.8`（`168.6..200.9`） | `204.3`（`196.7..213.2`） | 区间重叠，每次运行提示不同。相同提示，1 对：`193.3` -> `216.5` |
| `1 路短`（1.2K 提示 token，新生成 256），每侧 6 次 | 首 token / decode tok/s | `0.955 s` / `49.9`（`45.6..56.8`） | `0.794 s` / `51.9`（`47.7..55.2`） | 首 token `-16.9 %`；decode：每次运行提示不同，不能证明有变化（相同提示，1 对：`45.6` -> `46.6`） |
| 3 路在 decode 时来 1 个冷 72K 请求（每侧 2 次） | 新请求的首 token | `49.5`、`50.4 s` | `39.3`、`39.1 s` | `-21.6 %` |
| | 这段 prefill 期间 3 路的 decode，每路 | `4.3..5.3 tok/s` | `5.8..6.8 tok/s` | 两个服务器都是每轮 decode 后跑一个 prefill chunk |

- **回环与网络客户端的差别。** 主场景另有一对运行由 `scripts/perf_gate.py` 经隧道驱动（往返 322 ms）：prefill `186.08 s`（A）与 `133.60 s`（B），decode `119.5` 与 `108.9 tok/s`，轮 `103.59` 与 `96.82 ms`。四个提示词的上传结束时间不同，所以 prefill 长 3..5 s，客户端 decode tok/s 更低、更散；服务器侧数值相同。B 的隧道运行中，第一条流的首 token 比最后一条流早约 5.7 s，所以客户端合计 decode 值较低，而每轮更快、全部流早 55 s 结束。2.1 与 2.3 节的数字是经该隧道测得的。
- **B 的压力测试**（30 分钟，256 个请求：长 decode、`4 x 20K`、72K 缓存命中、冷 72K、客户端取消、客户端停止读取）：没有不结束的请求，194 次恢复中 `restore_sync_fallbacks` 为 0，`rr_reason_blocks` 为 0。停止读取的客户端在 50 s 后被取消（TCP 缓冲满，再加 30 s 发送超时）；这段时间其余三路保持每路 `84.7..87.2 tok/s`。三路 decode 时从 SSD 恢复一个 72K 前缀：首 token `1.51`、`1.54 s`（空闲服务器为 `1.82 s`）；恢复期间 `/api/status` 在 6 ms 内应答。
- **准入时的 GPU 时钟预热（`INK4060_ADMIT_WARMUP`，代码默认开）。** 在 B 上测单个请求（空闲 5 s / 60 s 后）：72K 的 SSD 命中快 `0.21..0.39 s`（`1.59` 对 `1.80 s`），短提示词相同，RAM 层的 72K 命中慢 `0.05 s`（`1.412 s`，`1.398..1.446`，对 `1.363 s`，`1.327..1.380`；各 8 次）。线上启动命令设 `INK4060_ADMIT_WARMUP=0`。上表是开关打开时测的；关闭后短场景相同（`4 路短` 首 token `2.54 s`、轮 `56.98 ms`，2 次），`4 x 72K` 的 SSD 命中为 `5.96 s`。
- **HTTP 输出。** 相同提示词的冷 `4 x 72K`，A 与 B 的 12 个输出哈希全部相同。空闲服务器上连发 4 个缓存命中请求时，第一路流（VRAM 命中时最多三路）的输出与 A 不同，且 B 的 VRAM 命中出现两组输出：异步恢复把四个请求放在同一轮准入，第一路不再先单独跑单流步。一路流的输出位取决于它各轮的 fused 宽度（见已知问题）；内核没有差别。
- **VRAM。** 成对 prefill 占用 63 MiB scratch；池大小计算里的 headroom 同量减小，所以 KV 池不变（同一会话、同一预算下两种配置都是 315,296 token）。B 的物理空闲 VRAM：服务就绪时 `541..575 MiB`，RAM 层满后跑完冷 `4 x 72K` 为 `293..353 MiB`，压力测试最差状态 `113 MiB`（54 次 CUDA graph 捕获）。

**CLI、完整模型、固定调度（各 1 次；CLI 逐路或按两对做 prefill）。**

| 测量 | `fe4eb9b`（本批次之前） | 本批次 | 加 `INK4060_MOE_PF_BATCH=1` |
|---|---|---|---|
| `4 x 72K` 的 prefill | `173.40 s`（1,660.9 tok/s） | `131.35 s`（2,192.6 tok/s） | `124.86 s`（2,306.6 tok/s） |
| fused-4 decode 轮，`4 x 72K` / `4 x 1.2K` | `106.43` / `68.19 ms` | `99.53` / `62.59 ms` | `99.82` / `62.00 ms` |
| 单路、一个 1024 行 prefill chunk，位置 0 / 36K / 72K（分量 profile） | `458.8` / `605.2` / `723.1 ms` | `349.3` / `460.2` / `559.5 ms` | 不适用（单路） |
| 同一构建的参考内核（`INK4060_REFERENCE_KERNELS=1`） | | prefill `201.09 s`，轮 `171.37 ms` | |

各节点的隔离内核数字（微基准，各自与同批次的基线比较）见节点报告与 `docs/PERF_SWITCHES.md`；它们不是端到端数字。

**门禁限值（`scripts/perf_gate_baseline.json`），已按本服务器重新记录：** `short4` decode `150 -> 165 tok/s`、prefill `6 -> 5 s`、轮 `72 -> 63 ms`；`short1` decode `39 -> 40 tok/s`、prefill `3 s`（不变）；`long72` decode `86 -> 92 tok/s`、prefill `196 -> 147 s`、轮 `112 -> 107 ms`。`4 x 74.1K` 的限值仍是 2026-12-06 的（本次 A/B 没有测）。门禁客户端经隧道运行。本批部署后的生产门禁（启动命令带 `INK4060_ADMIT_WARMUP=0`；新服务进程一次，RAM 层满后再一次）：`long72`（冷 `4 x 72K`）prefill `129.05 s` 与 `132.75 s`，轮 `97.15` 与 `96.94 ms`，decode `113.0` 与 `110.6 tok/s`；`short4` prefill `3.39` 与 `3.24 s`，轮 `57.44` 与 `56.79 ms`；`long74_full`（冷 `4 x 74.1K`，RAM 层满）prefill `138.21 s`，轮 `96.08 ms`，decode `110.0 tok/s`（2026-12-06 旧服务的实测：`193.2..194.1 s`、`104.5..104.6 ms`）。自 2026-12-08 起 `long72` 的限值针对 `INK4060_ATTN_TC_DECODE=7`：decode `92 -> 150 tok/s`，轮 `107 -> 75 ms`（只有 2 次运行，所以余量比其他限值宽）；全局注意力计数检查接受 FP32 快速内核或张量核内核（`docs/PROD_CANDIDATE_CONFIG.md`）。

---

### 2.5 2026-12-08 批次（`perf/integ5`）：严格端到端 A/B

本批次合入预填充优化（控制器、消息与 RMSNorm 合并为一次启动；相对位置表去掉栈拷贝；全局注意力尾部拆分；嵌入双缓冲）、
解码优化（n-tile 张量核注意力内核、双行 MoE 启动、单路校验的快速局部注意力）、调度器主机侧优化，以及一项配置变更：
`--dspark-kv-window 16384`（原为 `8192`）。

**方法。** 测试端口，线上参数（`--kv-quant k4v4-g3 --chunk 1024 --vram-headroom-mib 152`，
`INK4060_MULTI_FUSE=31 INK4060_MOE_PF_BATCH=1 INK4060_ADMIT_WARMUP=0 INK4060_ATTN_TC_DECODE=7`），前缀缓存开启，
每轮新起服务进程，本机回环客户端，温度 0，A 与 B 使用相同提示（源代码文本，72K 场景每路新生成 1,024 token）。
A = 线上 exe + `--dspark-kv-window 8192`。B = 本批次 exe + `--dspark-kv-window 16384`。
首 token = 第一个请求开始到最后一路首 token（客户端）。解码 tok/s = 各路（完成 token 数 - 1）之和 /（末 token - 首 token），客户端。
轮次 = 调度器完整迭代（服务端）。每侧只跑一次的数据是参考，不是结论。

| 场景 | 口径 | A | B |
|---|---|---|---|
| `4 x 72K` 冷启动，每侧 3 次 | 首 token | `129.08 s`（`128.09..130.10`） | **`120.24 s`**（`119.50..120.62`），`-6.8 %` |
| | 解码 tok/s，四路合计 | `147.8`（`143.4..150.6`） | `153.1`（`150.5..156.3`），区间重叠 |
| | 四路融合轮次 | `68.04 ms` | `67.68 ms` |
| `4 x 72K` 冷启动，RAM 层已满，1 对 | 首 token / 解码 | `131.53 s` / `147.9` | `119.48 s` / `153.7` |
| `4 x 72K` 冷启动，经网络隧道（`scripts/perf_gate.py` `long72`），1 对 | 首 token / 解码 / 轮次 | `127.70 s` / `197.1` / `65.09 ms` | `121.13 s` / `198.7` / `63.90 ms` |
| `1 x 200K + 3 x 28K` 冷启动，1 对（B 用窗口 8192 时 2 对：`170.49 s` -> `163.01 s`，`26.9` -> `28.3`） | 首 token / 解码 | `170.04 s` / `26.5` | `162.89 s` / `28.1` |
| `4 x 72K` SSD 缓存命中 / VRAM 命中，1 对 | 解码 | `145.9` / `127.1` | `156.7` / `143.9` |
| `2 x 72K` VRAM 命中，每侧 3 次 | 首 token / 解码 | `0.36 s` / `74.4` | `0.34 s` / `80.1` |
| `4 x 20K`，1 对 | 首 token / 解码 | `29.91 s` / `166.2` | `28.42 s` / `169.3` |
| `4 x 8K`，1 对 | 首 token / 解码 | `11.76 s` / `186.9` | `11.15 s` / `200.0` |
| `4 路短提示`（1.2K），1 对 | 首 token / 解码 / 轮次 | `2.57 s` / `163.3` / `57.52 ms` | `2.44 s` / `172.5` / `56.09 ms` |
| `4 x 72K` 散文文本，1 对 | 首 token / 解码 | `128.05 s` / `134.8` | `119.37 s` / `136.7` |

exe B 配窗口 8192 的实测（各 1 对，每一路输出与 A 完全一致）：`1 路短提示` 解码 `50.9` -> `69.9 tok/s`（单路步长
`66.84` -> `49.16 ms`），`1 x 8K` `53.1` -> `72.0`，`2 x 8K` `93.7` -> `95.2`，`3 x 8K` `118.4` -> `124.1`，
`3 x 72K` 冷启动首 token `98.59` -> `91.83 s`，`72K + 36K + 8K + 1.2K` 首 token `54.72` -> `52.01 s`。

- **草稿器窗口。** 若某一路的文本重复了 8,192 token 之前的片段，草稿接受率偏低。CLI，4 个相同的 20,005 token 提示
  （被复制的原文约在 9,930 token 之前）：每轮接受草稿数 `1.463`/3（窗口 8192）、`2.874`（12288）、`2.869`（16384）、
  `2.869`（24576）；`245.1` -> `377.0 tok/s`。CLI，`4 x 72K` 代码：第 3 路 `1.270` -> `2.714`/3，四路合计
  `186.6` -> `205.4 tok/s`（12288：`206.7`；24576：`204.2`）。草稿器每轮耗时 `5.08`（8192）、`5.44`、`5.74`、`6.51 ms`。
  预填充时间不变（`118.44` -> `118.24 s`）。在各路共同长度内（577..890 token，固定四路调度），所有窗口生成的 token 相同。
- **池容量代价。** 草稿器 KV 从 50.9 MiB 增至 95.9 MiB：在空闲 VRAM 相同时约占 KV 池 7,090 token（12288 约 3,545）。
  线上池约为 `295,100..296,200` token（计算值）。`4 x 74.1K` + 每路 1,024 新 token（300,583 token）在窗口 8192 的池内放得下，
  在本池内放不下：容量底线为 `4 x 72K`。
- **容量。** 池为 299,072 token 的服务：冷启动 `4 x 72K` + 每路 1,024 新 token 完成，`rr_reason_blocks` 为 0（占用
  291,000 token）。每路 4,096 新 token 时池被用满：服务暂停其中一路（`victim_pauses` 1，`rr_reason_blocks` 2），
  四个请求全部完成，无报错。
- **已知事项：流数变化之后 HTTP 文本可能不同；固定调度下 token 相同。** 窗口 8192 时，exe B 在全部 78 对流上与 A 文本一致。窗口 16384 时，某一路会在不同轮次结束，因此经 HTTP
  时其余各路的文本可能从该处开始不同（token 的位取决于所在轮次的路数）：温度 0 的场景共 67 对流，43 对到结尾完全
  一致，其余在路数首次变化之时或之后才出现差异。
- **压力测试**（每侧 21 分钟，请求顺序相同：长解码、`4 x 1.2K`、72K 缓存命中、72K 冷启动、客户端取消、客户端停止读取）：
  没有未结束的请求，两侧 `restore_sync_fallbacks` 为 0、`rr_reason_blocks` 为 0。两侧的物理空闲 VRAM 都随新的 CUDA
  图下降（A：12 轮后 56 个图，`439.9` -> `141.8 MiB`；B：12 轮后 65 个图，`429.9` -> `121.7 MiB`，再跑 3 轮不变）。
  这部分图内存不在池的预留之内；计划按字节设上限。
- **2026-12-08 第二批：解码 CUDA 图的字节预算。** 启动命令增加 `INK4060_GRAPH_CACHE_MIB=120`：在录制的编码代理会话中，
  最低物理空闲显存由 `105..183 MiB` 升到 `405..427 MiB`；token 与速度不变（见 `docs/PROD_CANDIDATE_CONFIG.md`）。
- **第二批已测、默认关闭：** 提示查找草稿（`INK4060_SPEC_LOOKUP=1`）加有界深度规则（`INK4060_SPEC_DEPTH=7`）：
  4 路都重印提示中长段内容时解码 `+13 .. +71 %`；新代码、单路以及录制的编码代理会话无变化（查找草稿约占其输出 token 的 1 %）。
  未写入启动命令。
- **编码代理会话的时间去向**（生产配置，带子代理的录制会话，67 个请求，350 s）：解码约占墙钟时间 68 %
  （其中单路步 45 %、2 路和 3 路轮 47 %、4 路轮 8 %），预填充 15 %，其余为客户端工具时间和空闲。4 个互不相关的会话
  同时运行时（55 个请求，268 s）：预填充 37 %，解码 58 %。性能门禁已加入该会话，
  场景名 `pisub`（`scripts/perf_gate.py`）。
- **未纳入本批次（已测，默认关闭）：** `INK4060_SPEC_DEPTH=7` 经 HTTP 在 `4 x 72K`：解码 `147.8` -> `139.4 tok/s`，
  物理空闲 VRAM 降到 `61.8 MiB`（图形状过多）；见 `docs/PERF_SWITCHES.md`。

## 3. 已知问题

- **张量核 decode 全局注意力已在线上开启，但质量 A/B 未完成**：`INK4060_ATTN_TC_DECODE` 在代码中默认关闭，与单精度路径不逐位一致（见 [`docs/PERF_SWITCHES.md`](docs/PERF_SWITCHES.md) 的 "Paths that change output bits"）。按所有者决定，线上启动配置自 2026-12-08 01:21 UTC 起开启级别 `7`。对比它与默认路径的能力 A/B 已暂停且未完成（没有结论），所以不做质量结论；对同一 prompt，线上输出文本可能与开关关闭时不同。只有速度数字：HTTP 性能门禁，各跑 1 次，`4 x 72K` fused-4 轮 `93.82 -> 63.10 ms`，decode `137.9 -> 203.3 tok/s`（第 2 节）；CLI（各跑 1 次）：轮 `99.65 -> 70.90 ms`，decode `146.75 -> 194.20 tok/s`。2.4 节的全部数字都是在该开关关闭时测得的。要关闭它，从启动命令中删去这一行，并使用提交 `fe713ae` 的 `long72` 门禁限值。
- **线上配置的物理空闲显存余量小**：MoE 成对 prefill（`INK4060_MOE_PF_BATCH=1`）多占 63 MiB scratch；`--vram-headroom-mib 152` 让 KV 池保持不变，所以这部分显存来自空闲余量。物理空闲显存：30 分钟压力测试最差状态 `113 MiB`（54 次 CUDA graph 捕获），部署检查后的线上服务 `160.5 MiB`（RAM 层已满，63 次 graph 捕获）；两者都是在 `INK4060_ATTN_TC_DECODE` 关闭时测得的。开关打开时：性能门禁检查中负载下最低 `436.6 MiB`（最差状态未测）。一次测量看到空闲显存将低于约 90 MiB 时出现第一次 WDDM 降级。如果出现降级（进程共享内存上升、专用显存下降），同时去掉 `INK4060_MOE_PF_BATCH=1` 和 `--vram-headroom-mib 152`（[`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md) 的 "Back to today"）。
- **`INK4060_ADMIT_WARMUP` 的代码默认值与线上不同**：代码默认开；线上启动命令设 `INK4060_ADMIT_WARMUP=0`（2.4 节）。不设该变量启动的服务会执行预热。
- **HTTP 多路输出取决于到达时间**：同一 exe、同一参数和 prompt 下，4 路 HTTP 运行的各路输出可能在多次运行间不同。原因：融合轮的组成（fused-2/3/4 或单流步）取决于请求到达的时间，而一路流的输出位取决于它各轮的 fused 宽度。在固定调度（CLI）下内核逐位一致（2.4 节）。自 2026-12-07 批次起，一批缓存命中请求在同一轮准入，所以这类请求的输出可能与之前的服务不同。
- **200K 大海捞针失败（2026-12-05，旧二进制，未重测）**：2026-12-05 压力测试中（`208,062` token 长上下文与 3 路短请求并发，旧版 pre-integ 生产二进制），200K 大海捞针检索**未通过**（`ok=false`，生成 64 tokens 后答案为空，耗时 `278.3 s`）。当前线上二进制上没有重跑该测试。
- **Chunk 1024 在部分 prompt 长度上与 chunk 512 不逐位相同（所有者 2026-12-06 已接受）**：当一个 prefill 段的长度对 1024 取模为 `513..528` 时，`--chunk 1024` 的 logits 与 `--chunk 512` 不同（`513..1023` 的其他长度逐位相同）。chunk 512 下最后 1..16 行是一次单独的 launch，走小行数内核路径；chunk 1024 下它们并入一次更大的 launch。在 22 个这样的长度上实测（0.5K、1.5K、33K 上下文，真实文本）：最大 logit 差 `5.47`，最大概率差 `0.134`，argmax 22/22 相同，top-5 顺序 10/22 不同；prefill 后的第一个 token 22/22 相同，其后的 16 个贪心 token 21/22 相同（长度 `1545` 处不同），所以贪心输出可能改变。两条内核路径都没有与全精度参考对比，所以不知道哪一条更接近。严格 HTTP A/B（同一 exe、缓存开、冷 prompt、`A B B A A B`、4 x 72K）：prefill chunk 512 为 `207.30 s`（207.18..207.47），chunk 1024 为 `179.48 s`（178.55..180.08）；聚合 decode `120.2`（113.5..127.0）对 `127.5`（126.5..129.5）tok/s，区间重叠；4 x 2K 最慢一路的 TTFT `6.49 s` 对 `5.69 s`。chunk 1024 占用约 12K 到 17.5K token 的 KV 池（测试端口，三对 A/B；同一 chunk 多次启动之间池本身也有约 4K 的波动；线上池读回 `315,184` -> `303,280` token）。
- **基线上的 CTest 失败**：完整 CTest 中 `e2e_mini` 因 GATE 4a / 4b 的 2 个断言失败（`logit_diff=0.0918742, gen_match=1`）；它在基线 `8a7708e` 上以同样的数值失败，不是内核工作引入的。该检查比较两种方式得到的末位 logits：一次 44 行的 prefill，与 32 行缓存前缀加一次 12 行的 prefill；两者的 token 相同。GATE 4a2 表明原因不在前缀缓存（不用缓存、按同样两次发射计算，logits 与缓存路径逐位相同）：提示行的数值取决于它所在发射的行数。设 `INK4060_MOE_M16_MIN_ROWS=12` 时差值为 0.0937357，说明 prefill 尾块的 MoE 内核参与其中，但不是唯一原因。`core_cache` 在 2026-12-09 之前停在 `tests/test_core_cache.cpp:1658`（`legacy.max_active_requests == 0`）：测试沿用了旧默认值，`AppSettings` 的默认值是 `4`。测试现在要求默认值，同一程序中它之后的 9 个测试（包括全部 SSD 缓存测试）会运行并通过。

---

## 4. 架构概览

### 目标模型（Inkling-2-Mini，26.4B MoE）
详见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：
- **循环核心 Transformer**：`hidden_size = 2304`，`24` 个物理层按 `48` 次虚拟访问（visit）执行（`L0..5` 外层 1 次，`L6..17` 循环核心 × `3` 次并带 rank-64 循环控制器，`L18..23` 外层 1 次），每 6 层一次 `AttnRes`，并包含 `k=4` 的 `ShortConv`。
- **混合 GQA 注意力**：`24` Query 头 / `8` KV 头（3:1 GQA），`head_dim = 128`，相对位置偏置（`d_rel = 16`, `rel_extent = 1024`），`4` 个全局物理层（`8` 次访问：`[5, 11, 17, 23]`）与 `20` 个本地 SWA-1024 层（`40` 次访问）。
- **稀疏 MoE**：每层 `128` 专家、`Top-8` 路由、`intermediate_size = 1152`（循环核心采用无损原生 NVFP4，外层采用 `NF3_G32_E4M3`）。
- **内置 DSpark Block-8 草稿模型（`mtp`）**：`3` 层（`L0/L2` SWA-1024，`L1` 全局 KV）+ rank-256 Markov RNN 头，采样主模型 visits `[5, 23, 41, 48]`。
- **按需加载视觉编码器**：BF16 视觉权重按需使用（`0 MiB` 常驻显存）。

### 代码结构
- **`kernels/`** — 自定义 CUDA C++20 内核（`sm_89;120a`，严格 IEEE-754，禁用 `--use_fast_math`）：`ink4060_kernels.cu/.cuh`（核心量化 GEMV/GEMM、分页 KV 与基础算子）、`ink4060_phase4_kernels.cu`（`cp.async` 分级全局 `k3v3` Prefill 注意力、查表解码 NVFP4/NF3 MoE Prefill、共享内存分级 Q6 `m16` 稠密线性层、逐比特一致快速全局 `k3v3` Decode/Verify 注意力，以及本地 SWA Verify 流水线内核 `INK4060_DECFIX`）、`ink4060_dspark_kernels.cu`、`ink4060_vision_kernels.cu`、`probe_sm89.cu`。
- **`src/engine/`** — 推理运行时：`ModelRunner`（48-visit 执行、WDDM CUDA Graph 捕获/回放、L2 驻留固定、1–4 路联合 `verify_block_multi`）、`DSparkDrafter`（`draft_block_multi` / `speculative_step_multi`）、`CudaGraphCache`、`VisionEncoder`、`RoundProfiler`。
- **`src/cache/`** — 三级 KV 与前缀缓存：`DynamicKvPool`（支持 `k8v4` / `k4v4` / `k4v4-g3` / `k8v4-g3` 分页显存及可选 GPU 映射锁页内存）、`PrefixCache`、`SsdCacheStore`、`cuda_backend.cu`。
- **`src/format/` & `src/tokenizer/`** — 严格防尾追载荷的 `.ik4060` 加载器（`ik4060_loader.cpp`）与纯 C++20 BPE 分词器/硬编码对话模板（`bpe_tokenizer.cpp`）。
- **`src/server/`** — 兼容 OpenAI 与 Anthropic 协议的 HTTP/SSE 服务（含内置 Web 管理页 `web_ui.hpp` 与请求日志）。
- **`tools/`** — 可执行程序：`ink4060_cli`、`ink4060_server`、`quantize_ik4060`。

---

## 5. 分支布局

本项目在 GitHub 上发布 `main`（另有本 README 不涉及的 `feat/*` 分支）。下表其他名称是内部工作分支，它们的工作在 `main` 的历史中（合并提交和提交说明里有这些名称），没有作为单独分支发布。

| 分支 | 定位 / 内容 |
| :--- | :--- |
| **`main`** | **自 2026-12-07 起为线上部署的分支头。** 在之前全部集成之上包含 2.4 节的逐位一致批次。线上启动配置：[`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md)；自 2026-12-08 01:21 UTC 起线上另设 `INK4060_ATTN_TC_DECODE=7`（所有者决定，见已知问题）。 |
| **`perf/integ2`..`perf/integ4`**（内部） | 2026-12-07 批次的集成轮次。`integ2`：节点分支 `perf/node-p1`..`p4`、`perf/node-d6`、`perf/node-d10`、`perf/node-d11` 与 `fix/sched-stall`（异步 SSD 恢复、每流输出队列）。`integ3`：加入 `perf/node-mb`（两路 MoE prefill 合批，`INK4060_MOE_PF_BATCH`，默认关）与 `perf/node-d1`（张量核 decode 全局注意力，`INK4060_ATTN_TC_DECODE`，默认关）。`integ4`：加入 `perf/node-p1b`、`perf/node-p6`、`perf/node-d1b`、显存报告、准入时 GPU 时钟预热与客户端 keepalive。连同端到端 A/B 文档合入 `main`。 |
| **`perf/node-*`、`fix/sched-stall`**（内部） | 单节点工作分支：每个只改一个内核或调度节点，只在该节点上做 A/B。经 `perf/integ2`..`perf/integ4` 合入。 |
| **`perf/final`**（内部） | 第 2 轮集成：合并 `perf/decfix`、`perf/attn2`、`perf/prefill2`；新增总开关 `INK4060_REFERENCE_KERNELS=1` 和 decfix / 转置 tile 路径的启动计数器，转置 MoE tile 默认关闭。已在 `main` 中。 |
| **`perf/300k-150tps`**（内部） | 原生产分支（v1.0 线）。是 `main` 的祖先。 |
| **`perf/integ`**（内部） | 第一个集成分支 — 集成 `perf/prefill` + `perf/longctx` 注意力 + warp barrier（`__syncwarp`）修复 + Prefill/快速注意力启动计数器 + CLI A/B 诊断（`--profile-at`、`--multi-ctx`、token 哈希） + `perf/attn2` 全局 Verify 多行内核。已在 `main` 中。 |
| **`perf/decfix`**（内部） | 逐比特一致的本地 SWA Verify 流水线内核（`INK4060_DECFIX`）、`tests/test_decfix_round.cu` 及扩展后的 `MultiProf` 4 路分项耗时分析。经 `perf/final` 合入 `main`（该分支后来的两个提交不在 `main` 中）。 |
| **`perf/prefill`**（内部） | `cp.async` 分级全局 `k3v3` Prefill 注意力、查表解码 NVFP4/NF3 MoE Prefill 与 `--profile-at` CLI 诊断。 |
| **`perf/longctx`**（内部） | 逐比特一致的快速全局 `k3v3` Decode / Verify 注意力内核及 CLI 诊断（`--profile-at`、`[CTX-HASH]`）。 |
| **`perf/attn2`**（内部） | 逐比特一致的全局 `k3v3` Verify 注意力内核（`2..8` 行）：每个 dot warp 处理 4 个 query 行，softmax / 取数 / 解码放在行 warp 内，精确按行启动配置（`NT=128..384`）。已合入 `perf/integ`。 |
| **`perf/prefill2`**（内部） | 查表解码 NVFP4/NF3 MoE Prefill 的转置尾块优化（`1..8` 余行，`INK4060_MOE_PF_TR`，默认关）。 |
| **`perf/dense-q6-smem`**（内部） | 共享内存分级 Q6 `m16` 稠密线性层与 `q/k/v/rel/gate` 分组启动。 |
| **`perf/moe-m16-cfg`**（内部） | `m16` Verify MoE 内核的按形状 UF/NT 默认配置。 |
| **`perf/s3-verify`**（内部） | Scratch 保护检查、Verify Graph 回放对比及多路诊断开关。 |
| **`t2/pi-adapter`**（内部） | Step 11 / 11.1（T2）pi-adapted LoRA 权重评估与 `moe_plan_kernel` `__syncwarp` 修复。 |

---

## 6. 量化精度与原版损失对比

衍生自 [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)（Apache-2.0，无审查/去拒绝版）。推理中反复执行 3 遍的核心循环层（`L6..17`）**100% 保持原版原生 NVFP4 无损**：

| 模块 | 量化格式与位置 | 体积 | 相对原版保真度 |
| :--- | :--- | :---: | :--- |
| **循环核心 MoE（`L6..17`，`3×/token`）** | **原生无损 NVFP4**（显存） | `6.407 GiB` | **`SQNR = ∞ dB` · `cos = 1.000000`** |
| **外围层 MoE（`L0..5, L18..23`，`1×/token`）** | `NF3_G32_E4M3` 3.25 bpw（显存） | `4.627 GiB` | `SQNR ≈ 15.8 dB` · `cos ≈ 0.987` |
| **稠密注意力 + 输出头** | `Q6_G32`（显存） | `0.836 GiB` | `SQNR ≈ 33.0 dB` · `cos = 0.9997` |
| **DSpark Block-8 草稿模型（`mtp`）** | `Q8_G32`（显存） | `0.315 GiB` | `SQNR = 45.8 dB` · `cos = 0.99999` |
| **词表嵌入 + 视觉编码器 + 控制/归一化** | **无损 BF16/FP32**（内存 / 按需） | `1.525 GiB` | **完全无损** |

| 对比原生无损基线（`sq15-lossless`，420-tok 混合评测集） | 上下文池 | KLD ↓ | Top-1 ↑ | Top-5 ↑ | 150K 大海捞针 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ink4060` 默认（`12g-tight + k4v4`）** | **`156,576 tok`** | **`0.0216`** | **`96.90%`** | **`100.00%`** | `EXACT PASS` |
| **`ink4060` 高精度 KV（`--kv-quant k8v4`）** | `113,584 tok` | **`0.0138`** | **`97.38%`** | **`100.00%`** | `EXACT PASS` |
| *参考：Strata `SQ-10` / `SQ-15`* | `100K` / `16K` | `0.0720` / `0.0107` | `92.35%` / `96.68%` | — | — |

---

## 7. 安全与供应链防投毒

针对 GGUF 生态出现的供应链攻击（文件末尾追加恶意载荷、以及在 `chat_template` 中注入恶意 Jinja2 提示词劫持 AI 编程助手）：

- **无 `chat_template` / 无 Jinja2 引擎**：`.ik4060` 仅保存张量、纯数值 `config.json` 与 BPE 词表；对话模板硬编码在纯 C++ 代码中（[`bpe_tokenizer.cpp`](src/tokenizer/bpe_tokenizer.cpp)），权重文件无法注入任何模板逻辑或命令。
- **严格防尾追载荷校验**：[`ik4060_loader.cpp`](src/format/ik4060_loader.cpp) 在加载时检查全部二进制区间，发现重叠、未映射空洞（`>= 64 B`）、越界或**文件末尾存在任何多余字节**即拒绝加载。
- **零 Pickle / 零 Python**：量化转换器由纯 C++ 从 `safetensors` 直接转换，绝不加载 `edit.pt` 或 Python 脚本。
- **SHA-256 强校验**：[`start.bat`](start.bat) 下载后会自动校验 `ink4060-12g-tight.ik4060` 的完整 SHA-256（`702296d234255fdcc64f8439d806037c683a3d69be1fb1479e94f91e6faca6ac`）。

---

## 8. 编译、快速上手与 CLI 参考

### 快速上手（Windows 便携包）
1. 从 [Releases](https://github.com/lzsnolimit/ink4060ti/releases) 下载 **`ink4060-v1.0.0-win-x64.zip`**（`~5.6 MiB`）。
2. 解压到剩余空间 `≥ 30 GB` 的 SSD 目录（如 `D:\ink4060\`）。
3. 双击 **`start.bat`**：自动测速选最快镜像（[HuggingFace](https://huggingface.co/nolimit/Inkling-2-Mini-Unbound-nv4060ti) / `hf-mirror.com`）断点续传并校验 SHA-256，启动后自动打开管理页 **`http://127.0.0.1:18088/`**。

<details>
<summary><b>接入 Claude Code / Cursor / Cline / Roo Code</b>（模型 ID：<code>ink4060-inkling-2-mini</code>）</summary>

- **Claude Code**（原生 Anthropic `/v1/messages` + `count_tokens` + `thinking` + `tools` + 截图识图）：
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:18088"
  $env:ANTHROPIC_AUTH_TOKEN = "ink4060"
  $env:ANTHROPIC_MODEL = "ink4060-inkling-2-mini"
  $env:ANTHROPIC_SMALL_FAST_MODEL = "ink4060-inkling-2-mini"
  claude
  ```
- **Cursor / Cline / Roo Code**（OpenAI 兼容）：Base URL 填 `http://127.0.0.1:18088/v1`，API Key 填 `ink4060`（或在管理页中修改后的 Key）。

</details>

### 从源码编译（CMake + CUDA `sm_89`）
需要 CMake ≥ 3.24、C++20 编译器（MSVC / GCC）和 CUDA Toolkit（`CMAKE_CUDA_ARCHITECTURES` 默认 `89;120a`，仅编 RTX 4060 Ti 可传 `89`）：

- **Windows（Visual Studio / 便携包）**：
  ```powershell
  .\scripts\build_win.ps1
  ctest --test-dir build --output-on-failure
  .\scripts\package_release_win.ps1 -Version v1.0.0
  ```
- **Linux / 通用 CMake（`sm_89`）**：
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
  cmake --build build -j
  ctest --test-dir build --output-on-failure
  ```
  主要产物：`ink4060_server`、`ink4060_cli`、`ink4060_quantize`、`ink4060_probe` 及全套 CTest 单元测试（含 `ink4060_test_decfix`、`ink4060_test_prefix_evict`、`ink4060_test_sched_stall`、`ink4060_test_prefill_pairing`、`ink4060_test_gpu_warmup`）。

### CLI 常用与诊断参数（`ink4060_cli`）
详见 [`tools/ink4060_cli.cpp`](tools/ink4060_cli.cpp)：

| 参数 | 说明 |
| :--- | :--- |
| `--model <path.ik4060>` | 指定模型权重路径（默认使用内嵌分词器，可用 `--tokenizer` 覆盖）。 |
| `--kv-quant <mode>` | KV 缓存量化：`k8v4`、`k4v4`、`k4v4-g3` 或 `k8v4-g3`（`-g3` 启用 3-bit 全局 KV）。 |
| `--max-total-ctx N` / `--kv-mib M` | KV 池容量（`0` 为自动显存 sizing）；可选 `--host-kv-mib`、`--ram-cache-mib`、`--ssd-cache-dir`、`--ssd-cache-gb`。 |
| `--chunk B` | Prefill 分块大小（默认 `1024`，线上服务自 2026-12-06 起也用此值；`--chunk 512` 仍可用）；`--no-graph` / `--no-l2-pin` 关闭 CUDA Graph / L2 固定。 |
| `--dspark` / `--test-dspark` | 启用 DSpark Block-8 投机解码 / 运行 DSpark 一致性与速度门禁测试。 |
| `--profile-at N` | Prefill `N` 个合成 token，输出 `[HASH]`（耗时与最后一行原始 logits 的 FNV-1a 哈希），随后在位置 `N` 执行 `ModelRunner::profile_forward`（分项统计 `chunk` 行 Prefill 与 `1` 行 Decode，区分 local/global KV+Attn），最后贪心解码 32 个 token 并输出 `[HASH]` 与 `[LAUNCH-COUNT]`。 |
| `--multi-ctx N` | 配合 `--test-dspark` 使用：固定调度 4 路联合长上下文基准测试——4 路依次 Prefill 至 `N` token（`--ctx-file` 足够长时切 4 段窗口，否则使用相移合成文本）并注入 DSpark context taps，随后同步执行 4 路 `speculative_step_multi` 轮次直到首路达到 `--ctx-gen` 或 EOS，输出每路 `[MULTI-CTX-HASH]` 与 `[LAUNCH-COUNT]`。 |
| `--ctx-file <path>` / `--ctx-gen N` | `--multi-ctx` / `--ctx-only` 使用的语料文件与目标生成长度。 |
| `--test-needle N` | 在上下文长度 `N` 下运行大海捞针与前缀/SSD 缓存一致性测试。 |
| `--eval-kld-dump` / `--eval-kld-ref` | 导出或对比逐 token 对数概率（支持 `--kld-corpus`、`--kld-prefix`、`--kld-tokens`、`--kld-chunk-rows R`）。 |
| `--round-profile` | 输出每轮 DSpark 分段耗时。 |

内核 A/B 环境变量：`INK4060_REFERENCE_KERNELS=1`（总开关：所有路径使用参考内核）、`INK4060_FUSE_EVICT=0`（调度器：融合轮不释放前缀缓存块；仅用于 A/B）、`INK4060_PREFILL_REFERENCE=1`（强制使用参考 Prefill 内核）、`INK4060_ATTN_FAST=0`（关闭快速全局 `k3v3` Decode/Verify 内核）、`INK4060_DECFIX=<mask>`（decode 轮快速路径，默认全开）、`INK4060_MOE_PF_TR=<mask>`（MoE prefill 转置尾块，默认关）、`INK4060_DISABLE_SM120_FP4=1`（禁用 SM120 FP4 路径）。全部开关与启动计数器见 [`docs/PERF_SWITCHES.md`](docs/PERF_SWITCHES.md)。

### 线上配置的服务启动参数（`ink4060_server`）

线上启动命令（[`docs/PROD_CANDIDATE_CONFIG.md`](docs/PROD_CANDIDATE_CONFIG.md)）：

```
set INK4060_MULTI_FUSE=31
set INK4060_MOE_PF_BATCH=1
set INK4060_ADMIT_WARMUP=0
set INK4060_ATTN_TC_DECODE=7
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 16384 --vram-headroom-mib 152 --port 18080 --no-open --log-dir off --log-max-mb 0
```

`set INK4060_ATTN_TC_DECODE=7` 自 2026-12-08 01:21 UTC 起用于线上（所有者决定；不逐位一致；见已知问题）。去掉这一行即为 2026-12-07 批次的命令。

| 参数 / 变量 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--vram-headroom-mib N`（服务与 CLI） | `512`（在池大小计算中表示 `215 MiB` headroom） | KV 池大小计算的显存余量；也计入权重加载上限（`空闲显存 - (N + 512) MiB`）。线上给 `152`，使池在多出成对 prefill scratch 后保持不变。`/api/status` 的 `vram_config` 与启动时的 `[VRAM-CFG]` 行显示生效值。 |
| `INK4060_MOE_PF_BATCH=1` | 关 | 两路 prefill 的分块合成一次 MoE 调用；逐位一致；多占 63 MiB scratch 显存，除非降低 headroom，否则从 KV 池中扣除。在 `INK4060_REFERENCE_KERNELS` 下或 `INK4060_MOE_PF_TR` 非 0 时无效。计数：`/api/status` 的 `sched.prefill_pair_steps`、`sched.prefill_pair_fallbacks`。 |
| `INK4060_ADMIT_WARMUP=0` | 开 | `0` 关闭准入时的 GPU 时钟预热（不影响输出位）。线上设 `0`。 |
| `INK4060_ATTN_TC_DECODE=1\|3\|5\|7` | 关 | 1..8 行 decode 轮与单 token decode 步的张量核全局 verify 注意力。**会改变输出位。** bit 0 = 开，bit 1 = Q 用 BF16 对，bit 2 = P 用 BF16 对（`1` 最快，`7` 偏差最小）。计数：`attn_tc_decode`。 |
| `INK4060_MULTI_FUSE=<mask>` | `31` | 多路轮次的融合 launch；线上设 `31`。 |
| `INK4060_RESTORE_ASYNC=0` | 开 | `0`：在调度线程上同步做 SSD 恢复（仅用于 A/B）。 |

---

<div align="center">

[Apache License 2.0](LICENSE) · 衍生自 [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)

</div>
