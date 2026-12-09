# Optimisation contract: nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b    last change: 2026-12-08

## Target
Hardware:   NVIDIA GeForce RTX 4060 Ti 16 GB (sm_89, 34 SMs, 16,380 MiB physical / 16,109 MiB [M*] OS-visible / ~15,400 MiB [C] safe budget after ~380 MiB [M*] desktop and ~90 MiB [M*, hypothesis] WDDM eviction margin; Driver 596.21 [M], CUDA 13.2 [M], 175 W power limit [M], 3,105 MHz max boost / 9,001 MHz mem [M]);
            Host CPU: AMD Ryzen 5 5600G (6C/12T) [M];
            Host RAM: 15.9 GB [M] (hard physical reason zero host-RAM weight offload is mandatory);
            Storage: C:\ GALAX BA1M0250F NVMe SSD (233 GB, 161.9 GB free [M]); D:\ Samsung 870 EVO SATA SSD (466 GB, 54.7 GB free [M]);
            PCIe link: x8 (pinned host read 6.6 GB/s [M*]); OS: Windows 11 x64 WDDM;
            Remote access: ssh west -> session1-admin (100.98.114.39); GPU lock: west:/home/jolu/.ink4060-gpu.lock.
Model:      Qwen4-35B-A3B (56.823B total: 32.212B Routed MoE [40 layers x 256 experts Top-8, H=2048, I=512], 2.317B Dense [30 GDN linear + 10 QSA sparse + 4-stream HC + shared expert], 0.509B embed_tokens, 0.509B lm_head [V=248,320], 0.859B 1207 MTP head, 0.447B Vision, 20.480B PLE N-gram table [128 shards, Layer 2 lookup only]).
Engine:     maxout engines/nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b (new standalone C++20/CUDA engine reusing Qwen4 topology from apple-m4pro-macos-metal/qwen4-35b-a3b and WDDM CUDA/Graph/L2/NF3/k4v4 infrastructure from nvidia-rtx4060ti-win-cuda/inkling2-mini).
May be changed: offline quantizer & container format (quant/), CUDA sm_89 kernels, C++20 runtime, WDDM CUDA Graphs, KV pool format, Windows NVMe OVERLAPPED direct-I/O PLE reader.

## Hardware Peaks (Measured on Target Host)
- BF16 Tensor Core peak:          48.6 TFLOPS [M*] (34 SMs @ 2.80 GHz, registers only; 43.7 TFLOPS [M*] w/ 2 smem loads/MMA; device-facts.md).
- FP32 FMA peak:                  21.65 TFLOPS [M*] (device-facts.md).
- GDDR6 contiguous read peak:     266..288 GB/s [M*] (296 GB/s [M*] in WDDM probe; 136 GB/s [M*] on scattered narrow packed reads; device-facts.md).
- PCIe x8 pinned host read:       6.6 GB/s [M*] (device-facts.md) -> ~40x [C] slower than GDDR6; proves any Transformer weight offload to RAM is fatal.
- CUDA Graph launch cost:         0.54 us [M*] empty node / ~0.7 us [M*] small kernel vs 2.51 us [M*] direct launch (device-facts.md).
- C:\ GALAX NVMe direct 4KB random read (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, 0 RAM page cache, measured 2026-12-08 [M] nvme_ple_probe.cpp):
  * 1-way Decode (16 lookups, QD=16):   p50 = 259.3 us (0.26 ms), p95 = 336.6 us, 61,705 IOPS (252.7 MB/s) [M]
  * MTP K=3 Verify (64 lookups, QD=32): p50 = 760.0 us (0.76 ms), p95 = 936.4 us, 84,211 IOPS (344.9 MB/s) [M]
  * Prefill T=64 (1,024 lookups, QD=64):  p50 = 9.62 ms, 106,463 IOPS (436.1 MB/s) [M]
  * Prefill T=256 (4,096 lookups, QD=64): p50 = 37.91 ms, 108,054 IOPS (442.6 MB/s) [M]
  -> Result: 0.26 ms/tok [M] is 100% hidden behind Layer 0+1 GPU compute (~0.50-0.65 ms [E]); 37.91 ms/256-tok [M] is 100% hidden behind double-buffered chunk N prefill (~55-80 ms [E]). Zero VRAM and zero OS RAM cache used.

## Goal (owner requirement, 2026-12-08)
Owner words:
  1) "Run Qwen4 on RTX 4060 Ti with zero host-RAM weight offload" (2026-12-08)
  2) "KV pool capacity must be at least 300K tokens" (2026-12-08)
  3) "0 MiB host-RAM weight offload (Transformer + 1207 MTP 100% inside 15.4 GiB VRAM, PLE direct from NVMe SSD), KV >= 300K, EXL3 2.5-2.75 bpw permitted subject to measured KLD/PPL/code parity gates" (2026-12-08)
Goal metric:        End-to-end throughput (prefill tok/s, 1-way plain & 1207 MTP K=3 decode tok/s, 4-way concurrent decode tok/s) under the hard 15.4 GiB VRAM + >= 300K KV + 0-RAM-offload capacity contract.
Direction:          Higher is better (throughput) / lower is better (ms/round, ms/chunk).
Target value:       None: toward the RTX 4060 Ti hardware floor (estimated plain 1-way ~80-100 tok/s [E], 1207 MTP K=3 ~150-260 tok/s [E], prefill ~3,000-4,500 tok/s [E], 4-way ~250-350+ tok/s [E]).
Phases optimised:   (1) Quantization & VRAM packing (capacity gate); (2) Prefill chunks (T=256..1024); (3) 1-way decode + 1207 MTP K=3 + Suffix; (4) 4-way concurrent serving (4 x 72K = 288K <= 300K pool).

## Capacity Floor (Hard Gate)
- Resident VRAM total <= 15,400 MiB [C] (leaves >= 239 MiB safety above 15,639 MiB [C] WDDM eviction cliff).
- Host RAM weight offload = 0 MiB (Transformer + 1207 MTP 100% resident in VRAM; PLE 20.48B table via unbuffered NVMe direct async I/O on C:\ = 0 MiB OS page cache; Vision lazy BF16 = 0 MiB permanent VRAM; embed_tokens direct row lookup or Q4).
- Full-VRAM Paged KV Pool >= 300,000 tokens (18,750 pages x 16 tok):
  * k4v4 (group-32, 144 B/head) + lossless BF16 PK_pool (1.0 KiB/page/layer) = 6.25 KiB/tok = 1,831 MiB [C] for 300,000 tokens.
  * k4v4 (group-64, 136 B/head) + lossless BF16 PK_pool = 5.9375 KiB/tok = 1,739 MiB [C] for 300,000 tokens.
  * Budget left for 32.212B Routed MoE:
    - With Q6 Dense (1,420 MiB [C]) + Q6 lm_head (394 MiB [M*]) + 1207 MTP (348 MiB [C]) + scratch/GDN/graphs (550 MiB [E]) + 300K k4v4 KV (1,831 MiB [C]) = 4,543 MiB [C] non-MoE -> 10,857 MiB [C] left for MoE (<= 2.83 bpw [C]).
    - With pure Q8 Dense (1,827 MiB [M*]) + same -> 4,950 MiB [C] non-MoE -> 10,450 MiB [C] left for MoE (<= 2.72 bpw [C]).

## Candidate Quantization Profiles (Stage 0 Quality Gate Before CUDA Kernel Work)
1. Profile Q-A (EXL3 / Trellis 2.50 bpw MoE + Q8 Dense + Q6 lm_head + 1207 MTP + 300K k4v4 KV):
   - MoE = 9,600 MiB [C], Total = 14,550 MiB [C] (+850 MiB headroom below 15,400 MiB; can expand KV to ~430K!).
2. Profile Q-B (Frequency-Mixed 2.75 bpw MoE [top 40% NF3_G32 3.25 bpw + bottom 60% 2.42 bpw] + Q6 Dense + Q6 lm_head + 1207 MTP + 300K k4v4 KV):
   - MoE = 10,560 MiB [C], Total = 15,103 MiB [C] (+297 MiB headroom below 15,400 MiB).
3. Profile Q-C (EXL3 / Trellis 2.35 bpw MoE + Q6 Dense + Q6 lm_head + 1207 MTP + 300K lossless Q8 KV):
   - MoE = 9,024 MiB [C], KV = 3,296 MiB [C], Total = 15,032 MiB [C] (+368 MiB headroom).

## Quality Rule
Owner requirement:  Quantization choice explicitly placed in scope by owner (2026-12-08) subject to measured KLD/PPL/code gates; kernel optimizations thereafter follow Rule A/B (bit-identical to reference CUDA path / exact lossless MTP & Suffix verification).
Operational rule:
  - Stage 0 (Quantization gate, vs Qwen4-35B-A3B-oQ4e reference):
    * Logit KLD <= 0.035 (target <= 0.030), Top-1 >= 94.5% (target >= 95.5%), Top-5 >= 99.0% on realistic_mixed_corpus.txt;
    * 64K / 256K Needle-in-a-Haystack retrieval = PASS;
    * Coding/JSON generation & 1207 MTP acceptance check (must preserve high step-1..3 acceptance).
  - Stage 1+ (CUDA engine & HLO kernels):
    * Rule A bit-identical against QWEN4_CUDA_REF=1 reference CUDA path (exact IEEE-754, NO --use_fast_math), plus Rule B exact greedy & rejection-sampling speculative parity.

## Standing Decisions Locked by Owner (2026-12-08)
- Selected Weight Format: EXL3 (turboderp/Qwen4-35B-A3B-exl3 @ 2.65bpw_h4_ng8, refreshed Dec 7 with 1207 MTP; 32.07 GiB on disk: 12.38 GiB model + 0.24 GiB mtp2 [or 0.34 GiB mtp3] + 19.37 GiB single-file NG8 ngram_embedding.safetensors).
  * GPU-resident Transformer backbone (Lazy Vision 0 MiB, embed_tokens direct lookup 0 MiB): ~11,346 MiB [C]
  * 1207 MTP (mtp3.safetensors, 3-bit EXL3): 348 MiB [M*]
  * Full-VRAM Paged k4v4 KV Pool (>= 300,000 tokens, lossless BF16 PK_pool): 1,831 MiB [C]
  * Scratch + 4-way FP32 GDN states + WDDM CUDA Graphs: ~550 MiB [E]
  * Total resident VRAM: ~14,075 MiB [C] (13.75 GiB) -> +1,325 MiB headroom below 15,400 MiB [C] safe budget!
  * Host RAM weight offload: 0 MiB (PLE NG8 via Windows FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED on C:\ GALAX NVMe).
- Execution Path: First measure ExLlamaV3 on RTX 4060 Ti as the [M] baseline & logit reference, then build native C++20/CUDA engine engines/nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b/ and optimize toward hardware floor.
- Live GPU Window Authorized (2026-12-08): Downloads and builds run with 0 downtime to :18080; GPU validation / kernel microbench / A/B runs may acquire west:/home/jolu/.ink4060-gpu.lock and briefly pause ink4060_server (:18080), always restoring :18080 on completion or timeout.

## Authority & Live Service Protection
- Live ink4060_server (:18080) is currently running production Inkling-2-Mini on 100.98.114.39.
- May do without asking: read-only probes, CPU/NVMe probes, local quantization quality experiments, code & CMake builds on Windows (CPU-only builds without stopping :18080).
- Needs GPU lock (west:/home/jolu/.ink4060-gpu.lock) AND owner approval for live :18080 downtime: any GPU microbench, kernel bring-up, or E2E run on RTX 4060 Ti that pauses ink4060_server (:18080); always restore :18080 on exit/timeout.
- Merge gate: complete end-to-end A/B (quality + speed) + owner approval before merging to main.
