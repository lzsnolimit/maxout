# Baselines of the generic engines on the same card (2026-12-09)

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB, one Colab G4 VM (driver 580.82.07, CUDA 13.0). Model: `thinkingmachines/Inkling-2-Mini` at commit `fcd43a42`, official checkpoint. All values are [M], one run each, measured with `bench_http.py` on the server host (loopback), `/v1/chat/completions` with `stream: true`, 256 output tokens per stream (`ignore_eos`), temperature 0, text only. Raw result files are not in the repository (they hold the host name of the VM).

## Engines and commands

| Label | Version | Command |
|---|---|---|
| `vllm-plain` | vLLM `0.35.0rc1.dev599+ga1f96766b` (nightly wheel), torch 2.14.0+cu132, triton 3.8.0, flashinfer 0.7.6.post1 | `vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a42 --tensor-parallel-size 1 --reasoning-parser inkling --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization 0.93 --limit-mm-per-prompt '{"image":0,"video":0}'` |
| `vllm-dspark` | same | the same, with `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'` |
| `sglang-balanced` | SGLang pull request 51926 (commit `ffc106df`), torch 2.14.1, flashinfer 0.7.4, sglang-kernel 0.4.11 | `sglang serve --model-path thinkingmachines/Inkling-2-Mini --revision fcd43a42 --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2` (official "Balanced" recipe for this card, without `--enable-multimodal`) |
| `sglang-dspark` | same | the same, with `--speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --max-running-requests 4` and the four `SGLANG_OPT_*` variables of the official "DSpark" recipe for this card |

Note 2026-12-09: the defaults of `serve_vllm.sh`, `serve_sglang.sh` and `run_baselines.sh` now give these commands and cells (before, the scripts needed the flags as environment settings; see the head of each script).

Precision labels (added 2026-12-09, review): `vllm-dspark` uses `draft_sample_method: probabilistic` and is treated as output-changing; its lossless-equivalent row is `vllm-plain`. The SGLang DSpark output was not compared with the plain output.

Differences from the published recipes, and why:

- **Text only** in both engines. The vision path of the vLLM wheel fails on this driver: `CUDA error: the provided PTX was compiled with an unsupported toolchain` (the wheel is built with CUDA 13.2, the driver supports 13.0, and the attention extension of the vision tower has no binary for this card). `--limit-mm-per-prompt` with 0 images avoids this path.
- **vLLM installs into the system Python** of the VM, because `UV_SYSTEM_PYTHON=true` is set there. `--max-model-len 131072` and `--max-num-seqs 16` are not in the recipe (the recipe has no entry for this card).
- **SGLang JIT kernels are built with the CUDA 13.0 toolkit of the VM** (`CUDA_HOME=/usr/local/cuda`, this `nvcc` first in `PATH`, `LIBRARY_PATH` set). With the `nvcc` 13.5 of the pip packages the build fails (`cannot find -lcudart`; then "CUDA compiler and CUDA toolkit headers are incompatible"). The install needs a Rust toolchain.
- `--inkling2-loop-share-cache` is not used: the official checkpoint has `is_varloop: false`, and both engines refuse the loop options for it.
- **The SGLang DSpark recipe admits 4 requests.** At 8 and 16 streams the other requests wait, so its aggregate rate does not grow after 4 streams and its TTFT contains the wait.

## KV pool and memory

| Engine | Weights and runtime | KV pool as the engine reports it |
|---|---|---|
| `vllm-plain` | 17.8 GiB + 1.78 GiB peak activation | 466,265 tokens; 66.48 GiB of KV memory. The token value is a bound of its planner: 16 streams x 83K tokens ran together. Correction 2026-12-09 (independent review): this planner value is not the pool. The vLLM log of the 16 x 83,387-token cell shows "Running: 16 reqs, Waiting: 0 reqs, GPU KV cache usage: 88.0%", that is about 1.33M tokens at 88 % of the cache, so the pool at memory fraction 0.93 is about 1.5M tokens [C from M]. A larger fraction gives more (not measured) |
| `vllm-dspark` | 18.78 GiB + 1.87 GiB | 403,063 tokens; 65.02 GiB. With 16 streams x 83K tokens the pool is too small: requests wait and the rate falls to 62 tokens/s. Note 2026-12-09: the token value is a planner value as in the row above; the real pool of this variant was not derived |
| `sglang-balanced` | 17.87 GB | 1,251,072 full-length tokens (38.2 GB) and 125,056 window tokens (19.1 GB); 11.4 GB left free |
| `sglang-dspark` | 17.87 + 1.27 GB (draft model) | 1,047,296 full-length tokens and 104,704 window tokens (48.0 GB), plus 4.8 GB for the draft model; 20.1 GB left free |

## Decode and time to first token

"Round ms" is the median time between two SSE chunks of one stream. With the draft model a chunk holds several tokens. "Warm" is the second pass with the same prompts (prefix cache hit); the decode columns are from the warm pass. Cold TTFT of `vllm-plain` contains JIT compilation of kernels at the first use of each shape, so its cold values for short prompts are too high.

### Workload `chat` (about 651 prompt tokens per stream)

| Engine, variant | Streams | Round ms (p50 time between chunks) | Per-stream decode tokens/s (p50) | Aggregate decode tokens/s, without TTFT | Aggregate tokens/s, with TTFT | TTFT p50 / p95 ms, warm | TTFT p50 / p95 ms, cold |
|---|---|---|---|---|---|---|---|
| vllm-plain | 1 | 6.83 | 147.7 | 147.7 | 129.5 | 250 / 250 | 7798 / 7798 |
| vllm-plain | 4 | 10.13 | 100.3 | 400.0 | 147.5 | 4400 / 4400 | 6565 / 6565 |
| vllm-plain | 8 | 13.00 | 78.8 | 628.8 | 231.4 | 5616 / 5616 | 4545 / 4546 |
| vllm-plain | 16 | 17.21 | 60.0 | 957.0 | 658.1 | 1971 / 1972 | 3017 / 3029 |
| vllm-dspark | 1 | 12.47 | 235.4 | 235.4 | 228.1 | 39 / 39 | 85 / 85 |
| vllm-dspark | 4 | 19.88 | 202.5 | 632.1 | 593.5 | 112 / 112 | 2886 / 2887 |
| vllm-dspark | 8 | 23.15 | 127.8 | 932.8 | 460.3 | 2262 / 2282 | 3094 / 3095 |
| vllm-dspark | 16 | 27.97 | 110.9 | 1548.3 | 1504.3 | 110 / 111 | 5321 / 5343 |
| sglang-balanced | 1 | 7.33 | 137.6 | 137.6 | 135.4 | 37 / 37 | 75 / 75 |
| sglang-balanced | 4 | 10.61 | 96.0 | 384.1 | 373.4 | 87 / 87 | 257 / 257 |
| sglang-balanced | 8 | 13.54 | 74.7 | 597.5 | 584.9 | 87 / 87 | 319 / 320 |
| sglang-balanced | 16 | 17.53 | 58.7 | 938.3 | 910.9 | 148 / 148 | 561 / 562 |
| sglang-dspark | 1 | 13.24 | 212.4 | 212.4 | 205.8 | 43 / 43 | 73 / 73 |
| sglang-dspark | 4 | 19.53 | 153.1 | 587.6 | 561.4 | 88 / 88 | 227 / 227 |
| sglang-dspark | 8 | 19.46 | 150.4 | 584.5 | 573.5 | 81 / 1876 | 175 / 2228 |
| sglang-dspark | 16 | 19.59 | 152.7 | 615.3 | 611.5 | 2284 / 5778 | 2377 / 5973 |

### Workload `code` (about 6,764 prompt tokens per stream)

| Engine, variant | Streams | Round ms (p50 time between chunks) | Per-stream decode tokens/s (p50) | Aggregate decode tokens/s, without TTFT | Aggregate tokens/s, with TTFT | TTFT p50 / p95 ms, warm | TTFT p50 / p95 ms, cold |
|---|---|---|---|---|---|---|---|
| vllm-plain | 1 | 7.00 | 144.6 | 144.6 | 70.2 | 1877 / 1877 | 3510 / 3510 |
| vllm-plain | 4 | 10.52 | 96.7 | 385.4 | 224.3 | 1928 / 1928 | 6995 / 7014 |
| vllm-plain | 8 | 13.80 | 74.2 | 591.5 | 285.3 | 3740 / 3740 | 6459 / 6482 |
| vllm-plain | 16 | 18.54 | 55.9 | 891.1 | 481.1 | 3946 / 3948 | 2800 / 5750 |
| vllm-dspark | 1 | 12.43 | 284.7 | 284.7 | 271.3 | 48 / 48 | 313 / 313 |
| vllm-dspark | 4 | 20.01 | 171.6 | 667.0 | 646.5 | 72 / 72 | 3402 / 3420 |
| vllm-dspark | 8 | 24.20 | 151.4 | 958.4 | 473.0 | 2219 / 2220 | 4358 / 4410 |
| vllm-dspark | 16 | 30.02 | 116.7 | 1598.5 | 868.9 | 2183 / 2208 | 5076 / 9147 |
| sglang-balanced | 1 | 7.34 | 137.2 | 137.2 | 133.9 | 53 / 53 | 352 / 352 |
| sglang-balanced | 4 | 10.84 | 93.9 | 375.5 | 364.8 | 90 / 91 | 1148 / 1149 |
| sglang-balanced | 8 | 14.31 | 71.9 | 574.9 | 557.6 | 124 / 125 | 2125 / 2125 |
| sglang-balanced | 16 | 19.10 | 54.0 | 864.5 | 839.4 | 160 / 161 | 4114 / 4115 |
| sglang-dspark | 1 | 13.05 | 278.9 | 278.9 | 263.1 | 59 / 59 | 352 / 352 |
| sglang-dspark | 4 | 19.88 | 168.4 | 673.5 | 637.8 | 91 / 91 | 1150 / 1150 |
| sglang-dspark | 8 | 19.82 | 197.1 | 643.2 | 627.0 | 94 / 2011 | 1176 / 3936 |
| sglang-dspark | 16 | 20.07 | 178.2 | 666.3 | 659.3 | 1948 / 5019 | 3763 / 8877 |

### Workload `agent16k` (about 19,291 prompt tokens per stream)

| Engine, variant | Streams | Round ms (p50 time between chunks) | Per-stream decode tokens/s (p50) | Aggregate decode tokens/s, without TTFT | Aggregate tokens/s, with TTFT | TTFT p50 / p95 ms, warm | TTFT p50 / p95 ms, cold |
|---|---|---|---|---|---|---|---|
| vllm-plain | 1 | 7.15 | 141.0 | 141.0 | 136.6 | 65 / 65 | 3650 / 3650 |
| vllm-plain | 4 | 11.32 | 89.6 | 357.3 | 144.6 | 4234 / 4234 | 2664 / 5742 |
| vllm-plain | 8 | 15.80 | 64.4 | 513.8 | 295.1 | 2981 / 2983 | 4493 / 9321 |
| vllm-plain | 16 | 21.65 | 46.9 | 748.1 | 407.3 | 4617 / 4619 | 7844 / 13903 |
| vllm-dspark | 1 | 12.64 | 237.9 | 237.9 | 225.4 | 64 / 64 | 914 / 914 |
| vllm-dspark | 4 | 19.89 | 158.5 | 609.2 | 578.8 | 94 / 95 | 2318 / 5842 |
| vllm-dspark | 8 | 25.62 | 132.8 | 990.7 | 942.1 | 134 / 135 | 4188 / 9370 |
| vllm-dspark | 16 | 33.71 | 98.5 | 1418.0 | 791.7 | 2301 / 2329 | 7533 / 16503 |
| sglang-balanced | 1 | 7.61 | 132.4 | 132.4 | 129.1 | 57 / 57 | 1002 / 1002 |
| sglang-balanced | 4 | 11.82 | 85.8 | 341.8 | 332.7 | 104 / 105 | 3887 / 3888 |
| sglang-balanced | 8 | 15.81 | 63.6 | 509.0 | 490.7 | 164 / 165 | 7714 / 7714 |
| sglang-balanced | 16 | 22.77 | 44.7 | 712.5 | 692.6 | 203 / 204 | 15341 / 15342 |
| sglang-dspark | 1 | 13.35 | 244.4 | 244.4 | 233.4 | 54 / 54 | 1004 / 1004 |
| sglang-dspark | 4 | 19.71 | 147.2 | 579.3 | 551.1 | 97 / 98 | 3900 / 3900 |
| sglang-dspark | 8 | 20.15 | 167.9 | 599.2 | 582.7 | 110 / 1876 | 3865 / 9401 |
| sglang-dspark | 16 | 19.94 | 154.3 | 575.8 | 573.0 | 2102 / 5834 | 9395 / 20723 |

### Workload `agent64k` (about 83,387 prompt tokens per stream)

| Engine, variant | Streams | Round ms (p50 time between chunks) | Per-stream decode tokens/s (p50) | Aggregate decode tokens/s, without TTFT | Aggregate tokens/s, with TTFT | TTFT p50 / p95 ms, warm | TTFT p50 / p95 ms, cold |
|---|---|---|---|---|---|---|---|
| vllm-plain | 1 | 8.52 | 118.3 | 118.3 | 110.1 | 169 / 169 | 7741 / 7741 |
| vllm-plain | 4 | 16.75 | 60.4 | 240.6 | 157.6 | 2272 / 2273 | 10712 / 22004 |
| vllm-plain | 8 | 26.36 | 38.3 | 304.2 | 186.6 | 4287 / 4313 | 20995 / 42528 |
| vllm-plain | 16 | 44.10 | 22.9 | 366.1 | 265.6 | 4293 / 4298 | 42950 / 87661 |
| vllm-dspark | 1 | 14.33 | 231.4 | 231.4 | 202.3 | 163 / 163 | 5124 / 5124 |
| vllm-dspark | 4 | 25.94 | 116.2 | 444.5 | 416.0 | 251 / 252 | 10290 / 22227 |
| vllm-dspark | 8 | 37.49 | 83.4 | 615.5 | 586.2 | 368 / 403 | 20830 / 43025 |
| vllm-dspark | 16 | 434.45 | 5.8 | 61.6 | 61.1 | 16861 / 64471 | 42081 / 86193 |
| sglang-balanced | 1 | 9.01 | 111.9 | 111.9 | 108.6 | 78 / 78 | 5449 / 5449 |
| sglang-balanced | 4 | 17.14 | 59.0 | 236.0 | 227.3 | 183 / 184 | 21431 / 21432 |
| sglang-balanced | 8 | 26.73 | 37.8 | 301.1 | 292.9 | 238 / 241 | 43323 / 43325 |
| sglang-balanced | 16 | 44.66 | 15.3 | 113.2 | 113.1 | 11308 / 33247 | 76158 / 98978 |
| sglang-dspark | 1 | 14.88 | 181.9 | 181.9 | 173.4 | 74 / 74 | 5457 / 5457 |
| sglang-dspark | 4 | 25.74 | 111.2 | 392.6 | 382.0 | 151 / 153 | 21475 / 21476 |
| sglang-dspark | 8 | 25.89 | 120.5 | 427.2 | 410.9 | 210 / 2865 | 21766 / 45939 |
| sglang-dspark | 16 | 26.04 | 33.1 | 95.3 | 76.4 | 29919 / 51561 | 46331 / 95065 |

### Cold prefill of the long prompt (`agent64k`)

| Engine, variant | Streams | Prompt tokens per stream | Time to the last first token (p95 TTFT) s | Aggregate prefill tokens/s = streams x prompt tokens / p95 TTFT |
|---|---|---|---|---|
| vllm-plain | 1 | 83,387 | 7.7 | 10,772 |
| vllm-plain | 4 | 81,967 | 22.0 | 14,900 |
| vllm-plain | 8 | 83,387 | 42.5 | 15,686 |
| vllm-plain | 16 | 83,387 | 87.7 | 15,220 |
| vllm-dspark | 1 | 83,388 | 5.1 | 16,274 |
| vllm-dspark | 4 | 81,968 | 22.2 | 14,751 |
| vllm-dspark | 8 | 83,388 | 43.0 | 15,505 |
| vllm-dspark | 16 | 83,388 | 86.2 | 15,479 |
| sglang-balanced | 1 | 83,380 | 5.4 | 15,302 |
| sglang-balanced | 4 | 81,957 | 21.4 | 15,296 |
| sglang-balanced | 8 | 83,380 | 43.3 | 15,396 |
| sglang-balanced | 16 | 83,380 | 99.0 | 13,479 |
| sglang-dspark | 1 | 83,381 | 5.5 | 15,280 |
| sglang-dspark | 4 | 81,958 | 21.5 | 15,265 |
| sglang-dspark | 8 | 83,381 | 45.9 | 14,520 |
| sglang-dspark | 16 | 83,381 | 95.1 | 14,034 |

## What the tables show

1. Plain decode: the two engines have nearly the same round time (1 / 4 / 8 / 16 streams at 0.65K context: 6.8 / 10.1 / 13.0 / 17.2 ms and 7.3 / 10.6 / 13.5 / 17.5 ms).
2. Best aggregate decode rate at 8 and 16 streams: `vllm-dspark`, 933..991 tokens/s at 8 streams and 1,418..1,598 at 16 streams for contexts up to 19K.
3. At 83K context and 16 streams no generic configuration holds its rate: `vllm-plain` gives 366 tokens/s, `vllm-dspark` and both SGLang variants fall to 62..113 tokens/s because requests wait for pool memory (16 x 83K = 1.33M tokens).
4. Cold prefill of an 83K prompt: 15.3K tokens/s for one stream and 13.5K..15.7K in aggregate, in both engines. Correction 2026-12-09 (independent review): the best rival prefill of one 83K prompt is 16,274 tokens/s (`vllm-dspark`, 1 stream, 83,388 tokens in 5.124 s; the table above), not 15.3K. 15.3K is `sglang-balanced`; `vllm-plain` gives 10.8K, because its cold value holds kernel compilation.

## Not measured

- Run-to-run noise (one run per cell).
- Image input.
- SGLang with the draft model and more than 4 running requests (not a published recipe for this card). Note 2026-12-09: the 8- and 16-stream values of `sglang-dspark` are limits of its admission cap, not of the engine; docs/PROTOCOL.md requires a run with the cap removed (`SGL_DSPARK_MAX_RUNNING=16`) before a claim at 8 and 16 streams.
- The largest KV pool of each engine (cell K of docs/PROTOCOL.md): the pools above are those of the measured configurations (vLLM at memory fraction 0.93 and a 131,072-token length limit, SGLang at its default memory fraction with 11.4 GB left free).
- Output equality between the engines, and between speculative and plain decode.

## Own engine behind its HTTP server, first protocol cells (2026-12-10)

All values [M], in situ, clean: one run per cell, `baselines/bench_http.py` (tool version 2: cold + warm pass, neutral header, `ignore_eos`, 256 tokens, temperature 0) on the server host, the server alone on the card inside one exclusive hold of the card lock (`tools/protocol/run_own_cells.sh`), card mark `exclusive` in every cell, 0 errors. One-run values are survey values (docs/PROTOCOL.md section 3): no claim.

Engine: `mx_server --real-engine`, tree of 2026-12-10 03:40 UTC, PLAIN decode (no draft model), expert weight definition `hf`, fast kernels and launch graphs at their defaults, BF16 KV. Server: 16 slots x 92,160 positions, prefill chunk 2,048 rows, 8 chunks between two decode rounds (`--chunks-per-step 8`), `--first-burst 4`, memory limit 93 GiB. (`chat` with 16 streams ran in the hold before, with 86,016 positions and without the first burst.) The engine has no prefix cache: in the warm pass the full prefill runs again, so its warm values equal its cold values.

Memory of the server [M]: weights 17.59 GiB, work buffers 18.83 GiB (of it the attention key scratch 2,048 rows x 24 heads x 92,160 keys x 4 B = 16.88 GiB), slabs 2.53 GiB, KV pool 45.00 GiB = 1,474,560 tokens (1,440 pages of 1,024 tokens, mapped), total 83.96 GiB.

Rival columns: `vllm-plain` and `vllm-dspark` from the tables above (one run of 2026-12-09, tool version 1; not the same batch). `d_warm` = warm aggregate decode tokens/s without TTFT (protocol cell D, version 1 metric); `d_all_cold` = cold all-streams window (protocol section 4); the rival files have no chunk times, so the steady rate of the rival (streams / round time) stands in its place.

| Cell | Own `d_all_cold` (window s) | Own `d_warm` | Own aggregate with TTFT, cold | Own round ms (chunk gap p50) | Own TTFT p50 / p95 s, cold | Own prefill tokens/s (all streams / last first token) | `vllm-plain`: `d_warm`, round ms, streams / round | `vllm-dspark`: `d_warm` | Result |
|---|---|---|---|---|---|---|---|---|---|
| chat (0.65K) x 8 | 328.7 (6.0) | 296.7 | 289.2 | 24.77 | 0.56 / 0.92 | 5,833 | 628.8, 13.00, 615 | 932.8 | lost |
| chat (0.65K) x 16 | 550.3 (7.3) | 502.2 | 456.9 | 29.63 | 1.55 / 1.57 | 6,904 | 957.0, 17.21, 930 | 1,548.3 | lost |
| agent16k (19K) x 8 | 254.5 (7.3) | 79.1 | 71.9 | 31.18 | 10.45 / 20.60 | 7,448 | 513.8, 15.80, 506 | 990.7 | lost |
| agent16k (19K) x 16 | 445.0 (7.6) | 85.6 | 81.7 | 36.47 | 20.53 / 41.09 | 7,432 | 748.1, 21.65, 739 | 1,418.0 | lost |
| agent64k (83K) x 8 | 139.3 (11.7) | 13.9 | 12.5 | 57.01 | 75.46 / 150.08 | 4,446 | 304.2, 26.36, 303 | 615.5 | lost |
| agent64k (83K) x 16 | 236.3 (10.1) | 13.5 | 12.7 | 69.41 | 149.74 / 305.65 | 4,407 | 366.1, 44.10, 363 | 61.6 | lost |

What the table shows:

1. The server holds 16 streams x 83K tokens (prompts of 79,987 to 91,434 tokens, 1.334M in total) and decodes all 16 together; admission never waited (`admit_waits` 0). `vllm-plain` also holds them; only the rival variants with the draft model fall by admission in this cell.
2. Plain decode round: 1.57x to 2.16x slower than `vllm-plain` in every cell (29.6 against 17.2 ms at 0.65K x 16; 69.4 against 44.1 ms at 83K x 16).
3. Prefill: 7.4K tokens/s at 19K and 4.4K tokens/s at 83K, against 22.0K and 15.4K (`vllm-plain`, cold, 16 streams): 3.0x and 3.5x slower.
4. `d_warm`: without a prefix cache the warm window holds the prefill of the other streams: 85.6 against 748..1,418 at 19K x 16, 13.5 against 366 at 83K x 16. With a cache hit the own warm value would be near the own `d_all_cold` value [E], still below `vllm-plain`.
5. The same request gives the same text in the cold and in the warm pass in every cell (first 200 characters of each stream: 16 of 16, 8 of 8).

Not measured here: the rivals in the same batch (the rival environment of `baselines/` is not on the present VM), repeats, 1 and 4 streams, the speculative round.

### Own engine, cell K (KV pool hold test, 2026-12-10)

`tools/protocol/kv_hold_test.py --streams 16 --start-tokens 178300 --growth 1.25 --refine 0 --gen-tokens 1024` (one step at the stream limit; the word list of the tool gives 0.739 tokens per unit of its size setting) against `mx_server --real-engine` with 16 slots x 133,120 positions, prefill chunk 512, 16 chunks between rounds, weights `hf`, memory limit 93.5 GiB, alone on the card in one exclusive hold [M, one run]:

- Memory of the server: weights 17.59 GiB, work buffers 7.54 GiB, slabs 2.53 GiB, KV pool 65.00 GiB = 2,129,920 tokens (2,080 mapped pages), total 92.67 GiB (nvidia-smi 95,691 of 97,887 MiB).
- Step 1 PASS: 2,107,939 prompt tokens held for 16 streams (131.7K per stream, from the usage of the server); 2,110,116 tokens at the start of the window; window 65.5 s with 750 or more chunks per stream; chunk gap p50 in the window 87.1 ms (the round of 16 rows at 132K context, 184 tokens/s); `reprefill_excluded` true; `counters_checked` false (the server has no `/metrics`; it has no preemption or offload path). Step 2 (164.6K per stream) is above the stream limit: HTTP 400.
- Prefill in this run: 2.108M tokens in 845 s = 2,495 tokens/s (chunk 512, positions 0 to 132K).
- Rival: the vLLM pool at memory fraction 0.93 is about 1.5M tokens [C from M, section "KV pool and memory"]; its largest pool with this tool is not measured. No claim.
- The pool grows when the chunk falls: the attention key scratch of the engine is chunk x 24 heads x positions x 4 B (16.9 GiB at chunk 2,048 x 92,160 positions, 6.1 GiB at 512 x 133,120). Largest pool for 16 equal streams: about 1.67M tokens at chunk 2,048 [C], 2.13M at chunk 512 [M], about 2.36M with no scratch [C].

### Own engine, cell P (cold prefill) and the chunk size (2026-12-10)

Same server and rules as the table above (plain, weights `hf`, chunk 2,048, card exclusive, one run, 0 errors) [M, in situ, clean]. `p_cold` = prompt tokens of all streams / time to the last first token, cold pass.

| Cell | Own `p_cold` tokens/s | Own TTFT p50 s, cold | Own round ms | Best rival `p_cold` (tables above) | Result |
|---|---|---|---|---|---|
| agent16k (19K) x 1 | 7,259 | 2.66 | 24.18 | 21,000..23,000 | lost |
| agent16k (19K) x 16 | 7,432 | 20.53 | 36.47 | 21,991 (`vllm-plain`) | lost |
| agent64k (83K) x 1 | 4,522 | 18.43 | 46.95 | 16,274 (`vllm-dspark`) | lost |
| agent64k (83K) x 16 | 4,407 | 149.74 | 69.41 | 15,479 (`vllm-dspark`) | lost |

Chunk size, agent16k x 16 (one run each, 16 slots x 22,528 positions for chunk 4,096): chunk 4,096 gives `p_cold` 8,354 tokens/s and `d_warm` 94.9 against 7,432 and 85.6 at chunk 2,048 (+12 %); the round is the same (36.58 and 36.47 ms). Chunk 4,096 needs 2x the attention key scratch, so it does not fit with 16 x 92,160 positions; chunk 512 (cell K) gives 2,495 tokens/s over positions 0 to 132K. The text of the chunk 4,096 run was not compared with the reference path.

## Rival cell K: vLLM plain at its largest pool, hold test (2026-12-10)

All values [M]: vLLM 0.35.0rc1.dev663 (system Python of the VM, torch 2.14.0+cu132, triton 3.8.0, flashinfer 0.7.6.post1), alone on the card in one exclusive hold of the card lock, one search. Start: `baselines/serve_vllm.sh plain` with `VLLM_VENV=/usr/local HF_HOME=/content/hf`, a new empty `TRITON_CACHE_DIR` and `VLLM_EXTRA_FLAGS="--gpu-memory-utilization 0.99 --max-model-len 262144"`. Effective command: `vllm serve thinkingmachines/Inkling-2-Mini --tensor-parallel-size 1 --reasoning-parser inkling --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization 0.93 --limit-mm-per-prompt {"image":0,"video":0} --host 127.0.0.1 --port 8017 --revision fcd43a42 --gpu-memory-utilization 0.99 --max-model-len 262144` (the later flag wins). 0.99 is the largest fraction below 1.00; it started in 2 of 2 starts (healthy after 100 to 105 s).

Server log at 0.99: "Available KV cache memory: 74.5 GiB", 36,384 KV cache blocks (71.06 GiB), weights + non-torch 17.73 GiB, peak activation 1.78 GiB, "GPU KV cache size: 821,024 tokens" (a planner value for the worst case of its layout, not the pool in tokens), nvidia-smi 91,889 of 97,887 MiB.

Tool: `tools/protocol/kv_hold_test.py --streams 16 --chars-per-token 5.41 --start-tokens 104000 --growth 1.035 --refine 1 --gen-tokens 1024 --metrics-url URL/metrics --counter-regex '^(?!.*_(bucket|count|created)$).*(preempt|retract|evict|swap|offload)'`. The counter rule leaves out the `_bucket`, `_count` and `_created` series of the histogram `vllm:request_num_preemptions`: they grow with every finished request, also with 0 preemptions, and the default rule of the tool then fails every step against this vLLM version. The `_sum` series and `vllm:num_preemptions_total` stay in the check.

| Prompt tokens per stream | New tokens per stream | Result | Prompt tokens of the 16 streams (usage) | Window s | Chunk gap p50 in the window ms |
|---|---|---|---|---|---|
| 88,000 (an earlier hold, default counter rule) | 1,024 | rules 1 to 3 pass, preemptions 0 | 1,407,190 | 37.1 | 43.4 |
| 104,000 | 1,024 | PASS | 1,663,021 | 40.2 | 48.7 |
| 107,640 | 1,024 | PASS | 1,721,314 | 41.5 | 50.9 |
| 111,408 | 1,024, then 5,067 | FAIL 2 of 2: no common window, the 16th request waits while 15 decode | 1,781,522 sent | - | - |
| 109,524 | 5,067 | PASS | 1,751,428 | 247.3 | 51.1 |

- Cell K of `vllm-plain` at its largest pool: 1,751,428 prompt tokens held for 16 streams; first failing size 1,781,522. Own engine with the same tool (section "Own engine, cell K"): 2,107,939. Own / rival = 1.204x. One search per engine: survey values, no claim by docs/PROTOCOL.md (missing: the other rivals, repeats, the 16 x 83K warm cell at 0.99).
- vLLM does not preempt above its limit (both preemption counters stay 0): the 16th request waits. While it waited, the usage gauge `vllm:kv_cache_usage_perc` showed 0.76 to 0.79. The gauge has its maximum while the streams prefill (0.996 at 16 x 109.5K) and falls by 0.15 to 0.20 when the last prefill ends (0.795 at 16 x 109.5K), so the limit of the hold test is the prefill peak of its KV layout. The steady gauge gives about 2.2M tokens per 100 % [C]; vLLM did not reach that value with 16 equal streams (the two failing steps had 15 streams in decode and the 16th still was not admitted).
- This corrects the value "about 1.5M tokens at memory fraction 0.93 [C from M]" of the section "KV pool and memory" only for the fraction: the hold value at 0.99 is 1.75M; 0.93 was not measured with the hold test.
- Not measured: `vllm-dspark` at 0.99 (see below if a later section gives it), SGLang (not installed on this VM), fraction 1.00, other stream counts, unequal streams.

## Rival cells with tool version 2: vLLM plain and vLLM with the draft model (2026-12-10)

All values [M], in situ, clean: one run per cell, `baselines/bench_http.py` tool version 2 with the call of `tools/protocol/run_own_cells.sh` (`--max-tokens 256 --ignore-eos --warm --neutral-header --server-pids PID --run-tag a1 --rep-offset 0`), the server alone on the card in one exclusive hold of the card lock per variant, card mark `exclusive` in all 12 cells, 0 errors. vLLM 0.35.0rc1.dev663 in the system Python of the VM, started with `baselines/serve_vllm.sh plain` and `serve_vllm.sh dspark` at their defaults (the commands of the table "Engines and commands"; environment `VLLM_VENV=/usr/local HF_HOME=/content/hf`, a new empty `TRITON_CACHE_DIR`). Before the cells of each variant one pass of other requests ran (chat x 8, chat x 16, agent16k x 16 with another run tag), so the kernel compilation of vLLM at the first use is not in the cold values. These files give the first rival values of the primary metric `d_all_cold` (the files of 2026-12-09 have no chunk times). One-run values are survey values: no claim.

Rows `own-plain`: the cells of the section "Own engine behind its HTTP server" (plain decode, no prefix cache, tree of 03:40 UTC, measured about 2.5 hours before the rival cells). Their run tag was `a1j2`, so their header line has 2 more characters (2 tokens per request) than the rival prompts; the rest of the prompt is equal. Columns: `d_all_cold` = cold all-streams window with its length; `d_all_warm` = the same window in the warm pass; `d_warm` = warm aggregate decode tokens/s without TTFT; round = median time between two chunks of a stream (with the draft model a chunk holds several tokens); `p_cold` = prompt tokens of all streams / time to the last first token, cold.

| Cell | Engine | d_all_cold (window s) | d_all_warm | d_warm | Aggregate with TTFT cold / warm | Round ms cold / warm | p_cold tokens/s | TTFT p50 / p95 s cold | TTFT p50 / p95 s warm | Prompt tokens, all streams | Errors | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat x 8 | own-plain | 328.7 (6.0) | 328.6 | 296.7 | 289.2 / 289.0 | 24.77 / 24.69 | 5,833 | 0.56 / 0.92 | 0.54 / 0.91 | 5,341 | 0 / 0 | exclusive |
| chat x 8 | vllm-plain | 627.5 (3.2) | 640.1 | 640.6 | 339.5 / 395.2 | 13.04 / 12.73 | 1,907 | 2.79 / 2.79 | 2.01 / 2.01 | 5,325 | 0 / 0 | exclusive |
| chat x 8 | vllm-dspark | 1099.2 (1.4) | 1101.4 | 872.7 | 272.6 / 835.0 | 23.38 / 23.35 | 1,002 | 5.31 / 5.31 | 0.13 / 0.13 | 5,325 | 0 / 0 | exclusive |
| chat x 16 | own-plain | 550.3 (7.3) | 549.4 | 502.2 | 456.9 / 456.2 | 29.63 / 29.66 | 6,904 | 1.55 / 1.57 | 1.55 / 1.57 | 10,872 | 0 / 0 | exclusive |
| chat x 16 | vllm-plain | 981.7 (4.1) | 976.5 | 976.2 | 811.3 / 645.4 | 16.66 / 16.94 | 11,873 | 0.90 / 0.91 | 2.18 / 2.18 | 10,840 | 0 / 0 | exclusive |
| chat x 16 | vllm-dspark | 1871.0 (1.4) | 1996.3 | 1600.7 | 512.2 / 844.8 | 28.14 / 28.41 | 2,082 | 5.18 / 5.21 | 2.32 / 2.32 | 10,840 | 0 / 0 | exclusive |
| agent16k x 8 | own-plain | 254.5 (7.3) | 254.9 | 79.1 | 71.9 / 71.9 | 31.18 / 31.30 | 7,448 | 10.45 / 20.60 | 10.41 / 20.59 | 153,433 | 0 / 0 | exclusive |
| agent16k x 8 | vllm-plain | 518.9 (3.7) | 521.4 | 520.8 | 156.7 / 341.0 | 15.41 / 15.55 | 16,631 | 4.51 / 9.22 | 2.10 / 2.10 | 153,417 | 0 / 0 | exclusive |
| agent16k x 8 | vllm-dspark | 1040.5 (1.1) | 1056.7 | 942.9 | 178.4 / 907.1 | 25.12 / 25.14 | 16,195 | 4.18 / 9.47 | 0.14 / 0.16 | 153,417 | 0 / 0 | exclusive |
| agent16k x 16 | own-plain | 445.0 (7.6) | 445.0 | 85.6 | 81.7 / 81.7 | 36.47 / 36.48 | 7,432 | 20.53 / 41.09 | 20.57 / 41.09 | 305,390 | 0 / 0 | exclusive |
| agent16k x 16 | vllm-plain | 721.6 (4.8) | 738.9 | 738.0 | 192.7 / 391.4 | 22.14 / 21.93 | 19,261 | 8.19 / 15.87 | 4.95 / 4.97 | 305,586 | 0 / 0 | exclusive |
| agent16k x 16 | vllm-dspark | 1482.7 (1.1) | 1586.0 | 1406.0 | 214.7 / 624.7 | 33.46 / 33.37 | 18,379 | 7.54 / 16.63 | 3.70 / 3.73 | 305,586 | 0 / 0 | exclusive |
| agent64k x 8 | own-plain | 139.3 (11.7) | 141.9 | 13.9 | 12.5 / 12.5 | 57.01 / 57.14 | 4,446 | 75.46 / 150.08 | 75.20 / 150.09 | 667,198 | 0 / 0 | exclusive |
| agent64k x 8 | vllm-plain | 302.4 (4.8) | 306.2 | 306.0 | 41.6 / 191.3 | 26.50 / 26.40 | 15,436 | 21.17 / 43.22 | 4.06 / 4.06 | 667,210 | 0 / 0 | exclusive |
| agent64k x 8 | vllm-dspark | 633.2 (0.4) | 688.8 | 627.3 | 44.8 / 582.4 | 37.32 / 37.43 | 15,341 | 20.88 / 43.49 | 0.34 / 0.37 | 667,210 | 0 / 0 | exclusive |
| agent64k x 16 | own-plain | 236.3 (10.1) | 233.9 | 13.5 | 12.7 / 12.7 | 69.41 / 69.27 | 4,407 | 149.74 / 305.65 | 149.30 / 305.52 | 1,346,897 | 0 / 0 | exclusive |
| agent64k x 16 | vllm-plain | 357.6 (4.3) | 363.4 | 362.9 | 42.7 / 226.0 | 44.48 / 44.35 | 15,436 | 42.98 / 87.32 | 6.91 / 6.94 | 1,347,827 | 0 / 0 | exclusive |
| agent64k x 16 | vllm-dspark | - (-34.0) | - | 56.4 | 45.8 / 56.4 | 458.23 / 441.77 | 15,434 | 41.55 / 87.33 | 21.94 / 70.34 | 1,347,827 | 0 / 0 | exclusive |

What the table shows:

1. `d_all_cold`, own plain against `vllm-plain` (lossless comparison): the own engine has 0.46x to 0.66x of the rival value in the 6 cells.
2. `vllm-dspark` (output-changing) has the highest `d_all_cold` in 5 cells (short windows of 0.4 to 1.4 s). In agent64k x 16 it has no common window and `d_warm` 56.4: requests wait for pool memory (warm TTFT p95 70.3 s).
3. `p_cold`: vLLM 15.4K tokens/s at 83K and 16.2K to 19.3K at 19K.
4. `vllm-plain` repeats its `d_warm` values of 2026-12-09 inside 2 %; `vllm-dspark` inside 9 %.
5. The warm TTFT of `vllm-plain` is 2.0 to 6.9 s in every cell, also with a prefix cache hit, so its warm aggregate with TTFT is far below its `d_warm`.
6. Prompt tokens of all streams, own against vLLM: inside 0.07 % for agent16k and agent64k; 0.30 % for chat (2 tokens per request, above the 0.1 % rule of docs/PROTOCOL.md section 3; not explained).

## Own engine with the prefix cache on the card: warm cells (2026-12-10)

`mx_server --real-engine --prefix-cache` (tools/mx_server.cpp sets `BatchOptions::checkpoints`; the scheduler parks a finished greedy stream and a request with an equal prompt takes the slot back with `rewind`). All values [M], in situ, clean: one run per cell, `tools/protocol/run_own_cells.sh` with `SERVER_FLAGS="--first-burst 4 --prefix-cache" RUN_TAG=a1 REP=0` in one exclusive hold, card mark `exclusive`, 0 errors. Tree: copy of 2026-12-10 05:46 UTC, PLAIN decode, weights `hf`, default kernels, 16 slots x 92,160 positions, chunk 2,048, 8 chunks between rounds, `MX_FAST_STATS=1`. Memory: weights 17.59, work 21.36 (with 2.53 GiB of shadow slabs for the checkpoints), slabs 2.53, pool 45.00 GiB = 1,474,560 tokens, total 86.49 GiB. The prompts are byte-equal to the prompts of the rival cells of the section above (prompt_sha256, 16 of 16 streams).

| Cell | Engine | d_all_cold (window s) | d_all_warm | d_warm | Aggregate with TTFT cold / warm | Round ms cold / warm | p_cold tokens/s | TTFT p50 / p95 s cold | TTFT p50 / p95 s warm | Prompt tokens, all streams | Errors | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent16k x 16 | own-plain-pc | 529.2 (6.4) | 532.3 | 531.2 | 91.2 / 529.6 | 30.64 / 30.46 | 8,159 | 18.88 / 37.42 | 0.08 / 0.08 | 305,358 | 0 / 0 | exclusive |
| agent64k x 16 | own-plain-pc | 288.6 (8.1) | 291.2 | 291.2 | 13.6 / 289.9 | 55.66 / 55.48 | 4,681 | 140.11 / 287.74 | 0.16 / 0.16 | 1,346,865 | 0 / 0 | exclusive |

| Cell | Metric | own-plain-pc | vllm-plain | vllm-dspark (output-changing) |
|---|---|---|---|---|
| agent64k x 16 | `d_warm` tokens/s | 291.2 | 362.9 | 56.4 |
| agent64k x 16 | `d_all_cold` tokens/s | 288.6 | 357.6 | no common window |
| agent64k x 16 | warm TTFT p50 / p95 s | 0.16 / 0.16 | 6.91 / 6.94 | 21.94 / 70.34 |
| agent64k x 16 | warm aggregate with TTFT tokens/s | 289.9 | 226.0 | 56.4 |
| agent16k x 16 | `d_warm` tokens/s | 531.2 | 738.0 | 1,406.0 |
| agent16k x 16 | `d_all_cold` tokens/s | 529.2 | 721.6 | 1,482.7 |
| agent16k x 16 | warm TTFT p50 / p95 s | 0.08 / 0.08 | 4.95 / 4.97 | 3.70 / 3.73 |
| agent16k x 16 | warm aggregate with TTFT tokens/s | 529.6 | 391.4 | 624.7 |

- Every warm request was a full cache hit (cached_tokens = prompt_tokens, 16 of 16 streams); the cold and the warm pass give the same text head for 16 of 16 streams in both cells.
- Text check at 19K context (shared lock, 3 slots): a request of 19,273 prompt tokens gives the same 64-token text cold, as a cache hit beside 2 cold streams, after a second and a third rewind of the slot, and on a server with `MX_REF=1` without the cache.
- Both goal cells stay lost on `d_warm` and `d_all_cold` against `vllm-plain` (0.80x and 0.72x); the warm TTFT and the warm aggregate with TTFT are better than those of `vllm-plain` (1.28x and 1.35x). The gap that is left in the warm cell is the plain decode round (55.7 against 44.4 ms at 83K x 16, 30.6 against 21.9 ms at 19K x 16).
- Survey values (one run, rivals not in the same hold): no claim.


## State at the end of 2026-12-10: draft model behind the server, claim run of agent64k x 16, session cell

Tree: commit 6324e5e. Own configuration unless a line says another: `mx_server --real-engine --draft --prefix-cache --first-burst 4`, expert weights `hf`, BF16 activations, BF16 KV, attention numerics version 1, draft model with 8 rows per stream, 16 slots. All default paths are bit-identical to the reference path (card gates of that tree). Rival: vLLM 0.35.0rc1.dev663 in its default configuration for this card (`vllm serve ... --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization 0.93`), "plain" without and "draft" with `--speculative-config {"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}`.

### Claim run, cell D, agent64k x 16 (16 streams x about 83K prompt tokens) [M]

Protocol section 3: own engine and the best rival of the cell interleaved (A B B A A B, then B A A B), 5 runs per engine, every run on an exclusive and empty card, temperature 0, `max_tokens` 256 with `ignore_eos`, prompt tokens of the engines within 0.071 %. Own switch for this cell: `--chunks-per-step 16` (docs/PROTOCOL.md section 7). The draft configuration of the rival has no common window in this cell (its requests wait for pool memory; 56 tokens/s warm), so vLLM plain is its best configuration here.

| Metric, tokens/s | this engine, min..max (median), n = 5 | vLLM plain, min..max (median), n = 5 | `verdict.py` |
|---|---|---|---|
| cold all-streams decode (`d_all_cold`, primary) | 489.4..528.9 (500.7) | 357.7..362.3 (360.3) | exceeds |
| warm decode (`d_warm`) | 457.7..488.3 (481.4) | 364.0..366.2 (364.9) | exceeds |
| warm all-streams decode (`d_all_warm`) | 494.5..521.4 (503.2) | 364.9..366.1 (365.5) | exceeds |

Beside the verdicts (first 3 runs per engine): warm aggregate with TTFT 472.9..486.8 against 244.2..267.4; warm TTFT p50 0.15..0.26 s against 4.18..5.65 s; cold TTFT p50 139..141 s against 42..43 s; cold aggregate with TTFT 13.9 against 42.2..42.5. The cold prefill is LOST (about 5K against about 16K prompt tokens per second at this context).

Limits: the cold windows of this engine are 2.3 to 3.4 s long and their token counts are estimates of the tool (a chunk of a speculative round holds several tokens); the rival windows are 4.3 to 4.4 s. The rival got a compile pass in its start command; this engine needs none. The rival quantises the expert activations by default on this card and this engine does not; the survey of 2026-12-10 showed the same speed for the rival's BF16 path.

### Survey values of the same tree (one run per cell, exclusive card; no claim)

| Cell | this engine | vLLM plain | vLLM draft |
|---|---|---|---|
| agent16k x 16, cold all-streams decode | 919.4 (`--chunks-per-step 16`; window 2.9 s) | 721.6 | 1,482.7 |
| agent16k x 16, warm decode | 816.7 | 738.0 | 1,406.0 |
| agent16k x 16, warm TTFT p50, s | 0.08 | 4.95 | 3.70 |
| chat x 16, cold all-streams decode (older tree 13d853d + adapter) | 1,136.8 | 981.7 | 1,871.0 |

So at about 19K and below, the draft configuration of the rival is ahead on decode (0.62x and 0.58x at agent16k x 16). Cause [M]: the cost of a row of a verify round outside the attention (expert and dense nodes).

### Cell S, coding-agent session (docs/PROTOCOL.md section 2c), client setting [M]

Interleaved (A B B A A B, then B A A B), 5 runs per engine, each run alone on an empty card, 0 errors, first-turn prompt tokens within 0.082 %. Own: `--draft --prefix-cache --prefix-extend --default-temperature 1.0`, 16 slots x 100,352, random default seed. Rival: vLLM plain, prefix caching at its default.

| Metric | this engine, min..max | vLLM plain, min..max | range rule |
|---|---|---|---|
| warm-turn TTFT p50, s (lower is better) | 0.98..1.08 (median 1.05) | 2.66..2.78 (median 2.73) | exceeds |
| warm-turn TTFT p95, s | 2.02..3.35 (median 2.40) | 5.32..5.49 (median 5.38) | exceeds |
| warm per-stream decode p50, tokens/s | 12.6..14.3 (median 13.6) | 7.5..10.1 (median 8.9) | exceeds |
| generated tokens / session time, tokens/s | 69.3..70.0 (median 69.8) | 94.9..105.5 (median 100.2) | lost |
| session time, s | 234.1..236.5 | 155.4..172.6 | lost |
| first-turn TTFT p50, s | 18.57..18.62 | 11.99..25.58 | no provable difference |
| first-turn TTFT p95, s | 164.7..164.9 | 50.4..51.0 | lost |

vLLM draft, one run: 107.5 tokens/s, warm-turn TTFT p50 / p95 3.05 / 8.55 s. The total rate is lost by the first-turn prefill of 828K prompt tokens (114 s more than the rival). The verdict words follow the range rule of section 3 with 5 runs per engine; `verdict.py` does not read the files of this tool, so the rule was applied by a table script on the run files. The tool is new (2026-12-10) and has had one independent review with no blocking finding.

### Not measured

- The rival in the client setting of cells D (sampling); 12 streams against a rival; the pool cell K of the rival with its draft model; the session cell in the protocol setting against the rival.

## Final state of 2026-12-10 (evening): server defaults with attention version 2

Tree: commit 14a5994. Server with NO option except the size of the cell (`--streams 16 --stream-ctx N --mem-limit-gib G --expert-weights hf --default-temperature 1.0`): prefix cache on, prefix extension on, draft model on, `--chunks-per-step 16`, `--first-burst 4`, `--attn-def 2`. Attention definition of every number in this section: attention with the rounding points of the publisher's transformers code (version 2, docs/ARCHITECTURE.md section 4.1). It is not the first definition (version 1, FP32 logits and probabilities, `--attn-def 1`) and it is not the attention of vLLM (docs/ARCHITECTURE.md section 5 item 3). The quality rule and the limits of the decision for version 2 as the default are in CONTRACT.md. BF16 activations, BF16 KV.

Card gates of this tree [M]: unit tests 41 of 41; card test; decode gates and stage 3 byte compares (0 different values); speculative gate; version 2: round kernels against the reference kernel `k_attn_v2` (0 of 66 comparisons differ), plain rounds at 1, 4, 8 and 16 streams and launch graphs equal to the reference path under version 2, draft rounds equal to plain rounds under version 2, long anchor, server text with the draft model equal to the server text without it; version 1 gate with no line of version 2 code in its logs; bit lines of the expert kernels with the `__syncwarp` fix (260 lines, 0 not equal; time ratio new / old 0.993); prefix extension against the reference server (`MX_REF=1`, no cache): last-logit hash and 256-token text equal on 3 conversations; server with no option against `--no-draft --no-prefix-cache`: equal text. The 16-byte moves of the version 2 kernels got a host-only branch after the first gate run; the card check of the kernels and the draft gate ran again on the final build.

### Cells, one run each, exclusive card [M] (survey: no claim; the rival was not on this VM)

The version 1 numbers of the same cells (tree 6324e5e, section above) and the rival numbers (same card type, earlier VM) are beside them.

| Cell and metric | version 2 default, 1 run | version 1, tree 6324e5e | vLLM plain | vLLM draft |
|---|---|---|---|---|
| agent64k x 16, cold all-streams decode, tokens/s | 574.6 | 489.4..528.9 (n = 5) | 357.7..362.3 (n = 5) | - |
| agent64k x 16, warm decode (`agg-ttft`), tokens/s | 525.3 | 457.7..488.3 | 364.0..366.2 | - |
| agent64k x 16, warm all-streams decode, tokens/s | 556.3 | 494.5..521.4 | 364.9..366.1 | - |
| agent64k x 16, warm TTFT p50, s | 0.14 | 0.15..0.26 | 4.18..5.65 | - |
| agent64k x 16, cold TTFT p50, s | 90.8 | 139..141 | 42..43 | - |
| agent64k x 16, cold aggregate with TTFT, tokens/s | 21.4 | 13.9 | 42.2..42.5 | - |
| agent16k x 16, cold all-streams decode, tokens/s | 1,034.6 | 919.4 (1 run) | 721.6 | 1,482.7 |
| agent16k x 16, warm decode, tokens/s | 888.4 | 816.7 | 738.0 | 1,406.0 |
| agent16k x 16, warm TTFT p50, s | 0.08 | 0.08 | 4.95 | 3.70 |
| session (cell S): generated tokens / session time, tokens/s | 101.1 | 69.3..70.0 (n = 5) | 94.9..105.5 (n = 5) | 107.5 (1 run) |
| session: session time, s | 162.1 | 234.1..236.5 | 155.4..172.6 | - |
| session: warm-turn TTFT p50 / p95, s | 0.70 / 1.50 | 0.98..1.08 / 2.02..3.35 | 2.66..2.78 / 5.32..5.49 | 3.05 / 8.55 |
| session: first-turn TTFT p50 / p95, s | 16.2 / 109.6 | 18.6 / 164.8 | 12.0..25.6 / 50.4..51.0 | - |

Reading: the cells that were won with version 1 stay above the rival range with the final default (one run each, so they are survey values; the claim of the section above is a version 1 claim). The cold prefill is still LOST (cold TTFT p50 90.8 s against 42..43 s; cold aggregate 21.4 against 42.2..42.5). The session total rate moved from lost to inside the rival range (101.1 against 94.9..105.5: no provable difference with one run). The decode at about 19K is still behind the rival with its draft model (0.70x cold, 0.63x warm). Draft statistics of the agent64k run: 3.16 tokens per stream round, verify round 68.4 ms, draft step 8.2 ms.

Memory: the server with no option at all (16 streams x 32,768, `--mem-limit-gib` default 80) starts with a pool of 524,288 tokens and 51.0 GiB on the card; with the old default 30 it did not start when the draft model was on.

## Round of 2026-12-11: prefill nodes Q1 and N8

Tree: branch `perf/rtxpro6000bw-inkling2-mini-prefill` (main f4fe12c + nodes Q1 and N8). Server defaults as in the section above (attention version 2 = attention with the rounding points of the publisher's transformers code; BF16 activations; BF16 KV). Both nodes change no output bit and are on by default (`MX_Q1=0`, `MX_N8=0` turn them off).

Card checks of the nodes [M]: Q1: 18 of 18 kernel compares equal, 912 of 912 projection outputs equal on real data, dumps equal to `MX_REF=1`. N8: equal to the reference kernel `k_attn_v2` in 4 shapes, 144 of 144 compare runs on real data, dumps equal to `MX_REF=1`, 120 calls and 0 shape fallbacks in 3 chunks.

Times [M], one prompt, chunks of 2,048 rows, switch off / on / off on an idle card:

| Node | Isolated | In situ |
|---|---|---|
| Q1 | 496..537 -> 366..375 us per layer application (2,048 rows) | chunk at position 0: -7.68 ms; at 65,536: 315.45 -> 308.08 ms |
| N8 | 0.936 -> 0.620 ms per local application (37.3 -> 24.8 ms per chunk); 1,024 rows 0.435 -> 0.379; 256 rows 0.383 -> 0.350 | prefill of 67,584 tokens 8,444 -> 7,997 ms (the two off runs: 8,444 and 8,454); chunk at 0: 178.0 -> 171.5; at 65,536: 321.2 -> 307.5 ms |

Cells of the integrated tree, 1 run each, exclusive card (survey) [M]; the column "before" is the section above (tree 14a5994, 1 run); rival values as in the sections above (another VM of the same card type):

| Cell and metric | this round | before | vLLM plain | vLLM draft |
|---|---|---|---|---|
| agent64k x 16, cold TTFT p50, s | 83.6 | 90.8 | 42..43 | - |
| agent64k x 16, cold TTFT p95, s | 171.7 | 185.7 | - | - |
| agent64k x 16, cold aggregate with TTFT, tokens/s | 23.0 | 21.4 | 42.2..42.5 | - |
| agent64k x 16, cold all-streams decode, tokens/s | 555.7 | 574.6 | 357.7..362.3 | - |
| agent64k x 16, warm all-streams decode, tokens/s | 557.1 | 556.3 | 364.9..366.1 | - |
| agent64k x 16, warm TTFT p50, s | 0.14 | 0.14 | 4.18..5.65 | - |
| session: generated tokens / session time, tokens/s | 108.2 | 101.1 | 94.9..105.5 (n = 5) | 107.5 (1 run) |
| session: session time, s | 151.4 | 162.1 | 155.4..172.6 | - |
| session: warm-turn TTFT p50 / p95, s | 0.70 / 1.57 | 0.70 / 1.50 | 2.66..2.78 / 5.32..5.49 | 3.05 / 8.55 |
| session: first-turn TTFT p50 / p95, s | 14.8 / 101.1 | 16.2 / 109.6 | 12.0..25.6 / 50.4..51.0 | - |

Reading: the prefill is about 8 % faster in the cell (cold TTFT p50 and p95). The cold prefill cells stay LOST. The session total rate is above the range of the rival's 5 plain runs with 1 own run (survey, not a claim) and at the rival's one run with its draft model. The decode numbers did not change in kind (no decode change; 555.7 against 574.6 is the spread of single cold windows of about 3 s).

Removed in this round: node F1 (controllers, mixes, router): bit-identical but slower on the card (controllers 15.4 -> 21.9 ms per chunk).

## Batch of 2026-12-11 (evening): expert operand decode (node E2)

Tree: branch `perf/rtxpro6000bw-inkling2-mini-batch3` (main 38e9418 + node E2). Server defaults as above (attention version 2, BF16 activations, BF16 KV). E2 changes no output bit and is on by default (`MX_E2=0` turns it off).

Node check on the card [M]: 12 of 12 kernel checks equal, dumps equal to `MX_REF=1` (176 calls, 0 fallbacks). Isolated, 2,048 rows, new / old: gate/up 0.805 to 0.874, down 0.815 to 0.848. In situ (off / on / off): expert nodes 83.38 -> 74.28 ms per chunk; chunk 174.91 -> 167.53 ms (off runs 177.89 and 174.91).

Cells, 1 run each, exclusive card (survey) [M]; "before" = the round of the morning (Q1 + N8):

| Cell and metric | this batch | before | vLLM plain |
|---|---|---|---|
| agent64k x 16, cold TTFT p50 / p95, s | 81.3 / 165.9 | 83.6 / 171.7 | 42..43 / - |
| agent64k x 16, cold aggregate with TTFT, tokens/s | 23.8 | 23.0 | 42.2..42.5 |
| agent64k x 16, cold / warm all-streams decode, tokens/s | 563.2 / 557.3 | 555.7 / 557.1 | 357.7..362.3 / 364.9..366.1 |
| agent64k x 16, warm TTFT p50, s | 0.23 | 0.14 | 4.18..5.65 |
| session: generated tokens / session time, tokens/s | 109.6 | 108.2 | 94.9..105.5 (n = 5) |
| session: first-turn TTFT p50 / p95, s | 14.2 / 97.6 | 14.8 / 101.1 | 12.0..25.6 / 50.4..51.0 |
| session: warm-turn TTFT p50 / p95, s | 0.70 / 1.47 | 0.70 / 1.57 | 2.66..2.78 / 5.32..5.49 |

Other card numbers of this batch [M]: verify round at 16 streams x 19,000 with the defaults: p50 54.8 ms (58.2 without the parallel launches, 59.8 without launch graphs); profiler parts: experts 23.8, attention 14.4, attention projections 9.1, controllers 3.7. Attention definition 3 (private tree, not in this branch), kernels only: far keys 1.164 ms per 1,000 keys x 8 applications against 2.76 to 2.95 for version 2 (isolated, 16,320 far keys).
