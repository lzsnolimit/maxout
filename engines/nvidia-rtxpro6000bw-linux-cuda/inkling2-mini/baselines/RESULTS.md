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
