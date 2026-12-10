# Rival engines on the same card: survey of the unified protocol (2026-12-09)

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB, one Colab G4 VM (driver 580.82.07, CUDA 13.0, toolkit
13.0). Model: `thinkingmachines/Inkling-2-Mini` at commit `fcd43a42`. Protocol: `docs/PROTOCOL.md` (cells D, S, P,
T). Scripts: `tools/rivals/` (`README.md` there). vLLM and SGLang: `RESULTS.md` of this directory (not repeated).
Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. All cell values are [M].

## Status and scope (read first)

- **Survey values, one run per cell, no repeat.** PROTOCOL.md section 3 needs 3 or more interleaved runs per cell for
  a claim. No number here supports "exceeds" or "lost" alone.
- **Trimmed by the task owner at 23:35 UTC (budget, no top-up):** the lossless variants (llama.cpp, Unsloth,
  TokenSpeed) were removed; Unsloth best was stopped during agent64k x4; Ollama and transformers got one short chat
  run each. Rows below that are "not run" for this reason say so.
- **Shared card.** Other jobs used the card during the survey. Each bench cell held an exclusive `flock` on the card
  lock file, so no timed job of the other workers ran on the GPU while a cell measured. Their processes could still
  hold device memory (about 20 GB each, see `gpu_mem_*.log` in the archives). Server starts did not hold the lock.
  Cell durations in the "Status" column include the wait for the lock.
- **Memory limit of 40 GiB per rival server** (task rule). Each engine was set for it (table below). Cells that need a
  larger KV pool than this setting gives are **NOT_RUN (memory limit of the shared card)**. With the whole card the
  engines can hold more long streams; these cells are listed for a later exclusive window.
- **Not run in this task:** cell K (fill test, needs the whole card), cell Q.
- Client: `baselines/bench_http.py` on the VM (loopback), `/v1/chat/completions`, `stream: true`, `max_tokens 256`,
  `ignore_eos`, temperature 0, seed 1234, cold pass (unique header per stream) then warm pass (same requests).
- Raw archives (bench JSON, cells.log, server.cmd, server.log, versions.txt, GPU memory samples every 5 s) are not in
  the repository (they hold the host name of the VM).

## Engines, versions, commands, precision

| Label | Version | Weights: experts layers 0-19 / experts layers 20-23 / attention, dense, embedding, output (tensor types read from the files [M]) | KV cache | Speculative mode | Memory setting for the 40 GiB limit | Peak device memory of the server [M] |
|---|---|---|---|---|---|---|
| `llamacpp-best` | llama.cpp tag b13104, commit `60caf033`, built here with CUDA 13.0 for `120a` | ggml-org `Inkling-2-Mini-NVFP4.gguf`: NVFP4 (original) / Q8_0 (from MXFP8) / Q8_0; norms and routers F32 | F16 | DSpark drafter (Unsloth `Mainline_Support/dspark-Inkling-2-Mini-Q8_0`, Q8_0), `--spec-draft-n-max 3` | `-c 393216` total (16 slots, unified) | 36,682 MiB |
| `unsloth-best` | Unsloth llama.cpp prebuilt `b13075-mix-55ce265` (`linux-x64-cuda12-portable`, CUDA 12.8 runtime and cuBLAS from NVIDIA wheels) | Unsloth `UD-Q4_K_XL`: NVFP4 (original) / Q8_0 / Q8_0 with 32 attention tensors BF16 | F16 | DSpark root drafter `dspark-Inkling-2-Mini-Q8_0.gguf` (same sha256 as the mainline file), `--spec-draft-n-max 2` | `-c 393216` | 35,522 MiB |
| `tokenspeed-best` | TokenSpeed 0.1.1.post20261209 (nightly wheels: tokenspeed-kernel 0.1.5.post20261209, torch 2.14.0+cu130, flashinfer 0.7.6) | official checkpoint: NVFP4 / MXFP8 / BF16 | **BF16** (published best: mxfp8; it has no decode kernel on this card, see the start records) | DSPARK (bundled `mtp.safetensors`): 3 steps, 4 draft tokens | `--gpu-memory-utilization 0.41`: KV arena 6.37 GB of 1,103 pages; one 84.6K-token request used 715 pages [M], so the pool is about 130K tokens [C] | 34,866 MiB |
| `ollama-best` | Ollama v0.40.21 (Linux amd64 release; its bundled llama-server, CUDA 13 libraries), tag `inkling-2-mini:26b-a5b-iq4_NL` | IQ4_NL (requantized from NVFP4) / Q8_0 / Q8_0 | F16 | yes: the tag carries a draft model; the log says "auto-detected speculative type 'draft-dflash'", "adding speculative implementation 'draft-dspark'" (draft_num_predict 4) | `OLLAMA_NUM_PARALLEL=16`, `OLLAMA_CONTEXT_LENGTH=20480` per sequence (KV 10,240 MiB global + 7,680 MiB window) | **42,622 MiB (over the limit by about 1.6 GiB)** |
| `transformers-plain` | transformers 5.27.0, torch 2.14.1+cu130 (own venv), through `tools/rivals/openai_adapter.py` | official checkpoint as transformers loads it | - | none | `--memory-fraction 0.41` (38.94 GiB allowed) | did not start: see the start records |

Exact server commands (paths on the VM; `SNAP` = the snapshot directory of the model in the shared HF cache):

```
llamacpp-best:  llama-server -m Inkling-2-Mini-NVFP4.gguf -ngl 999 -fa on -np 16 -c 393216 -kvu --jinja --no-mmproj
                --cache-type-k f16 --cache-type-v f16 --host 127.0.0.1 --port 8101
                -md Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 3 -ngld 999
unsloth-best:   llama-server (Unsloth prebuilt) -m Inkling-2-Mini-UD-Q4_K_XL.gguf -ngl 999 -fa on -np 16 -c 393216 -kvu
                --jinja --no-mmproj --cache-type-k f16 --cache-type-v f16 --host 127.0.0.1 --port 8102
                -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 2 -ngld 999
tokenspeed-best: env TRITON_USE_SLP_VECTORIZER=1 TOKENSPEED_KERNEL_OVERRIDE_EMBEDDING_ROPE=triton_embedding_rope
                ts serve SNAP --served-model-name thinkingmachines/Inkling-2-Mini --tp 1 --ep-size 1
                --max-model-len 262120 --max-num-seqs 16 --cudagraph-capture-sizes 1 2 4 8 16 32 64
                --sampling-backend triton --kv-cache-dtype bfloat16 --speculative-algorithm DSPARK
                --host 127.0.0.1 --port 8100 --gpu-memory-utilization 0.41
ollama-best:    env OLLAMA_HOST=127.0.0.1:8104 OLLAMA_NUM_PARALLEL=16 OLLAMA_CONTEXT_LENGTH=20480
                OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_KEEP_ALIVE=-1 OLLAMA_MAX_LOADED_MODELS=1
                OLLAMA_NOPRUNE=1 ollama serve      (model loaded with one short request before the cells)
transformers-plain: python -u openai_adapter.py --model-path SNAP --model-id thinkingmachines/Inkling-2-Mini
                --host 127.0.0.1 --port 8103 --max-batch 16 --batch-window-ms 200 --memory-fraction 0.41
```

Draft acceptance from the server logs [M] (all cells of the run): llama.cpp best 20,251 of 35,526 draft tokens
accepted (0.57), median mean length 2.70 per round; Unsloth best 17,095 of 25,966 (0.66), median 2.30; Ollama
8,028 of 16,734 (0.48), median 2.87; TokenSpeed mean `Accept_num_tokens_avg` 3.32 over 153 requests.

Publisher precision statements (not measured here): ggml-org NVFP4 GGUF KL divergence 0.0029 against its BF16 GGUF;
Unsloth UD-Q4_K_XL KLD 0.0107 against UD-Q8_K_XL. The Ollama IQ4_NL experts are a second quantization of the NVFP4
experts. Cell Q (output agreement) is not measured for any engine here.

## Cells

Column notes: "aggregate decode" = all completion tokens minus one per request / (latest last chunk - earliest
first chunk); "chunk gap" = median time between two SSE chunks (llama.cpp and Ollama send the tokens of one
speculative round as separate chunks with almost no gap, so for them use "per-token ms" = per request (last chunk -
first chunk) / (tokens - 1)); "cold prefill" = sum of prompt tokens / largest cold TTFT (includes queueing, a coarse
P value). Output tokens per request were 256 in every cell of every engine (Ollama too).

### `llamacpp-best`

| Workload | Streams | Prompt tok (mean) | Warm: aggregate decode tok/s | Warm: chunk gap ms p50 | Warm: per-token ms p50 | Warm: per-stream tok/s p50 | Cold: aggregate decode tok/s | TTFT ms p50/p95 cold | TTFT ms p50/p95 warm | Cold prefill tok/s (sum prompt / last TTFT) | Output tok per request (min..max) | Errors cold/warm | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | 653 | 166.3 | 0.02 | 6.01 | 166.3 | 166.2 | 254 / 254 | 69 / 69 | 2568 | 256..256 | 0/0 | ok 4s |
| chat | 4 | 680 | 315.0 | 0.02 | 11.52 | 84.3 | 366.7 | 816 / 817 | 302 / 303 | 3329 | 256..256 | 0/0 | ok 8s |
| chat | 8 | 677 | 449.8 | 0.02 | 15.47 | 61.4 | 463.9 | 1752 / 1828 | 589 / 593 | 2961 | 256..256 | 0/0 | ok 11s |
| chat | 16 | 688 | 518.4 | 0.03 | 26.53 | 35.9 | 447.4 | 4630 / 5337 | 1201 / 1207 | 2064 | 256..256 | 0/0 | ok 23s |
| agent16k | 1 | 19293 | 175.4 | 0.02 | 5.70 | 175.4 | 149.0 | 6580 / 6580 | 107 / 107 | 2932 | 256..256 | 0/0 | ok 10s |
| agent16k | 4 | 19252 | 292.5 | 0.02 | 11.58 | 74.6 | 30.1 | 20034 / 40436 | 1025 / 1027 | 1904 | 256..256 | 0/0 | ok 49s |
| agent16k | 8 | 19188 | 55.3 | 0.03 | 135.06 | 7.2 | 20.6 | 45565 / 105421 | 5051 / 36661 | 1456 | 256..256 | 0/0 | ok 153s |
| agent16k | 16 | 19096 | 13.8 | 0.03 | 468.70 | 1.7 | 13.2 | 108097 / 310367 | 155447 / 298373 | 984 | 256..256 | 0/0 | ok 627s |
| agent64k | 1 | 83361 | 136.5 | 0.02 | 7.32 | 136.5 | 122.6 | 46088 / 46088 | 189 / 189 | 1809 | 256..256 | 0/0 | ok 106s |
| agent64k | 4 | 82696 | 8.3 | 0.03 | 464.21 | 2.2 | 3.4 | 122556 / 348602 | 9541 / 124902 | 949 | 256..256 | 0/0 | ok 486s |
| agent64k | 8 | - | - | - | - | - | - | - | - | - | - | - | NOT_RUN (memory limit of the shared card) |
| agent64k | 16 | - | - | - | - | - | - | - | - | - | - | - | NOT_RUN (memory limit of the shared card) |

### `unsloth-best`

The chat cells, agent16k x1, x4, x8 and the first part of agent16k x16 ran while an idle TokenSpeed server (left
by the killed TokenSpeed run, no requests) held 33.8 GB of the card (23:24:56 to 23:34:28 UTC); it did no GPU work
in that time [H: idle, no requests were sent to it]. agent64k x4 was stopped by the task owner (budget).

| Workload | Streams | Prompt tok (mean) | Warm: aggregate decode tok/s | Warm: chunk gap ms p50 | Warm: per-token ms p50 | Warm: per-stream tok/s p50 | Cold: aggregate decode tok/s | TTFT ms p50/p95 cold | TTFT ms p50/p95 warm | Cold prefill tok/s (sum prompt / last TTFT) | Output tok per request (min..max) | Errors cold/warm | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | 652 | 231.0 | 0.02 | 4.33 | 231.0 | 229.9 | 240 / 240 | 53 / 53 | 2713 | 256..256 | 0/0 | ok 37s |
| chat | 4 | 679 | 309.9 | 0.04 | 11.95 | 77.5 | 315.1 | 721 / 721 | 211 / 211 | 3765 | 256..256 | 0/0 | ok 44s |
| chat | 8 | 676 | 492.7 | 0.03 | 13.54 | 67.0 | 472.3 | 1540 / 1612 | 431 / 432 | 3354 | 256..256 | 0/0 | ok 65s |
| chat | 16 | 688 | 573.9 | 0.03 | 24.39 | 41.0 | 443.2 | 3476 / 3735 | 805 / 806 | 2945 | 256..256 | 0/0 | ok 136s |
| agent16k | 1 | 19292 | 220.8 | 0.02 | 4.53 | 220.8 | 168.6 | 3554 / 3554 | 90 / 90 | 5428 | 256..256 | 0/0 | ok 62s |
| agent16k | 4 | 19250 | 249.1 | 0.03 | 15.84 | 63.1 | 65.3 | 9176 / 16915 | 770 / 770 | 4552 | 256..256 | 0/0 | ok 35s |
| agent16k | 8 | 19187 | 137.4 | 0.03 | 37.71 | 19.5 | 56.6 | 18363 / 36665 | 2746 / 11264 | 4186 | 256..256 | 0/0 | ok 109s |
| agent16k | 16 | 19095 | 68.7 | 0.03 | 148.35 | 6.7 | 49.8 | 37913 / 80337 | 17407 / 55830 | 3803 | 256..256 | 0/0 | ok 192s |
| agent64k | 1 | 83360 | 161.7 | 0.02 | 6.18 | 161.7 | 133.5 | 17161 / 17161 | 169 / 169 | 4858 | 256..256 | 0/0 | ok 32s |
| agent64k | 4 | - | - | - | - | - | - | - | - | - | - | 4/4 | stopped by the task owner (budget): "server is shutting down" |
| agent64k | 8 | - | - | - | - | - | - | - | - | - | - | - | NOT_RUN (memory limit of the shared card) |
| agent64k | 16 | - | - | - | - | - | - | - | - | - | - | - | NOT_RUN (memory limit of the shared card) |

### `tokenspeed-best` (KV BF16 instead of the published mxfp8)

The run was killed by its hard limit (1800 s, set for a start probe) after agent64k x8 had finished; agent64k x16
was not run (time budget). At 83K prompts the KV pool of about 130K tokens [C] holds one request at a time, at 19K
prompts about six, so the other streams wait (high TTFT, low aggregate decode at x4 and x8 for agent64k).

| Workload | Streams | Prompt tok (mean) | Warm: aggregate decode tok/s | Warm: chunk gap ms p50 | Warm: per-token ms p50 | Warm: per-stream tok/s p50 | Cold: aggregate decode tok/s | TTFT ms p50/p95 cold | TTFT ms p50/p95 warm | Cold prefill tok/s (sum prompt / last TTFT) | Output tok per request (min..max) | Errors cold/warm | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | 652 | 118.1 | 34.08 | 8.47 | 118.1 | 120.6 | 328 / 328 | 366 / 366 | 1990 | 256..256 | 0/0 | ok 29s |
| chat | 4 | 679 | 178.5 | 64.33 | 17.76 | 47.9 | 195.5 | 918 / 918 | 1245 / 1246 | 2957 | 256..256 | 0/0 | ok 19s |
| chat | 8 | 676 | 247.2 | 82.56 | 26.06 | 37.9 | 257.8 | 1708 / 1708 | 2373 / 2373 | 3165 | 256..256 | 0/0 | ok 67s |
| chat | 16 | 688 | 417.2 | 111.47 | 29.64 | 30.4 | 385.7 | 3303 / 3303 | 4628 / 4628 | 3330 | 256..256 | 0/0 | ok 64s |
| agent16k | 1 | 19292 | 90.3 | 34.07 | 11.08 | 90.3 | 92.1 | 5753 / 5753 | 5788 / 5788 | 3353 | 256..256 | 0/0 | ok 70s |
| agent16k | 4 | 19250 | 74.1 | 62.20 | 21.39 | 46.8 | 55.9 | 11932 / 27556 | 17216 / 28485 | 2794 | 256..256 | 0/0 | ok 80s |
| agent16k | 8 | 19187 | 48.4 | 63.34 | 42.82 | 16.8 | 45.4 | 22873 / 54991 | 26828 / 55680 | 2791 | 256..256 | 0/0 | ok 160s |
| agent16k | 16 | 19109 | 41.8 | 61.01 | 59.72 | 15.8 | 40.9 | 53811 / 111641 | 50156 / 110801 | 2739 | 256..256 | 0/0 | ok 233s |
| agent64k | 1 | 83388 | 75.3 | 37.52 | 13.27 | 75.3 | 90.7 | 26742 / 26742 | 26785 / 26785 | 3118 | 256..256 | 0/0 | ok 62s |
| agent64k | 4 | 82702 | 11.2 | 37.53 | 10.96 | 86.5 | 11.2 | 55794 / 115010 | 54630 / 114523 | 2876 | 256..256 | 0/0 | ok 251s |
| agent64k | 8 | 83411 | 9.7 | 37.34 | 11.51 | 83.0 | 9.7 | 114979 / 234617 | 116413 / 235091 | 2844 | 256..256 | 0/0 | JSON complete; the run was killed after this cell (no cells.log line) |

### `ollama-best` (chat x8 and x16 only, by the owner's trim)

| Workload | Streams | Prompt tok (mean) | Warm: aggregate decode tok/s | Warm: chunk gap ms p50 | Warm: per-token ms p50 | Warm: per-stream tok/s p50 | Cold: aggregate decode tok/s | TTFT ms p50/p95 cold | TTFT ms p50/p95 warm | Cold prefill tok/s (sum prompt / last TTFT) | Output tok per request (min..max) | Errors cold/warm | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 8 | 676 | 291.4 | 0.02 | 25.81 | 38.7 | 184.6 | 3800 / 3908 | 482 / 485 | 1383 | 256..256 | 0/0 | ok 37s |
| chat | 16 | 688 | 349.8 | 0.03 | 40.61 | 24.0 | 273.1 | 2354 / 4910 | 1005 / 1012 | 2241 | 256..256 | 0/0 | ok 39s |

## Start failures and not runnable configurations

| Engine, configuration | Command difference | Error text [M] | Cause |
|---|---|---|---|
| TokenSpeed best as published (KV mxfp8, DSPARK), try 1, 22:01 UTC | `--kv-cache-dtype mxfp8 --speculative-algorithm DSPARK --gpu-memory-utilization 0.41` | `RuntimeError: Check failed: (status == cudaSuccess) is false: BatchQKApplyRotaryPosIdsCosSinCache failed with error code no kernel image is available for execution on the device` (drafter warmup, `tokenspeed_kernel/thirdparty/cuda/rope.py`) | The prebuilt CUDA kernels of `tokenspeed-kernel` have no code for this card: `cuobjdump` lists SASS `sm_90a sm_100a sm_103a` and no PTX in all 29 `thirdparty/cuda/objs/*.so` files [M]. The target model load and the flashinfer autotune passed before the error. |
| TokenSpeed best as published, try 2, 22:28 UTC | try 1 + `TOKENSPEED_KERNEL_OVERRIDE_EMBEDDING_ROPE=triton_embedding_rope` (the engine's kernel override: Triton rope) | `tokenspeed_kernel.selection.NoKernelFoundError: No kernel found for attention.rel_mha_decode_with_kvcache (k_cache=mxfp8[...], q=dense[...], v_cache=mxfp8[...]) on NVIDIA RTX PRO 6000 Blackwell Server Edition` | No decode attention kernel for an mxfp8 KV cache on this card. Try 3 (KV BF16) ran: `tokenspeed-best` above. |
| transformers plain, 23:41 UTC (one chat run by the owner's trim: chat x8) | command above | `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 49.19 GiB. GPU 0 has a total capacity of 94.97 GiB of which 89.43 GiB is free. [...] 38.94 GiB allowed` (in `caching_allocator_warmup` of `from_pretrained`) | Not runnable within the 40 GiB limit of this task: transformers 5.27.0 reserves 49.19 GiB for the weights of this checkpoint (the size of all weights in BF16 [H]: the NVFP4 and MXFP8 experts are not kept packed). The card has 95 GiB: a later exclusive window can run it. |

## Not run, for a later exclusive window or a new budget

- Lossless variants `llamacpp-lossless` (UD-Q8_K_XL mainline, no drafter), `unsloth-lossless` (UD-Q8_K_XL),
  `tokenspeed-lossless` (KV BF16, no speculation): removed by the task owner (budget). Files are on the VM.
- `llamacpp-best`, `unsloth-best`: agent64k x8 and x16 (memory limit of the shared card: `-c 393216` holds about
  4 x 84K tokens).
- `unsloth-best` agent64k x4 (stopped by the owner); `tokenspeed-best` agent64k x16 (time).
- `ollama-best`: all cells except chat x8 and x16 (owner's trim). agent64k with Ollama needs
  `OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=86016` (prepared, not run).
- `transformers-plain`: all cells (memory limit: 49.19 GiB weights).
- Cell K for every engine; cell Q for every engine.

## Script fixes made on the card (tools/rivals/)

1. `ollama/setup.sh`: the VM has no `zstd` program; the `.tar.zst` release is unpacked with the Python `zstandard`
   package of a small venv. The temporary pull server runs with `CUDA_VISIBLE_DEVICES=-1` (no GPU use).
2. `unsloth/setup.sh`: the hf CLI takes one pattern per `--include` (the Q4_K_XL file was not downloaded); the
   portable bundle carries no CUDA runtime (its BUILD_INFO.txt: "cuda runtime: not bundled; requires
   libcudart.so.12, libcublas.so.12, libcublasLt.so.12"), so the setup installs `nvidia-cuda-runtime-cu12==12.8.*`
   and `nvidia-cublas-cu12==12.8.*` into its venv and writes their directories to `cuda_libs.txt`;
   `unsloth/conf.sh` `unsloth_libpath` puts them on `LD_LIBRARY_PATH` (before: "Available devices: (none)").
3. `lib.sh` `card_probe`: the GPU probes of the setups run under a shared `flock` on `CARD_LOCK`.
4. `lib.sh` stop guard: the PID file now has the process start time (`ENGINE.start`); `stop_by_pidfile` accepts a
   process with the same start time also when its title changed (TokenSpeed renames itself `ts-serve`, so the old
   command-line check refused to stop it).
5. `run_rival.sh`: `SKIP_CELLS`/`SKIP_REASON` (cells recorded as NOT_RUN); long steps run in the background with
   `wait`, so a TERM from a hard limit runs the traps at once (before: the trap waited for the cell, the KILL came
   first and the server stayed on the card); the trap output goes to the script output, not to bench.log.
6. `openai_adapter.py` `--memory-fraction` and `transformers/serve.sh` `TF_MEM_FRACTION` (torch memory cap).

## Not verified

- One run per cell; no repeat; no interleaving with this engine or with vLLM/SGLang in the same batch.
- Fixes 4 and 5 were made after the runs: they did not run on the card. Host tests cover fix 5 (TERM during a cell)
  and the path of fix 4 without `/proc` (macOS); the `/proc` start-time path is not tested.
- Ollama exceeded the 40 GiB limit by about 1.6 GiB (its own memory plan for 16 x 20480 tokens plus the draft model).
- Precision against the official checkpoint is stated from the files and the publishers; cell Q is not measured.
- The transformers memory cause ("weights in BF16") is inferred from the 49.19 GiB request, not from a loaded model.
