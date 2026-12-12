# Baselines: vLLM and SGLang on RTX PRO 6000 Blackwell (96 GB), Inkling-2-Mini

These scripts measure the generic engines with their official recipes on the same card as the custom engine.
The client (`bench_http.py`) works the same against vLLM, SGLang and a later custom engine, so the numbers
can be compared.

Status: the scripts are written and tested on a Mac against a mock server only. **No part of this directory
has run on a GPU, on Linux, or with vLLM or SGLang.** See "Verification and known limits".

## Files

| File | Purpose |
|---|---|
| `common.sh` | Shared settings (paths under `/content`, model id, ports). Every value can be set in the environment. |
| `setup_vllm.sh` | uv venv `/content/venv-vllm`, vLLM nightly, version check (>= 0.35.0), versions to `$RUN_DIR/versions_vllm.json`, model download. |
| `setup_sglang.sh` | uv venv `/content/venv-sglang`, SGLang from `refs/pull/51926/head`, versions and source commit to `$RUN_DIR/versions_sglang.json` and `source_sglang.json`, model download. |
| `download_model.sh` | One download into the shared cache `$HF_HOME` (default `/content/hf_home`) with Xet high-performance mode and hf_transfer. Writes `$RUN_DIR/model.txt` (snapshot commit, size, time). |
| `record_versions.py` | Writes the package versions, torch CUDA version, GPU name and driver of one venv as JSON. |
| `serve_vllm.sh [plain\|dspark\|plain-fp8kv\|dspark-fp8kv]` | Starts vLLM detached and waits until it is healthy. |
| `serve_sglang.sh [balanced\|dspark]` | Starts SGLang detached and waits until it is healthy. |
| `serve_lib.sh` | Start (setsid + nohup, log file, PID file), health wait with a hard timeout, stop. |
| `stop_server.sh NAME` | Stops a server through its PID file only (SIGTERM to its process group, then SIGKILL). |
| `bench_http.py` | Streaming OpenAI client (standard library only). |
| `run_baselines.sh` | Full matrix, one hard timeout per cell, resumable. |
| `prepare_data.sh`, `data/` | `prepare_data.sh` copies the prompt sources without change from `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/tests/data/` into `data/` (not tracked; SHA-256 below). Run it one time before `bench_http.py`. |

## How to run (Colab G4, Linux, no docker)

```bash
cd engines/nvidia-rtxpro6000bw-linux-cuda/inkling2-mini/baselines
./setup_vllm.sh            # also downloads the model one time
SKIP_DOWNLOAD=1 ./setup_sglang.sh
./run_baselines.sh         # all variants, all cells; run it again to continue after a stop
```

A smaller matrix:

```bash
VARIANTS="vllm:dspark sglang:dspark" WORKLOADS="chat code" CONCURRENCY="1 8" MAX_TOKENS=128 ./run_baselines.sh
```

One server by hand:

```bash
./serve_vllm.sh dspark                     # log and command line: /content/baseline-runs/servers/vllm.log
python3 bench_http.py --targets vllm=http://127.0.0.1:8000 --workloads chat --concurrency 1,4 --out-dir /content/r1
./stop_server.sh vllm
```

A B B A A B between two live servers (for example two ports of the custom engine):

```bash
python3 bench_http.py --targets A=http://127.0.0.1:8000,B=http://127.0.0.1:8001 --ab \
  --workloads chat,code --concurrency 8 --max-tokens 128 --out-dir /content/ab1
```

For each cell, the targets run in the order A, B, B, A, A, B, so that A and B are close in time. The end of
`summary.txt` has the median of the repeats per label, the range, and `non_overlap` (Protocol D needs
non-overlapping ranges). `--order` takes any list of labels.

### Settings that change the server

All flags are in variables at the top of the serve scripts. The effective command line is the first lines of
the server log and is in `server.cmd` of each result directory.

- vLLM: `VLLM_BASE_FLAGS` (default `--tensor-parallel-size 1 --reasoning-parser inkling`), `VLLM_SPEC_CONFIG`
  (default `{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}`),
  `VLLM_KV_FP8_FLAGS` (default `--kv-cache-dtype fp8`, only in the `-fp8kv` variants; off by default because an
  FP8 KV cache changes the output), `VLLM_EXTRA_FLAGS`.
- SGLang: `SGL_BASE_FLAGS` (recipe: `--tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128
  --grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2`),
  `SGL_LOOP_SHARE_CACHE` (default 1, adds `--inkling2-loop-share-cache`), `SGL_DSPARK_FLAGS` (recipe:
  `--speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --max-running-requests 4`),
  `SGL_DSPARK_MAX_RUNNING` (recipe 4), `SGL_DSPARK_ENV` (the four `SGLANG_OPT_*` variables of the recipe),
  `SGL_EXTRA_FLAGS`.
- Both: `MODEL_ID`, `MODEL_REVISION`, `HF_HOME`, `HF_HUB_OFFLINE` (default 1 at serve time: the servers use
  only the shared cache), `HEALTH_TIMEOUT` (default 2400 s), `STOP_TIMEOUT` (default 90 s), ports
  `VLLM_PORT` (8000) and `SGLANG_PORT` (30000). The servers listen on 127.0.0.1 only.
- `MODEL_REVISION` default: commit `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (download), `fcd43a42` (serve).
  `serve_vllm.sh` gives vLLM the snapshot directory of that revision in the cache (`resolve_snapshot` in
  `common.sh`) with `--served-model-name $MODEL_ID`, so vLLM does no hub lookup: the offline lookup of
  huggingface_hub finds a short hash only through a `refs/<short hash>` file, and a download by the full hash
  writes no `refs/` file (2026-12-11, three failed starts).

Source of the flags: the task request (vLLM, collected 2026-12-09) and the SGLang cookbook recipe for RTX PRO
6000 in sgl-project/sglang#51926 (`docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, head
`ffc106df`), read on 2026-12-09. None of them is verified on this card.

## Workloads

All prompts are realistic text, because DSpark acceptance is near zero on random tokens. Each request starts
with a unique header line (`[bench <run tag> <label> rep<k> <workload> c<C> m<max> s<stream> r<round>]`), so
the cold pass has no prefix cache hit; the text after the header is also different for each stream.

| Workload | Target prompt | Source |
|---|---|---|
| `chat` | ~0.5K tokens | A window of `realistic_mixed_corpus.txt` and one of four questions. |
| `code` | ~4K tokens | A window of `long_context_source.txt` (source files) and a review task. |
| `agent16k` | ~16K tokens | One coding-agent session of `pisub.json` (10 sessions) as a transcript, a file read from `long_context_source.txt`, and a "next tool call" task. |
| `agent64k` | ~64K tokens | The same, with a larger file read. |

The prompt size comes from an assumed 3.6 characters per token [E] (the client has no tokenizer). Each JSON has
the measured `prompt_tokens` and `chars_per_prompt_token`. Give `--chars-per-token` with the measured value to
move the prompts nearer to the targets. `--list-workloads` prints the sizes in characters.

The agent sessions are sent as text in one user message (the transcript), not as tool messages, so no server
needs a tool-call parser for the benchmark. 16 streams of agent64k need about 1M tokens of distinct text; the
source has about 979K characters, so the windows of different streams overlap in content but start at
different offsets after different headers (no prefix match is possible).

Request fields: `stream: true`, `stream_options.include_usage: true` (off with `--no-stream-usage`),
`temperature: 0`, `seed: 1234`, `max_tokens` from the list. `--ignore-eos` sends `ignore_eos: true`
(a vLLM and SGLang extension) for a fixed output length. `--extra-body '{"reasoning_effort":"medium"}'` adds
fields (for example the reasoning effort or `chat_template_kwargs`).

## Numbers in one run

One run = one target, one repeat, one cell (workload, max_tokens, concurrency C). C streams start at the same
time (a barrier). Each stream sends `--rounds` requests one after the other (default 1). With `--warm`, the same
requests are sent again after the cold pass.

| Field | Meaning |
|---|---|
| `ttft_ms` p50/p95 | Request send to the first SSE chunk with content, reasoning text or a tool call. It includes queueing in the server. |
| `itl_chunk_ms` p50/p95 | Time between two chunks of one request, all requests pooled. With speculative decoding a chunk can hold more than one token, so this is per chunk, not per token. |
| `tpot_ms` p50/p95 | Per request: (last chunk - first chunk) / (completion_tokens - 1). |
| `per_stream_decode_tps` | Per request: (completion_tokens - 1) / (last chunk - first chunk). Same formula as Protocol C and `bench_realistic.py`. |
| `agg_output_tps_incl_ttft` | All completion tokens / (last response end - first request send). |
| `agg_decode_tps_excl_ttft` | (completion_tokens - 1) of all requests / (latest last chunk - earliest first chunk). |
| `prefill_est_tps` | A coarse estimate, not a prefill measurement: prompt_tokens / TTFT per request. TTFT also holds queueing, network and the first decode step, so the value is lower than the true prefill speed. In the warm pass a cache hit makes it higher. `prefill_est_uncached_tps` uses prompt_tokens - cached_tokens. `agg_prefill_est_tps` = sum of prompt_tokens / largest TTFT. |
| `completion_tokens_usage_total`, `stream_chunks_total` | The count from the server usage field and the count of chunks in the stream. |
| `token_source` | `usage` = token counts from the server usage field. `stream_chunks_fallback` = the server sent no usage, so the chunk count is used; it is lower than the true count when a chunk holds more than one token. |
| `errors`, `error_samples`, `finish_reasons` | Failed requests (HTTP status, SSE error, socket error). Statistics use only the requests without errors. |
| `cached_tokens_total` | From `usage.prompt_tokens_details.cached_tokens` when the server sends it (vLLM sends it only with `--enable-prompt-tokens-details`); null otherwise. |
| `gpu_before`, `gpu_after` | `nvidia-smi` memory used, utilization and power, when all targets are on this host (`--nvidia-smi auto`). |

Percentiles are nearest-rank. Each JSON also has the request fields, the per-request rows (times, token counts,
first 200 characters of the output), the client Python version and `metric_notes`.

Output: `<label>_rep<k>_<workload>_c<C>_m<max>.json` per run, and one line per pass in `summary.txt`
(columns: TTFT p50/p95 ms, ITL p50/p95 ms, per-stream decode tok/s p50, aggregate tok/s with and without TTFT,
prefill estimate p50, prompt tokens p50, token source). `run_baselines.sh` puts each variant in
`$RESULTS_DIR/<engine>-<variant>/` with `server.cmd`, `server.log` and `bench.log`, and writes one status line per
cell to `$RESULTS_DIR/cells.log` (`ok`, `rc=N` = some requests failed, `TIMEOUT`).

Exit code of `bench_http.py`: 0 = no failed request, 1 = at least one failed request, 2 = bad arguments.

## Verification and known limits

Verified on a Mac (Python 3.12, bash 3.2) against a mock OpenAI streaming server with known delays (test
double, kept outside the repository):

- `bench_http.py` at C = 1, 4, 8, 16, all four workloads, cold and warm: mock TTFT 200 ms and 10 ms per token
  gave TTFT p50 202..218 ms [M], ITL p50 9.9..10.0 ms [M], per-stream decode 99.9..100.4 tok/s [M] (expected
  100 [C]), aggregate with TTFT 86.7..86.9 x C tok/s [M] (expected 128 / 1.47 s = 87.1 x C [C]), aggregate
  without TTFT 99.6..100.4 x C tok/s [M] (expected 100 x C [C]).
- No usage field, 2 tokens per chunk, every 5th request HTTP 500, 4 server slots for 16 streams: the run is
  labelled `stream_chunks_fallback`, the error count is right (3 of 16), and TTFT p95 holds the queue time.
- A B B A A B with two mocks (10 and 20 ms per token): the order is right and the A/B table shows the 2x gap.
- `run_baselines.sh`, `serve_*.sh` and `stop_server.sh` with stand-in server programs that start the mock:
  start, health wait, all cells, stop, resume (complete cells and variants are skipped), a cell timeout, a
  server that does not become healthy (stopped at the timeout), a server that exits at start, an unknown variant.
  On macOS, `setsid` and `timeout` were stand-ins; the `/proc` check of the PID owner in `stop_server` did not run.

Not verified (needs the G4 session):

- Any install command, the vLLM nightly version check, the SGLang pull request install, the model download,
  and whether the CUDA wheels support sm_120 on this card.
- All server flags. The vLLM flags are from the request [H]; the SGLang flags are from the cookbook recipe for
  this card class, which is marked verified there but was not run here.
- The `/health` endpoint is assumed for both servers. The SSE fields `reasoning_content` and `reasoning` are
  both read, because the field name differs between versions.
- The time for the first start (model load, graph capture) is not known; `HEALTH_TIMEOUT` is 2400 s [E].

Known limits:

- `--inkling2-loop-share-cache` is on by default because the task asked for it. The cookbook lists it as a
  Playground option outside the verified recipe and says it changes the gsm8k score (shared K/V across loop
  passes), so it changes the output. For a lossless baseline, run SGLang with `SGL_LOOP_SHARE_CACHE=0`.
- The SGLang DSpark recipe sets `--max-running-requests 4`. At C = 8 and 16, the other streams wait in the
  server queue, and their TTFT holds that time. Set `SGL_DSPARK_MAX_RUNNING=16` for a second, non-recipe run.
- The model can stop before `max_tokens` (end of sequence). Each JSON has the per-request token counts and
  finish reasons; use `--ignore-eos` for fixed lengths.
- agent64k at C = 16 holds about 1M prompt tokens [C]. If the KV pool is smaller, the server queues or rejects
  requests; the TTFT and the error count show this.
- The client runs on the same host as the server and uses CPU time for 16 streams; at very high token rates
  the client can be a bottleneck (not measured).
- `--rounds 1` (default) gives C samples per pass; p95 of few samples is the maximum. Use `--rounds` for more.

## Data files

| File | Bytes | SHA-256 |
|---|---|---|
| `data/realistic_mixed_corpus.txt` | 37702 | `73529799702c046d2ebc6335ef2e241c70887241455c1ceb40a3c6ea85ad5485` |
| `data/long_context_source.txt` | 978963 | `fc40a54726f690eb74cfd92471a5f0caf03e7dfe11af05a289c156e318985958` |
| `data/pisub.json` | 518699 | `f686dc2a0e44f2c0810d338dd284131b62e694aa68dff1cf6975d567afa059b8` |

Copied from `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/tests/data/` (`pisub.json` from `pi_session/`).
