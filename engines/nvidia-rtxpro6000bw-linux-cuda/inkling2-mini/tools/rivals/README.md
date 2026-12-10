# Rival engines for the unified protocol

Scripts that install, start, measure and stop each rival engine of `docs/PROTOCOL.md` on the card VM (Colab G4:
RTX PRO 6000 Blackwell 96 GB, `sm_120`, driver 580.82.07 = CUDA 13.0 only, toolkit 13.0, no container runtime).
vLLM and SGLang are in `../../baselines/` (not repeated here).

Status of this file: written 2026-12-09 from public primary sources (read on 2026-12-09). First card runs on
2026-12-09 (shared card, 40 GiB per server, one run per cell): results, start failures and the script fixes they
needed are in `../../baselines/RIVALS.md`; the "Not verified" list below is from before those runs. Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. "Runnable" below is a judgement
from the sources, not a test result.

## Use

```
tools/rivals/ENGINE/setup.sh                 # install into $RV_ROOT/ENGINE (default /content/rv), versions.txt
tools/rivals/run_rival.sh ENGINE VARIANT     # start, protocol cells, cell K, stop, archive
#   -> /content/mx/results/ENGINE-VARIANT/ and /content/mx/results/ENGINE-VARIANT.tgz
tools/rivals/ENGINE/serve.sh VARIANT         # start only (detached, setsid; log, pid, cmd in $RV_ROOT/ENGINE/)
tools/rivals/ENGINE/stop.sh                  # stop by the PID file only
```

- `lib.sh`: shared functions (hard timeout per step `timeout -k 10 S`, detached start, health loop with a hard
  limit, stop by PID file, versions file). Pattern: `baselines/serve_lib.sh`.
- `llama_common.sh`: the llama-server command line of `llamacpp/` and `unsloth/` (16 slots).
- `run_rival.sh`: `SKIP_CELLS` (WORKLOAD:STREAMS words) records cells as NOT_RUN with `SKIP_REASON`;
  `CARD_LOCK` makes each cell hold an exclusive flock (setup GPU probes take it shared, `lib.sh card_probe`).
- `run_rival.sh`: cells `chat agent16k agent64k` x `1 4 8 16` streams, `max_tokens 256`, `--ignore-eos`, cold
  then warm pass (`bench_http.py --warm`), hard timeout per cell (`CELL_TIMEOUT`, default 1800 s), state capture
  on a failure (`fail_*.txt`: last 100 server log lines, `nvidia-smi`, the process), one restart when the server
  is not healthy before a cell, then cell K (`kv_fill_test.py`), stop, archive. Resumable (`--skip-done`).
- `kv_fill_test.py`: cell K for any OpenAI-compatible server. 16 streams with unique prompts that grow by
  `--growth` per step, `--gen-tokens` each with `ignore_eos`; a step passes when no request fails, no first token
  waits longer than `--wait-limit` (stated limit, default 300 s), and the last first token comes before the first
  end (all streams held together). Then bisection (`--refine`). Reports `held_prompt_tokens` of the largest passing
  step (from `usage`, else estimated) and the reason of the first failure. A `no_overlap` failure can also come
  from slow serial prefill: the JSON keeps the per-request times.
- `openai_adapter.py`: thin OpenAI-compatible server (standard library) over the Python API of an engine without
  an HTTP service (`/health`, `/v1/models`, `/v1/chat/completions` with SSE and usage). Concurrency: static batches
  of up to 16 (requests that arrive within `--batch-window-ms` form one `model.generate()` call, left padded).
  Greedy only. Numbers through it are marked "adapter".
- Tests: `tests/test_rivals_adapter.py`, `tests/test_rivals_kv_fill.py`, `tests/test_rivals_shell.py` (fake
  engine, fake servers, and one end-to-end run of `run_rival.sh` on loopback).

## Table

Variant names are the `serve.sh` arguments. "best" = best published configuration for this card class;
"lossless" = the configuration nearest to the official precision with no output-changing switch.

| Engine | Runnable on this card | Precision (variant) | Speculative mode | Command (`run_rival.sh ...`) | OpenAI HTTP |
|---|---|---|---|---|---|
| TokenSpeed | unknown, likely no [H]: no NVIDIA command for Mini, no `sm_120` in the docs | official checkpoint; best: KV mxfp8 (output-changing); lossless: default KV | DSpark (bundled `mtp.safetensors`) in best | `tokenspeed best`, `tokenspeed lossless` | yes (`ts serve`, health `/readiness`) |
| llama.cpp mainline | yes [H]: arch `inkling2_loop` and `draft-dspark` are in mainline; CUDA build with toolkit 13.0 | best/plain: ggml-org `NVFP4` GGUF (NVFP4 experts of layers 0-19 kept, the rest Q8_0, 17.6 GB); lossless: Unsloth `UD-Q8_K_XL` mainline layout (NVFP4 experts kept, MXFP8 and the rest BF16, 22.9 GB) | best: DSpark drafter (Unsloth `Mainline_Support/dspark-...-Q8_0`, depth 3) | `llamacpp best`, `llamacpp plain`, `llamacpp lossless` | yes (`llama-server`, `/health`) |
| Unsloth (its llama.cpp prebuilt) | yes [H]: the run guide has a decode table row "NVIDIA RTX PRO 6000 Blackwell" | best/plain: `UD-Q4_K_XL` (17.6 GB, KLD 0.0107 vs UD-Q8_K_XL); lossless: `UD-Q8_K_XL` | best: DSpark root drafter Q8_0, depth 2 | `unsloth best`, `unsloth plain`, `unsloth lossless` | yes (`llama-server`) |
| Hugging Face transformers | yes [H]: model card `library_name: transformers`; transformers has the model code (ARCHITECTURE.md cites its `core_model_loading.py`); not yet run on this card | checkpoint as transformers loads it, BF16 compute | none (plain generate) | `transformers plain` | no: adapter, numbers marked "adapter" |
| Unsloth Python library | not a separate engine here: the Unsloth page for this model documents inference only through Unsloth Studio/Desktop and its llama.cpp builds | - | - | - (see the Unsloth row) | - |
| Ollama | unknown [H]: card lists Ollama "On Apple Silicon"; library page says "runs on a Mac with 32GB+ memory or a DGX Spark" (Linux CUDA) | tag `26b-a5b-iq4_NL` (19 GB, IQ4_NL experts [H]); the `nvfp4` tags are MLX (Apple only) | none on Linux [H] (`dflash2` tag is MLX) | `ollama best` | yes (`/v1/chat/completions`); no `ignore_eos` |
| NVIDIA NIM | no: container only (`docker run`), no RTX PRO 6000 recipe; the engine inside is SGLang | NVFP4 recipes for B200, GB200, H200, H20, H20-3e, DGX Spark | DSpark recipes | none | - |
| NVIDIA Dynamo | no as published: Kubernetes + container image, B200/VR200, TP2 EP2, "A single-GPU worker is rejected"; a pip `ai-dynamo` front end with an SGLang worker is only a front end of SGLang, which is measured in `baselines/` | NVFP4 | - | none | - |
| Llama App (`llama serve`) | not run: a front end of llama.cpp ("By the llama.cpp team and Hugging Face"); the llama.cpp rows measure its engine | - | - | none | - |
| Exo Labs, MLX | no: Apple silicon only (card: "On Apple Silicon"; task: MLX is not for this card) | - | - | none | - |
| vLLM, SGLang | yes [M*]: measured in `baselines/RESULTS.md` | see `baselines/` | DSpark | `baselines/run_baselines.sh` | yes |

## Evidence (primary sources, read 2026-12-09)

Model card, https://huggingface.co/thinkingmachines/Inkling-2-Mini (README.md, section "Required software"):
"Inkling 2 Mini supports inference using the following frameworks": Hugging Face, SGLang, vLLM, TokenSpeed,
"NVIDIA NIM and Dynamo", "Unsloth, including quantized GGUF versions", "llama.cpp, for quantized GGUF versions"
(ggml-org/Inkling-2-Mini-GGUF), "Llama App"; "On Apple Silicon: Ollama and Exo Labs".

TokenSpeed, https://lightseek.org/tokenspeed/recipes/inkling-2: validated hardware table "Inkling 2 Mini | Four
MI350X GPUs"; NVIDIA commands exist for Inkling 2 Small on GB300/B300 ("Applies to GB300 and B300 (SM103)");
the Mini section is "Serve Inkling 2 Mini on AMD" (flags `--decode-monokernel` gfx950, `--max-model-len 262120`,
`--cudagraph-capture-sizes 1 2 4 8 16 32 64`). Install: https://lightseek.org/tokenspeed/guides/getting-started
("For CUDA nightly wheels, use an NVIDIA GPU host with CUDA 13"; `uv pip install --upgrade tokenspeed --index
https://lightseek.org/whl/nightly`). HTTP: guides/launching ("tokenspeed serve starts an OpenAI-compatible HTTP
server"; readiness `GET /readiness`). No page names `sm_120` or an RTX card (search of the recipe, install,
launching, backends, API and speculative-decoding pages).

llama.cpp: https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF README: files BF16 52.2 GB ("NVFP4 and MXFP8
experts of the original checkpoint are upcast to BF16"), Q8_0 27.8 GB, NVFP4 17.6 GB ("Original NVFP4 experts in
layers 0-19, everything else at Q8_0"), IQ4_NL 17.6 GB; "KL divergence against the BF16 on wikitext-2: Q8_0 0.0030,
NVFP4 0.0029, IQ4_NL 0.0095"; run line `llama serve -hf ggml-org/Inkling-2-Mini-GGUF:NVFP4`. Repository commit
0bdc5806 (2026-11-25). Unsloth https://huggingface.co/unsloth/Inkling-2-Mini-GGUF `Mainline_Support/README.md`:
"These files need #32704, which is merged: any mainline build from b12611 on works. Older builds lose the
per-expert NVFP4 scales on the second and third passes ... (perplexity about 130 instead of 7.65)". llama.cpp
`tools/server/README.md` (master, 2026-12-09): `--spec-type ... draft-dspark ...`, `-np, --parallel N`,
`-kvu, --kv-unified`, `GET /health`, request field `ignore_eos`. GitHub API: pull request 32218 "feat: Inkling 2
DSpark support" merged 2026-11-24. Newest release tag b13104 (2026-12-09); ggml-org publishes no Linux CUDA
binary in the release assets, so `setup.sh` builds from source.

Unsloth: https://unsloth.ai/docs/models/inkling-2-mini: decode table (tg1024, UD-Q4_K_XL, F16 KV) row "NVIDIA RTX
PRO 6000 Blackwell: previous b12588 81.71, b12631 101.11, new Unsloth 125.24, mainline b12649 81.35 tokens/s"
(single stream, their measurement); "--spec-draft-n-max 2 is the fastest depth for Inkling 2 on this build";
"UD-Q8_K_XL upcasts MXFP8 to BF16 so KLD = 0"; Linux prebuilt
`app-<tag>-linux-x64-cuda12-portable.tar.gz` ("With CUDA 13, swap cuda12-portable for cuda13-portable").
`dspark/README.md`: "greedy output with the drafter is not guaranteed to be bit identical to a run without it:
the target's batched verification can flip near-tie tokens on CUDA". Newest prebuilt b13075-mix-55ce265
(2026-12-09).

transformers: https://hf.co/blog/inkling2mini: `AutoModelForMultimodalLM.from_pretrained(model_id)` and
`model.generate(**inputs, max_new_tokens=1024)`. This repository loads the class
`Inkling2LoopForConditionalGeneration` in `tools/meas/c_hf_ref.py`.

Ollama: https://ollama.com/library/inkling-2-mini: tags `latest` (19-20 GB), `26b-a5b-dflash2-nvfp4` (MLX, 20 GB),
`26b-a5b-nvfp4` (MLX, 20 GB), `26b-a5b-iq4_NL` (19 GB); "runs on a Mac with 32GB+ memory or a DGX Spark". Linux
install: ollama/ollama `docs/linux.mdx` (`ollama-linux-amd64.tar.zst`, `ollama serve`). Release v0.40.21.

NIM: https://catalog.ngc.nvidia.com/orgs/nim/nvidia/resources/inkling-2-mini-recipe: "thinkingmachines/Inkling-2-Mini
with the SGLang Model-Free NIM (Experimental) container"; recipe files for b200, gb200, h200, h20, h20-3e (4 GPUs)
and spark (1 GPU, dspark); start with `docker run -d --name inkling-2-mini ...`; "A recipe is required for this
model".

Dynamo: https://docs.nvidia.com/dynamo/recipes/inkling-2-mini: "A Kubernetes cluster with the Dynamo platform
installed and 2 B200 GPUs available"; image `nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-inkling-2-mini-dev.1`
("It carries the model owners' SGLang runtime for this model"); "The NVFP4 expert kernel needs expert parallelism,
so every worker runs --tp 2 --ep-size 2. A single-GPU worker is rejected." PyPI `ai-dynamo` 1.7.1 has extras
`sglang`, `trtllm`, `vllm`: a pip front end over an engine that `baselines/` measures.

## Cell K and the configured pool

The fill test measures the pool of the running configuration. For a fair cell K, start the engine with the
largest pool that its options allow: llama.cpp and Unsloth `LLAMA_CTX` (default 1441792 tokens, sized for 16 x
agent64k; raise it until the start fails), Ollama `OLLAMA_CONTEXT_LENGTH` (per request; Ollama cuts a longer
prompt [H], so held tokens are then below the sent size), TokenSpeed `--max-model-len` and
`--gpu-memory-utilization` through `TS_EXTRA_FLAGS`. Record the setting with the number.

## Not verified

- No script here has run on the card or on Linux with a GPU. The shell flow (`run_rival.sh` with start, cells,
  cell K, stop, archive, state capture) is tested on loopback with a fake engine only.
- TokenSpeed on `sm_120` and with a CUDA 13.0 driver; its flags with `--tp 1 --ep-size 1`; DSpark for Mini on
  NVIDIA; whether `--kv-cache-dtype` has a BF16 value name (the lossless variant uses the default).
- llama.cpp: build arch `120a` (FP4 MMA path) [H]; memory of `-c 1441792 -kvu` with F16 KV (about 47 GB at
  32 KiB per token for 8 global layer applications [C, MODEL_FACTS.md], plus the windows) [E]; DSpark with 16
  slots; whether the mainline drafter file format still matches the current master.
- Unsloth: whether the CUDA 12 runtime in `cuda12-portable` has `sm_120` kernels that load on driver 580.82; the
  root-layout files need the Unsloth build.
- transformers: the expert path (NVFP4/MXFP8 dequantized to BF16 or a kernel), left padding with the looped and
  windowed attention, memory of a batch of 16 x 83K tokens (an out-of-memory error at agent64k x 16 is likely
  and is recorded as the result of that cell).
- Ollama: whether the Linux CUDA build loads the `iq4_NL` tag of this architecture; `ignore_eos` is not honoured
  (the produced token count is in the JSON); usage chunks in the stream.
- Precision of each GGUF and Ollama number against the official checkpoint: stated by the publishers (KLD values
  above), not measured here. Cell Q (token agreement and logit distance) is not part of these scripts.
- One run per cell is a survey value (PROTOCOL.md section 3); a claim needs the interleaved repeats.
