# Unified test protocol: all engines on one RTX PRO 6000 Blackwell 96 GB, Inkling 2 Mini

Version 2, 2026-12-09 (version 1 of the same day, changed after the independent review of the measurement side; the changes are listed in section 6). Source: owner requirement of 2026-12-09 (CONTRACT.md, "Goal"); the content below is the agents' definition of "one unified protocol". It extends `docs/BENCHMARK_STANDARD.md` of the repository (protocols A to D) to 1, 4, 8 and 16 streams and to three context sizes. No speed claim of this engine against another engine is made outside this protocol.

## 1. Fixed conditions

- Card, VM type, driver and toolkit: as in `../../README.md`. One card, one engine process at a time, nothing else on the card. The client records the compute processes on the card before and after each cell and the process ids of the server (with their child processes) in the cell JSON (field `card`, section 2b).
- Model: `thinkingmachines/Inkling-2-Mini` at commit `fcd43a42`, official checkpoint. An engine that needs another file format (for example GGUF) is run with the highest-fidelity conversion that exists, and the precision difference is stated beside each of its numbers (section 1a).
- Client: `baselines/bench_http.py` of this directory, on the server host (loopback), `/v1/chat/completions` with `stream: true`. An engine without an OpenAI-compatible HTTP service gets a thin adapter that is listed with its code; its numbers are marked "adapter".
- Requests: realistic prompts only, the same prompt texts for every engine (workloads `chat` about 0.65K prompt tokens, `agent16k` about 19K, `agent64k` about 83K), text only, temperature 0, fixed seed, `max_tokens` 256 with `ignore_eos` (where an engine has no such option, the run is marked and the produced token count is reported). Claim runs use `--neutral-header`: the unique header line of a request holds the run tag and the repeat index but not the engine label, so every engine gets the same prompt text in the same repeat.
- A stream that ends without a `finish_reason` is an error (it is not counted as a success).
- Streams: 1, 4, 8, 16 concurrent, closed loop, one request per stream per pass.
- States: cold pass (new unique header per stream: no prefix cache hit) then warm pass (the same requests again). Both are reported; the state is stated with each number. Warm pass of an engine without a prefix cache (this engine, docs/SERVER.md): the same requests are sent again and the engine does the full prefill again; its warm numbers are reported as measured, and nothing is put in their place.
- Each rival runs in its best published configuration for this card, with its speculative mode and its native FP4/FP8 path where it has them. The exact command and versions are recorded with the result. A second line per rival gives its lossless-equivalent configuration (BF16 KV cache, no speculation that changes the output) when that differs.
- SGLang with the draft model: the published recipe admits 4 requests (`--max-running-requests 4`). At 8 and 16 streams it also runs with the cap removed (`SGL_DSPARK_MAX_RUNNING=16` in `baselines/serve_sglang.sh`), and the cap is stated beside each of its cells. The better of the two rows is the rival value of the cell.

### 1a. Precision labels

| Engine, variant | Label beside each number | Lossless-equivalent row |
|---|---|---|
| vLLM plain | official checkpoint (NVFP4 + MXFP8 experts as published), BF16 KV | itself |
| vLLM with the draft model | output-changing: `draft_sample_method: probabilistic`; an upstream issue reports greedy output different from plain | vLLM plain |
| SGLang balanced | official checkpoint, BF16 KV | itself |
| SGLang with the draft model | speculative; output equality with plain not checked (cell Q) | SGLang balanced until cell Q shows equality |
| llama.cpp "lossless" | GGUF conversion, F16 KV cache (not BF16); "KLD = 0" is a claim of the publisher against the BF16 GGUF, not against the official checkpoint | itself, with this label |
| other rivals | the format and KV type of their command | as stated with the command |

The bench note of a rival run (`--note`) must hold this label; `tools/rivals/run_rival.sh` writes only the mark (for example `gguf`) at present (open point, section 7).

## 2. Cells

| Cell group | Metric (direction) | Cells | Goal cell |
|---|---|---|---|
| D: decode | aggregate output tokens/s of all streams without TTFT, warm pass (`warm agg_decode_tps_excl_ttft`, verdict metric `d_warm`) (higher). Reported beside it: `agg_decode_tps_all_streams` of the cold and warm pass (section 4, proposal) and the aggregate with TTFT | 3 contexts x 4 stream counts | 8 and 16 streams at each context (6 cells) |
| D-stable | round time p50 (time between chunks) and accepted tokens per round (reported with D) | same | judged with D |
| S: per-stream | per-stream decode tokens/s p50 (higher) | same | reported |
| P: prefill | prompt tokens of all streams / time to the last first token, cold pass (`cold agg_prefill_est_tps`, verdict metric `p_cold`) (higher) | 19K and 83K x 1, 4, 8, 16 streams | 1 and 16 streams at each context (4 cells) |
| T: time to first token | TTFT p50 and p95, cold and warm (lower) | all | reported |
| K: KV pool | prompt tokens that the engine holds for 16 streams at the same time on the card, proven by the hold test (section 2a) (higher) | 1 | goal cell |
| Q: output | for temperature 0: the output tokens of each engine against its own non-speculative run (count of different tokens in 256), and the logit distance to the Hugging Face reference on the fixed sequences | all engines | reported; this engine must pass its own quality gate |

### 2a. Cell K: hold test and maximum pool

Tool: `tools/protocol/kv_hold_test.py` (replaces the fill test `tools/rivals/kv_fill_test.py` for cell K; the fill test passes a server that preempts, retracts or offloads a stream after its first token, and it allows a 300 s wait).

A step at S prompt tokens per stream sends 16 streaming requests at the same time (unique prompts, temperature 0, `ignore_eos`). It passes only when:

1. every request ends with a `finish_reason` and without an error;
2. in the window W from the latest first chunk to the earliest finish, every stream sends 16 or more chunks (all 16 streams decode at the same time);
3. no stream has a gap in W longer than L = max(3 m, min(10 m, S_i / 100,000 tokens/s)), m = median gap between chunks in W, S_i = prompt tokens of the stream. 100,000 tokens/s is above every measured prefill rate on this card (best rival 16.3K, own floor 35K to 53K), so S_i / 100,000 s is shorter than any re-prefill of the stream;
4. for vLLM and SGLang: no counter of `/metrics` whose name matches `preempt|retract|evict|swap|offload` grows during the step (`--metrics-url`).

"Until the first request waits or fails" (version 1) now means: until a step fails one of these rules. A request that waits for pool memory cannot decode in W, so it fails rule 2. There is no wait limit; only the socket timeout of a request (3,600 s). When rule 2 fails only because the first streams finish before the last stream starts (slow serial prefill), the tool raises `max_tokens` to the estimated need and runs the step once more.

What a pass proves: during W the server made tokens for all 16 streams, without a pause long enough to prefill a stream again (the step says `reprefill_excluded: true`) and without a preemption or swap that the server counts. A decode step needs the KV of all earlier tokens of its stream, so the KV of all 16 prompts existed at the same time.

What a pass cannot prove from outside the server: (a) that the KV is in card memory and not in host memory that the server reads in place or moves back faster than L: host offload must be switched off by the command (below), and the round time in W (`window_gap_p50_s`) is compared with the decode round at the same context; (b) that the server keeps the full KV and does not drop or compress parts (cell Q covers it); (c) the prompt tokens when the server sends no usage (`token_source: estimate`); (d) a re-prefill that is faster than S_i / 100,000 s (a prefix cache hit after a preemption: then the KV was still on the card); (e) pools for unequal streams or other stream counts.

Maximum pool: each engine runs cell K at the largest pool that it can start with on 94.38 GiB (allocatable). Search: raise the setting in the steps below until the server does not start or a 16 x 83K warm cell fails; use the last value that passed. Record the setting, the pool that the engine reports in its log, and the hold result.

| Engine | Setting of the measured runs (cap) | Cell K setting |
|---|---|---|
| vLLM (plain and draft model) | `--gpu-memory-utilization 0.93 --max-model-len 131072`: 16 equal streams cannot pass 16 x 131,072 = 2.10M tokens; the log shows about 1.5M tokens of pool at 0.93 [C from M] | `VLLM_EXTRA_FLAGS="--gpu-memory-utilization F --max-model-len 262144"`, F from 0.93 up in steps of 0.01; `--max-num-seqs 16`; no `--cpu-offload-gb`, no KV offload connector; metrics at `URL/metrics` |
| SGLang (balanced and draft model) | default `--mem-fraction-static` (11.4 GB left free in the balanced run), draft model capped at 4 running requests | `SGL_EXTRA_FLAGS="--mem-fraction-static F --context-length 262144 --max-running-requests 16"`, F from the value that the log reports for the default run up in steps of 0.01; no `--enable-hierarchical-cache` (host offload); `--enable-metrics` for the counters |
| llama.cpp and Unsloth | `-np 16 -kvu -c 1441792` (16 x 90,112), F16 KV | `LLAMA_CTX` up in steps of 131,072 until the start fails; `-ngl 999`; never `-nkvo` / `--no-kv-offload` (that keeps the KV in host memory) |
| TokenSpeed, Ollama | as in `tools/rivals/README.md` | the largest `--max-model-len` and memory fraction that start (TokenSpeed); Ollama cuts a longer prompt [H]: held tokens are then below the sent size |
| this engine | its default pool sizing | the same tool and command |

Command (per engine, after the start with the cell K setting):

```
python3 tools/protocol/kv_hold_test.py --url http://127.0.0.1:PORT --streams 16 --start-tokens 16384 \
  --growth 1.25 --refine 3 --gen-tokens 1024 --metrics-url http://127.0.0.1:PORT/metrics --out kv_hold_LABEL.json
```

The model accepts 1,048,576 tokens (MODEL_FACTS.md), so 262,144 per stream is enough for pools up to 4M tokens at 16 streams.

### 2b. Card exclusivity

`bench_http.py` runs `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader` before and after each cell when the target is on the same host (`--card-procs`, off for a remote target) and stores the list, the server process ids (`--server-pids`) and their child processes in the field `card` of the cell JSON. Status: `exclusive` (every listed process belongs to the server), `shared` (another process, or more than one process and no server ids), `unverified` (no server ids and one process, the list failed, or it shows no process, for example in a container), `off` (no check). The summary table shows the mark. `tools/protocol/verdict.py` leaves `shared` runs out of the ranges, and a range with an `unverified` or `off` run cannot give "exceeds". A process that starts and ends inside a cell is not seen (limit).

### 2c. Cell S: coding-agent session (added 2026-12-10)

Purpose: the workload of this card is a coding agent with 10 to 16 streams and large context (owner definition of 2026-12-10, `CONTRACT.md`). Goal ranks: (1) the warm turn with the prefix cache (TTFT; prefill of the new tokens only), (2) decode at long context with 16 streams, (3) the KV pool; cold prefill counts less. Cells D, P and T measure one request per stream; cell S measures turns that grow.

- Tool: `tools/protocol/agent_session.py` (client on the server host, loopback, `/v1/chat/completions`, `stream: true`, OpenAI fields only plus `ignore_eos`; no engine-specific field).
- Plan (default; the same for every engine): 16 streams; stream i starts with prompt number i of the `bench_http.py` workload `agent16k` (even i) or `agent64k` (odd i); 5 turns; `max_tokens` 256, 128, 256, 128, 256 with `ignore_eos`; turn t > 0 = the messages of turn t - 1, the answer of turn t - 1 as an assistant message, and a user message with a tool result of 5,400 characters cut from `baselines/data/pisub.json` at a fixed place per stream and turn. Closed loop: a stream sends its next turn when the last one has finished; no think time.
- Settings: (a) the protocol setting `--temperature 0`; (b) the client setting `--client-sampling` (no temperature and no seed field: the server default applies; for this checkpoint that is temperature 1.0, which vLLM applies by default; this engine needs `--default-temperature 1.0`). The client setting is the workload.
- Metrics per turn class (first turn; warm turns): TTFT p50 and p95; decode tokens/s in the common window of each turn index; per-stream decode tokens/s p50; prompt tokens and cached tokens. Whole run: session time, generated tokens / session time (the generated tokens are equal for every engine: 16 x 1,024), errors; the card record of `bench_http.py` version 2.
- Primary metrics of cell S: warm-turn TTFT p50 (goal rank 1, lower is better) and generated tokens / session time (higher is better).
- Runs: one run per engine and setting is a survey value. A comparison follows section 3 (interleaved, 3 or more runs per engine, exclusive card). The turn texts depend on the answers of each engine, so the 0.1 % rule on the prompt tokens applies to the first turn only.
- Limits: the conversations of two engines are not byte-equal after turn 0. An engine whose prefix cache needs an equal prompt gets no warm hit in this cell: this engine needs `--prefix-extend` (default off; an extended prompt gave the bits of a cold prefill in the card checks of 2026-12-10, see `docs/SERVER.md`).
- Section 1, "Requests": cell S and the client setting of cells D send no temperature field; the server default applies and is stated with the result.

## 3. Runs and judgement

- Order: for a claim, the engines of a cell run interleaved in the same session batch (A B B A A B for two engines; for more, the order of the targets on even repeats and the reverse order on odd ones), 3 or more runs per engine per cell (5 when the gain is under twice the larger range). Speculative engines (rivals and this engine) get 5 runs in every cell: their output at temperature 0 is not fixed (`vllm-dspark`, chat, 1 stream: 219.7 to 426.3 tokens/s over 5 runs). One-run numbers are survey values and carry no claim.
- Tool: `tools/protocol/claim_run.py --config claim.json`. One engine on the card at a time: the runner starts the engine of a slot (its start command), runs `bench_http.py` once per cell with `--rep-offset K --neutral-header --skip-done` and the server process ids of its pid file, and stops it. It refuses to start an engine when the card is not empty. File names hold the label and the repeat index; a second call continues where the first stopped. At the end it writes `verdict.txt`.
- Verdict tool: `tools/protocol/verdict.py DIR --own LABEL [--metric d_warm|d_all_cold|d_all_warm|p_cold|s_warm]`. Per cell: each engine's range min..max and median over the repeats, the engine with the higher median, and the verdict.
- "Exceeds" in a cell: the minimum of this engine is above the maximum of the best rival (ranges do not overlap), with the run counts above, every counted run on an exclusive card, and the prompt token counts of the engines within 0.1 % of each other. Otherwise: "not claimable (reason)", "no provable difference" or "lost".
- Runs with errors in the pass of the metric, or on a shared card, are left out of the ranges and counted beside the cell.
- Every cell is reported, with min..max and the number of runs. A subset is never presented as the result.
- Where a rival uses a setting that changes the output and this engine does not, two comparisons are shown: like for like (this engine with the same kind of switch, if it has one, marked as output-changing) and lossless (this engine in its default configuration, against the lossless-equivalent rows of section 1a).
- An engine that cannot run on this card is listed as "not runnable on this card" with the evidence (command, error text, version).
- The bench_http summary table at the end of an A/B run (`ab_table`) uses the cell D metric and is a survey view; the claim verdict is `verdict.py`.

## 4. Primary decode metric (proposal of the tool author; decision of the task owner below)

Decision of the task owner (agent decision of 2026-12-09, not an owner decision): the proposal is adopted with one added condition. The primary like-for-like metric of cell D is the cold all-streams decode window (`d_all_cold`). The version 1 metric (`d_warm`) and the aggregate with TTFT are reported beside it in every table. Added condition for a claim: a cell counts as "exceeds" only when `d_all_cold` exceeds AND `d_warm` does not show the other engine higher with non-overlapping ranges; a cell where the two metrics name different winners is reported as "not exceeded". Reason: the condition can only make a claim of this engine harder. Run `verdict.py` with both metrics for every claim.

Text of the proposal:

Proposal: make the cold all-streams decode window (`cold agg_decode_tps_all_streams`, verdict metric `d_all_cold`) the primary like-for-like metric of cell D, and keep the version 1 metric (`warm agg_decode_tps_excl_ttft`) and the aggregate with TTFT beside it.

Reasoning:

1. The version 1 window runs from the earliest first chunk to the latest last chunk. When the first tokens of the streams are spread, the window holds the prefill and queue time of other streams. At 16 x 83K the value measures pool admission, not decode: `vllm-dspark` 61.6 tokens/s with warm TTFT p95 64.5 s; `sglang-balanced` 113 tokens/s with warm TTFT p95 33.2 s (RESULTS.md).
2. In the warm pass the rivals get prefix cache hits and this engine (no prefix cache) does the full prefill again. The warm window of this engine therefore holds prefill work that the rivals do not do. The pass is not like for like.
3. In the cold pass every engine does the same work (full prefill, no cache hit). The all-streams window (latest first chunk to earliest finish) leaves out prefill and queue time for every engine in the same way, and it ends at the finish chunk, so tokens without a visible delta at the end use window time.
4. Direction (fairness rule): at long context the window helps the rivals whose version 1 value is cut by admission, and it removes the warm prefill of this engine. It is not one-sided. Where an engine has no common window in a cell (a stream ends before the last stream starts), its value is "no common window"; that cell is then judged on the version 1 metric, and both values are shown.
5. Limits: with the draft model a chunk holds more than one token; the tokens in the window are then estimated per stream from its usage (`exact: false`). The window can be short at 16 x 83K; it is reported with its length.

`verdict.py` still uses `d_warm` by default; `claim_run.py` writes the verdicts of both `d_warm` and `d_all_cold`.

## 5. Tools of this protocol

| Tool | Purpose |
|---|---|
| `baselines/bench_http.py` | client of all cells except K; per cell JSON with cold and warm summaries, the `card` record, prompt token totals and the decode windows |
| `tools/protocol/claim_run.py` | interleaved claim runs, one engine on the card at a time |
| `tools/protocol/verdict.py` | per-cell ranges, the higher engine and the verdict |
| `tools/protocol/kv_hold_test.py` | cell K |

## 6. Changes from version 1 (2026-12-09, after the independent review)

- Cell K: the hold test replaces the fill test; the 300 s wait limit is gone; the maximum-pool settings per engine are stated (section 2a).
- Card exclusivity is recorded per cell and gates the verdict (section 2b).
- Claim runs and the verdict have tools (section 3); the survey A/B table of bench_http now uses the cell D metric (before: the cold aggregate with TTFT).
- A stream without a finish is an error. Prompt token counts are recorded per cell and compared across engines (0.1 %). Claim runs use the same prompt text for every engine.
- SGLang with the draft model also runs without its admission cap at 8 and 16 streams. Speculative engines get 5 runs per cell. Precision labels (section 1a).
- The numbers published before this version are not changed; RESULTS.md has dated notes where the review corrected a statement.

## 7. Open points and checks on the card

- The adapter for engines without an HTTP service is not written yet. The rivals other than vLLM and SGLang are not measured yet.
- `tools/rivals/run_rival.sh` does not pass `--server-pids`, `--neutral-header` or the precision label to bench_http (another worker owns it). Claim runs go through `claim_run.py`, which passes the first two.
- The prompt tokens are compared across engines, not against the Hugging Face template count (the tools have no tokenizer); a cell with a flag is not claimable until the difference is explained.
- To check on the card (none of the new tools has run there): (1) `python3 baselines/bench_http.py --targets vllm=http://127.0.0.1:8000 --workloads chat --concurrency 16 --max-tokens 256 --ignore-eos --warm --server-pids $(cat $RUN_DIR/servers/vllm.pid) --out-dir $RUN_DIR/excl` with vLLM up: the `card` status must be `exclusive` (vLLM runs its engine core as a child process); then the same with a second CUDA process on the card: `shared`. (2) `kv_hold_test.py` (command in section 2a) against vLLM at memory fraction 0.93: the result must be near the pool of its log (about 1.5M tokens), and against vLLM started with `--max-num-seqs 16 --gpu-memory-utilization 0.5`: the step above its pool must fail (rule 2, 3 or 4), and the `vllm:num_preemptions_total` counter must be read (`counters_checked: true`). (3) `claim_run.py` with two short targets (vllm plain and SGLang balanced, `"workloads": ["chat"], "concurrency": [8], "repeats": 3`): order A B B A A B in `claim.log`, 12 files, `verdict.txt`. (4) The serve scripts with no settings start the RESULTS.md commands (`serve_vllm.sh`, `serve_sglang.sh balanced`).
- First runs of the tools on the card (2026-12-10, own engine; numbers in `baselines/RESULTS.md`, own engine section): `bench_http.py` version 2 ran 7 cells against `mx_server` with `--server-pids`; every cell has the card mark `exclusive` (the server is one process). `tools/protocol/run_own_cells.sh` runs the cells of this engine in one exclusive hold of the card lock. Not yet run on the card: `claim_run.py`, `verdict.py`, and the checks (1) to (4) above against vLLM.
- Prompt sizes that an engine must accept [M, official tokenizer]: `agent64k` at 16 streams has prompts of 79,987 to 91,434 tokens (1,334K in total; the p50 is the 83K of the tables), at 8 streams 81,573 to 84,649; `agent16k` 17,756 to 20,017. A per-stream limit below 91,434 + `max_tokens` refuses requests of the 16-stream cell (an error cell).
- `kv_hold_test.py`: the prompt text of the tool (its word list) has 5.41 characters per token with the tokenizer of this model, and the default `--chars-per-token` is 4.0, so a step of "size" S sends 0.739 x S prompt tokens. The result is not wrong (the held tokens come from the usage of the server), but `--start-tokens` and the stop size are in units of 0.739 tokens. Use `--chars-per-token 5.41`, or scale the sizes.
- Tool gaps found in the first claim run (2026-12-10, cell D agent64k x 16; not fixed): `verdict.py` does not check the rule "speculative engines get 5 runs" (it asks 5 only when the gain is under twice the larger range; the claim run was made with 5 runs per engine by hand); `claim_run.py` does not put the precision label of a target into the bench note; `claim_run.py` runs all slots in one process, so it cannot leave the card lock between slots (the run used a driver that calls one slot per hold).
- Cell D at agent64k x 16 and this engine: with `--chunks-per-step 8` the first streams end before the last stream has its first token, so `d_all_cold` has no common window; `--chunks-per-step 16` gives the window (2.3 to 3.4 s; token counts in it are estimates because a chunk of a speculative round holds several tokens) with the first tokens at the same times [M, one run each]. The configuration is stated with each result.
