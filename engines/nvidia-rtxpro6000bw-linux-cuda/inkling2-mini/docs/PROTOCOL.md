# Unified test protocol: all engines on one RTX PRO 6000 Blackwell 96 GB, Inkling 2 Mini

Version 1, 2026-12-09. Source: owner requirement of 2026-12-09 (CONTRACT.md, "Goal"); the content below is the agents' definition of "one unified protocol". It extends `docs/BENCHMARK_STANDARD.md` of the repository (protocols A to D) to 1, 4, 8 and 16 streams and to three context sizes. No speed claim of this engine against another engine is made outside this protocol.

## 1. Fixed conditions

- Card, VM type, driver and toolkit: as in `../../README.md`. One card, one engine process at a time, nothing else on the card (GPU processes listed before and after each run).
- Model: `thinkingmachines/Inkling-2-Mini` at commit `fcd43a42`, official checkpoint. An engine that needs another file format (for example GGUF) is run with the highest-fidelity conversion that exists, and the precision difference is stated beside each of its numbers.
- Client: `baselines/bench_http.py` of this directory, on the server host (loopback), `/v1/chat/completions` with `stream: true`. An engine without an OpenAI-compatible HTTP service gets a thin adapter that is listed with its code; its numbers are marked "adapter".
- Requests: realistic prompts only, the same prompt texts for every engine (workloads `chat` about 0.65K prompt tokens, `agent16k` about 19K, `agent64k` about 83K), text only, temperature 0, fixed seed, `max_tokens` 256 with `ignore_eos` (where an engine has no such option, the run is marked and the produced token count is reported).
- Streams: 1, 4, 8, 16 concurrent, closed loop, one request per stream per pass.
- States: cold pass (new unique header per stream: no prefix cache hit) then warm pass (the same requests again). Both are reported; the state is stated with each number.
- Each rival runs in its best published configuration for this card, with its speculative mode and its native FP4/FP8 path where it has them. The exact command and versions are recorded with the result. A second line per rival gives its lossless-equivalent configuration (BF16 KV cache, no speculation that changes the output) when that differs.

## 2. Cells

| Cell group | Metric (direction) | Cells | Goal cell |
|---|---|---|---|
| D: decode | aggregate output tokens/s of all streams without TTFT, warm pass (higher) | 3 contexts x 4 stream counts | 8 and 16 streams at each context (6 cells) |
| D-stable | round time p50 (time between chunks) and accepted tokens per round (reported with D) | same | judged with D |
| S: per-stream | per-stream decode tokens/s p50 (higher) | same | reported |
| P: prefill | prompt tokens of all streams / time to the last first token, cold pass (higher) | 19K and 83K x 1, 4, 8, 16 streams | 1 and 16 streams at each context (4 cells) |
| T: time to first token | TTFT p50 and p95, cold and warm (lower) | all | reported |
| K: KV pool | total context tokens that the engine holds at the same time on the card, proven by a fill test (16 streams, growing prompts, until the first request waits or fails) (higher) | 1 | goal cell |
| Q: output | for temperature 0: the output tokens of each engine against its own non-speculative run (count of different tokens in 256), and the logit distance to the Hugging Face reference on the fixed sequences | all engines | reported; this engine must pass its own quality gate |

## 3. Runs and judgement

- Order: for a claim, the engines of a cell run interleaved in the same session batch (A B B A A B for two engines; a rotation for more), 3 or more runs per engine per cell (5 when the gain is under twice the larger range). One-run numbers are survey values and carry no claim.
- "Exceeds" in a cell: the minimum of this engine is above the maximum of the best rival (ranges do not overlap). Otherwise: "no provable difference" or "lost".
- Every cell is reported, with min..max and the number of runs. A subset is never presented as the result.
- Where a rival uses a setting that changes the output and this engine does not, two comparisons are shown: like for like (this engine with the same kind of switch, if it has one, marked as output-changing) and lossless (this engine in its default configuration).
- An engine that cannot run on this card is listed as "not runnable on this card" with the evidence (command, error text, version).

## 4. Open points

- The fill test of cell K is not written yet.
- The adapter for engines without an HTTP service is not written yet.
- The rivals other than vLLM and SGLang are not installed or measured yet.
