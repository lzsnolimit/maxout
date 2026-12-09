# Node table: RTX PRO 6000 Blackwell + Inkling 2 Mini (official precision), 2026-12-09

Labels: [M] measured now, [C] computed, [E] estimate, [H] hypothesis. Baseline: the generic engines on the same card (no engine of this directory exists yet). "Now" is the generic engine vLLM (version in `../baselines/RESULTS.md`), measured over HTTP on the same host, 256 output tokens per stream, greedy. The per-node times of the generic engine were not measured: the table gives the floor of each node and the measured total.

## 0. Conclusions (read first)

1. **Plain decode at 16 streams is already at the memory-bandwidth floor in the generic engine** [M against C]: 17.1 ms per round at 0.65K context against a computed floor of 15.9 ms; 44.0 ms at 83K context against 44.3 ms. The floor uses a routing assumption that can be too high (section 8). A faster kernel cannot give much there. The gain must come from less work per token.
2. **Rank 1 by recoverable gap is prefill**: 15.3K tokens/s for one 83K prompt in both generic engines [M] against a compute floor of 35K (BF16 activations) to 53K (native FP4 and FP8 expert instructions) [C]: 2.3x to 3.5x. (Corrected on 2026-12-09, see section 10: the bars are 16.3K tokens/s and about 1.5M tokens.)
3. **Rank 2 is the KV pool**: 2.1M to 2.4M tokens at BF16 are possible on this card [C]; the generic engines give 0.40M to 0.47M (vLLM, planner value) and 1.25M (SGLang) [M]. (Corrected on 2026-12-09, see section 10: the bars are 16.3K tokens/s and about 1.5M tokens.)
4. **Rank 3 is decode at 1 to 8 streams** (85 %, 44 % and 23 % above the floor at 1, 4 and 8 streams) and **speculative decode at 8 to 16 streams** (the generic engine is 13 to 35 % above the floor of a round that reads all experts). More accepted tokens per round is worth more than a faster round: after about 128 rows all experts are read, and more rows cost compute only (0.02 ms per row at the BF16 peak).
5. **Largest gap behind the quality rule**: at long context the round is bound by KV-cache bytes (28 of 44 ms at 16 x 83K). An FP8 KV cache halves these bytes and doubles the pool. It changes the output: owner decision.

## 1. Conditions

- Hardware peaks [M] from `../../README.md`: memory read 1,536 GB/s; BF16 tensor core 467.6 TFLOPS; FP8 935.2; FP4 block-scaled 1,870; launch in a recorded graph 0.45..0.83 us; allocatable memory 94.38 GiB.
- Model bytes and dimensions [M] from `MODEL_FACTS.md`.
- Floor arithmetic: bandwidth floor = bytes / 1,536 GB/s. Compute floor = operations / peak. A node that needs both: the maximum of the two, if the kernel has enough warps (hardware README, overlap) [H for each real kernel].
- Expert bytes of one round with M rows: each layer application reads the experts that at least one row selects. With uniform and independent routing the number is 128 x (1 - (1 - 1/16)^M) [H]: 8.0, 29.1, 51.6, 82.4, 111.8, 125.9 for M = 1, 4, 8, 16, 32, 64. Real routing is correlated, so the real number is lower: the floors below are upper values. One expert over all applications: 44 x 4,478,984 + 4 x 8,211,456 = 229.9 MB [C].

## 2. Phase: one plain decode round (N streams, one row per stream)

| # | Node | bytes / operations per round | floor ms (arithmetic) | reach under the quality rule |
|---|---|---|---|---|
| D1 | Expert weights (NVFP4, MXFP8), 48 applications | N=1: 1.84 GB; 4: 6.69; 8: 11.86; 16: 18.94 GB [C, H routing] | 1.20; 4.36; 7.72; 12.33 | yes (kernel); fewer bytes only by fewer distinct experts (not under the rule) |
| D2 | Dense BF16 weights of 48 applications (attention projections, gates, controllers, routers) | 2.79 GB, same for each N | 1.81 | yes |
| D3 | Unembedding (201,024 x 2304 BF16) | 0.93 GB, same for each N | 0.60 | yes |
| D4 | KV reads, local windows (40 applications x up to 1,024 positions) | up to 168 MB per stream | up to 0.11 per stream | yes |
| D5 | KV reads, global (8 applications x context) | 32,768 B x context per stream: 0.62 GB at 19K, 2.73 GB at 83K | 0.41 per stream at 19K; 1.78 per stream at 83K | yes (kernel); half the bytes with an FP8 KV cache (not under the rule) |
| D6 | Arithmetic of all rows | 10.8 GFLOP per row [C from the model card] | 0.023 per row at the BF16 peak | yes |
| D7 | Launches and host work between kernels | about 1,000 launches per round [E] | 0.45..0.83 [E] | yes |
| D8 | Sampling, detokenise, SSE write | not counted | 0 [E] | yes |

| Streams, context | Floor ms [C] | vLLM plain ms per round [M] | % of floor | Aggregate tokens/s now -> at floor |
|---|---|---|---|---|
| 1, 0.65K | 3.69 | 6.83 | 185 % | 148 -> 271 |
| 4, 0.65K | 7.06 | 10.16 | 144 % | 399 -> 567 |
| 8, 0.65K | 10.69 | 13.21 | 124 % | 620 -> 748 |
| 16, 0.65K | 15.85 | 17.09 | 108 % | 953 -> 1,009 |
| 16, 19K | 22.4 | 22.0 | 98 % | 748 -> (floor too high, see 8) |
| 16, 83K | 44.3 | 44.0 | 99 % | 366 -> (floor too high, see 8) |

A value below 100 % shows that the floor is too high: the routing assumption gives too many distinct experts (section 8, item 1).

## 3. Phase: one speculative decode round (N streams x 8 rows: 7 draft tokens and 1)

At 64 rows and more nearly all 128 experts are read in each application [C, H routing]: 126 experts x 229.9 MB = 29.0 GB at 64 rows, 29.4 GB at 128 rows.

| # | Node | bytes / operations per round | floor ms |
|---|---|---|---|
| S1 | Expert weights, all experts | 29.4 GB | 19.2 |
| S2 | Dense weights and unembedding | 3.71 GB | 2.42 |
| S3 | Draft model (3 layers, BF16, 636 MB; one block forward per round [H]) | 0.64 GB | 0.41 |
| S4 | KV reads | as D4 and D5; the 8 rows of one stream can share one read of its KV [H: kernel design] | as D4, D5 |
| S5 | Arithmetic: 128 rows x 10.8 GFLOP = 1.38 TFLOP | | 2.96 at the BF16 peak; 1.5 [E] with native FP4 and FP8 expert instructions |
| S6 | Verify, accept, rollback, launches | | 0.5..1 [E] |

| Streams, context | Floor ms (S5 overlaps .. S5 adds) [C] | vLLM with the draft model, ms per round [M] | % of floor | Tokens per round [C from M] | Aggregate tokens/s now [M] |
|---|---|---|---|---|---|
| 1, 0.65K (8 rows: 51.6 experts) | 10.6 .. 10.8 | 12.4 | 115..117 % | 2.9 | 236 |
| 4, 0.65K (32 rows) | 19.6 .. 20.3 | 19.9 | 98..102 % | 3.1 | 616..632 |
| 8, 0.65K (64 rows) | 22.2 .. 23.7 | 23.4 | 99..105 % | 2.7 | 933..942 |
| 16, 0.65K (128 rows) | 23.2 .. 26.2 | 28.1 | 107..121 % | 2.7 | 1,479..1,548 |
| 16, 19K | 29.8 .. 32.8 (KV shared per stream) | 33.6 | 102..113 % | 3.0 | 1,418 |

The round time is the time between two SSE chunks of one stream. Tokens per round = aggregate rate x round time / streams.

## 4. Phase: prefill

| # | Node | operations per token [C] | floor |
|---|---|---|---|
| P1 | Expert arithmetic: 48 applications x 8 experts x 2 x 7.96M weights | 6.11 GFLOP (5.60 NVFP4, 0.51 MXFP8) | 13.1 us at the BF16 peak; 3.5 us with native FP4 and FP8 instructions |
| P2 | Dense projections: 26.8M weights per application x 2 x 48 | 2.58 GFLOP | 5.5 us |
| P3 | Attention, local windows: 24 heads x 128 x 1,024 x 4 x 40 applications | 0.50 GFLOP | 1.1 us |
| P4 | Attention, global: 24 x 128 x 4 x 8 applications x mean context | 98.3 kFLOP x context: 4.1 GFLOP at a mean context of 41.5K (prompt of 83K) | 8.7 us |
| P5 | Weight bytes of one chunk: all weights one time | 19.5 GB per chunk: 12.7 ms; 1.5 us per token at 8,192 tokens per chunk | max with P1..P4 [H] |
| P6 | KV writes: 32,768 B per token global, plus the window ring | 0.02 us per token | - |
| P7 | Tokenise, admission, chunk schedule | not measured | 0 [E] |

| Case | Floor [C] | Generic engines [M] | % of floor |
|---|---|---|---|
| One prompt of 83K tokens, cold (tokens/s = prompt tokens / time to first token) | 28.4 us per token = 35.2K tokens/s (BF16 activations); 18.9 us = 53K tokens/s (native FP4 and FP8) | 15.3K (both engines; 10.8K in the first vLLM run, which contains JIT time) | 43 % of 35.2K; 29 % of 53K. Both engines use the native FP4 path for the experts on this card, so 53K is their floor |
| 16 prompts of 83K tokens, cold, aggregate | same per token | 13.5K..15.7K | 38..45 % of 35.2K; 25..30 % of 53K |
| Short prompts (0.65K..6.8K) | 19.7 us = 50.8K tokens/s (BF16); 10.2 us = 98K (native) | not usable: the time to first token contains JIT compilation of the first use of each shape | - |

## 5. Capacity: KV pool

| Item | Value |
|---|---|
| Allocatable device memory | 94.38 GiB [M] |
| Weights on the device: main file without vision tower (lazy) and without embedding table (host) | 16.73 GiB [C] |
| Draft model | 0.59 GiB [C] |
| Scratch for 128 rows and one prefill chunk | 1.0 GiB [E] |
| Per stream: local window ring 160 MiB + convolution state and its backup about 8 MiB | 2.6 GiB at 16 streams [C] |
| Left for the global KV pool | 73.5 GiB [C] |
| Tokens at BF16, 32,768 B per token (36,864 B if the draft model keeps one global cache of its own [H]) | 2.41M (2.14M) [C] |
| Tokens with an FP8 KV cache (changes the output) | 4.3M .. 4.8M [C] |
| vLLM: reported pool; KV memory | 466,265 tokens (plain), 403,063 (with draft model); 66.5 and 65.0 GiB [M]. The value is a planner bound: 16 x 83K tokens ran together in the plain run [M] |
| SGLang: reported pool | 1,251,072 tokens full-length, 125,056 window tokens; 57.3 GB [M] |

## 6. Work per goal unit (candidates that reduce the work)

| Parameter | Now (generic engine) | Candidate | Bound (arithmetic) | Resource cost | Quality rule | Smallest test |
|---|---|---|---|---|---|---|
| Accepted tokens per round | 2.7..3.1 with 7 draft tokens [C from M] | More rows per stream when streams are few (16 rows per stream at 8 streams); tree drafts (2 candidates at the first positions) | The round cost stays 22..26 ms from 64 rows to about 256 rows; each +1 accepted token per stream at 16 streams is +570..700 tokens/s [C] | Scratch per row; draft model time | Exact by construction (verified speculation) | Acceptance against draft width on recorded target logits, offline |
| KV bytes read per round at long context | 32,768 B x context x streams | One read per stream for all its rows; FP8 KV | 83K x 16: 28.4 ms -> 14.2 ms with FP8 | none; FP8 doubles the pool | Shared read: inside the rule. FP8: changes the output | Attention kernel alone, 1 and 8 rows per stream |
| Distinct experts per round | uniform bound 82 of 128 at 16 rows [H] | none inside the rule | - | - | - | Count the routed experts of 16 real streams |
| Embedding table on the device | 0.86 GiB | Host memory (16 rows per round over a 56.9 GB/s link) | +28K pool tokens | 0.1 ms per round [E] | inside the rule | - |
| Prefill chunk size | 8,192 tokens | Larger chunk until the weight bytes are hidden | 1.5 us per token at 8,192 | Scratch memory | Changes the split of the prompt: fixed per configuration | Sweep |
| Activation format in the experts | FP4 and FP8 activations, native instructions (both generic engines on this card) | BF16 activations with decoded weights | Prefill expert arithmetic 3.5 us (native) against 13.1 us (BF16) per token | none | Owner decision 4 in the contract | Logit distance of the two paths on a fixed set |

## 6a. Whole-pipeline ranking

| Rank by recoverable gap | Node or candidate | Now -> reachable at most | Under the quality rule? |
|---|---|---|---|
| 1 | Prefill arithmetic (P1..P4) | 15.3K -> 35K tokens/s (83K prompt, BF16 activations); 53K with native instructions | yes for BF16; native: owner decision |
| 2 | KV pool layout (rival bar corrected to about 1.5M, section 10) | 0.40M..1.25M -> 2.1M..2.4M tokens | yes |
| 3 | Accepted tokens per round (speculation width at 8..16 streams) | 1,480..1,550 tokens/s at 16 streams -> about 2,100 at 3.0 tokens per round on a 23 ms round, more with wider drafts [C] | yes |
| 4 | Decode round at 1..8 streams (D1..D3, D7) | 148 -> 271 (1 stream); 399 -> 567 (4); 620 -> 748 (8) tokens/s, plain | yes |
| 5 | KV read at long context (D5, S4) | 16 x 83K: 44 ms -> about 30 ms with one read per stream in speculative rounds; -> 16 ms more with FP8 | shared read yes; FP8 no |
| 6 | Speculative round at 16 streams (S1..S6) | 28.1 -> 23.2..26.2 ms | yes |
| 7 | Plain decode round at 16 streams | 17.1 -> 15.9 ms or lower | yes; small |

## 7. Port or rewrite (decision)

Decision: **write a new compute core for this target and port the periphery of the RTX 4060 Ti engine.**

Facts behind the decision (code study of `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/`, 2026-12-09):

- The 4-stream limit is in fixed-size arrays of the runner, the draft code and the kernel argument structures (about 300 places). The kernels are tuned for 1 to 32 rows and for a card where each byte from device memory is the limit at every row count. On this card a round has 16 to 256 rows and the limits are different (sections 2 to 4).
- The fast kernels are for the re-quantised weight formats of the 16 GB card. BF16 dense weights have only a generic prefill kernel, MXFP8 experts have no kernel for a small row count, and the KV cache has no BF16 format.
- The only native FP4 kernel pair is for prefill, quantises the activations, and was never run on hardware.
- Reusable with small changes (about 14K lines): tokenizer, configuration, container format and loader (a pass-through profile for BF16 dense weights is needed), prefix and disk cache logic, protocol and request-log code, the CPU-only tests. All Windows calls have POSIX branches; a Linux build was never run.
- Reusable after a port (about 25K lines): HTTP server and scheduler, CLI test modes (`--ctx-only`, `--test-dspark`, `--kld-corpus`), profiler and launch counters, the reference kernels as a correctness check.
- New (replaces about 30K lines): model runner for N streams and M rows, draft and verify rounds for up to 16 streams, grouped expert kernels for 16 to 256 rows, BF16 dense kernels, BF16 KV attention, memory layout and pool sizing for 94 GiB.

## 8. Not measured / uncertain

1. Distinct experts per round with real streams. The uniform bound is too high at least at long context (rows 5 and 6 of section 2 are below 100 %). First measurement of the next step.
2. Per-node times of the generic engines (only round totals were measured).
3. Whether the KV reads of the generic engine at long context are the limit as computed (the totals agree with the byte count, which supports it).
4. The acceptance of wider drafts.
5. Prefill of short prompts without JIT time.
6. The scratch memory of the new core (1 GiB is an estimate).
7. Each number is from one run. Run-to-run noise was not measured.

## 9. Correction of 2026-12-09, about 09:30 UTC: measured distinct experts (plain decode)

Measured with a hook in the generic engine vLLM (plain decode, 100 to 255 rounds per cell, 256 tokens per stream, different text per stream; tool `tools/meas/`, one run per cell) [M]. Mean number of distinct experts per layer application, of 128:

| Rows per round | chat 0.65K | code 6.8K | agent 19K | agent 83K | uniform routing (section 1) |
|---|---|---|---|---|---|
| 4 | 24.8 | 24.7 | 22.5 | 23.0 | 29.1 |
| 8 | 38.5 | 38.0 | 35.3 | 34.8 | 51.6 |
| 16 | 57.7 | 54.9 | 49.8 | 50.6 | 82.4 |

- At 16 rows the real expert bytes are 60 to 70 % of the uniform value: 11.4 to 13.3 GB per round, not 18.9 GB [C from M]. The first 6 layers use more experts (61 to 66 at 16 rows) than the looped layers (47 to 59).
- Corrected floor of one plain round at 0.65K context [C]: 4 streams 6.42 ms, 8 streams 8.75 ms, 16 streams 12.2 ms. The generic engine is at 158 %, 149 % and 140 % of these floors (10.13, 13.00 and 17.09 ms [M]). At 16 streams x 19K context: floor 17.5 ms against 22.0 ms (126 %); at 16 x 83K: 39.5 ms against 44.0 ms (111 %).
- This replaces conclusion 1 of section 0 and rows 4 to 6 of the table in section 2: plain decode at 16 streams is not at the floor; about 29 % of the round time is recoverable at short context, and less at long context, where the KV bytes are the largest part.
- Not measured yet: the same count for speculative rounds (rows = streams x 8). Section 3 still uses the uniform value, which is an upper value. The hook has an internal check against the routing kernel output that did not agree; the meaning of that check is not resolved, so these counts have this limit.
- Run-to-run noise of the generic engine [M, 5 repeats, tool `tools/meas/a_noise_chain.sh`]: round time p50 0.1 to 2.7 % (plain) and 0.8 to 4.6 % (draft model); aggregate rate with the draft model 4 to 23 % at 4 to 16 streams, because the accepted tokens change with the text. Working thresholds for this target: a decode change counts only above 3 % of the round time (about twice the larger plain range is 5 %; use 5 % for one run per side, 3 % with 3 runs per side); judge speculative changes on round time and accepted tokens per round, not on the aggregate rate of one run.
- Cold prefill of short prompts in the generic engine, without JIT time [M]: 21K to 23K tokens/s for prompts of 6.8K to 19K tokens (15.3K for 83K prompts).

## 10. Correction of 2026-12-09, about 21:00 UTC: speculative rounds, draft step, prefill bytes

Sources: the same hook as section 9, run with the draft model (one run per cell, 256 new tokens per stream, 89 to 172 rounds per cell); host computation for the product path. The route check of the hook was valid in all measured decode rounds (81,600 layer applications, 0 mismatches) [M]; this closes the limit named in section 9.

Mean distinct experts per layer application in speculative rounds, of 128 [M]:

| Streams | Rows | chat 0.65K | code 6.8K | agent 19K | uniform routing |
|---|---|---|---|---|---|
| 1 | 8 | 30.1 | 28.9 | 28.8 | 51.6 |
| 4 | 32 | 65.7 | 65.1 | 56.2 | 111.8 |
| 8 | 64 | 82.8 | 79.7 | 71.5 | 125.9 |
| 16 | 128 | 97.7 | 94.7 | 81.0 | 128.0 |

- The real count is 0.49 to 0.76 of the uniform value. Expert bytes per speculative round at 16 streams: 18.6 to 22.5 GB, not 29.4 GB [C from M]. Expert floor at 1,536 GB/s: 12.1 to 14.7 ms at 16 streams, 10.7 to 12.4 ms at 8 streams [C]. This replaces the uniform value in section 3.
- At 83K context no round with all 8 or 16 streams was measured (the generic engine held at most 6 streams at memory fraction 0.60).
- Node S3 (draft step) was too low. One draft step reads the block weights (0.64 GB), the unembedding for the base logits (0.92 GB) and the folded head 7 times (0.72 GB): 2.17 to 2.28 GB (the source gives the total 2.17 GB, and its three parts sum to 2.28 GB; not resolved), floor 1.41 to 1.48 ms at 1,536 GB/s, not 0.41 ms [C].
- Node P5 (prefill experts) was wrong in words. The expert weight bytes of one prefill chunk are 29.4 GB, because the looped layers are read 3 times; it is not "all weights one time" [C]. At a chunk of 256 rows the expert node is bound by these bytes (floor 19.2 ms per chunk); it becomes compute-bound at about 1,370 rows per chunk [C].
- Scratch memory of the product path: 355,928 B per chunk row [C from the plan in `src/engine/fast_plan.hpp`]. This replaces the 1 GiB estimate of section 8, item 6, for chunks up to about 3,000 rows; a chunk of 8,192 rows needs 2.7 GiB.
- Pool size with these numbers [C]: 2,382,848 tokens at 16 streams with a chunk of 4,096 rows; 2,118,144 tokens if the draft model keeps its own global cache (36,864 B per token).
- Corrections from the independent review of 2026-12-09 (measurement side): (a) the best rival prefill of one 83K prompt is 16,274 tokens/s (vLLM with the draft model), not 15.3K (plain vLLM); the prefill bar is 16.3K at 83K and 21K to 23K at 6.8K to 19K prompts [M]. (b) The pool of vLLM in section 5 (0.40M to 0.47M tokens) is a planner value; its own log shows 16 streams x 83,387 tokens running at 88 % of its KV cache, so its real pool is about 1.5M tokens at memory fraction 0.93 [C from M], and more at a higher fraction (not measured). The pool bar for this engine is therefore above 1.5M tokens, not 1.25M. (c) The plain-decode floors of section 9 are 1.5 to 4 % lower than a recomputation from the same expert counts; this makes percent-of-floor values slightly worse, not better. (d) The memory read rate of 1,536 GB/s is a device-memory rate; reads of 256 to 512 MiB that repeat reach 1,762 to 1,864 GB/s through the L2 cache, so a byte floor for small repeated reads is not a strict floor.
- In-situ state of the product path at commit 7be68a1 [M, clean, one chunk at position 0, expert weights `exact`, all fast switches on, 3 runs]: prefill chunk 64.4 / 215.1 / 408.9 / 906.6 ms at 256 / 2,048 / 4,096 / 8,192 rows (3,975 / 9,521 / 10,017 / 9,036 tokens/s); one decode round of 1 row 34.6 ms at context 256 and 85.5 ms at context 8,192. With the default weight definition `hf` the NVFP4 experts run the reference kernels: 253.3 / 570.1 / 2,007.2 ms at 256 / 2,048 / 8,192 rows. Largest nodes at 2,048 rows (`exact`): attention 60.5 ms, expert gate/up 58.3, attention projections 36.1, expert down 27.2, controllers 16.2.
