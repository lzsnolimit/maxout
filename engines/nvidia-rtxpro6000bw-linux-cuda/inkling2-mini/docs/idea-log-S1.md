# Idea log of prefill node S1: key scratch with the rows of a round, prefill chunks of 4,096 rows while no stream decodes

Last change: 2026-12-12. Labels: [F] read in the source (file given), [M] measured (document given), [C] computed, [E] estimate, [H] hypothesis.
Name: this is the prefill node S1 of batch 4. The "node S1" in `src/spec/` and in `BatchEngine` is the sampled speculative round; it is another node.
State: built and checked on the host. NOT run on the card. The numbers of sections 1 and 4 are predictions until the card script has run.

## 1. Mechanism and prediction (written before the build)

Part (a), memory. The attention key scratch of the multi-stream engine has `rows x 24 heads x maxkeys x 4 B`, and `rows` was the largest prefill chunk (`src/engine/batch_engine.cuh`, `core.n1.scratch_rows = max_rows`). The default prefill kernels of attention definition 2 do not read it (section 2). The scratch now has the rows of the largest round when only these kernels can run a chunk of 32 rows or more.
- Goal cell (16 slots x 92,160 positions, verify rounds of 128 rows, chunk 2,048): 2,048 rows = 18,119,393,280 B = 16.875 GiB before; 128 rows = 1,132,462,080 B = 1.055 GiB now; 15.82 GiB less [C].
- No time effect is predicted: no kernel and no launch changes.

Part (b), time. While no stream decodes, a prefill chunk has `MX_S1_CHUNK` rows (default 4,096). The one mechanism is the rate of the GEMM kernels, which rises with the rows of a launch.
- Basis [M, docs/idea-log-E2.md and docs/idea-log-P1.md, quoted in the task result of worker H2]: at 8,192 rows the NVFP4 expert kernel runs at 44 % of the tensor-core peak against 35.8 % at 2,048 rows (74.3 -> about 60.5 ms for each 2,048 rows); the dense `wq` projection takes 478 us at 8,192 rows = 119.5 us for each 2,048 rows against 151 to 161 us. A chunk of 2,048 rows at position 0 takes about 167 ms: experts 74, projections 28, local attention 22 to 25, controllers 15, rest 12 [M].
- Prediction at 4,096 rows [C / E: half of the measured step from 2,048 to 8,192 rows]: experts -5 to -7 ms, projections -3 ms, launches below -1 ms: 6 to 10 ms less for each 2,048 rows at positions 0 to 4,095 (4 to 6 % of 167 ms). Confidence: 55 % for 5 ms or more.
- At a long context one effect goes the other way [C from M, docs/idea-log-N7.md]: the far kernels of a global layer take the keys below `pos0 - 1,024` of the chunk. With 4,096 rows the mean number of near keys of a row goes from about 2,050 to about 3,070, and the near kernel needs about 6.3 ms for each 1,000 keys of a chunk of 2,048 rows against 2.0 ms on the far kernels: about +4 ms for each 2,048 rows. Prediction at positions 61,440 to 65,535: 2 to 6 ms less for each 2,048 rows (about 1 to 2 % of about 300 ms). Confidence: 40 % for 3 ms or more.
- Earlier measurement on an older tree with attention definition 1 [M, baselines/RESULTS.md]: agent16k x 16, chunk 4,096 against 2,048: +12 % cold prefill rate (one run each).

## 2. Readers of the key scratch [F]

| Reader | File | Rows that it needs | Rule of this node |
|---|---|---|---|
| Kernels of a decode round and of a verify round (version 1, long context, verify, definition 2) | `kernels/decode_round.cuh`, `decode_attn_long.cuh` (`long_l`), `decode_attn_spec.cuh` (`spec_l`), `decode_attn_v2.cuh` (`v2_scratch`, `v2_fits`) | the rows of the round: each index is below `rows of the round x heads x maxkeys` | the scratch has `max_round_rows` rows or more in each state |
| Reference kernels of a prefill chunk, `k_attn` and `k_attn_v2` | `kernels/ref_kernels.cuh` | one row for each (chunk row, head) | `MX_REF=1` or `MX_FAST_ATTN=0`: chunk rows (reason `kernel`) |
| `k_attn_v2` for a chunk below 32 rows (`kAttnMinRows`) | `src/engine/fast_nodes.cuh`, fallback `shape` | at most 31 rows | the scratch has 32 rows or more (`kS1MinScratchRows`) |
| `k_attn_v2` as the compare run of `MX_FAST_CHECK=1` | `src/engine/fast_nodes.cuh` (`check_on`) | chunk rows | chunk rows (reason `check`) |
| Fast prefill kernels of attention definition 1: `k_fast_attn2`, `k_fast_attn_logits`, `k_fast_attn_values` | `kernels/fast_nodes_attn.cuh`, `fast_nodes_attn2.cuh` | chunk rows | chunk rows (reason `attn_def`) |
| `k_fast_attn3` (`MX_FAST_ATTN3_REG=0`) | `kernels/fast_nodes_attn3.cuh` | chunk rows | chunk rows (reason `kernel`) |
| `k_attn_v2` after another fallback of `FastNodes::attn_v2` (head counts, ring capacity, 32-bit positions) | `src/engine/fast_nodes.cuh` | chunk rows | the plan tests these conditions for the first and the last chunk position of a stream; when one fails: chunk rows (reason `shape`) |
| `k_attn_v2` after the alignment fallback (a buffer that is not 16-byte aligned) | `src/engine/fast_nodes.cuh` | chunk rows | not known when the buffers are sized. The engine stops with the error "attention: the reference kernel needs a key scratch of more rows" (`src/engine/ref_engine.cu`, mark "S1 hook"). The buffers of the engine come from `cudaMalloc` and from the 2 MiB slab layout, so the case is not expected [C] |
| The draft model | `src/spec/draft_batch.cuh` | its own scratch | no change |
| The single-stream engine (`RefEngine`, `mx_ref`, `mx_q1_prefill`, `mx_decode --ref-single`) | `src/engine/ref_engine.cu` | chunk rows | no change (`n1.scratch_rows` = 0) |

Not readers [F]: `k_fast_attn3r`, `k_fast_attn4f`, `k_fast_attn4n`, `k_fast_attn5` (the file heads of `kernels/fast_nodes_attn3r.cuh` and `fast_nodes_attn5.cuh`; `FastNodes::attn_v2` tests the alignment of the scratch only with `MX_FAST_ATTN3_REG=0`).

## 3. Why no output bit depends on the chunk split [F, with the gate that proves it on the card]

1. Attention with keys of the chunk itself: `k_attn_v2` reads a key of the chunk from the chunk buffer and an earlier key from the cache; the block grid is on absolute positions (`kernels/ref_kernels.cuh`, comment of `k_attn_v2`; docs/ARCHITECTURE.md section 4.1 gives byte-equal dumps of the reference kernel for chunks of 256, 64, 37 and 1 rows [M]). Each fast kernel gives the bits of `k_attn_v2`. The cache is written after the attention (`first_row_to_write`), so the ring of 1,024 slots of a local layer serves a chunk of any size (`src/cache/kv_ring.hpp`, host test `kv_ring`).
2. Short convolutions at the chunk edge: a row reads its 3 earlier inputs from the chunk or, before the chunk, from the state (`mxk::conv_x`); the state after a chunk is the last 3 inputs (`k_state_update`); `k_fast_sconv` holds the same 3 values in registers and makes the same FMA chain. The values are equal for each split.
3. Context commit of the draft model (`DraftBatchT::commit`, `src/spec/draft_batch.cuh`): each row is fused, projected and written alone; the local ring gets a row when `position + 1,024 > last position of the call`, so after the last chunk the ring holds the last 1,024 positions for each split; `f_rnn` is a function of the last row only. The commit buffers have `max_rows` rows (the engine gives the rows of the larger chunk).
4. Experts and projections: one row is one GEMM row; the row tiles change with the chunk. The equality for each tile form is the present claim of each fast GEMM kernel (hypothesis H1 of docs/PRODUCT_PATH.md, the card dumps of nodes E2 and Q1 with chunks of 2,048 and 256 rows [M]).
5. Launch grids at 4,096 rows [F]: no grid dimension grows above its limit (the largest: 4,096 in `k_attn_v2`, tile lists of at most 32,768 / 16 + 128 entries). Kernels of this tree ran at 8,192 chunk rows in isolated tests [M, docs/idea-log-E2.md, docs/idea-log-P2.md section 12].
6. Earlier card evidence for moved chunk bounds [M, docs/SERVER.md section 2a]: prefix extension gave the bits of a cold prefill.

Gate on the card (`a_bits` of the card script): traces with the hash of each logit row, chunk 4,096 with speculative rounds against `MX_REF=1` on the single-stream engine at chunk 4,096, against chunk 2,048, and against `MX_S1_SCRATCH=0`.

Limit that the task owner must know: with the larger chunk the split of a prompt depends on the state of the server (a stream that decodes or not). `CONTRACT.md` names "chunk split of the prefill" as a part of the fixed configuration of a comparison. Prefix extension already moves the chunk bounds. The claim of item 4 is thus used by the default path.

## 4. Device memory of the goal cell [C]

Cell: `mx_server --real-engine`, 16 slots x 92,160 positions, draft model, prefix cache, chunk 2,048, limit 93 GiB. Before: 93.08 of 97.9 GiB in use [M, task result].
- Key scratch: -15.82 GiB (section 1).
- Work buffers for 4,096 rows in place of 2,048: 355,928 B for each row (the sum of `RefEngine::Impl::alloc_buffers`; docs/NODE_TABLE.md gives the same value) + 18,432 B (taps of the draft model) + 12,480 B (row maxima and value accumulators of the fast attention) + about 9,250 B (commit buffers of the draft model) = about 396,090 B for each row: +0.76 GiB.
- With the two switches on: about 93.08 - 15.82 + 0.76 = 78.0 GiB. With `MX_S1_CHUNK=0`: about 77.3 GiB. With `MX_S1_SCRATCH=0`: 93.08 GiB (the present path; the larger chunk is then off).
- The KV pool of this cell does not grow by itself: it is `streams x stream_ctx` = 1,474,560 tokens = 45.00 GiB already (`plan_batch_memory`: no more pages can be mapped). The free 15.1 GiB are there for a larger `--stream-ctx`: each position of all 16 streams costs 16 x 32,768 B (pool) + 12,288 B (scratch of 128 rows) + 65,536 B (context of the draft model) + 12,288 B (scratch of the draft step) = 614,400 B, so about 26,000 more positions for each stream (16 x about 118,000 = about 1.89M tokens) [C]. This is a decision of the task owner (the owner's rule: only the total pool counts).

## 5. What is built

- `src/engine/s1_prefill.hpp` (new, host code): the switches, `s1_scratch_why`, `s1_plan`, the counters and their JSON line.
- `src/engine/batch_engine.cuh`, `batch_engine.hpp` (hook blocks "S1 hook"): the plan at the start of `BatchCore`; `scratch_rows` from the plan; `BatchOptions::idle_chunk` (the caller asks for the larger chunk; default false, so the tools do not change); `BatchEngine::idle_chunk()` and `s1_stats()`; `prefill_chunk` takes `max(max_chunk, idle_chunk())` rows.
- `src/engine/ref_engine.cu` (one line): the error when the reference kernel of attention definition 2 gets more rows than the scratch has.
- `src/sched/scheduler.hpp`, `scheduler.cpp`: `SchedConfig::chunk_tokens_idle`, `prefill_chunk_limit`, `prefill_chunk_cost`, three counters. A larger chunk counts as `ceil(n / chunk_tokens)` chunks of `--chunks-per-step` and has at most the tokens of the chunks that the step has left, so the tokens of one step (the time to the next intake and cancel check) do not grow. The larger chunk thus needs `--chunks-per-step` 2 or more (server default 16).
- `src/server/api.cpp`: the new configuration value and the counters in the scheduler statistics.
- `tools/mx_server.cpp`: `BatchOptions::idle_chunk = true`, `chunk_tokens_idle` from the engine, the line `s1_prefill: {...}`.
- `tools/mx_s1_prefill.cpp` (new): the in-situ timing tool. `cmake/s1.cmake` (new) and one include line in `CMakeLists.txt`.
- `tests/cpp/test_s1_prefill.cpp` (new): 262 checks.

Switches (environment): `MX_S1_SCRATCH` (default 1; 0 = the scratch has the chunk rows, the present path, and the larger chunk is off), `MX_S1_CHUNK` (rows, default 4096; 0 = off; at most 16384) and `MX_S1_BUSY` (default 0; section 8). Counters with `MX_FAST_STATS=1`: the line `{"mx_s1_stats": ...}` (plan, reasons `scratch_why` and `chunk_why`, prefill chunks and rows, chunks and rows above `max_chunk`); the fallbacks of the attention kernel by reason are in the line `mx_fast_node_stats` (ATTN); the scheduler statistics have `prefill_idle_chunks`, `prefill_idle_tokens` and `prefill_busy_chunks`.

## 6. Checks and what is not checked

Host [M]: the test `s1_prefill` (switch values, each reader of section 2 as a reason, the plan of the goal cell and of each switch state, the byte counts of section 1, the counter line, the chunk rule of the scheduler with the fake engine: sizes, counters, tokens of a step, equal output tokens); all host tests; a mutation check of the host rules (21 changes, 21 found); the compile check with the CUDA toolkit.

Not checked: every device statement. No kernel ran. The error line in `ref_engine.cu` and the hook lines of `batch_engine.cuh`, `mx_server.cpp`, `api.cpp` and `mx_s1_prefill.cpp` have no host test. Not measured: the time gain, the device memory of the cell, the server path with 16 streams.

## 7. Ideas

| Idea | State | Reason |
|---|---|---|
| Scratch with the rows of a round when no prefill kernel reads it | built | section 1 part (a) |
| The reference kernel in row slices when a chunk falls back with more rows than the scratch | not built | the kernel needs a row offset (a change of the reference kernel, or a copy of it); the only fallback that the plan does not exclude is the alignment one, which the buffers of the engine do not cause. The engine stops with an error |
| Chunk of 4,096 rows while no stream decodes | built | section 1 part (b) |
| Chunk of 8,192 rows | not the default (`MX_S1_CHUNK=8192` works) | +2.27 GiB of buffers at the cell [C]; the near keys of the global layers grow more (section 1); the small FP32 nodes leave the L2 cache [M, docs/idea-log-P2.md section 12] |
| The larger chunk while streams decode | built behind `MX_S1_BUSY=1`, default off | the request names the state "no stream decodes"; section 8 gives the reason for the switch |
| Far limit of the attention for each CTA in place of each chunk | not built (another node) | it removes the near-key loss of section 1 |
| The free memory as pool | not built | the pool of the cell is at `streams x stream_ctx`; a larger `--stream-ctx` is a configuration decision (section 4) |

## 8. A limit of the rule "while no stream decodes", and the switch `MX_S1_BUSY` (proposal of the node)

Read in the scheduler [F, `src/sched/scheduler.cpp` step 4 and step 5]: each chunk goes to the prefilling stream that was admitted first, and a stream decodes from the step of its last chunk. So in a cold start of N prompts only the first stream prefills while no stream decodes. Streams 2 to N prefill while stream 1 decodes, with chunks of `--chunk` rows.
- Effect at the goal cell (16 prompts) [C]: 1 of 16 prompts gets the larger chunk, so the cold prefill of the cell gets about 1 / 16 of the gain of section 1 (about 0.1 to 0.4 % in place of 1 to 6 %).
- The rule "no stream decodes" protects the time between two rounds. The scheduler already bounds that time by `--chunks-per-step` chunks (16), and this node counts a larger chunk as 2 chunks and bounds it by the chunks that the step has left. A step of the first burst has one chunk, so it keeps a chunk of `--chunk` rows. So the larger chunk while streams decode does not add tokens between two rounds [F, host test `s1_prefill`].
- `MX_S1_BUSY=1` (default 0) lets the scheduler send the larger chunk while streams decode too, with these two bounds. It is not a part of the request of this node; the task owner decides. It changes no kernel and no bit rule (section 3 holds for each split). It is not measured.
