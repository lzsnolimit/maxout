# Node P2: the prefill chunk outside the GEMM kernels (idea log and state, 2026-12-09)

Engine for one NVIDIA RTX PRO 6000 Blackwell 96 GB and Inkling 2 Mini. This file is the record of node P2: the work of one prefill chunk that is not inside the three GEMM kernel families (dense, NVFP4 experts, MXFP8 experts; node P1). Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. All times are in situ (the real engine, real token ids, one chunk at position 0) unless a line says another thing. "Clean" means: no other compute process was on the card before and after the run. Baseline ("base") is the stage-2 code with the fast GEMM kernels on and the P2 switches off; "fast" has the P2 switches on. Both are the same binary.

The measured tree is the repository state of 19:15 UTC plus the files of this node. The repository changed after that time (expert weight definition, new GEMM kernels). Section 9 says what was checked on the newer tree.

## 1. State and limiting factor

- Limiting factor of the chunk outside the GEMM kernels, before: the reference attention kernel. Its value loop makes one function call (a 64-bit modulo) per key: 223 instructions per 4 FMA [M, machine code]. It was 68.8 % of the chunk at 2,048 rows and 83.0 % at 8,192 rows [M, clean].
- Now: the attention is 2 kernels and takes 60.2 ms of 315.5 ms at 2,048 rows and 409.7 ms of 1,237.0 ms at 8,192 rows [M, clean]. It runs at 15 to 16 % of the FP32 FMA peak of the card [C from M]. The logit kernel waits for key loads: with more warps on one key stream it is faster (section 4, ideas 6 and 10). This is still the limiting factor of the node.
- Target of the task: the chunk outside the GEMM kernels below 20 % at 2,048 and 8,192 rows. **Not reached: 31.0 % at 2,048 rows and 46.1 % at 8,192 rows** (before: 75.3 % and 87.3 %). At 256 rows: 18.9 % (before 27.7 %) [M, time mode, section 2].

## 2. Timeline of one chunk, before and after

One clean batch (20:52 to 20:58 UTC), final build. "Wall" is the minimum of 6 to 9 repeats in 2 to 3 cycles base, fast, base, fast, with no profiler (the repeats agree within 0.1 %). "Kernels" is the sum of all kernel times with a synchronisation before and after each launch (measurement shim); the sum agrees with the wall within 9 % at 256 rows and within 3 % at 2,048 and 8,192 rows.

| Rows | Wall base, ms | Wall fast, ms | Ratio | Prefill tokens/s fast | Kernels base / fast, ms | GEMM kernels base / fast, ms | Other kernels base | Other kernels fast |
|---|---|---|---|---|---|---|---|---|
| 256 | 122.43 | 108.97 | 1.12 | 2,349 | 132.92 / 119.37 | 96.06 / 96.81 | 36.85 ms (27.7 %) | 22.56 ms (18.9 %) |
| 2,048 | 896.17 | 315.49 | 2.84 | 6,492 | 906.12 / 323.49 | 223.69 / 223.35 | 682.43 ms (75.3 %) | 100.14 ms (31.0 %) |
| 8,192 | 5,357.82 | 1,236.97 | 4.33 | 6,623 | 5,499.65 / 1,236.41 | 696.91 / 667.01 | 4,802.74 ms (87.3 %) | 569.40 ms (46.1 %) |

All [M]. Clean, except the time-mode run "fast, 8,192 rows": a process of another worker started near its end (flag "disturbed"); its kernel sum (1,236.41 ms) agrees with the clean wall (1,236.97 ms). Decode round of 1 row after the chunk of 256 rows: 96.5 ms base, 95.6 ms fast [M, clean] (the attention of a chunk below 32 rows stays on the reference kernel).

Kernels outside the GEMM families, ms per chunk [M, time mode, same batch]:

| Kernel (launches per chunk) | 256 base | 256 fast | 2,048 base | 2,048 fast | 8,192 base | 8,192 fast |
|---|---|---|---|---|---|---|
| attention: `k_attn` (48) -> logits + values (96) | 15.41 | 4.11 | 623.75 | 60.16 | 4,554.81 | 409.69 |
| relative logits (48) | 1.95 | 1.21 | 12.32 | 3.46 | 48.09 | 17.94 |
| q and r clip (96) | 3.24 | 1.22 | 8.95 | 1.82 | 31.91 | 6.06 |
| short convolution + state: (192 + 192) -> 192 | 3.70 | 3.35 | 6.32 | 4.81 | 23.09 | 10.01 |
| SwiGLU (48) | 0.92 | 0.98 | 5.20 | 3.87 | 21.91 | 15.98 |
| block mix `k_mix` (119) | 3.25 | 3.26 | 9.33 | 9.28 | 39.00 | 36.67 |
| blend + norm `k_blend_norm` (96) | 1.41 | 1.42 | 3.09 | 3.10 | 28.40 | 24.49 |
| K/V finish `k_kv_finish` (48) | 2.05 | 2.06 | 4.37 | 4.39 | 18.08 | 17.65 |
| pair norm `k_pair_rms` (96) | 1.19 | 1.20 | 3.58 | 3.59 | 18.90 | 15.00 |
| expert combine `k_combine` (48) | 0.55 | 0.55 | 2.18 | 2.19 | 13.31 | 12.26 |
| router top-8 `k_route` (48) | 2.72 | 2.74 | 2.71 | 2.71 | 3.56 | 2.70 |
| cache write `k_kv_write` (48) | 0.44 | 0.45 | 0.60 | 0.73 | 1.59 | 0.88 |

The rows below "SwiGLU" are reference kernels in both columns (their differences are run-to-run changes of the time mode).

## 3. Launches, synchronisations and copies per chunk [M, shim, count mode]

| | Base | Fast |
|---|---|---|
| Kernel launches | 2,009 | 1,865 (-192 state updates, +48 for the second attention kernel) |
| Host time inside all launch calls | 3.7 ms (1.9 us per launch) | 3.5 ms |
| Copies host to device (blocking calls) | 338 (1.3 MB at 256 rows, 9.9 MB at 2,048, 39.5 MB at 8,192) | 338 |
| Copies device to host (blocking calls; each one waits for all earlier kernels) | 48 (routed expert ids: 8 x rows x 4 B each) | 48 |
| Copies device to device (asynchronous) | 7 | 7 |
| Explicit device synchronisations | 1 (end of the chunk) | 1 |
| Time of all copies with an idle device (time mode) | 1.05 ms (256), 1.42 ms (2,048), 9.67 ms (8,192) | same |
| Device allocations inside a chunk | 0 | 0 |

The host round trip of the expert plan (48 per chunk: copy of the ids, host sort, 3 copies back, then the tile lists of the expert GEMM) is not changed. Bound of its cost [C from M]: the router node is 6.5 ms (256 rows), 8.1 ms (2,048) and 13.5 ms (8,192) with its GEMM (about 2 to 3 ms [E]) and `k_route` (2.7 ms); so the copies and the host sort are at most about 1.5, 3 and 8 ms per chunk: 1.4 %, 1.0 % and 0.6 % of the fast chunk. It was not built for this reason (idea 13). It is necessary for a recorded launch graph and for decode rounds (48 blocking points per round).

## 4. Idea table

Before -> after is in situ, same batch, ms per chunk; "time mode" values are kernel times from the table of section 2. Output identical: "yes" = compare mode (section 7), 0 different values.

| # | Idea | Before -> after | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 1 | Attention V0: one warp per (row, KV group); lane = 4 keys x 3 heads; logits in shared memory | chunk at 8,192 rows 8,505..9,141 -> 3,660..3,786 [M, disturbed] | yes (288 compare runs x 3 sizes) | 0 | replaced by 2: logits of more than 1,024 keys need the scratch, 14 KB of shared memory per warp gives 7 warps per SM |
| 2 | Attention V1: two kernels. Logits: lane = one query, all lanes read the same key. Values: lane = 4 value dimensions x 3 heads, no 64-bit modulo, key rows as 3 contiguous runs | attention at 2,048 rows 622.9 -> 70.1; at 8,192 rows 4,469.5 -> 512.5 [M, clean, profiler nodes, build 4] | yes | 96 floats per chunk row (row maxima) | adopted |
| 3 | Slices of rows so that the logits of one slice stay in the L2 cache | attention at 2,048 rows: 194 (no slices) -> 650 (24 MB slices) -> 2,408 (8 MB slices); chunk at 8,192 rows 1,817 -> 16,760 [M, disturbed, 1 run each] | yes | 0 | rejected, removed: a slice gives the logit kernel too few warps (one warp per head and 32 rows) |
| 4 | Short convolution: thread = channel, loop over 32 rows, taps and the last 3 inputs in registers, state update in the same launch | time mode: 3.70 -> 3.35 (256), 6.32 -> 4.81 (2,048), 23.09 -> 10.01 (8,192) | yes (2,304 compare runs per size, output and state) | 0 | adopted; -192 launches per chunk |
| 5 | SwiGLU: thread = column, loop over 16 rows, one 4-byte load for gate and up | 0.92 -> 0.98 (256), 5.20 -> 3.87 (2,048), 21.91 -> 15.98 (8,192) | yes (288 runs per size) | 0 | adopted (no gain at 256 rows: inside the noise) |
| 6 | Logit kernel with 4 warps per (head, 32 rows) that share the queries and split the keys; 16-byte loads | attention at 2,048 rows: 80.1 (2 warps) / 69.9 (4) / 62.5 (8) [M, clean, build 6]; final build: 73.6 (4) / 66.4 (8) / 59.6 (16) / 61.2 (32); at 8,192 rows: 530.4 (4) / 492.9 (8) / 410.2 (16) / 396.4 (32) | yes; the output does not depend on the warp count (host test, and compare mode with 16) | shared memory per CTA: 12 KB | adopted with 16 warps (`MX_FAST_ATTN_WARPS`, 1..32). 32 warps: -1.3 % of the chunk at 8,192 rows, +0.6 % at 2,048 rows: not the default |
| 7 | Expert combine: thread = column, loop over 8 tokens | time mode: 0.555 -> 0.679 (256), 2.20 -> 2.29 (2,048), 12.29 -> 12.39 (8,192) [M, clean, build 4] | yes | 0 | rejected, removed: no gain. The reference kernel is at 116 % of its byte floor at 8,192 rows |
| 8 | Cache write with 8-byte copies | 0.447 -> 0.575 (256), 0.62 -> 0.77 (2,048), 0.76 -> 0.80 (8,192) [M, clean, build 4] | by the end-to-end dumps | 0 | rejected, removed: slower, and 0.1 % of the chunk |
| 9 | q and r clip with 16-byte loads and stores; relative logits with thread = distance, 16 projection values in registers, loop over 64 rows | clip 3.24 -> 1.22, 8.95 -> 1.82, 31.91 -> 6.06; relative logits 1.95 -> 1.21, 12.32 -> 3.46, 48.09 -> 17.94 | yes (864 compare runs per size) | 0 | adopted |
| 10 | Value kernel: the weights of 4 keys as one 16-byte load (fewer load instructions) | value kernel at 2,048 rows 31.75 -> 48.65 [M, time mode, builds 4 and 5; the second run disturbed]; attention node at 8,192 rows 512.5 -> 594.0 | yes | 0 | rejected, removed: slower (the run change per key inside the loop stopped the unrolled loop) |
| 11 | Fast attention for a chunk below 32 rows (decode round) | decode round 96.4 -> 98.5 with it, 96.5 -> 95.6 with the reference kernel below 32 rows [M, clean] | yes | 0 | rejected: one lane per row needs many rows. Rule in the launch code |
| 12 | Record the launches of one chunk as a graph | bound [C from M]: all launch calls take 3.5 ms per chunk: 3.2 % at 256 rows, 1.1 % at 2,048, 0.3 % at 8,192; a graph can save at most about 75 % of this | - | - | not built: bound below 1 % at the target sizes, and the expert plan needs a host round trip in each layer application |
| 13 | Expert plan on the device (or one asynchronous copy) | bound: section 3, at most 1.4 % (256), 1.0 % (2,048), 0.6 % (8,192) of the chunk | - | - | not built for prefill; needed for decode rounds and for 12 |
| 14 | Logit buffer for one row (`MX_LOGIT_ROWS`) | memory: 6.13 GiB less at a chunk of 8,192 rows [C]; no time change | same output; an error when a call asks for more rows | saves memory | adopted as an option (default: the reference size). Needed to run 8,192 rows below 30 GiB |

Stop reason: the deadline of the task. The next idea is in section 5.

Ideas outside the quality rule: none was built. One was seen: the attention dot product with the BF16 tensor-core instruction (467.6 TFLOPS against 106.8 for FP32 FMA [M, hardware README]) changes the order of the sum inside one dot product, so the logits can change in the last bits. Estimate [C]: floor of the dots 4.4 times lower. Reported here only.

## 5. What remains, ranked, with floors (fast path, ms per chunk)

Floors: FP32 FMA peak 53.4e12 FMA/s; memory 1,536 GB/s [M, hardware README]. FMA count of the attention [C]: 256 per (row, head, key); keys per row = min(row + 1, 1,024) in 40 local applications and row + 1 in 8 global applications (chunk at position 0): 4.90e11 at 2,048 rows, 3.58e12 at 8,192 rows.

| Rank | Part | 2,048 rows: now / floor | 8,192 rows: now / floor | Limit now | Next step |
|---|---|---|---|---|---|
| 1 | Attention (2 kernels) | 60.2 / 9.2 [C] (656 %) | 409.7 / 67.1 [C] (611 %) | logits: key loads (idea 6 and section 6); values: 29 to 31 instructions per key and 4 loads per 12 FMA | keys and values of the chunk range as FP32 in a staging buffer (vector loads, no unpack: about 1.3 instructions per FMA [C] against 2.6 to 3.1 now [M, machine code]); the 3 heads of one KV group in one CTA so that 3 times more warps read one key stream; weights and their sum in the logit kernel so that the scratch is written one time |
| 2 | Block mix `k_mix` | 9.3 / - | 36.7 / about 13 [E] | about 100 barrier steps per row (2 tree sums per source) | one pass for all sources; tree sums with warp shuffles in the same order (exact) |
| 3 | Blend + norm, pair norm (controllers) | 6.7 / - | 39.5 / 35.3 [C] (112 %) | memory at 8,192 rows: FP32 mixes of 9,216 B per row are read and written | only less data helps: join the pair norm with the mix that makes its input |
| 4 | Relative logits + clip | 5.3 / - | 24.0 / 15.7 [C] (153 %) | memory: 49 KB per row written, then read by the attention | compute the relative logit inside the logit kernel (16 FMA per key more, no buffer) |
| 5 | K/V finish | 4.4 / 0.5 [C] | 17.6 / 2.1 [C] (840 %) | one thread per (row, head) with 2-byte loads | 16-byte loads as in the clip kernel |
| 6 | SwiGLU, combine | 6.1 / - | 28.2 / 24.8 [C] (114 %) | memory at 8,192 rows | join SwiGLU with the end of the gate-up GEMM (a file of node P1) |
| 7 | Short convolutions | 4.8 / - | 10.0 / 9.2 [C] (109 %) | memory at 8,192 rows | at the floor |
| 8 | Router top-8, cache write | 3.4 | 3.6 | fixed time per launch (57 us for `k_route`) | counts only for small chunks and decode |
| 9 | Host round trip of the expert plan | at most 3 [E] | at most 8 [E] | 48 blocking copies | device plan (idea 13) |

Byte floors [C]: bytes read and written one time per chunk / 1,536 GB/s. Per row and layer application: SwiGLU 55.3 KB, combine 41.5 KB, short convolutions 35.8 KB, blend 41.5 KB (2 calls), pair norm 27.6 KB (2 calls), relative logits 49 KB written (the read is in the attention), clip 12.3 KB, K/V finish 8.2 KB. A "-" at 2,048 rows: the buffers of one layer application (18.9 MB each) stay in the L2 cache of 128 MiB, the measured time is at or below the byte floor of device memory, so that floor is not a bound there.

With the attention at its FMA floor and nothing else changed, the part outside the GEMM kernels would be 18.0 % of the chunk at 2,048 rows and 25.4 % at 8,192 rows [C]. So the target at 8,192 rows needs the attention near its floor and also less data in rows 2 to 6. The GEMM kernels (node P1) are 223 ms and 667 ms now; when they get faster, the same times outside them are a larger share.

## 6. Limiting-factor work on the attention (what was measured)

- Machine code [M, cuobjdump of build 2]: reference `k_attn`: dot loop 56 instructions per 16 FMA; value loop 223 instructions per 4 FMA with 4 calls (the 64-bit modulo of the ring slot is evaluated for each key). New value kernel: 114 to 124 instructions per 48 FMA, no call. New logit kernel (8-byte loads): 100 instructions per 32 FMA, of these 10 loads and about 40 unpack instructions.
- Ablation of the logit kernel at 2,048 rows [M, disturbed period, relative values of one batch]: all key loads from one cache line: the dot loop costs about 50 ms per chunk; real key rows: about 800 ms in that period. The kernel waits for key loads, not for arithmetic.
- More warps per (head, 32 rows) on the same key stream: idea 6. 2 -> 4 -> 8 -> 16 warps: 80.1 -> 69.9 -> 62.5 (build 6) and 73.6 -> 66.4 -> 59.6 (final build) at 2,048 rows [M, clean].
- Rate now [C from M]: 8.1e12 FMA/s at 2,048 rows and 8.7e12 at 8,192 rows: 15 % and 16 % of the FP32 FMA peak.

## 7. Bit identity

Argument, the same for each fast kernel: each output value is made by the statements of the reference kernel in the same order (same `fmaf` chains in the same index order, same places of plain multiply and add, same `expf`, `logf`, `tanhf`, `rsqrtf` calls, one rounding with `f32_to_bf16`). Different are only: which thread makes a value, how operands are loaded (8-byte and 16-byte loads of BF16 values), and for the attention the order of the maximum (a maximum does not depend on the order; the sign of a zero maximum does not change `exp(l - m)` or `m + log(s)`). The translation unit has `-fmad=false` as before.

Checks [M]:

| Check | Cases | Result |
|---|---|---|
| Compare mode (`MX_FAST_CHECK=1`): each fast kernel and then its reference kernel on the same input, compare of all output values on the device | final build, chunks of 256, 2,048 and 8,192 rows at position 0, all 48 layer applications, with 3 decode rounds: per size 144 attention, 2,304 convolution (output and state), 288 SwiGLU, 864 clip and relative-logit compare runs | 0 different values in all runs |
| The same on prefills with many chunks | section 9 | section 9 |
| End-to-end dumps against `MX_REF=1` (`tools/card_stage3.sh`, step 4): top-64 logits of every position, log-sum-exp, last logits, hidden state of the last row after each layer application | 768 tokens in chunks of 256 rows; 2,304 tokens in chunks of 2,048 rows (the second chunk reads the rings after a wrap) | all arrays byte-equal |
| Host test `fast_nodes_emu` (CUDA emulation): fast kernels against reference kernels | 17,924 checks: attention with 1 to 2,148 keys, ring wrap, 1 to 32 warps; convolutions static and dynamic with all addend cases and 1 to 70 rows; SwiGLU; clip with and without tau; relative logits | 0 failed (Mac and the card host) |

Not covered: a context above 8,192 positions; chunk sizes other than those of this table and of section 9; the attention at rows 32 to 255 other than in section 9; non-finite values (a NaN logit takes another way through the maximum in both kernels; not compared).

## 8. Switches, counters, hooks

| Variable | Meaning |
|---|---|
| `MX_REF=1` | all fast node kernels off (with the fast GEMM kernels): the reference path |
| `MX_FAST_ATTN=0` | attention on `k_attn` |
| `MX_FAST_CONV=0` | short convolutions on `k_sconv` + `k_state_update` |
| `MX_FAST_ACT=0` | SwiGLU on `k_swiglu` |
| `MX_FAST_QR=0` | clip and relative logits on `k_l2_clip` and `k_rel_logits` |
| `MX_FAST_ATTN_WARPS=N` | warps of one CTA of the logit kernel, 1..32, default 16; the output is the same for each value |
| `MX_FAST_CHECK=1` | compare mode (slow) |
| `MX_FAST_STATS=1` | one more JSON line (`mx_fast_node_stats`) on stderr when the engine is destroyed: per kernel on, calls, launches, fallbacks by reason (switch, shape, align), compare runs, different values |
| `MX_LOGIT_ROWS=N` | rows of the logit buffer (default: one per chunk row) |

Default: all fast node kernels on. A value other than 0 or 1 is an error. The profiler counts each launch of a fast kernel in the node of the call. A call that does not meet the conditions of a fast kernel (shape, alignment, a chunk below 32 rows for the attention) runs the reference kernel and the fallback counter goes up.

Files: `kernels/fast_nodes_attn.cuh`, `kernels/fast_nodes_elem.cuh`, `src/engine/fast_nodes.hpp` (host rules), `src/engine/fast_nodes.cuh` (launch code), `tests/cpp/test_fast_nodes_emu.cpp`, `cmake/p2.cmake`, `tools/card_stage3.sh`. Hooks in `src/engine/ref_engine.cu`, each marked `P2 hook` (the reference statements are not changed; with a switch off or `MX_REF=1` the same statements run): the include; the member `nodes`; the memory plan line and the logit buffer size (`MX_LOGIT_ROWS`); `nodes.init`; a test at the top of `sconv`; an `if` around the two clip launches and the relative-logit launch; an `if` around the attention launch; an `if` around the SwiGLU launch; a row check before the unembedding.

## 9. More checks [M]

Compare mode on prefills with many chunks (final build; the caches, the rings after a wrap and a long global context are read; chunk sizes that are not a multiple of 32):

| Chunk rows | Tokens (chunks) | Compare runs: attention / convolution / SwiGLU / clip and relative logits | Different values |
|---|---|---|---|
| 256 | 4,096 (16 chunks, last one at position 3,840) | 768 / 6,144 / 768 / 2,304 | 0 |
| 1,000 | 3,500 (chunks of 1,000, 1,000, 1,000, 500) | 192 / 1,536 / 192 / 576 | 0 |
| 40 | 600 (15 chunks) | 720 / 5,760 / 720 / 2,160 | 0 |
| 2,048 | 8,192 (4 chunks, context 8,192) | 192 / 1,536 / 192 / 576 | 0 |

`tools/card_stage3.sh` on the final build (the measured tree): PASS. Host tests 11 of 11; compare mode 0 different values at 256, 2,048 and 8,192 rows; both end-to-end dumps byte-equal; timeline at 8,192 rows, clean: 5,358.4 -> 1,237.0 ms.

After the timeline there were 2 edits with no effect on the device code: one comment line in `kernels/fast_nodes_attn.cuh`, and the removal of a switch field that no code read (2 lines of `src/engine/fast_nodes.hpp`). `tools/card_stage3.sh` on this final source (measured tree, 21:12 UTC): PASS. Build with 0 warnings; host tests 11 of 11; compare mode 0 different values at 256, 2,048 and 8,192 rows; both end-to-end dumps byte-equal. Its timeline had other processes on the card: not used.

`tools/card_stage3.sh` on the repository tree of 20:57 UTC with the files and hooks of this node (other nodes had changed it: the default NVFP4 weight definition now runs the reference expert kernels, new GEMM kernels, a sublayer dump): build passes (no warning from the files of this node); host tests 22 of 23 (`fast_nodes_emu` passes; `server_e2e`, a test of another node, fails); compare mode 0 different values at 256, 2,048 and 8,192 rows; both end-to-end dumps byte-equal, with the new array `sub_last`. The script result is FAIL because of the `server_e2e` test only. Its timeline had one repeat and other processes on the card: not used. On that tree the expert GEMMs are slower (reference kernels by default), so the shares of section 2 do not apply to it.

## 10. Hardware facts for other nodes [M unless a label says another thing]

1. A blocking copy or a synchronisation costs about 1 ms when another process computes on the card (time slices), against 8 us alone. The profiler of `mx_ref` (a synchronisation per node) then shows every node 3 to 7 times too long. Compare only runs of one period, and take the minimum of repeats.
2. Two other processes on the card can make a run 2 to 4 times longer while `nvidia-smi` shows no process before and after it. The clean check is necessary, not sufficient: repeats must agree.
3. A direct launch costs 1.9 us of host time in the real engine (2,009 launches: 3.7 ms).
4. A kernel that has one warp per work item and a long serial loop needs enough work items per launch: with 192 CTAs of one warp the launch took as long as one CTA (0.6 ms), whatever the SM count.
5. For a kernel that streams rows from the L2 cache, more warps of one CTA on the same stream were faster than more CTAs on different streams (idea 6) [H for the cause: shared lines in the first-level cache].
6. A 64-bit modulo by a variable inside an inner loop is a function call in the machine code. Compute ring positions as contiguous runs outside the loop.
7. In a clean run the reference kernels with one thread per output value (convolution, SwiGLU, combine, cache write) are within 7 to 16 % of their byte floor at 8,192 rows; a loop kernel does not help there.
