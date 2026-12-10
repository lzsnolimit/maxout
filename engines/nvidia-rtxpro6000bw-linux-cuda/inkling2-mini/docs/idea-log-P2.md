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

---

# Part 2 (node N2, 2026-12-09 21:34 UTC to 2026-12-10 00:23 UTC): second round

Part 1 above is not changed. Labels and words as in part 1. All timings of part 2: in situ, the real engine, real token ids, `--expert-weights exact`, one chunk, wall time without profiler unless a line says another thing. Each timing ran under the exclusive card lock. "Clean" in part 2: exclusive lock, the repeats agree, and no other compute process was in the process list (the final batch). "Lock only": exclusive lock and the repeats agree, but another engine held device memory (it did not compute). "Before" is the state of part 1 on the same tree and in the same batch (`MX_FAST_ATTN_FUSED=0 MX_FAST_KV=0 MX_FAST_MIX=0 MX_FAST_CTRL=0`); "now" is the default.

Tree of the measurements: the repository snapshot of 21:47 UTC with the files of this node and a private copy of `src/engine/ref_engine.cu` that has 4 more hooks (section 20). The GEMM kernels of that tree are faster than the ones of part 1 (143.9 ms against 223.4 ms per chunk at 2,048 rows), so the shares of part 2 are not comparable with the shares of part 1.

## 11. State and limiting factor (part 2)

- Targets of the task: the attention at or below 200 % of its FMA floor at 2,048 and 8,192 rows; the time outside the GEMM kernels below 20 % of the chunk at 2,048 rows. **Both are not reached.** Attention: 360 % of the floor at 2,048 rows and 303 % at 8,192 rows (before: 653 % and 615 %). Outside the GEMM kernels at 2,048 rows: 32.0 % (before: 41.0 %) [M, clean, time mode].
- The chunk is 1.16 times faster at 2,048 rows (236.15 -> 204.22 ms, 10,028 tokens/s), 1.31 times at 8,192 rows (980.64 -> 749.66 ms, 10,928 tokens/s), 1.06 times at 256 rows (63.17 -> 59.85 ms) and 2.12 times at 2,048 rows at position 16,384 (650.42 -> 306.80 ms) [M, clean].
- Limiting factor before: the two attention kernels of part 1. Now: still the attention, one fused kernel: 33.06 of 204.2 ms at 2,048 rows. Its dot products run at 41 % of the FP32 FMA peak [C from M, ablation]; the rest of its time is the fill of the shared-memory tiles and the weights (`expf` and the read of the logit scratch). The kernel is limited by the number of warps per SM: with 128 registers per thread 2 CTAs (16 warps) run on one SM; each variant with more registers (1 CTA per SM) was slower (ideas 15, 21). [H] for what limits one warp: the shared-memory load path (16 B loads). The machine code of the inner loops was not read in this round (only instruction counts): a gap.
- With the attention at its floor and nothing else changed, the time outside the GEMM kernels at 2,048 rows would be 43.7 ms = 23.3 % [C]: the 20 % target now needs more than the attention, because the GEMM kernels are faster than in part 1.

## 12. Timeline of one chunk, before and after (one clean batch, 23:57 to 00:14 UTC, final source)

Wall: minimum of 4 to 10 repeats in 2 cycles before, now; the repeats agree within 0.3 % (256 rows: within 2 %). Kernels: time mode of the shim (a synchronisation before and after each launch).

| Rows, position | Wall before, ms | Wall now, ms | Ratio | Tokens/s now | GEMM kernels before / now, ms | Other kernels before | Other kernels now |
|---|---|---|---|---|---|---|---|
| 256, 0 | 63.17 | 59.85 | 1.06 | 4,277 | 51.03 / 50.26 | 23.02 ms (31.1 %) | 18.88 ms (27.3 %) |
| 2,048, 0 | 236.15 | 204.22 | 1.16 | 10,028 | 143.91 / 143.92 | 99.81 ms (41.0 %) | 67.63 ms (32.0 %) |
| 8,192, 0 | 980.64 | 749.66 | 1.31 | 10,928 | 410.22 / 410.29 | 572.02 ms (58.2 %) | 341.05 ms (45.4 %) |
| 2,048, 16,384 | 650.42 | 306.80 | 2.12 | 6,675 | 143.39 / 143.37 | 515.64 ms (78.2 %) | 170.56 ms (54.3 %) |

All [M, clean]. The share is other / (GEMM + other) of the same run. The token ids of the chunk at position 16,384 are the start of the id file again (the file has 16,384 ids); the 8 chunks before it fill the caches and are not timed.

Kernels outside the GEMM families, ms per chunk, before -> now [M, clean, time mode, same batch]:

| Kernel | 256 rows | 2,048 rows | 8,192 rows | 2,048 rows at 16,384 |
|---|---|---|---|---|
| attention (96 -> 48 launches) | 4.17 -> 2.73 | 59.85 -> 33.06 | 412.69 -> 202.97 | 475.76 -> 136.09 |
| block mix (119) | 3.33 -> 2.65 | 9.28 -> 8.47 | 36.35 -> 30.96 | 9.21 -> 8.43 |
| K/V finish (48) | 2.10 -> 0.59 | 4.37 -> 0.82 | 17.39 -> 2.37 | 4.37 -> 0.81 |
| pair norm (96) | 1.24 -> 1.04 | 3.58 -> 3.35 | 14.92 -> 14.38 | 3.57 -> 3.33 |
| blend + norm (96) | 1.45 -> 1.34 | 3.08 -> 2.38 | 25.02 -> 24.83 | 3.06 -> 2.37 |
| relative logits (48), not changed | 1.22 -> 1.20 | 3.46 -> 3.46 | 17.89 -> 17.89 | 3.47 -> 3.46 |
| q and r clip (96), not changed | 1.25 -> 1.21 | 1.84 -> 1.86 | 6.00 -> 6.02 | 1.86 -> 1.85 |
| short convolution (192), not changed | 3.38 -> 3.33 | 4.75 -> 4.75 | 10.01 -> 9.98 | 4.72 -> 4.74 |
| SwiGLU (48), not changed | 1.05 -> 1.03 | 3.82 -> 3.82 | 15.92 -> 15.92 | 3.82 -> 3.81 |
| expert combine (48), not changed | 0.58 -> 0.58 | 2.31 -> 2.30 | 12.15 -> 12.14 | 2.32 -> 2.31 |
| router top-8 (48), not changed | 2.77 -> 2.71 | 2.70 -> 2.71 | 2.71 -> 2.71 | 2.71 -> 2.71 |
| cache write (48), not changed | 0.45 -> 0.45 | 0.73 -> 0.60 | 0.88 -> 0.78 | 0.72 -> 0.60 |

Attention against its FMA floor (256 `fmaf` per (row, head, key) at 53.4e12 FMA/s) [floor C, time M]:

| Rows, position | (row, head, key) triples | Floor, ms | Before: ms (% of floor) | Now: ms (% of floor) |
|---|---|---|---|---|
| 256, 0 | 3.79e7 | 0.18 | 4.17 (2,290 %) | 2.73 (1,500 %) |
| 2,048, 0 | 1.913e9 | 9.17 | 59.85 (653 %) | 33.06 (360 %) |
| 8,192, 0 | 1.399e10 | 67.08 | 412.69 (615 %) | 202.97 (303 %) |
| 2,048, 16,384 | 8.859e9 | 42.47 | 475.76 (1,120 %) | 136.09 (320 %) |

Launches and copies per chunk [M, shim, count mode, this tree]: 1,769 launches before, 1,721 now (-48: one attention launch in place of two); 242 copies host to device, 48 device to host, 7 device to device (the same before and now). Host time inside all launch calls: 3.3 ms.

## 13. Tensor cores and the floor of the attention

Reference lines (`kernels/ref_kernels.cuh`, `k_attn`):

- Score: `for (int dd = 0; dd < 128; ++dd) dot = fmaf(qs[dd], bf16_to_f32(k[dd]), dot);` then `float l = dot * a.scaling;` and `l = l + bf16_to_f32(rel[dist]);`. One score is a chain of 128 `fmaf` in ascending dimension, with one FP32 rounding after each step.
- Value sum: `acc = fmaf(w, bf16_to_f32(v[d]), acc);` in ascending key, with the FP32 weight `w = expf(L[jj] - m)`, and `s += w` in ascending key.

Tensor cores: not possible under the quality rule, for both sums.

1. Score. The operands are BF16, so each product is exact in FP32 (16 significant bits). But the reference rounds after each of the 128 adds, in a fixed order. The BF16 tensor-core instruction (`m16n8k16`, FP32 accumulate) adds 16 products and the accumulator inside one instruction; the order and the rounding inside it are not specified (the host emulation of this repository says so in `tests/cpp/cuda_emu.hpp`, and the GEMM self test of the engine reports a difference between the tensor-core GEMM and the scalar GEMM). The two results are equal for all inputs only when no partial sum is rounded. That needs all 128 products of one score inside one 24-bit window; the model does not guarantee it (a clipped key can hold values of very different size). No proof exists, so no intermediate of the score is provably bit-equal.
2. Value sum. The weight is a full FP32 value (24 significant bits). The tensor-core instruction takes BF16 or narrower operands, so it cannot hold the weight.

So the floor of the attention is the FP32 FMA floor: 256 `fmaf` per (row, head, key) at 53.4e12 FMA/s, plus one `expf` per (row, head, key), which the FMA floor does not count.

## 14. Design of the fused attention kernel (`kernels/fast_nodes_attn2.cuh`)

The two sums are FP32 matrix products with a fixed order of the adds. The kernel is a register-blocked FMA product with tiles in shared memory, as a classic SGEMM kernel:

- One CTA = (KV group, 8 x RW chunk rows), 8 warps, one launch per layer application. A warp owns QW = 3 x RW queries: RW rows x the 3 heads of the KV group (the 3 heads read the same keys and values).
- Pass 1, scores. A lane holds 4 keys; a thread holds 4 x QW chains in registers. The key tile (128 keys; 160 in the shifted mode) and the queries of the CTA go to shared memory as FP32, 32 dimensions at a time: a BF16 value is unpacked one time per tile, not one time per use. Per 4 dimensions a thread makes 4 key loads (16 B each, a different address in each lane) and QW query loads (16 B, the same address in all lanes) for 16 x QW `fmaf`.
- Shifted mode (local layer, each row of the CTA has a full window): row r of a thread reads the keys base + r + n. Each row then reads exactly its own window, and no dot product is thrown away.
- Pass 2, weights and values, 32 keys at a time. The values go to shared memory as FP32. The weights `expf(l - m)` of all queries of the CTA go to shared memory (each thread makes QW of them: the `expf` work is spread over all lanes). Threads 0 .. 8 x QW - 1 add the weights of their query to its sum. A lane holds 4 value dimensions; a thread holds 4 x QW chains. Per 4 keys a thread makes 4 value loads and QW weight loads (same address in all lanes) for 16 x QW `fmaf`.
- The logit scratch is written one time and read one time (8 B per (row, head, key)); the first round wrote it two times and read it two times (16 B). Each CTA has one contiguous region of the scratch: [32 keys][query of the CTA][key]. Pass 2 reads one slice of 32 keys as one block. The reference layout ([row x head][key]) spreads the rows of one CTA over the whole buffer.

## 15. Bit identity of the new kernels

Fused attention kernel, against the statements of `k_attn`:

- Score: the same `fmaf` chain in ascending dimension, start 0 (the chain of one (query, key) pair stays in one register over the 4 tile slices). Then `acc * scaling` and `+ rel[dist]` when `dist < extent`, as the reference.
- Maximum: a maximum does not depend on the order; the sign of a zero maximum does not change `expf(l - m)` or `m + logf(s)` (argument of section 7).
- Weight: `expf(l - m)`, the same call on the same operands.
- Sum of the weights: adds in ascending key, start 0. A weight outside the key range of a query is stored as +0; `s + 0` is `s` for each `s >= +0` (and for NaN), so the sum has the bits of the reference sum.
- Value sum: `fmaf(w, v, acc)` in ascending key, start 0. A key outside the key range of a row makes no `fmaf` (a test per (row, key) in the groups of 4 keys at the ends of the range). A multiplication by a zero weight is not used for this: `fmaf(0, v, acc)` can change the sign of a zero `acc` and gives NaN for an infinite `v`.
- Output: `(acc / s) * sigmoid(gate)`, then `* sigmoid((m + logf(s)) - sink)`, then `f32_to_bf16`, as the reference.
- A row after the last row of the chunk (a partial CTA) is a copy of the last row and stores nothing.

K/V finish: one thread per (row, head, key or value) as the reference; the sum of squares is the same serial sum `ss += v * v`; the same factor expression; only the loads and stores are 16 B wide.

Block mix, pair norm, blend + norm: each per-thread partial sum is the reference chain. The block sum of 256 partial sums has the tree order of `mxk::block_sum` (levels 128, 64, 32, 16, 8, 4, 2, 1): `mix_tree_a` makes the levels 128, 64 and 32 for 32 threads, `mix_tree_b` makes the other levels in one thread. The host test compares the tree with the reference loop on values where the order changes the result. The blend kernel makes the blend value of an element one time and keeps it in a register; the reference kernel makes it two times with the same statements (the translation unit has `-fmad=false`, so both are the same multiply, multiply, add).

## 16. Idea table (part 2)

Before -> after: in situ, same batch, ms. "Lock only" and "clean" as defined at the top of part 2. Output identical "yes": device compare mode, 0 different values.

| # | Idea | Before -> after | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 15 | Fused attention kernel with 4 rows per warp (48 chains per thread) | attention node at 2,048 rows 59.67 -> 54.04; chunk 235.60 -> 229.89 [M, lock only, 6 repeats] | yes | 168 registers per thread: 1 CTA (8 warps) per SM | kept as the switch value `MX_FAST_ATTN_RW=4`, not the default: too few warps per SM |
| 16 | The same kernel with 2 rows per warp (24 chains per thread) | attention 59.67 -> 37.67 (2,048 rows), 409.80 -> 234.84 (8,192), 3.71 -> 3.06 (256) [M, lock only] | yes | 128 registers: 2 CTAs (16 warps) per SM | adopted (default) |
| 17 | 1 row per warp (12 chains, 78 to 86 registers, 2 to 3 CTAs per SM) | chunk at 2,048 rows: 208.69 (2 rows) against 211.20 (1 row); final batch 204.22 against 213.06 [M, clean] | yes | - | killed as the default (switch value 1 stays): more key loads per `fmaf` cost more than the warps give |
| 18 | K/V finish with 16 B loads and stores | 4.37 -> 0.82 (2,048), 17.39 -> 2.37 (8,192), 2.10 -> 0.59 (256) [M, clean, time mode] | yes | 0 | adopted; at 8,192 rows 113 % of its byte floor of 2.1 ms |
| 19 | Block mix: partial sums of all sources in shared memory, 3 barriers for all sums (tree order of `block_sum`) | 9.28 -> 8.47 (2,048), 36.35 -> 30.96 (8,192), 3.33 -> 2.65 (256) [M, clean, time mode] | yes | 13.9 KB of shared memory per CTA | adopted. The gain is small: the barriers were not the main cost of this kernel (part 1 had this as [H]) |
| 20 | Pair norm and blend + norm: 3 barriers per block sum; the blend value is made one time | pair + blend 6.66 -> 5.73 (2,048), 39.94 -> 39.21 (8,192), 2.69 -> 2.38 (256) [M, clean, time mode] | yes | 0 | adopted at 0.4 % of the chunk at 2,048 rows; at 8,192 rows the gain (0.1 %) is at the noise: memory bound there |
| 21 | All loads from device memory of one fill in one group before the stores (a load after a store waits for the loads before it) | 4 rows per warp, same occupancy: chunk 224.90 -> 214.09. 2 rows per warp: 208.69 -> 214.17 [M, lock only] | yes | 2 rows per warp: 158 registers (1 CTA per SM) | killed in this form: the register cost removes one CTA per SM |
| 22 | Fill loads in two groups, weights in groups of 3, and the logit scratch as one contiguous region per CTA (2 rows per warp stay at 128 registers) | attention 37.98 -> 33.06; chunk 208.69 -> 204.27 (2,048 rows) [M, lock only]; final batch [M, clean]: section 12 | yes | no more memory: the regions are in the scratch of the reference path | adopted. Two changes in one test (load groups, scratch layout): their parts are not separated |
| 23 | Touch loads: read one word of each line of the next fill before the arithmetic of the current slice | chunk 204.14 (off) -> 206.80 (on), 2 runs each, agree within 0.1 % [M, lock only] | yes (host test) | 0 | killed, removed: the fills do not wait for the cache miss time of their loads |
| 24 | Key positions as 32-bit values relative to the chunk position | no change of the register count (168 and 128) [M, assembler report]; not timed alone | yes | 0 | kept (simpler index code); no measured gain |
| 25 | Tensor cores for the score or the value sum | - | no (section 13) | - | not built: not bit-equal |
| 26 | Remove launches and host-to-device copies at 256 rows (recorded graph, expert plan on the device) | cost on the critical path about 0.8 ms = 1.3 % of the chunk [C from M, section 18] | - | - | not built: below the 3 % rule of the task |

Stop reason: the deadline of the task. The next ideas are in section 19.

Ideas outside the quality rule: none was built in this round.

## 17. Limiting-factor work on the fused kernel (2,048 rows, 2 rows per warp)

Ablation with the measurement switch `MX_FAST_ATTN_ABL` (parts of the kernel are left out; the output is wrong; chunk wall time against the full kernel in the same batch) [M, lock only, 3 repeats each, repeats agree within 0.2 %]:

| Part left out | Chunk, ms (full kernel: 204.27) | Time of the part, ms |
|---|---|---|
| pass 2 (weights, sums, values) | 189.36 | 14.9 |
| pass 1: the dot products (fills and barriers stay) | 193.00 | 11.3 |
| pass 1: the tile fills after the first one | 197.97 | 6.3 |
| pass 2: `expf` and the read of the logit scratch (weight = 1) | 193.55 | 10.7 |
| pass 2: the value sums | 195.64 | 8.6 |
| pass 2: the fills after the first one (values, weights) | 196.25 | 8.0 |

The parts of one pass overlap (their sum is larger than the pass), so each number is an upper value for its part. Pass 1 is about 18.2 ms (attention with pass 1 only: 18.2 to 18.9 ms).

- Dot products: 2.45e11 `fmaf` in 11.3 ms = 21.7e12 FMA/s = 41 % of the FMA peak [C from M]. Value sums: 2.45e11 `fmaf` in 8.6 ms = 53 % of the peak.
- Instruction counts of the compiled kernel [M, machine code of the card compiler]: 2 rows per warp: 4,881 instructions, of these 2,035 `FFMA` and 228 shared-memory loads. PTX: all tile loads are 16 B loads (`ld.shared.v4.f32`).
- Occupancy [M]: 4 rows per warp, 168 registers, 8 warps per SM: 40.2 ms. 2 rows per warp, 128 registers, 16 warps per SM: 33.1 ms. 1 row per warp, 2 to 3 CTAs per SM: 41.9 ms. So more warps help only when the chains per thread stay.
- The time per (row, head, key) is nearly the same at all sizes: 17.3 ps at 2,048 rows, 14.5 ps at 8,192 rows, 15.4 ps at position 16,384 [C from M]. The floor is 4.79 ps.

## 18. The cases that part 1 did not cover

(a) A chunk that is not at position 0 (2,048 rows at position 16,384; the 8 global applications read 16,385 to 18,432 keys per row):

- Chunk 650.42 -> 306.80 ms; attention 475.76 -> 136.09 ms = 320 % of its FMA floor of 42.47 ms [M, clean; floor C].
- What bounds it: the FMA work and the path of the kernel around it, as at position 0. Evidence [C from M]: the time per (row, head, key) at position 16,384 (15.4 ps) is the same as at position 0 (14.5 to 17.3 ps); a bound by the KV read at the memory rate would make it larger at a long context.
- Floors [C]: FMA 42.47 ms. KV bytes: each key and value row is 256 B per KV group; read one time per layer application they are 18,432 x 4,096 B x 8 global applications + 40 local applications x 3,071 x 4,096 B = 1.1 GB = 0.7 ms at 1,536 GB/s. The fused kernel reads each key and value one time per CTA (48 queries): 10.7 B per (row, head, key) = 95 GB per chunk; the keys and values of one application (75.5 MB) are in the L2 cache (128 MiB), read rate 6,000 GB/s and more [M, hardware README]: 16 ms or less [C]. Logit scratch: 8 B per (row, head, key) = 70.9 GB = 46 ms at the device-memory rate [C], or less when the region of a CTA stays in the L2 cache (6.7 MB per CTA at this position: it does not stay). So at a long context the logit scratch is a second bound of about the size of the FMA floor. It is not the limit now (same time per triple as at position 0), but it will be one when the kernel is near 200 % of the FMA floor.
- The first-round kernels were much slower here (1,120 % of the floor): one CTA of the old logit kernel read the keys for one head and 32 rows.

(b) Launches and host-to-device copies at 256 rows (this tree: 1,721 launches, 242 copies host to device, 48 device to host; chunk 59.85 ms):

- Method: the shim adds a busy wait inside each launch call or each copy call; the change of the chunk time per added time says how much of the host time of these calls is on the critical path [M, clean, 12 repeats, 2 runs each].

| Added wait | Chunk, ms (minimum; second run) | Added host time, ms | On the critical path |
|---|---|---|---|
| none (shim on) | 59.83; 59.89 | 0 | - |
| none (shim off) | 59.89; 60.00 | 0 | - |
| 2 us per launch | 60.15; 60.16 | 3.44 | 0.09 |
| 5 us per launch | 60.36; 60.46 | 8.61 | 0.07 |
| 20 us per launch | 66.31; 66.27 | 34.42 | 0.19 |
| 5 us per copy | 60.56; 60.50 | 1.49 | 0.46 |
| 20 us per copy | 63.48; 63.50 | 5.94 | 0.61 |

- Cost [C from M]: launch calls 3.26 ms of host time x 0.07 to 0.09 = 0.23 to 0.29 ms. Copies: 0.88 ms with an idle device x 0.46 to 0.61 = 0.40 to 0.54 ms. Together 0.6 to 0.8 ms = 1.1 to 1.4 % of the chunk of 59.85 ms. This is below the 3 % rule of the task, so they were not removed. One attention launch per layer application was removed with the fused kernel (-48).
- Not in this number: the time that the device needs between two kernels (start and end of a kernel on the device). It was not measured.

## 19. What remains, ranked, with floors (now, ms per chunk)

| Rank | Part | 2,048 rows: now / floor | 8,192 rows: now / floor | Limit now | Next step |
|---|---|---|---|---|---|
| 1 | Attention (fused kernel) | 33.06 / 9.17 [C] (360 %) | 202.97 / 67.08 [C] (303 %) | 16 warps per SM at 128 registers; tile fills 6.3 ms and weights 10.7 ms of 33 ms (upper values) | read the machine code of the two inner loops; 4 rows per warp at 128 registers or less (it has half the key loads per `fmaf`; now 168 registers: find what holds them); the queries of the CTA for all 128 dimensions in shared memory one time (no query fill per slice); tile slices of 64 dimensions (half the fills and barriers) |
| 2 | Block mix | 8.47 / - | 30.96 / about 13 [E] | loads: each source value is read 2 or 3 times | keep the 9 values per source of one thread in registers between the passes |
| 3 | Short convolutions, SwiGLU, combine | 10.87 / - | 38.04 / 34.0 [C] (112 %) | memory at 8,192 rows | at the floor at 8,192 rows |
| 4 | Pair norm, blend + norm | 5.73 / - | 39.21 / 35.3 [C] (111 %) | memory at 8,192 rows | join the pair norm with the mix that makes its input |
| 5 | Relative logits + clip | 5.32 / - | 23.91 / 15.7 [C] (152 %) | memory: 49 KB per row written, then read by the attention | relative logit inside the attention kernel (16 `fmaf` per key more, no buffer) |
| 6 | Router top-8, cache write, K/V finish | 4.13 | 5.86 | fixed time per launch (router 57 us) | counts for small chunks and decode |
| 7 | Launches and copies of the host | about 0.8 [C] | - | section 18 | recorded graph and expert plan on the device: needed for decode rounds, not for prefill |

Floors of rows 2 to 5: part 1, section 5. With all parts of rows 2 to 7 as they are (34.6 ms at 2,048 rows), the 20 % target at 2,048 rows needs the attention at 1.4 ms: not possible. The target needs rows 2 to 5 lower too, or it must be set against a fixed GEMM time.

## 20. Switches, files, hooks (part 2)

| Variable | Meaning |
|---|---|
| `MX_FAST_ATTN_FUSED=0` | attention on the two kernels of part 1 (default 1: the fused kernel `k_fast_attn2`) |
| `MX_FAST_ATTN_RW=N` | rows of one warp of the fused kernel: 1, 2 (default) or 4; the output is the same for each value |
| `MX_FAST_KV=0` | K/V finish on `k_kv_finish` |
| `MX_FAST_MIX=0` | block mix on `k_mix` |
| `MX_FAST_CTRL=0` | pair norm and blend + norm on `k_pair_rms` and `k_blend_norm` |
| `MX_FAST_ATTN_ABL=N` | measurement only (section 17): N > 0 leaves parts of the fused kernel out and the output is wrong. Default 0. Remove it when the tuning of this kernel ends |

`MX_REF=1` turns all of them off. The counter line (`MX_FAST_STATS=1`) has the new kernels `KV`, `MIX`, `CTRL`. The fused kernel runs when the conditions of part 1 hold, the value buffers have 16-byte addresses and the logit regions of all CTAs fit in the scratch of the reference path (`attn2_scratch_fits`); else the two kernels of part 1 run.

Files: `kernels/fast_nodes_attn2.cuh` (new: the fused kernel), `kernels/fast_nodes_elem.cuh` (`k_fast_kv_finish`, `k_fast_mix`, `k_fast_pair_rms`, `k_fast_blend_norm`), `kernels/fast_nodes_attn.cuh` (2 fields in `FastAttnArgs`), `src/engine/fast_nodes.hpp` (switches, kernel names, scratch rule), `src/engine/fast_nodes.cuh` (launch code), `tests/cpp/test_fast_nodes_emu.cpp`, `tools/card_stage3.sh` (names of the new switches).

Hooks: the fused attention kernel needs no new hook. The K/V finish, the block mix and the two controller kernels need 4 new hook groups in `src/engine/ref_engine.cu` (another node owns that file now). This node did not edit that file: it wrote the diff into the task folder (`hook-request-n2.diff`) and measured with a private copy that has the 4 hook groups. At 00:19 UTC the repository file has the 4 hook groups (`nodes.mix`, `nodes.pair`, `nodes.blend`, `nodes.kvfin`; the owner of the file put them in). The repository tree of 00:20 UTC with the final files compiles with the card compiler (compile check only; no run on the card).

## 21. Checks of part 2 [M]

| Check | Cases | Result |
|---|---|---|
| Device compare mode (`MX_FAST_CHECK=1`), final source | chunks of 256, 2,048 and 8,192 rows at position 0: per size 144 attention (fused), 2,304 convolution, 288 SwiGLU, 864 clip and relative-logit, 576 K/V finish, 1,242 block mix, 1,152 controller compare runs | 0 different values |
| The same for 4 rows and 1 row per warp | 256 and 2,048 rows (builds before the final one; the kernel body of these variants did not change after it except the fill groups and the scratch layout, which the final check at 256 rows covers for 1 row per warp) | 0 different values |
| Compare mode on prefills with many chunks, final source | chunk 256 x 16 (4,096 tokens); chunk 1,000 (3,500 tokens); chunk 40 (600 tokens); chunk 2,048 x 4 (8,192 tokens): 768 / 192 / 720 / 192 attention runs, all on the fused kernel (0 fallbacks) | 0 different values |
| End-to-end dumps against `MX_REF=1` (top-64 logits of each position, log-sum-exp, last logits, hidden state of the last row after each layer application, sublayer dump), final source | 768 tokens in chunks of 256; 2,304 tokens in chunks of 2,048; one prompt of 16,384 tokens in 8 chunks of 2,048 | all arrays byte-equal |
| Host test `fast_nodes_emu` | 18,136 checks: the fused kernel for 1, 2 and 4 rows per warp in all attention cases of part 1 and 6 new ones (shifted mode with and without ring wrap, a window that is not a multiple of the tile, the change to full windows inside one CTA, partial CTAs); K/V finish; block mix with 1 to 6 sources, addend, norm, widths 2,304, 700 and 100; the tree order; controllers; switches; scratch rule | 0 failed (Mac, card host) |
| All host tests (ctest), final source, Mac | 22 tests | 22 passed |
| Compile check with the card compiler | the measured tree, and the repository tree of 00:20 UTC with the final files | section 22 |

Not covered: a context above 18,432 positions; a chunk at a position other than 0 in the compare mode with one chunk of 8,192 rows; non-finite values; the fallback to the two kernels when the scratch is too small (host rule tested, not run on the card).

## 22. Not verified, limits (part 2)

- No independent review was done. The code with the highest risk: `kernels/fast_nodes_attn2.cuh` (key index maps, shifted mode, the test per (row, key) at the ends of a key range) and the scratch rule in `src/engine/fast_nodes.hpp`.
- The machine code of the inner loops of the fused kernel was not read (instruction counts and the PTX load types only). The statement about what limits one warp is [H].
- The ablation numbers are upper values (the parts overlap), from a "lock only" batch.
- The timings and the card checks are from the snapshot tree of 21:47 UTC with a private `ref_engine.cu`. Other nodes changed the repository after that time. The repository tree of 00:20 UTC was compiled only, not run.
- `MX_FAST_ATTN_ABL` is still in the source (default 0).
- The device time between two kernels at 256 rows was not measured (section 18).
- 8 to 16 streams: not tested (one stream).

# Part 3 (node N4, 2026-12-10 00:36 to 07:00 UTC, with one stop from 01:17 to 03:45 UTC): attention version 2 on the tensor cores

Labels as in part 1. All timings: in situ (`n4bench`, one prefill chunk of 2,048 rows, expert weights `hf`), attention node of the profiled repeat, exclusive card lock, no other process on the card, 2 or 3 repeats that agree inside 0.2 % ("clean"). Tree: the repository snapshot of 03:40 UTC with the files of this node. Version 1 was measured again in 5 of the 7 batches (135.94..136.07 ms at position 16,384).

## 23. Definition of version 2 and the gate against the Hugging Face reference

Definition: `docs/ARCHITECTURE.md` section 4.1 (fixed before the comparison). Reference kernel `k_attn_v2`. Gate A (24 sequences, 76,032 positions, the saved Hugging Face dumps): the deviation term of version 2 is 2.015e-3 (bootstrap 1.838e-3..2.191e-3) against 2.005e-3 (1.829e-3..2.196e-3) for version 1; KL mean of the 4 pairs 3.942e-3 against 3.931e-3; per-sequence strict rule 10 of 24 against 13 of 24 (the weight definitions `bf16` and `exact` had 9 of 24). Verdict by the rule of the task: pass; the point values of the strict rules are a little worse (the task owner decides the default).

## 24. Limiting factor of the first kernel (`k_fast_attn3`: logits in the scratch, 3 passes)

Chunk of 2,048 rows at position 16,384 = 8.858e9 (row, head, key) values in the 48 layer applications (8 global, 40 local); one product = 2.268e12 FLOP = 4.85 ms at the tensor-core peak.

| Pass (ablation, upper values) | ms | Reading |
|---|---|---|
| 1: score product, logits to the scratch, maximum | 66.4 | 34 TFLOPS = 7.3 % of the peak if the pass is the product |
| 2: block sums from the scratch | 19.7 | |
| 3: probabilities from the scratch, value product | 60.1 | 38 TFLOPS = 8.1 % |
| all | 146.2 | version 1: 135.9 |

Found, in this order:
1. The logit scratch costs 6 bytes of device memory traffic per (row, head, key) (one write, two reads) = 53 GB per chunk = 35 ms at the measured read rate [C]. This alone is near the target, so the second kernel keeps the logits in registers.
2. Bank conflicts of the shared memory [C from the index arithmetic, then M]. The key stage `[key][64 words]` gives the B operand of a lane at word `key * 64 + lt + 8 s`: the 32 lanes of a warp read 4 banks, an 8-fold conflict on each of the 2 loads per score instruction. With the stage order `[tile][part][key]` (word = part * 32 + lane) the score part of sweep 1 went from 17.4 ms (130 TFLOPS) to 5.65 ms (401 TFLOPS = 86 % of the peak) [C from M: difference of the sweep with and without the instructions].
3. Occupancy [M]: 134 (first kernel) and 158..160 registers per thread give 2 CTAs = 12 warps per SM, so 376 of the 512 CTAs run at once and 136 run as a second wave: a cell with 1,504 rows (376 CTAs) takes 0.59..0.61 of the time for 0.73 of the rows, that is +21..24 % for the second wave. The limits of one SM: 65,536 registers and 102,400 B of shared memory; 3 CTAs of 192 threads need at most 113 registers and 34,133 B each.
4. Latency of the instruction stream of a warp: at 12 warps per SM a sweep with no score instruction and no load from device memory still takes 9.7 ms (first form) to 17.3 ms (final form, with the loads): about 2,500 to 3,000 clock cycles per stage of 32 keys for about 200 instructions. The softmax arithmetic itself is small: sweep 2 (all logits, `expf`, block sums) is 3 ms above sweep 1.
5. Key loads: 4.2 ms per sweep (the CTAs of one KV group read all its keys: 18.3 GB per sweep through the L2 cache).

## 25. The second kernel (`kernels/fast_nodes_attn3r.cuh`, `k_fast_attn3r`)

One CTA = (KV group, 32 rows on the absolute position grid), 6 warps (3 heads x 2 tiles of 16 rows). Three sweeps over the keys in stages of 32 keys: (1) score product and maximum; in a block where no key has a relative term the maximum of the raw dots is taken (the logit is a function of the dot that does not decrease); (2) score product, logits, `expf`, block sums (pairs in the lane, two lane exchanges give the tree of `attn2_sum16`); (3) score product, logits, probabilities, value product: the lane that gets a logit from the score instruction is the lane that holds this probability in the A operand of the value instruction, so no logit leaves the registers. The 4 tiles of a stage are 4 accumulator chains in turn. Blocks are of three kinds per warp (all keys in range and no relative term; all in range with a relative term; general with a test per key). Stages that are one run of rows take their loads with one row base.

## 26. Idea table (part 3)

| # | Idea | Before -> after, attention ms at position 16,384 [M, clean] | Same bits (device compare) | Status |
|---|---|---|---|---|
| 1 | First kernel `k_fast_attn3` (logits in the scratch) | version 1 135.9; first kernel 146.2 | yes | kept behind `MX_FAST_ATTN3_REG=0`; not the default |
| 2 | Second kernel, no scratch, 3 sweeps, query in registers, 2 chains (build A) | 146.20 -> 135.05 | yes (3 shapes) | replaced by 4 |
| 3 | Query operand in shared memory `[warp][lane][step]`, 4 chains (build B) | 135.05 -> 165.31 | yes | killed: a 32-fold bank conflict on the new load |
| 4 | Key stage order `[tile][part][key]`, query in registers, 4 chains (build C) | 135.05 -> 106.15 | yes (3 shapes) | kept |
| 5 | Two launches: sweeps 1 and 2 with 64 registers and 33,536 B (3 CTAs per SM), then sweep 3 | 112.11 against 106.15 (later batch: 113.81 against 107.04) | yes (3 shapes, build C) | killed as the default; switch `MX_FAST_ATTN3_SPLIT=1` |
| 6 | Value stage order with no bank conflict on the reads (more on the stores) (build D) | 106.15 -> 107.04 | yes | killed, removed |
| 7 | Lean loads for stages that are one run of rows (build E) | 106.96 -> 104.90 (same batch, switch) | yes (4 shapes) | kept |
| 8 | Sweep 3 below 114 registers (stages of 16 keys, query in shared memory, the row values of a lane computed where they are used, one tile at a time in the probabilities) | compile only: 128 -> 123 -> 121 registers | - | not reached (needs 113); the "computed where used" part is in the kernel |

## 27. Timeline (one clean batch, 06:05 to 06:12 UTC, build E; chunk of 2,048 rows)

| Position | version 1: chunk / attention ms | version 2, `k_fast_attn3r`: chunk / attention ms | attention ratio |
|---|---|---|---|
| 0 | 205.31 / 33.07 | 203.48 / 31.12 | 1.06 |
| 16,384 | 307.69 / 136.03 | 276.67 / 104.90 | 1.30 |
| 32,768 (1 repeat, 06:33 UTC) | 403.89 / 232.11 | 347.03 / 175.30 | 1.32 |

Sweeps at position 16,384: 23.15 / 26.38 / 55.37 ms. The target of the task (attention below 45 ms at position 16,384) is NOT reached. Position 65,536 was not measured: the scratch of the reference path alone is 13.3 GB there, above the 30 GiB that this node may use on the shared card.
Slope [C]: 4.50 ms per 1,000 key positions from 0 to 16,384 and 4.30 from 16,384 to 32,768 (version 1: 6.28 and 5.86).

## 28. What remains, ranked, with floors (position 16,384)

| # | Part | Now, ms | Floor [C] | What bounds it | First idea |
|---|---|---|---|---|---|
| 1 | Sweep 3 (probabilities, value stage, value product) | 55.4 | 9.7 (the two products at the peak) + arithmetic | 158 registers = 12 warps per SM and a second wave; `expf` and an FP32 division per value (112 CALL instructions in the machine code of the sweep, not read); the transposed value stage | below 114 registers (3 CTAs, one wave); the probability as a product with 1/S and the true division only near a rounding point (exact, not tested) |
| 2 | Stage loop of sweeps 1 and 2 | 17.3 of 22.9 per sweep | 4.85 per sweep (product) + 4 (loads) | latency of about 200 instructions per stage at 12 warps per SM | one loop for the far blocks with stages of 64 or more keys; fewer instructions per stage |
| 3 | Key and value loads | about 4 per pass, 4 passes | 1 pass of each | each CTA of 32 rows reads all keys of its group through the L2 | CTAs of 64 or more rows |
| 4 | Local layers and the near keys (position 0: 31.1 ms) | 31.1 at position 0 | 2.6 (two products at the peak) | the general and near paths (relative term loads of 2 B, tests per key) | the same structure as 2 |

Not built: the decode-round shape (1 to 128 rows). A chunk below 32 rows runs on `k_attn_v2`; a decode core that wants version 2 must use `mxk::attn2_logit`, `mxk::attn2_sum16` on the blocks of 16 absolute key positions, `mxk::attn2_prob`, `mxk::attn2_out` and the instruction order of `k_attn_v2`.

## 29. Checks and limits (part 3)

- Device compare mode against `k_attn_v2`, build E (default path): chunk 2,048 at position 0 (144 runs); 40-row chunks to 600 tokens (720); 1,000-row chunks to 3,500 tokens (192); 2,048-row chunks to 6,144 tokens (144): 0 different values. Two-launch path: build C only (3 shapes), 0 different values; in the later builds it has the host test only.
- End-to-end dumps against `MX_REF=1` with `--attn-def 2`, build E, new reference dumps of the same build: 768 tokens in chunks of 256; 2,304 and 16,384 tokens in chunks of 2,048: all arrays byte-equal (top-64 logits, log-sum-exp, last logits, hidden states, sublayer dump), 0 fallbacks.
- Host test `fast_nodes_emu`: 18,413 checks, 0 failed (the second kernel as one launch and as two launches in all version 2 cases, with 3 new sequences: blocks of the three kinds, a chunk start off the grid of 32, a ring of window - 1 slots). All host tests of the measured tree: 24 of 24 passed (3 skipped).
- The machine code was not read (instruction counts and register counts only). The bank-conflict cause is from the index arithmetic and the measured effect.
- The ablation numbers are upper values (the parts overlap). The 401 TFLOPS of the score product is a difference of two ablations.
- A test of this file, `test_qr`, depends on the random data when the host compiler contracts `a * b + c`: the new cases of this part put the random source back to keep its data.
- `MX_FAST_ATTN_ABL` (measurement only) is still in the source: units digit 1 or 2 stops after sweep 1 or 2; tens digit bit 1, 2, 4.
