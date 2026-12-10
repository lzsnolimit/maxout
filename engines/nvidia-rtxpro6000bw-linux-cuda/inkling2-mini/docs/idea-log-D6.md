# Idea log of node D6: the draft step of a speculative round at long context

Date: 2026-12-10. Files: kernels/draft_batch_long.cuh, src/spec/draft_batch_long.cuh, src/spec/draft_batch.cuh,
tests/cpp/test_draft_long_emu.cpp, tests/cpp/test_draft_long_card.cpp, cmake/d6.cmake.

Labels: [M] measured, [M*] measured earlier (source given), [C] computed, [E] estimate, [H] hypothesis.
Configuration of all numbers: one RTX PRO 6000 Blackwell, weights `hf`, fast kernels (MX_REF unset), launch
graphs on for verify rounds, batched draft step, greedy unless a line says sampled. "Clean" = under the exclusive
card lock with no other process on the card. "Isolated" = tests/cpp/test_draft_long_card on synthetic caches.
"In situ" = mx_decode_pt --bench --spec.

## 1. Limiting factor

The draft step is one block forward of the draft model for all streams (S x 8 block rows, 3 layers) and 7 small
recurrent steps. Only ONE launch reads bytes in proportion to streams x context: the block attention of draft
layer 1 (the global layer). The 7 recurrent steps and the context commit do not read the context.

The present kernel at long context, mxd::k_draft_attn_b, has one CTA per (block row, key group). It reads the
context of a stream 8 times per draft step (one time per block row), and each multiply-add has its own load
from shared memory.

Split of the draft step [M]:

| streams x context | draft step, present | global block attention, isolated | all other parts |
|---|---|---|---|
| 16 x 0.65K | 3.60 ms | (short form) | 3.5 ms |
| 8 x 19K | 5.66 ms | 2.25 ms | 3.4 ms |
| 16 x 83K | 21.69 ms | 18.11 ms | 3.6 ms |

Law [M]: the global block attention is proportional to streams x context keys when the device is full:
13.6 ns per (stream x key) with the present kernel. All other parts: 3.5 to 3.6 ms at each context.

Floor [C]: one read of the context per draft step = streams x keys x 4,096 B / 1,536 GB/s: 0.405 ms at
8 x 19,000, 0.811 ms at 16 x 19,000, 3.541 ms at 16 x 83,000.

## 2. Ideas

| # | Idea | Test | Before | After | Bits | Verdict |
|---|---|---|---|---|---|---|
| 1 | The 24 (block row, head) chains of a stream and key group share ONE read of the context. Two launches with the CTA structure of the verify attention of node D4 (640 threads: 384 workers with 8 chains each, 256 loaders that stage the next block of 128 keys): logits per (stream, key group, stripe), value sums per (stream, key group, part of the dimensions). All chains use all keys, so there is no test per chain. | isolated, clean, 16 x 83,000 | 18.108 ms (again 18.007) | 5.699 ms | equal (card check) | KEPT. In situ 16 x 83K: draft step 21.691 -> 9.285 ms (-12.41 ms). In situ 8 x 19K: 5.658 -> 4.253 ms; round p50 48.245 -> 46.857 ms. |
| 2 | The same two launches in place of k_draft_attn_s: the 2 local layers (1,024 keys) and the global layer at short context. At most 2 stripes. | isolated, clean | local layer: 0.124 ms (16 streams), 0.124 ms (8 streams); 16 x 650: 0.086 ms | 0.101 / 0.064 / 0.068 ms | equal (card check with a ring, gate) | KEPT (MX_DRAFT_LONG_LOCAL, default 1). In situ, 2 holds: -0.15 ms at 8 x 19K, -0.085 and -0.083 ms at 16 x 0.65K on the draft step; the round p50 at 16 x 0.65K moves inside its noise. |
| 3 | More stripes in the logit launch than the rule gives (rule: the smallest count whose waves / stripes is within 10 % of the best; 7 at 16 streams). | isolated, clean, 16 x 83,000 | 7 stripes: 2.739 ms | 16: 2.697; 22: 2.647 ms | equal | NOT TAKEN: -0.04 to -0.09 ms (0.07 % of a round). The rule stays as node D4 has it. |
| 4 | Other dimension splits of the value launch at 16 streams. | isolated, clean, 16 x 83,000 | 1 part: 2.925 ms | 2 parts: 4.066; 4 parts: 5.950 ms | equal | REJECTED: 256 or 512 CTAs of 640 threads need 2 or 3 waves. |
| 5 | k_draft_attn_s (one CTA of 128 threads per stream and key group) for the global layer at long context. | isolated, clean | k_draft_attn_b: 2.250 (8 x 19,000), 18.108 (16 x 83,000) | 2.358 / 11.729 ms | equal | Not used: slower than idea 1 at both shapes (0.818 / 5.699 ms). |

## 3. Where the two launches are now (16 x 83,000, isolated, clean) [M]

- Logit launch 2.739 ms: staging only 2.534 ms (2.72 GB of keys: 1,075 GB/s, 70 % of the read peak); dot
  products only 2.171 ms.
- Value launch 2.925 ms: sums only 2.726 ms. It has 128 CTAs on 188 SMs: 32 % of the SMs have no work.
- Both launches run at the instruction rate of 12 worker warps on an SM [C from M]: a value block of 128 keys is
  12 warps x 128 keys x 13 instructions = 20 K warp instructions in 4.5 us = 4.4 G warp instructions/s per SM
  (node D4 measured 3.3 to 4.8 G/s for a full SM). More chains per thread lower the loads but the warp then
  needs more time per block; more warps do not help a full SM.
- Sum: 5.70 ms = 161 % of the one-read byte floor (3.54 ms).

## 4. Not built, with bounds

| Idea | Bound | Why not built |
|---|---|---|
| Value launch that uses all 188 SMs at 16 streams (for 3 pairs of (stream, key group): 3 CTAs with 96 dimensions each and 1 CTA with the last 32 dimensions of the 3 pairs; 171 CTAs) | -0.7 ms per draft step at 16 x 83K [C] (0.6 % of the round) | A new CTA structure with 18 worker warps and 3 staged pairs in one CTA; above 100 KB of shared memory. |
| Logit launch with loaders that hold fewer loads each (512 loaders x 4 pieces) | -0.3 to -0.5 ms at 16 x 83K [E] | Below the stop value (0.5 % of the round). |
| Tensor cores for the logits (BF16 GEMM of 24 queries x keys) | the logit launch to about 1.8 ms (byte limit) [E] | Changes the bits of the draft distribution, so the tokens of a sampled request for a seed change (the output distribution stays exact; greedy output does not change). Outside the quality rule: reported only. |
| Launch graph with parallel groups for the part of the draft step that does not grow (about 3.5 ms) | 0.3 to 0.5 ms [E, node D2] | Not the context part; see section 5 for its split. |

## 5. Parts of the draft step with the final default [M, in situ, clean, MX_DRAFT_PROF=1]

| part | 16 x 0.65K | 8 x 19K | 8 x 19K, present kernels |
|---|---|---|---|
| setup (host tables, copies, embedding, block input) | 0.070 ms | 0.057 | 0.057 |
| dense part of the 3 layers (21 GEMMs, norms: about 40 launches) | 1.063 | 0.993 | 0.992 |
| block attention of the 2 local layers | 0.175 | 0.155 | 0.309 |
| block attention of the global layer | 0.085 | 0.829 | 2.235 |
| head (unembedding GEMM of streams x 7 rows, context GEMM) | 1.105 | 1.069 | 1.068 |
| 7 recurrent steps (5 launches each) | 1.071 | 1.062 | 1.062 |
| copy of the tokens | 0.010 | 0.011 | 0.011 |

The part that does not grow with the context is 3.4 ms. Byte floors [C]: unembedding matrix 922 MB = 0.60 ms;
the weights of the 3 layers 495 MB = 0.32 ms; the fold matrix 102 MB x 7 steps = 0.47 ms. The dense part and the
recurrent steps are chains of about 40 and 35 small launches (about 25 to 30 us per launch in sequence).

## 6. Rules for other nodes

- A kernel with one CTA per (row, key group) and one load from shared memory per multiply-add is at 13 to 15 ns
  per (stream x key) for 8 rows x 24 heads; the D4 structure with 8 chains per worker thread is at 4.3 ns
  (16 streams) to 5.4 ns (8 streams).
- When all rows of a run use the same keys (no causal mask inside the run), the D4 structure needs no test per
  chain and no tail code; the same shape (16 x 8 rows x 83,000 keys) then takes 5.70 ms against 8.38 ms of the
  verify launches [M* res-d4.md].
- Same batch, isolated, clean (chain 4, 11:59 UTC), 16 x 8 rows x 83,000 keys: D6 logits 2.76 ms and values
  2.92 ms; D4 verify launches: logits about 3.6 ms and values 4.93 ms (sum 8.53 ms). The ablations are equal
  (dot products only 2.17 against 2.34 ms; sums only 2.73 against 2.75 ms; staging only 2.53 against 2.61 ms).
  So the verify launches lose about 2.9 ms per global layer application in the full kernel, not in their
  arithmetic and not in their staging alone.
- Cause and test [M, experiment with a private copy of the D4 kernels, isolated, clean, bit check on the card]:
  the D4 kernels hold the code of all cases (local window, runs of 1 to 8 rows) in their loops: the value
  kernel has 49 loads and 42 stores of thread-local memory in the staging code of its loaders (machine code).
  A compile-time case "global layer, each run has 8 rows" (a template parameter that sets the window to 0 and
  the run length to 8) gives 8.53 -> 5.80 ms per launch at 16 x 8 x 83,000 and 1.126 -> 0.867 ms at
  8 x 8 x 19,000, with the same bits. Block-level fast paths at run time give less (6.71 ms) and do not add to
  the compile-time case (5.98 ms with both). Rule: when a kernel serves several cases and the device has no
  free registers (640 threads per CTA), make the common case a compile-time instance; a run-time fast path
  leaves the spills of the general path in the loop.
- A/B in one process: MX_DRAFT_LONG=2 alternates the two forms per draft step. At 16 x 83K the prefill is 277 s,
  so two processes do not fit in one hold of 8 minutes; one process gave both times (the values agree with the
  separate processes at 8 x 19K: 5.664 / 4.247 against 5.658 / 4.253 ms).
