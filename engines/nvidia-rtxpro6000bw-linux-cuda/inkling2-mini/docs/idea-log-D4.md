# Idea log of node D4: attention of a verify round (one read of the cache per run)

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. Card: RTX PRO 6000 Blackwell, 188 SMs.
"Launch" = the attention of one layer application of a verify round (a round has 8 global and 40 local ones).
"Run" = the rows of one stream in a verify round (up to 8 successive positions). "Pair" = (run, key group); a
round of S runs has 8 S pairs. Isolated numbers: tests/cpp/test_round_attn_spec_card.cpp, synthetic inputs,
exclusive card lock, no other process on the card, 3 timed launches after 1 warm-up (20 for short contexts).
One-read byte floor of a launch = runs x keys x 8 key groups x 256 B x 2 sides / 1,536 GB/s.

Files: kernels/decode_attn_spec.cuh (k_spec_long_logits, k_spec_long_values), src/engine/round_attn_spec.hpp
(switches, plan), src/engine/round_attn_spec.cuh (RoundAttnSpec::attn), tests/cpp/test_round_attn_spec_emu.cpp,
tests/cpp/test_round_attn_spec_card.cpp, cmake/d4.cmake.

## 1. Limiting factor

The request named the bytes as the limit (the 8 rows of a run load the cache of the stream 8 times). Measured:
with one read per run the limit is the ARITHMETIC, not the bytes.

- Work of one launch at 8 runs x 8 rows x 19,000 keys [C]: 64 rows x 24 heads x 19,000 keys x 128 dimensions =
  3.73 G FP32 multiply-adds for the logits and 3.73 G for the value sums. Each is one statement of a serial
  chain with a fixed order (bit identity), so the tensor cores cannot do it.
- An SM does about 1.0 G warp loads from shared memory per second, with any mix [M: value sums only; 3 kernels
  with 3, 2 and 2 loads per 12, 7 and 5 instructions gave 1.03, 1.00 and 1.04 G loads/s per SM].
- A warp does about 0.3 to 0.4 G instructions/s [M: 0.40 G/s with multiply-adds from registers only; node D3:
  0.27 to 0.29].
- Multiply-adds with operands from registers: 3.73 G in 0.190 ms on 128 SMs with 12 warps each [M] (4.8 G warp
  instructions/s per SM). The same sums with their operands loaded from shared memory: 0.454 ms [M].
- So a kernel is fast when (a) each load from shared memory serves many multiply-adds (wide loads, several
  chains per thread) and (b) many warps work at the same time. For the value sums the two rules work against
  each other: the chains are serial over the keys, a pair has only 24 x 128 chains, and more chains per thread
  means fewer warps. At 8 runs the best point found is 4 chains per thread with 2 dimension parts (128 CTAs).
- The logits of the 8 rows must be stored and read again (the maximum of a row must be known before its
  weights): 96 B per key and key group written and read, against 512 B of keys and values. So an exact two-pass
  design reads and writes 1.375 times the one-read byte floor [C]; the target of 1.25 times that floor is not
  reachable with exact arithmetic at 8 rows per run [C].
- Machine code check [M, cuobjdump of the card binary]: version 1 of the logit kernel had 161 STL and 155 LDL
  per block (values in the local memory of the thread) because a CTA of 1,024 threads permits only 64 registers
  per thread. Version 2: no STL / LDL.

## 2. Ideas (in the order of the tests)

| # | Idea | Test | Result | Decision |
|---|---|---|---|---|
| 1 | Version 1: thread = (row, key) or (row, dimension) with 3 chains; each thread also loads pieces; 1,024 threads per CTA | isolated, 8 runs x 19,000 keys | logits 4.8 to 7.1 ms, values 1.435 ms (2 parts); the present default is 2.326 ms | REJECTED (register bound: local memory; 2 loads per 3 multiply-adds) |
| 2 | Version 2: worker thread with 8 chains (8 / parts for the values), 384 workers + 256 loaders per CTA, logits in stripes | the same | logits 0.421 ms (8 stripes), values 1.082 ms (2 parts), both 1.639 ms | KEPT as the base |
| 3 | Logits of one key group adjacent in the scratch (16-byte loads of 4 logits; before: the 12 B of a row inside each 32-byte sector, read by 8 CTAs) | the same | values 1.082 -> 0.631 ms (2 parts); both launches 1.639 -> 1.236 ms | KEPT |
| 4 | Local layers (window 1,024) and global layers at short context on the same two launches (union of the keys of a run with a first key per row) | isolated, 8 and 16 runs; in situ | local, 8 runs: 0.202 -> 0.097 ms; 16 runs: 0.204 -> 0.172; global at 650 keys, 16 runs: 0.133 -> 0.119; in situ 8 x 19,000: -4.13 ms per round | KEPT (switches MX_ATTN_SPEC_LOCAL, MX_ATTN_SPEC_SHORT) |
| 5 | Value launch with 1, 2 or 4 dimension parts | isolated | 8 runs: 1.909 / 1.082 / 1.231 ms (before idea 3) | 2 parts below 12 runs, else 1 (rule of attn_spec_plan) |
| 6 | Stripe count of the logit launch by waves of 188 CTAs (smallest count within 10 % of the best waves / stripes) in place of a target of 376 CTAs | isolated; in situ 8 x 19,000 | 8 runs: logits 0.604 -> 0.471 ms; 16 runs x 83,000: 4.809 (3 stripes) -> about 3.6 ms (7 stripes); round p50 51.436 -> 50.573 ms (two holds) | KEPT |
| 7 | Place of a logit in the scratch = union key mod maxkeys (local layers with a scratch of window keys) | in situ, stream context 1,024 | 16 x 650: 46.44 -> 45.60 ms; 8 x 650: 39.96 -> 36.45 ms | KEPT |

Not built (numbers only):
- Value rows staged with the keys as the fast index (one 16-byte load gives one dimension of 8 keys): 9 loads
  per 32 multiply-adds in place of 16 [C]; bound of the gain 1.37 times on the sums at 8 runs [C].
- Logit worker with 4 keys x 8 chains (20 loads per 256 multiply-adds): needs 3 key blocks of shared memory per
  SM for 9 warps; bound of the gain 1.9 times on the dot products [C].

## 3. Numbers

Isolated, ms per launch [M, one clean batch (hold A, 07:58 UTC), plan of that build: 6 stripes and 2 parts at 8
runs, 3 stripes and 1 part at 16 runs, at most 2 stripes for local layers and short contexts]:

| runs x rows, keys | present default | new | one-read floor | % of floor before -> after |
|---|---|---|---|---|
| 8 x 8, 19,000 (global) | 2.379 (parts of 4 rows) | 1.236 (logits 0.604, values 0.631) | 0.405 | 587 -> 305 |
| 16 x 8, 9,000 (global) | 2.030 | 1.179 (0.592 + 0.583) | 0.384 | 529 -> 307 |
| 16 x 8, 83,000 (global) | 19.149 | 9.930 (4.993 + 4.964) | 3.541 | 541 -> 280 |
| 2 x 8, 83,000 (global) | 4.361 (one CTA per row) | 2.659 (0.656 + 2.020) | 0.443 | 985 -> 601 |
| 16 x 8, 650 (global, short) | 0.133 (one CTA per run) | 0.119 | 0.028 | 481 -> 431 |
| 8 x 8, 842 (global, short) | 0.165 (one CTA per run) | 0.080 | 0.018 | 919 -> 447 |
| 8 x 8, local window 1,024 | 0.202 (one CTA per run) | 0.097 | 0.022 | 926 -> 442 |
| 16 x 8, local window 1,024 | 0.204 | 0.172 (1 stripe: 0.164) | 0.044 | 467 -> 394 |

Parts at 8 x 8 x 19,000 [M]:

| Item | ms |
|---|---|
| logit launch, 1 / 2 / 3 / 4 / 6 / 8 / 12 / 16 / 24 stripes | 1.192 / 0.623 / 0.790 / 0.628 / 0.604 / 0.491 / 0.523 / 0.493 / 0.501 |
| logit launch, 6 stripes: staging only / dot products only | 0.373 / 0.392 |
| value launch, 1 / 2 / 4 parts | 1.144 / 0.631 / 0.947 |
| value launch, sums only, 1 / 2 / 4 parts | 0.656 / 0.449 / 0.866 |
| value launch, multiply-adds from registers, 1 / 2 parts | 0.293 / 0.188 |
| value launch before idea 3 (logits of the key groups mixed), 1 / 2 / 4 parts | 1.909 / 1.082 / 1.231 |

Stripe rule (idea 6): a CTA of these launches has 640 threads and 91 KB of shared memory, so one CTA runs on an
SM at a time and the CTAs run in waves of 188. The time of the logit launch follows waves / stripes: 64 pairs
with 3 stripes are 192 CTAs (2 waves for 3 stripes: 0.790 ms), with 8 stripes 512 CTAs (3 waves for 8 stripes:
0.491 ms). attn_spec_plan takes the smallest stripe count whose waves / stripes is within 10 % of the best
(8 stripes at 8 runs, 7 at 16 runs, 11 at 2 runs).

In situ: see the result file of the node (res-d4.md) and section 5.

## 5. In situ and final plan

Final plan (stripes by waves; 8 stripes and 2 parts at 8 runs, 7 stripes and 1 part at 16 runs, 11 stripes and
4 parts at 2 runs). Isolated, ms per launch [M, one clean batch (08:23 UTC)]:

| runs x rows, keys | present default | new (logits + values) | one-read floor | % of floor before -> after |
|---|---|---|---|---|
| 8 x 8, 19,000 | 2.331 (again 2.336) | 1.084 (0.471 + 0.615) | 0.405 | 575 -> 267 |
| 16 x 8, 9,000 | 2.045 (again 2.027) | 1.050 | 0.384 | 533 -> 273 |
| 16 x 8, 83,000 | 18.684 (again 18.675) | 8.383 (about 3.6 + 4.827) | 3.541 | 528 -> 237 |
| 2 x 8, 83,000 | 4.291 (one CTA per row) | 2.446 | 0.443 | 969 -> 553 |

Parts at 16 x 8 x 83,000 [M]: logit launch with 1 / 2 / 3 / 4 / 6 / 8 / 12 / 16 / 24 stripes 4.949 / 4.896 /
4.809 / 3.724 / 4.066 / 3.708 / 3.684 / 3.483 / 3.544 ms (7 stripes: staging only 2.605, dot products only
2.346); value launch with 1 / 2 / 4 parts 4.827 / 5.185 / 5.943 ms (sums only 2.749 / 3.738 / 5.478;
multiply-adds from registers 1.198 / 1.513). The present kernel with one CTA per run: 16.297 ms.

In situ [M, clean, mx_decode_pt --bench --spec, weights hf, launch graphs, batched draft step]:

| cell | present kernels | new launches | difference |
|---|---|---|---|
| 8 streams x 19,000, round p50 ms | 64.771 (again 64.731) | 50.573 | -14.20 (-21.9 %) |
| the same, attention node (profiler) | 27.127 (again 27.152) | 12.887 | -14.24 |
| the same, only the global layers on the new launches | | 54.707 (attention 17.071) | -10.06 global, -4.13 local |
| 16 streams x 650 (stream context 1,024), round p50 ms | 46.440 | 46.318 | -0.12 (the local layers stay on the present kernel, see below) |
| 16 streams x 83,000, round p50 ms (one run) | not run | 132.751 (verify 110.7, attention 74.1) | attention before 157.6 [C from the isolated lines] |

Idea 7 (KEPT): the place of union key u in the scratch is u mod maxkeys. Before, the local layers needed a
scratch of window + 7 keys per row, so an engine with a stream context of 1,024 (maxkeys 1,024) kept its local
layers on the present kernel (160 of 192 calls). A row uses at most maxkeys successive union keys, so the places
of one row do not collide. In situ after the change [M, clean, one hold 08:46:57 to 08:47:36, 16 timed rounds
after 6, stream context 1,024, all 192 calls of a round on the new launches]:

| cell | present kernels | new launches | difference |
|---|---|---|---|
| 16 streams x 650, round p50 ms | 46.444 (again 46.446) | 45.599 | -0.85 (-1.8 %); attention node 8.141 -> 6.912 |
| 8 streams x 650, round p50 ms | 39.958 | 36.448 | -3.51 (-8.8 %); attention node 7.949 -> 4.179; 1,114 -> 1,219 tokens/s |

Target of the request (1.25 times the one-read byte floor): not reached and not reachable with this structure:
267 % at 8 x 8 x 19,000 and 237 % at 16 x 8 x 83,000. See section 1: the floor of the arithmetic at the measured
limits (sums only + dot products only) is 0.449 + 0.392 = 0.84 ms at 8 x 8 x 19,000 (208 % of the byte floor).

## 4. Notes for other nodes

- A CTA of 1,024 threads gets 64 registers per thread. A kernel that needs more does not start ("too many
  resources requested for launch"); the error shows only in cudaGetLastError(). With __launch_bounds__ the
  compiler keeps the bound and uses the local memory of the thread, which is slow. Use 640 threads or fewer for
  a kernel with wide unrolled loops.
- The present local-layer rule of the verify round (one CTA per run for the local layers) is slower than parts
  of 4 rows at 64 rows [M, isolated]: 0.197 ms against 0.125 ms per launch (40 launches per round).
- Read the logits of a row group with 16-byte loads from adjacent places. Scattered 4-byte loads of 12 B in each
  96 B cost more than the value bytes.

# Part 2 (node D7, 2026-12-10): a compile-time instance of the kernels for a global layer

Source of the idea: node D6 (docs/idea-log-D6.md and its result file): the launches of this node took 8.53 ms
where the launches of the draft model took 5.68 ms for the same count of multiply-adds, because the kernels of
this node keep the code of all cases in their loops.

## 5. Limiting factor (part 2)

Machine code of the general kernels [M, cuobjdump of the card test binary]: the value kernel (1 part) has 49
loads and 42 stores of thread-local memory (LDL / STL), the value kernel with 2 parts 21 + 21, the logit kernel
8 + 8. They come from the code of the local layers (the window start of each row, the keys that a row skips),
which stays in the loops when the window is a run-time value. With the window 0 at compile time: 12 + 12
(value kernel, 1 part), 0 (2 parts), 0 (logit kernel). The run length as a compile-time value adds nothing.
After the change the launches are near their own arithmetic [M, 16 runs x 8 rows x 83,000 keys]: logit launch
2.689 ms (staging only 2.562, dot products only 2.357), value launch 2.933 ms (sums only 2.721).

## 6. Idea table (part 2)

Isolated numbers: one launch pair of a global layer application, exclusive card lock, card empty, 3 timed launches
(20 at short context), the general instance timed before and after in the same process. "Short run" = a run of 5
rows (a stream with fewer than 8 tokens left).

| # | idea | result | numbers [M, isolated, clean] |
|---|---|---|---|
| 1 | Instance "global layer and each run has 8 rows" (window 0 and run length 8 at compile time; the proposal of node D6). It needs the rows of the round from the engine (a hook argument) and runs only in rounds in which each run has 8 rows. | REPLACED by idea 4 | 16 x 8 x 83,000: 8.537 -> 5.795 ms; 8 x 8 x 19,000: 1.084 -> 0.839; 16 x 8 x 650: 0.111 -> 0.080. In situ (private build): 8 x 19K round p50 46.648 -> 44.831 ms; 16 x 83K round 124.87 -> 103.38 ms (direct launches, both forms in turn in one process). Card check equal. |
| 2 | Rounds with a short run: the instance of idea 1 for the runs of 8 rows and the general code for the other runs, as 4 launches (a CTA of a run of the other kind returns at once). | REJECTED, removed | 16 runs x 83,000 with 1 short run: 12.881 ms against 10.719 for the general instance alone; 8 short runs: 13.273 against 10.884; 8 x 19,000: 1.700 against 1.274. A launch takes the time of its slowest CTA and the launches run in sequence. |
| 3 | One kernel in which each CTA takes the code of its run (the code of idea 1 for a run of 8 rows, else the general code). | REPLACED by idea 4 | Each run 8 rows: 5.864 ms (idea 1: 5.801). 1 short run of 16: 9.550 against 10.777 (the CTAs of the short run stay slow: value launch 6.549). With the code of idea 4 for the short runs: 6.029. |
| 4 | Instance "global layer" (GLOB = 1): the window 0 at compile time, the run length a run-time value. No argument from the engine; serves each round of a global layer. | KEPT | 16 x 8 x 83,000: 8.540 -> 5.607 ms (general again 8.546); 8 x 8 x 19,000: 1.077 -> 0.823 (1.080); 16 x 8 x 650: 0.111 -> 0.080; 8 x 8 x 842: 0.077 -> 0.060; 2 x 8 x 83,000: 2.454 -> 2.290. With 1 short run: 16 x 83,000: 10.736 -> 5.849 (10.721); 8 x 19,000: 1.253 -> 0.826; 16 x 650: 0.121 -> 0.080. With 8 short runs of 16 at 83,000: 10.882 -> 5.751. |
| 5 | Idea 4 + a path in the loader code for the weights of a short run (cache keys: one test per weight in place of three). | REJECTED, not in the tree | Each run 8 rows: 6.089 ms (idea 4: 5.617); 1 short run: 6.034 (5.842). More code in the loop makes the common path slower. |
| 6 | LOCAL layers: instance GLOB = 2, one kernel with two code bodies; a CTA takes the body "the window of each row of the run is full" (position of row 0 >= window - 1: the first key of row j is union key j and the run has window - 1 cache keys, as compile-time expressions), else the general body. The kernel code moves into body functions for it. | MEASURED, NOT in the live tree (private tree only; see below) | Isolated, local application (window 1,024): 8 runs 0.097 -> 0.076 ms (one body, each window full), 0.080 ms (two bodies); 16 runs 0.162 -> 0.132 (one body), 0.138 (two bodies). In situ 8 streams x 19K: round p50 44.693 -> 43.941 ms (-0.75 ms, -1.7 %; again 44.687); attention node 10.867 -> 10.193. In situ 16 streams x 0.65K (no window is full, each CTA takes the general body): 44.404 -> 44.898 ms (+0.49 ms; attention node 6.632 -> 7.100): SLOWER. Card check 395 of 395 equal; gate at N = 1, 4, 8, 16 and with launch graphs: all trace files equal. |

New fact found with idea 2 [M]: with the general instance ONE short run makes the launch pair slower for the whole
round (16 runs x 83,000 keys: 10.74 ms against 8.54 ms; the value launch 7.19 against 4.94 ms), because the CTAs
of the short run take the slow weight path and a launch takes the time of its slowest CTA. The instance of idea 4
removes this (5.85 ms). Share of such rounds [C from measured kept-draft histograms, continuous load]: 20 % (8
streams) to 35 % (16 streams) of the verify rounds for max_tokens 256; 5 to 10 % for 1,024; about 2 % for 4,096.

A case "all runs have the same length below 8" was not built: the streams end in different rounds, so 86 to 94 %
of the runs of a round with a short run have 8 rows [C], and idea 4 serves those rounds at the time of a full round.

## 7. Before and after (part 2)

Percent of the one-read byte floor, one launch pair: 16 x 8 x 83,000: 241 -> 158; 8 x 8 x 19,000: 267 -> 203;
16 x 8 x 650: 399 -> 289; 2 x 8 x 83,000: 554 -> 517.
In situ: see the result file of node D7 (round time at 8 x 19K, 16 x 0.65K and 16 x 83K).

Switches: MX_ATTN_SPEC_GLOBAL (1 default; 0 = the general instance for each layer; 2 = measurement aid: the calls
for a global layer change between the two instances after each MX_ATTN_SPEC_ALT calls (default 8 = one verify
round), and the counter line gives the time of each group; use it with MX_SPEC_GRAPH=0, because a recorded launch
graph keeps its kernels). The aid gives the same difference as two processes [M, 8 x 19K: -1.84 against -1.82 ms].
Launch graphs: the instance depends on the layer kind only, so each recorded graph holds the right kernels.
Counter: "calls_global" in the line "mx_attn_spec_stats".

## 8. Not built (part 2), with bounds

- LOCAL layers (idea 6): a gain of 0.75 ms per round is measured where each window is full, but the kernel with
  two bodies is slower than the general kernel when its CTAs take the general body (+0.012 ms per local launch
  at 16 runs and short context: +0.49 ms per round), and the body functions change the machine code of the value
  kernels (isolated: general 1.077 -> 1.127 ms and global instance 0.823 -> 0.850 ms at 8 runs x 19,000 keys; no
  change at 16 runs x 83,000 keys; no change of the attention node in situ at 8 x 19K). Open points before it can
  go into the tree: (a) the launch code must take the general kernel when no row can have a full window
  (largest position < window - 1; both kernels are correct for each call, so launch graphs stay valid);
  (b) rounds with short and long streams together take the slower general body for the short streams;
  (c) find why the body functions change the value kernels (the shared arrays are function arguments there).
  The files are in the private tree of node D7 (result file of node D7).
  A window VALUE at compile time alone is not enough: the window start of each row stays a run-time value.
- Stripes of the logit launch for the new instance at 16 runs x 83,000: 22 stripes 2.655 ms against 2.689 ms with
  the 7 of the plan (-0.03 ms per launch, -0.3 ms per round): below the stop value.
- Items 1a and 1b of part 1 (section 3, "What remains" of the result file of node D4) are open as before.
