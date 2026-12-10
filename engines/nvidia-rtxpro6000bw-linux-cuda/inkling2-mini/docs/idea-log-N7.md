# Node N7: attention of the global layers in prefill chunks at a long context, numerics version 2 (idea log and state, 2026-12-10)

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis, [F] read in a source file.
All numbers: `--attn-def 2` (attention numerics version 2, `docs/ARCHITECTURE.md` section 4.1; the default of the engine is version 1), expert weights `hf`, chunk of 2,048 rows. "Isolated" = `tests/cpp/test_fast_attn4_card.cpp`, ONE application of a global layer on synthetic BF16 inputs. "In situ" = one prefill chunk of the engine (`n4bench`, the driver of node N4). "Clean" = exclusive card lock, no other compute process on the card before and after, repeats inside 0.5 %.

## 1. State

- The far keys of a global layer (the keys that no row of the chunk reads with a relative term) run on new kernels: `k_fast_attn4f` (far) and `k_fast_attn4n` (near), six launches per layer application, switch `MX_FAST_ATTN4` (default 1), only with `--attn-def 2`. Bits: equal to `k_attn_v2` (section 5).
- In situ, attention of one chunk [M, clean]: position 4,096: 57.07 -> 52.94 ms; position 16,384: 104.90 -> 78.08 ms (1.34 x); position 32,768: 175.36 -> 110.67 ms (1.58 x). Slope from 16,384 to 32,768: 4.30 -> 1.99 ms per 1,000 key positions (8 applications). Chunk time: 250.80 -> 224.02 ms and 321.37 -> 256.85 ms.
- Hypothesis of the task [H: below 1.5 ms per 1,000 key positions for the far keys]: NOT met. Reached: 2.0 (in situ 1.99 to 2.01; isolated 1.97 at 81,920 far keys, 2.00 at 16,320), against 4.30 to 4.50 before. The reason is in section 3: the tensor-core products are not the bound.

## 2. Design

Far keys: keys 0 .. nfar - 1, nfar = floor((pos0 - extent + 1) / grid) * grid (grid 192 for the default shape), at least 2,048, global layer only (`mx::attn4_far_keys`). Each row of the chunk reads each far key, with no relative term: a plain rectangle.

The definition needs three sweeps over the keys of a row (m, then S, then the probabilities and the value sum), and each sweep goes on in the near keys. So one layer application is six launches, with per-row state between them (2 floats per (row, head) for the maximum / m and the running sum / S; 128 FP32 value accumulators per (row, head) after the far sweep 3, 25 MiB for 2,048 rows):

| Launch | Kernel | Does |
|---|---|---|
| 1 | `k_fast_attn4f<1>` | far: maximum of the raw dots |
| 2 | `k_fast_attn4n<1>` | near: the maximum goes on; sink; m |
| 3 | `k_fast_attn4f<2>` | far: block sums in ascending block |
| 4 | `k_fast_attn4n<2>` | near: block sums go on; sink term; S |
| 5 | `k_fast_attn4f<3>` | far: probabilities, value accumulators in ascending block |
| 6 | `k_fast_attn4n<3>` | near: accumulators go on; gate; output |

Far kernel (`kernels/fast_nodes_attn4.cuh`): one CTA = (KV group, 96 rows), 18 warps (head x tile of 16 rows), one CTA per SM, 176 CTAs for 188 SMs (one wave). The loads of the NEXT key and value stage go into registers before the products of the present stage start. Query operand in shared memory (one 16-byte load per step for all key tiles of the stage); key operand of one score instruction = one 8-byte load; value operand of two value instructions = one 16-byte load. 98,304 B of dynamic shared memory; 84 / 84 / 96 registers. A chunk with fewer rows takes CTAs of 48 or 32 rows (section 6).

Near kernel (`kernels/fast_nodes_attn4n.cuh`): the text of `k_fast_attn3r` with the first key = nfar, the start values from the far kernels, one sweep per launch.

Arithmetic with fewer instructions and the same bits (`a4_logits`, `a4_sum`, `a4_probs`; the proof is in the comment of the kernel file):
1. BF16 rounding with no NaN test when the 4 dots of a lane and tile have no NaN (one sum test); the third rounding of the far logit is the identity and is left out.
2. `p = bf16(e / S)` as `e * (1 / S)`: the product is within 7 FP32 steps of the rounded quotient [C], so it has the same BF16 value unless its lower 16 bits are within 8 steps of the rounding point; then (17 of 65,536 values) and for each value that is not finite the true division runs. One test per 4 values, no branch on the hot path.

## 3. Limiting factor (isolated, one application, 16,384 far keys; one product at the tensor-core peak = 0.441 ms)

First form (arithmetic helpers of `k_fast_attn3r`), ablation with parts left out [M, clean, upper values]:

| Far sweep | All | No score instructions | No arithmetic | No value instructions | No loads | None of them |
|---|---|---|---|---|---|---|
| 1 | 0.749 | 0.212 | - | - | 0.653 | - |
| 2 | 1.329 | 0.877 | 0.738 | - | 1.231 | 0.213 (no score, no arithmetic) |
| 3 | 2.728 | 2.057 | 1.633 | 2.261 | 2.404 | 0.218 |

Reading: the largest part was the per-value arithmetic of sweeps 2 and 3 (0.59 + 1.09 ms of 4.81), not the products (sweep 1 runs at 275 TFLOPS = 59 % of the peak; the score part alone at about 82 %). Machine code [M, static]: about 100 instructions per value in sweep 3 for 4 tensor-core instructions per value-pair group.

After the lean arithmetic and with stages of 96 / 96 / 48 keys (final form, 16,320 far keys) [M, clean]:

| Far sweep | All | No score instructions | No arithmetic | No value instructions | No loads | None of them |
|---|---|---|---|---|---|---|
| 1 | 0.749 | 0.204 | - | - | 0.648 | - |
| 2 | 1.086 | 0.623 | 0.738 | - | 0.983 | 0.207 (no score, no arithmetic) |
| 3 | 2.237 | 2.385 | 1.699 | 1.827 | 2.582 | 0.719 (no score, no arithmetic, no value) |

Sum 4.082 ms (first form 4.805): arithmetic 0.35 + 0.54 (was 0.59 + 1.09).

Machine code of the final sweep 3 [M, read]: 9 instructions for the logit, 9 for `expf` (one MUFU.EX2), about 12 for the product with 1 / S, its test and the rounding; one branch per 4 values. The arithmetic is now at the size that the definition needs; the kernel is bound by the instruction rate of the SM (the parts of the ablation add up; "no score instructions" changes sweep 3 by 1 %).

## 4. Idea table

| # | Idea | Before -> after [M, isolated, clean; ms per application, 16,384 far keys unless a row says another thing] | Same bits (device) | Status |
|---|---|---|---|---|
| 1 | Far keys as a rectangle on their own kernels, six launches | `k_fast_attn3r` 9.209 -> 6.508 (far 4.805 + near 1.687) | yes | kept |
| 2 | CTA shape: 96 rows x 1 CTA per SM; 48 rows x 2; 32 rows x 3 | far 4.805; 5.087; 5.702 (2,048 rows) | yes | 96 rows kept for 2,048 rows (see 7) |
| 3 | Key stage 64 keys in sweeps 1 and 2 in place of 32 | far 5.112 -> 4.805 | yes | kept (then 5) |
| 4 | Lean arithmetic, one test per value | sweep 2 1.374 -> 1.156; sweep 3 2.702 -> 2.520 (switch in one binary) | yes | replaced by 4b |
| 4b | Lean arithmetic, one test per 4 values, no branch on the hot path | sweep 2 1.358 -> 1.120; sweep 3 2.740 -> 2.400 (switch in one binary) | yes; also with an infinity and a NaN in far keys | kept |
| 5 | Key stages 96 / 96 / 48 keys (shape 4) | far, ms per 1,000 keys x 8: 2.133 -> 1.996 at 65,536 far keys; 2.073 -> 1.991 at 81,920; 2.09 -> 2.11 at 16,384. In situ attention 79.44 -> 78.34 (16,384), 113.47 -> 111.19 (32,768) | yes | kept, default |
| 7 | Shape from the row count of the chunk (32-row CTAs up to 736 rows, 48-row CTAs up to 1,104 rows) | 256 rows: 4.50 -> 3.60 (`k_fast_attn3r` 4.11); 1,024 rows: 4.80 -> 4.20 (4.82); section 6 | yes (each row count) | kept |
| 6 | Lean arithmetic in the far blocks of the near kernel | near 1.688 -> 1.646; in situ the three near launches 13.74 -> 13.18 ms per chunk | yes | kept |

Killed without a card run: `p` from a table per row (65,536 entries per (row, head)); the logits or `expf` values in device memory between the sweeps (2 to 4 bytes of traffic per value: 2 ms per application, above the gain); a cheap `expf` with a test (the test fails for 0.4 % of the values at the accuracy that is cheaper than `expf`, so a warp of 256 values takes the slow path in most steps).

## 5. Bit identity

- Host emulation test `fast_attn4_emu`: 94 checks on the Mac, 96 on x86 (the card host and the compiler container), 0 failed. The six launches against `k_attn_v2` in 5 far shapes; chunk starts off the grid, dead rows, two KV groups, a full cache, a far part smaller than it can be, no far part; values that are not finite (a NaN is compared as a NaN of any bits there: the NaN bits of the HOST depend on the operand order of the host compiler); the arithmetic helpers value by value against `mxk::attn2_logit` and `mxk::attn2_prob` (3.4 million values, quotients at and near a rounding point).
- Device, isolated: 0 different values of 6,291,456 against `k_attn_v2` at 16,384, 65,536 and 81,920 far keys, and with an infinity, a NaN and a negative infinity in three far keys.
- Device, compare mode of the engine (`MX_FAST_CHECK=1`): prefill of 8,192 tokens in chunks of 2,048: 192 applications of the attention compared with `k_attn_v2`, 0 different values; prefill of 34,816 tokens (the token file used 3 times), 17 chunks, far keys up to 31,680: 816 applications, 0 different values. Last tree (shape from the row count): prefills of 8,192 tokens in chunks of 512, 1,024 and 2,048 rows: 768, 384 and 192 applications, 0 different values. The other node kernels: 0 different in each run.
- End-to-end dumps against `MX_REF=1 --attn-def 2`: 2,304 and 16,384 tokens in chunks of 2,048: all arrays byte-equal (tokens, top-64 indices and logits, log-sum-exp, last logits, hidden states, sublayer dump), 0 fallbacks of the attention.
- Version 1: the default path (version 1) of the final build against the frozen build of the committed tree, end-to-end dump of 6,144 tokens in chunks of 2,048: all arrays byte-equal, and the same node counters (attention: 144 calls, 144 launches). The chunk at position 16,384 has 1,721 launches with version 1 and with version 2 on `k_fast_attn3r`, 1,761 with the far kernels.

## 6. Timeline of one chunk [M, in situ, clean]

Chunk of 2,048 rows, ms, batch of 12:03 to 12:11 UTC (position 0: batch of 11:49 UTC), 2 repeats inside 0.03 %:

| Position | version 1 (`k_fast_attn2`): chunk / attention | version 2, `k_fast_attn3r` (`MX_FAST_ATTN4=0`): chunk / attention | version 2, far kernels: chunk / attention | attention ratio | percent of the 4-product floor, before -> after [C] |
|---|---|---|---|---|---|
| 0 | - | 176.95 / 31.30 | 176.94 / 31.29 (no far key: the same kernel) | 1.00 | |
| 4,096 | - | 203.03 / 57.07 | 198.81 / 52.94 | 1.08 | |
| 16,384 | 281.94 / 135.93 | 250.80 / 104.90 | 224.02 / 78.08 | 1.34 | 18.5 -> 24.8 (floor 19.4 ms) |
| 32,768 | - | 321.37 / 175.36 | 256.85 / 110.67 | 1.58 | 19.1 -> 30.3 (floor 33.5 ms) |
| 82,944 [C, from the slopes; not measured] | | about 537 / 391 | about 357 / 211 | 1.86 | |

Per kernel (shim, one synchronisation per launch) [M, clean]:

| Position | local layers (40 x `k_fast_attn3r`) | far sweeps 1 / 2 / 3 (8 launches each) | near launches 1 / 2 / 3 | far, ms per 1,000 keys |
|---|---|---|---|---|
| 16,384 (15,360 far keys) | 34.25 | 5.69 / 8.21 / 17.00 = 30.90 | 2.89 / 3.38 / 6.90 = 13.18 | 2.01 |
| 32,768 (31,680 far keys) | 34.28 | 11.54 / 16.77 / 34.84 = 63.15 | 2.99 / 3.46 / 7.02 = 13.47 | 1.99 |

With `k_fast_attn3r` the 8 global applications took 70.65 ms at position 16,384 (104.90 - 34.25); now 44.08.

Chunks with fewer rows (a warm turn of a session) [M, isolated, clean, ms per application, 16,384 far keys; bits 0 different in each run]:

| Rows | `k_fast_attn3r` | shape 2 (32-row CTAs) | shape 3 (48 rows) | shape 4 (96 rows) | shape of the engine |
|---|---|---|---|---|---|
| 48 | 4.07 | 3.66 | 3.95 | 3.63 | 2 |
| 256 | 4.11 | 3.60 | 3.92 | 4.50 | 2 |
| 512 | 4.07 | 3.79 | 4.06 | 4.65 | 2 |
| 700 | 4.08 | 3.73 | 4.00 | 4.61 | 2 |
| 1,024 | 4.82 | 4.88 | 4.20 | 4.80 | 3 |
| 1,536 | 9.17 | - | 6.17 | 5.38 | 4 |
| 2,048 | 9.23 | - | - | 5.73 | 4 |
| 256, 81,920 far keys | 20.98 | 16.67 | 18.34 | 21.30 | 2 |
| 1,024, 81,920 far keys | 21.36 | 21.30 | 18.14 | 21.00 | 3 |

Reading: with few rows the time does not go down with the row count: one CTA walks the far keys of its rows in order (the sum S and the value accumulators are chains over the blocks), and that walk takes 3.2 ms per 16,384 keys with 6 warps on the SM and 4.1 ms with 18. The engine takes the shape from the row count (`mx::attn4_shape`). In situ at position 16,384 [M, clean, 2 repeats]: chunk of 512 rows: 111.62 / attention 46.78 ms -> 107.30 / 42.39; chunk of 1,024 rows: 147.76 / 53.18 -> 143.18 / 48.58; chunk of 2,048 rows: 251.03 / 104.84 -> 224.28 / 78.06. For few rows the gain is small (9 to 10 % of the attention): the bound there is the walk of one CTA over the keys, not the arithmetic.

Product floor [C]: one product of one application over 1,000 far keys for 2,048 rows and 24 heads is 1.258e10 FLOP; 8 applications x 4 products (three score sweeps, one value sweep) = 0.861 ms per 1,000 key positions at 467.6 TFLOPS (2 products: 0.431 ms). The far kernels are at 2.0: 43 % of the 4-product floor.

Memory rule: the chunk at position 65,536 was not run in situ: the plan of the engine is 33.06 GiB [M] (the scratch of the reference attention kernel is 13.3 GiB of it), above the 30 GiB of this node. The far kernels do not use that scratch. Isolated at 65,536 and 81,920 far keys (scratch of the reference kernel 13.5 and 16.7 GiB): section 4, row 5.

## 7. What remains, ranked, with floors (ms per chunk at position 16,384 unless a row says another thing)

| # | Part | Now | Floor [C] | What bounds it | First idea |
|---|---|---|---|---|---|
| 1 | Local layers (40 applications on `k_fast_attn3r`) | 34.2 | about 5 (four products at the peak, 1,024 keys per row) | not in the scope of this node; structure of `k_fast_attn3r` (2 CTAs per SM and a second wave, a relative term for each key, tests per key) | CTAs of 96 rows with the stage loads ahead; the lean arithmetic with the relative term |
| 2 | Far sweep 3 | 1.10 per 1,000 far keys (55 % of the far time) | 0.43 (two products) + 0.27 (arithmetic at the measured instruction rate) | instruction rate: 32 instructions per value; 48-key stages (the queries of 18 warps take 72 KiB of the 100 KiB of shared memory) | stages of 64 or 96 keys with the query operand of a part of the warps in registers; 4 score chains |
| 3 | Near part of the global layers (keys nfar .. position, about 2,100 per row) | 13.7 (constant per chunk) | about 1.8 | the kernel of `k_fast_attn3r`: 2 CTAs per SM with a second wave in part 3 (163 registers) | a rectangle kernel for the 1,024 to 1,215 keys before the chunk (relative term from the table) |
| 4 | Far sweep 2 | 0.53 per 1,000 far keys | 0.22 + 0.17 (arithmetic) | instruction rate | - |
| 5 | Far sweep 1 | 0.36 per 1,000 far keys | 0.22 | 59 to 60 % of the tensor-core peak | 8 chains per warp |
| 6 | A fourth product | 0.22 per 1,000 far keys at the peak | 0 | the definition: m before S before p | none found that keeps the bits (section 4, killed ideas) |
| 7 | Chunks with few rows at a long position (warm turns) | 256 rows: 3.6 ms per application per 16,384 far keys, the same as 700 rows | the products of 256 rows: 0.22 ms | one CTA walks the keys in order: 3 sweeps x about 1 ms; the sum S and the value accumulators are chains over the blocks | sweep 1 split over the keys (a maximum has no order); block sums of sweep 2 from CTAs that each take a part of the keys, added in order by a last small launch; CTAs of 16 rows |

## 8. Switches, files, hooks

- `MX_FAST_ATTN4` (default 1): 0 = `k_fast_attn3r` for all keys. `MX_FAST_ATTN4_VARIANT` (not set: the shape from the row count): shape of the far kernels, 0..4, same output. Both act only with `--attn-def 2`.
- New files: `kernels/fast_nodes_attn4.cuh`, `kernels/fast_nodes_attn4n.cuh`, `src/engine/fast_nodes_attn4.hpp`, `src/engine/fast_nodes_attn4.cuh`, `tests/cpp/test_fast_attn4_emu.cpp`, `tests/cpp/test_fast_attn4_card.cpp`, `cmake/n7.cmake`, this file.
- Hook blocks "N7 hook": `src/engine/fast_nodes.hpp` (two switches and their read), `src/engine/fast_nodes.cuh` (one include, the call in `FastNodes::attn_v2`, `attn4_try`, one buffer and its release), `CMakeLists.txt` (one include line).
- The buffer of the value accumulators (25 MiB for 2,048 rows) is made at the first use, so version 1 has no new allocation and no new launch.

## 9. Not verified, limits

- In-situ checks and timings use one token sequence (`source_long_16384`, used again from its start above 16,384 tokens); the isolated runs use synthetic data.
- In situ above position 32,768: not run (memory rule, section 6). The far slope there is from the isolated runs (1.97 to 2.00 at 65,536 and 81,920 far keys).
- 8 to 16 streams, the server, the batch engine and decode rounds: not in the scope of this node and not run. Version 2 has no decode-round kernel (as before this node).
- The rule of the division (`a4_probs`): a computed bound, a host test of 3.4 million values with quotients at the rounding points, and the device compares; not a test of all values. It needs IEEE rounding of the FP32 multiply and divide on the device.
- A NaN: one device run with an infinity, a NaN and a negative infinity in far keys (0 different); the host test compares a NaN by class.
- The near kernel is a copy of the text of `k_fast_attn3r` (that file is read-only for this node): a later change of `k_fast_attn3r` must be made in `kernels/fast_nodes_attn4n.cuh` too.
- Shapes 0 and 1 are measurement shapes only. The row thresholds of `mx::attn4_shape` come from 8 isolated cells; chunk sizes between them were not timed.
- The machine code was read for the hot path of the far sweep 3 only. No independent review.
