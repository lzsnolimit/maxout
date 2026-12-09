# Idea log P1: fast GEMM kernels of the product path (dense BF16, grouped NVFP4 and MXFP8)

Date: 2026-12-09. Device: RTX PRO 6000 Blackwell, 188 SMs, sm_120, CUDA 13.0.

Scope: `kernels/fast_kernels.cuh` (version 1), `kernels/fast_gemm_v2.cuh` (version 2, new),
`src/engine/fast_path.cuh`, `src/engine/fast_plan.hpp`, `tools/mx_bench_kernels.cpp`.
The switch `MX_FAST_IMPL` selects the version (1 or 2). `MX_REF=1` is the reference path.

Labels: [M] measured, [C] counted from code or machine code, [E] estimate.
All times are from `tools/mx_bench_kernels` (isolated: one kernel, production shapes, random data).
"clean" = no other compute process on the card before and after the run. The card was shared with other
jobs for most of the session. The numbers below are from the clean windows only, if not marked.
Timing mode of the idea tests: one launch for each synchronisation, minimum of 30 to 100 rounds
(`--reps 1 --rounds N`). This mode adds about 5 to 8 us to each time. The final table of the node result
uses `--reps 5` and the minimum-of-rounds mode, both with version 1 in the same batch.

Output rule: each kept idea is bit-equal to the reference kernel. The argument is the same as for version 1:
each output value gets the same tensor-core instruction (`mxk::mma_bf16`, m16n8k16) for each group of 16 K
values in ascending order of K, with the same operand values, then the same scale statement and the same
`f32_to_bf16`. Version 2 changes only where the operands come from (shared memory, `ldmatrix`), how the
weights are decoded (a table that holds the result of the same decode expression for each input) and how the
tiles are cut. Proof on the card: 397 quick cases (all 34 dense and 25 expert variants) and all full cases
of all batches: 0 different values.

## 1. Device facts that the ideas use [M]

| Fact | Value | Source |
|---|---|---|
| Shared memory for one CTA (opt-in) | 101,376 B | cudaDeviceGetAttribute, printed by the benchmark |
| Shared memory for one SM | 102,400 B | same |
| Registers for one SM | 65,536 | same |
| L2 cache | 128 MiB | same |

A CTA with more than 51,200 B of shared memory, or with 8 warps and more than 128 registers, runs one time
on each SM. The first plan (3 or 4 copy stages for a tile of 128 x 128) assumed 227 KB for each SM. That was
wrong for this device.

## 2. Limiting factors found

Dense, 8,192 x 3,072 x 2,304 (attn_wq), version 2, tile 128 x 128, 2 CTAs for each SM (variant big2h),
ablation in one clean batch [M]:

| Variant | ms |
|---|---|
| full | 0.469 |
| no copies from device memory after the first stage | 0.319 |
| no tensor-core instruction | 0.467 |
| no output | 0.477 |
| no copies and no tensor-core instruction | 0.187 |
| floor (467.6 TFLOPS) | 0.248 |

- The copy path from L2 to shared memory is the limit: 0.15 ms of 0.469 ms. With the copies in place, the
  tensor-core instructions cost nothing more (0.467 without them).
- Without copies the kernel is at 0.319 ms (129 % of the floor): `ldmatrix` (12 for each lane and K step of
  32, about 6 cycles each [C]) and the barriers.
- Machine code of one lane and one K step of 32 (cuobjdump) [C]: 32 HMMA, 12 LDSM, about 26 NOP between the
  HMMA, about 20 instructions of address arithmetic, and (before idea 6) about 80 instructions for 4 cp.async
  copies. The measured K step agrees with a model of 1 warp instruction for each cycle and 4 cycles for each
  HMMA: the kernel is bound by the number of instructions in the K step, not by memory latency.
- Version 1 (tile 64 x 64, 4 warps), same call: full 0.735, no staging 0.457, no staging and no tensor-core
  instruction 0.445 [M, clean, batch b1]. Version 1 is bound by the shared loads of the operands (48 for each
  lane and K step [C]).

Small dense shapes (16 rows, or N of 24..128) [M]: the time is the number of K steps times the latency of
one copy round trip, divided by the stages in flight. The launch cost (about 2 us) is not the limit.

Grouped expert GEMM, tile 128 x 128 (big2h), 65,536 rows (gate_up_w13), one clean batch [M]:

| Variant | NVFP4 ms | MXFP8 ms |
|---|---|---|
| full | 4.838 | 3.115 |
| no decode | 3.096 | - |
| no copies and no decode | 1.769 | 1.777 |
| no copies, no decode, no tensor-core instruction | 1.055 | - |
| floor | 1.488 | 1.488 |

- Large row counts: the decode (NVFP4 36 %) and the copies (27 %) are the limit. Each row tile of 128 rows
  decodes the weights of its expert again (512 rows for each expert give 4 decodes of the same weights).
- Small row counts (128..8,192 rows, 128 experts in use): the time is the read of all stored weights of the
  experts in use (0.2 to 0.7 GB, more than L2). One CTA does its K steps in sequence, with two barriers and
  one wait for device memory in each step. So the time is (K steps) x (latency of one step). See idea 13.

## 3. Idea table

Times in us. "v1" = version 1 in the same batch. Cases compared = cases of the benchmark with bit-equal
output on the card for the variant.

| # | Idea | Isolated before -> after (same batch, unit) | Output identical (cases compared) | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 1 | Version 2 kernel: cp.async ring of stages, `ldmatrix.x4` operand loads, warp tile 64 x 32, CTA 128 x 128, dynamic shared memory | dense wq 8,192 rows: v1 692 -> 597 (big2); 2,048 rows: 207 -> 203 | yes (26 quick + full list) | tile list for experts (16 B for each row tile) | adopted as the base of the next ideas |
| 2 | Output written as pairs of BF16 values (one store for two values) | bound from ablation "no output": 0.10 ms of 0.635 ms (8,192 rows, batch b1); big2 -> big2e about 635 -> 600 (disturbed) | yes | 0 | adopted (part of all "h" and "y" variants) |
| 3 | More copy stages for the big tile (3 or 4 in place of 2) | 8,192 rows: 630..770 against 600 with 2 stages (disturbed, same batch) | yes | shared memory 61..82 KB: 1 CTA for each SM | rejected: shared memory is 102,400 B for each SM, more stages halve the CTAs on an SM |
| 4 | NVFP4 decode with a table of 4,096 single values (8 KiB) in place of 65,536 byte pairs (256 KiB) | NVFP4 w13 65,536 rows: 14,850 (big2) -> 4,822 (big2h, with idea 6); table reads were 76 % of the time | yes | 8 KiB device memory | adopted; the pair table does not stay in the L1 cache |
| 5 | MXFP8 decode with a table of 65,536 values (128 KiB; index = scale code and byte) | MXFP8 w13 65,536 rows: v1 6,611 -> 3,192 (big2) | yes | 128 KiB device memory | adopted. The benchmark uses few scale codes (about 2.5 KiB of the table in use). Not verified with the scale codes of the real model in isolation (the end-to-end check covers the real weights) |
| 6 | Each thread computes the addresses of its copies, decode blocks and `ldmatrix` rows one time before the K loop | dense wq 8,192 rows: 597 (big2) -> 478 (big2h, with idea 2); 2,048 rows: 203 -> 161 | yes | registers 126 -> 128 (still 2 CTAs for each SM) | adopted |
| 7 | 1..16 rows: CTA of one warp for 16 columns, 16 stages in flight (nar2h) | 16 rows, 8 dense cases: v1 59..127, reference 32..60 -> 14..27. But 1 row: attn_wq 64 (reference 33), unembedding 1,806 (reference 1,120, v1 1,002); 4 rows: unembedding 2,184 | yes | 0 | rejected after the in-situ profile of the decode round showed the unembedding slower than the reference (1.81 against 1.23 ms). The time of this variant goes up when the rows are few and the columns are many. Cause not found (hypothesis: all CTAs read the same few activation rows at the same time) |
| 8 | CTA of 32 x 64 (8 warps of 16 x 16), 4 stages (low2h) for calls with few CTAs | 256 rows, N of 24..1,024: v1 41..89, reference 34..63 -> 16..35. 1 row, 8 dense cases: reference 30..54 -> 18..34 (attn_wq: 34.0 against 32.7 for the reference); 16 rows: 17..31 | yes | 0 | adopted when it gives 188 CTAs or less (this includes all calls with 1..16 rows but the unembedding) |
| 9 | K step 64 for the tile 64 x 64 (mid2hk64): half the barriers and waits | 2,048 rows, N 384: v1 64 -> 40; 8,192 rows, N 24..64: v1 42..93 -> 24..62 | yes | 0 | adopted when the tile 64 x 64 gives 188 CTAs or less |
| 10 | Other tiles: 128 x 64 (tall), 16 warps (256 x 64, 128 x 128), warp tile 64 x 64 (CTA 128 x 256, 202..214 registers) | no gain in the same batch (batches b2..b5, most runs disturbed) | yes | - | rejected: 16 warps or more than 128 registers leave 1 CTA for each SM |
| 11 | Expert kernels: ring of the stored weight bytes deeper than the ring of the activations (4, 6, 8 stages) | 4 stages on the tile 64 x 64 (mid2h): NVFP4 w13 2,048 rows 1,003 (v1) -> 777; no gain on the tile 128 x 128 | yes | shared memory | kept for the tile 64 x 64 with K step 32 and 64; rejected for 128 x 128 |
| 12 | Plain loads and one stage in place of the cp.async ring (two barriers for each K step, the thread loads to registers and stores to shared memory; experts: decode from the registers) | dense 8,192 rows wq: big2h 478 -> big2y 679 (154 registers, 1 CTA for each SM): lost. Tile 64 x 64 with K step 64 (mid2yk64, 70 registers, 4 CTAs for each SM): wq 2,048 rows 161 -> 151; wr 8,192 rows 100 -> 89; wk 2,048 rows 63 -> 58. Unembedding (201,024 columns), 1 / 4 / 16 rows: 624 / 631 / 643 (reference 1,120 / 1,304 / 1,494; v1 1,002 / 1,007 / 1,021; byte floor 603) | yes | 0 | adopted for the tile 64 x 64 when it gives 189..1,024 CTAs, for K <= 64, and for 1..16 rows with more CTAs (unembedding of the decode rounds); rejected for the tile 128 x 128 (dense) |
| 13 | Expert kernels, few rows for each expert: long K step (64 or 128) on the tile 64 x 64 (fewer barriers and waits for each byte read; 2 to 4 CTAs for each SM) | MXFP8 w13 (mid2yk128): 128 rows 771 -> 304; 2,048 rows 1,361 -> 553 (121 % of the byte floor); 8,192 rows 1,476 -> 852. MXFP8 w2: 2,048 rows 585 -> 284. NVFP4 w13 (mid2hk64): 2,048 rows 829 -> 604; 8,192 rows 1,314 -> 833. NVFP4 w2: 2,048 rows 302 -> 273 | yes (397 quick cases; emulation) | registers 104..125 (2 CTAs for each SM) | adopted: mean rows for each expert below 128 |
| 14 | Expert kernels, tile 128 x 128 with plain loads and K step 128 (big2yk128) | MXFP8 w13 16,384 rows: big2h 1,604 -> 1,271; w2: 761 -> 695. At 65,536 rows it loses: 3,096 -> 4,060. NVFP4 w13 65,536 rows: 4,835 -> 4,341, but w2 loses: 1,646 -> 2,278 | yes | 242..248 registers, 1 CTA for each SM | adopted for MXFP8 with a mean of 128..255 rows for each expert; not for NVFP4 (gain and loss depend on K) |
| 15 | Ablation switch in the version 1 kernel (template argument, 0 in the product) | no change of the product code path (same machine code for ABL = 0) | yes | 0 | adopted (benchmark only) |

In situ (mx_ref --profile, clean, one run, final source; details in the node result): prefill chunk of 256 rows
252.8 ms (version 1: 276.7, reference path: 310.6); decode round of 1 row 40.7 ms (version 1: 91.3, reference
path: 55.7). With the default weight definition (hf) the engine does not call the fast NVFP4 expert kernel
(44 of 48 expert layers): with --expert-weights exact the chunk of 256 rows takes 65.4 ms (version 1: 113.1) and
the chunk of 2,048 rows 214.6 ms (version 1: 316.5, reference path: 1,330.5).

Stop reason: deadline of the task. The targets (dense 80 % of the peak, experts within 1.5 x of the floor)
are reached only for the small MXFP8 shapes. See the node result for the table of all production shapes.

## 4. Rule of the engine (src/engine/fast_plan.hpp)

Dense, `dense_shape2_id(M, N, K)`:
1. K <= 64: mid2yk64.
2. 188 CTAs of 32 x 64 or less: low2h.
3. 188 CTAs of 64 x 64 or less: mid2hk64.
4. 1,024 CTAs of 64 x 64 or less, or 1..16 rows: mid2yk64.
5. else big2h (128 x 128).

Experts, `expert_shape2_id(rows, experts_used, mxfp8)`:
1. Mean rows for each expert below 128: NVFP4 mid2hk64, MXFP8 mid2yk128.
2. MXFP8, mean below 256: big2yk128.
3. else big2h.

The rule is a set of thresholds from the measurements of sections 3 and 5. It is not the best variant for
each shape: see next idea A.

## 5. Closed doors

| Idea | Closed by | Evidence | Reopen if |
|---|---|---|---|
| 3 or 4 cp.async stages for a CTA of 128 x 128 | isolated test, device fact | batches b2..b4, shared memory 102,400 B for each SM | a staging layout below 51 KB for 3 stages (for example K step 16) |
| NVFP4 table of byte pairs | isolated test | batch b6: 14,850 against 4,822 us | never on this device (256 KiB against L1) |
| 16-warp CTAs, warp tile 64 x 64 | isolated test, register count | batches b2..b5, ptxas: 202..214 registers | a code form with 128 registers or less for the 64 x 64 warp tile |
| Plain loads for the dense tile 128 x 128 | isolated test | batch b6: 679 against 478 us | the register count goes to 128 or less |
| K step 128 with plain loads for NVFP4 with few rows | isolated test | batch b8: no gain against K step 64 with the copy ring (numbers in section 6, E) | the NVFP4 decode gets cheaper (idea F) |
| Launch cost as the limit of the small shapes | arithmetic and test | 2 us launch against 14..60 us | - |
| CTA of one warp for 16 columns (nar2h) for 1..16 rows | isolated test and in-situ profile | 1 row: 64 us against 33 us (reference) for attn_wq, 1.8 ms against 1.1 ms for the unembedding | the cause of the slow runs with few rows is found and removed; it is the fastest variant at 16 rows by up to 3 us |

## 6. Next ideas and expected value

| # | Idea | Attacks | Expected value | Exactness | Cheapest test |
|---|---|---|---|---|---|
| A | Rule from a cost model in place of thresholds: time = K steps x step time(CTAs on one SM) for each variant. Examples of what the thresholds lose now: wo 1,024 rows 101 (rule) against 84 (big2h); wq 2,048 rows 161 against 151; wk 8,192 rows 212 against 187 | dense mid shapes | 5..20 % on about 6 of 45 dense shapes [M for the examples] | no change of the kernels | host table test and one batch |
| B | Copy warps apart from tensor-core warps in one CTA (the hardware notes say that tensor-core work overlaps with other work only when it is in other warps), or copies of 2 K steps in one cp.async group | dense big tile: the 0.15 ms of copies in 0.469 ms | 8,192 rows: 0.47 -> 0.33..0.36 ms (69..75 % of the peak) [E from the ablation] | same operands, same order | one variant, ablation again |
| C | Less work for `ldmatrix` and barriers in the K step: K step 64 for the tile 128 x 128 with 128 registers or less; A operands of one warp loaded one time for 2 column tiles | dense: the 0.07 ms between "no copies" 0.319 and the floor 0.248 | up to 0.05 ms at 8,192 rows [E] | same operands | one variant |
| D | Expert kernels, many rows for each expert: row tile of 256 or 512 rows for each decode (decode one time, use it for 2 or 4 row tiles of 128), for example CTA of 16 warps with warp tile 64 x 16 and K step 32, or two passes over the same decoded stage | NVFP4 decode: 36 % of 4.8 ms at 65,536 rows | NVFP4 w13 65,536 rows 4.5 -> about 3.3 ms; MXFP8 3.1 -> about 2.5 ms [E] | same operands | one variant |
| E | (closed, see section 5) NVFP4 with few rows and K step 128 | - | measured with plain loads (mid2yk128): 327 / 560 / 644 / 978 us against 350 / 564 / 604 / 833 us for mid2hk64 at 128 / 512 / 2,048 / 8,192 rows: no gain. NVFP4 with few rows is bound by the decode, not by the K-step latency | - | - |
| F | Decode of NVFP4 with fewer instructions for each value (for example one table read for a byte = two values with a table for each scale code that is in use in the K step, kept in shared memory; or packed arithmetic in registers) | NVFP4 decode: the small shapes are at 222..254 % of the byte floor, the big shapes spend 36 % in the decode. In situ (exact weights) the NVFP4 experts are 34 of 65 ms for a chunk of 256 rows | small shapes toward the MXFP8 result (125 % of the byte floor): NVFP4 w13 2,048 rows 0.61 -> about 0.35 ms [E] | the table holds the result of the same expression | micro test of the decode alone (ablation bit 16 gives the bound) |

## 7. Ideas outside the quality rule

None was built. Reported only:
- BF16 copies of the expert weights in device memory (decode one time at load): exact, removes the decode,
  but costs 4 x (NVFP4) or 2 x (MXFP8) the device memory of the expert weights. This is a resource trade for
  the owner, not an output change. Bound from the ablation: NVFP4 65,536 rows 4.8 -> about 3.1 ms, but the
  bytes read from device memory go up by the same factor for the shapes that are bound by bytes.
- No idea that changes the output was tested.

## 8. Evidence

Raw data of all batches (b1..b9), scripts, register reports and machine code: `~/.ai-tmp/maxout-g4/p1/`
(`res/bN/*.jsonl`, `sass/`, `outN.log`).
