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

---

# Part 2 (node N3, 2026-12-09, 21:40Z to 2026-12-10): default weight bits on the fast expert path, decode-round expert shapes, follow-ups

Scope of part 2: the files of part 1, the new kernel `kernels/fast_gemm_rows16.cuh`, the new options of
`tools/mx_bench_kernels` (`--wdef`, `--decode`, `--cold`, `--nv-codes`, `--n16`). Part 1 is not changed.

Labels as in part 1. "clean" in part 2 = the job ran under the exclusive card lock (`/content/mx/card.lock`) and
no other compute process was on the card before and after it. Batches: a1 (21:54Z), a2 (22:13Z), a3 (22:23Z),
a4 (22:58Z, disturbed: another engine ran on the card), a5 and later (see the node result). Evidence:
`~/.ai-tmp/maxout-g4/n3/res/`.

## 9. Method changes of part 2 (they change how to read the numbers)

1. Cold L2 for decode-round cases (`--cold`). In a decode round 37 to 55 experts are in use; their stored bytes
   (55 x 3.0 MB for gate_up, 55 x 1.5 MB for down) fit in the L2 cache (128 MiB) or nearly. The benchmark of part
   1 repeats one call, so the weights came from L2 and a call ran faster than its byte floor (down, 55 experts,
   no table read: 36.5 us at a floor of 53.7 us [M, a2]). In the engine each layer application reads other
   weights. With `--cold` a kernel reads 192 MiB of other memory before each timed round (not timed). All
   decode-round numbers of part 2 are cold.
2. Scale codes of the checkpoint (`--nv-codes real`). The synthetic NVFP4 weights of part 1 have 104 block
   scale codes with equal weight. The checkpoint has 48 codes in total (79..126, no zero, no negative), 25 to 43
   for each expert matrix, and the 16 most frequent codes of an expert cover 99.5 % of its blocks [M, host count
   of all 40 NVFP4 scale tensors]. The size of the table storage in use depends on this, and with it the speed of
   each table variant (a pair table is 3.5 times slower with the 104 codes). Decode-round numbers of part 2 use
   `real`.
3. Routing of decode rounds (`--decode`): exactly 37 (8 streams), 55 (16 streams), 78 (8 streams x 8 rows) and
   90 (16 streams x 8 rows) used experts of 128, each with 1 row or more and a skew (docs/NODE_TABLE.md,
   sections 9 and 10), in place of 128 experts with equal row counts.

## 10. Limiting factors found in part 2

NVFP4, 16 streams plain (55 experts, 128 rows), gate_up, kernel of part 1 with a 16 x 128 tile and plain loads
(wide2yk128), L2 not cold, synthetic codes [M, a1, clean]:

| Variant | us |
|---|---|
| full | 239.5 |
| no table read in the decode | 142.0 |
| no weight read and no decode | 49.9 |
| byte floor (107.0 with cold L2) | 107.0 |

- The table reads of the decode (one read for each value, each warp reads 32 different addresses) and the
  instructions around them are 41 % of the time. MXFP8 has the same number of values and reads, but twice the
  bytes: it is at 132 % of its byte floor, NVFP4 at 224 %.
- The measured peak of plain FP32 instructions of this card (106.8 TFLOPS, about 9 warp instructions for each
  nanosecond and SM) is far above the instruction rate of these kernels (about 1.3 to 1.6 for each nanosecond
  and SM [C from M]): the kernels do not wait for an issue slot, they wait for loads.
- The L1 storage of an SM is shared by the shared memory of its CTAs, the decode tables and the weight bytes in
  flight. Evidence [M]: a pair table (1 KiB for each scale code and expert) is fast in a kernel with 4.5 KB of
  shared memory for each CTA, and 2 to 3 times slower than the table of single values in the kernels with 26 to
  70 KB of shared memory (idea 17); per-expert pair tables cost 10 to 14 % against one table; CTAs of 4 warps
  (8 CTAs with other experts on one SM) are 3 times slower with per-expert pair tables.

Dense, 2,048 x 3,072 x 2,304 (attn_wq), tile 128 x 128 (big2h) [M, a4, disturbed batch, one run]:

| Variant | us |
|---|---|
| full | 170.0 |
| no copies after the first stage | 115.0 |
| the same copy instructions, but each copy reads the bytes of K step 0 again | 176.7 |

- The cost of the copies is the copy instructions and their waits, not the transport of new bytes from L2. This
  supports idea B (copy warps apart from the tensor-core warps) for the dense kernel. For the NVFP4 expert
  kernel with the same tile (gate_up, 65,536 rows) the transport is a part: full 4,182, hot bytes 3,373, no
  decode 3,077, no copies 2,548 us [M, a4, disturbed].

## 11. Idea table of part 2

Times in us. All kept ideas are bit-equal to the reference kernels on the card (quick list with each variant
and both weight definitions: 692 cases in batch a3; production shapes: see the node result).

| # | Idea | Isolated before -> after (same batch) | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 16 | Default weight definition `hf` on the fast NVFP4 kernel: one table of 4,096 BF16 values for each expert, with the outer scale inside (bf16(inner value x scale), the expression of k_dequant_nvfp4_scaled), selected for each CTA; no output scale | in situ, chunk of 256 rows: 252.8 ms (part 1, NVFP4 on the reference kernels) -> 67.6 ms; `exact` in the same batch 67.1 ms. Isolated cost against `exact`: tile 128 x 128 +0.2..1 %, tile 64 x 64 +3..12 % | yes: 22 production cases, end-to-end dumps byte-equal to MX_REF=1 at chunks of 256 and 2,048 rows | 1 MiB for each expert matrix set, 41.9 MB in total | adopted. `FastPath::expert(..., scale_in_weight)` |
| 17 | Idea F in the shared-memory kernel: table of byte pairs (one read for two values) with per-expert tables | gate_up, 16 chunk rows: 370 -> 1,055; 2,048 chunk rows (tile 128 x 128): 1,389 -> 1,598; 8,192: 4,207 -> 4,872 [M, a3, clean, real codes] | yes | 16 to 48 KiB of table in use for each expert | rejected: the pair table and the shared memory of the CTA do not fit together in the L1 storage |
| 18 | Decoded block to shared memory in two 16-byte stores (in place of 8 stores of 4 bytes) | tile 128 x 128, 6 shapes: -1..-3 % (4,207 -> 4,069; 1,389 -> 1,362), one case +2.6 %; tile 64 x 64 with K step 128: 0 % | yes | 0 | rejected: inside the noise threshold of 3 % |
| 19 | 16-row NVFP4 kernel (`k_nv16`): the weights do not pass through shared memory; each lane makes its two operand registers from the stored bytes with two reads of a table of byte pairs (one table for `exact`; per-expert tables for the code range of each expert for `hf`); CTA of 8 warps, 16 x 128, K step 128 | 16 streams plain, cold: gate_up 280.7 -> 185.0 (exact), 281.4 -> 203.5 (hf); down 123.1 -> 91.8, 127.7 -> 99.9. 262 / 263 % -> 173 / 190 % of the byte floor (gate_up) [M, a3, clean] | yes (emulation and card) | pair tables: about 35 KiB for each expert and matrix (code range x 1 KiB), about 180 MB for all 40 NVFP4 matrix sets when each one was used in a round [C from the code ranges] | kept as the kernel form; its pair tables were replaced by the tables of single values (idea 25) |
| 20 | Other CTA forms of `k_nv16`: 16 x 256 (2 column tiles more for each warp), 4 warps, 1 warp, K step 64 | cold, 16 streams, gate_up, exact: 185 (8 warps, 16 x 128) against 197 (16 x 256), 216 (4 warps, 16 x 128); hot: 1 warp 729, K step 64 285; hf with 4-warp CTAs 618 | yes | - | rejected |
| 21 | MXFP8 at decode-round routing: CTA of 4 warps and 16 x 64 with plain loads and K step 128 (w4yk128) | cold: 8 streams 177.7 / 95.4 -> 166.8 / 88.7; 16 streams 258.3 / 135.8 -> 232.8 / 117.9 (132 / 138 % -> 119 / 120 % of the byte floor); 8 x 8 rows 347 / 180 -> 328 / 170; 16 x 8 rows: equal [M, a3, clean] | yes | 0 | adopted when the 16-row tiles are at most 1.125 x the experts with rows |
| 22 | Idea D, one decode for 256 rows: CTA of 16 warps (4 x 4 warps of 64 x 32) | NVFP4 and dense: the launch fails (more than 65,536 registers for one CTA). MXFP8: 1,984 -> 2,114 (4,096 chunk rows), 3,119 -> 3,671 (8,192) [M, a4, disturbed] | yes (emulation) | - | rejected. The closed door of part 1 (16-warp CTAs) holds for the expert kernels too |
| 23 | `k_nv16`: all table reads of a K step before its tensor-core instructions (an instruction then does not wait for its two reads) | pair tables: 16 streams gate_up 180 -> 172 (exact), 194 -> 193 (hf). Tables of single values: 176 -> 168, 175 -> 170; down 79 -> 76, 81 -> 77 [M, a5, two runs, agree within 2 %] | yes | 32 registers | adopted with idea 25 |
| 23b | `k_nv16`: touch of the stored bytes of the next K step (4-byte read, value not used) | with idea 23: 172 -> 173, 193 -> 193, 87 -> 87 [M, a5] | yes | 0 | rejected: no gain |
| 24 | Touch of the next K step in the shared-memory kernel with plain loads (MXFP8) | 165 -> 164, 230 -> 230, 325 -> 321 [M, a4, disturbed] | yes (emulation) | 0 | rejected: no gain; the code was removed |
| 25 | `k_nv16` with the tables of single values of idea 16 (8 KiB for each expert, about 0.5 KiB of it in use) in place of the pair tables: four table reads for each tensor-core instruction in place of two, but 16 to 30 times less table storage in the L1 of the SM; with idea 23 (n16w8c2nb) | cold, two runs. 16 streams plain: gate_up 180 -> 167 (exact), 194 -> 169 (hf); down 88 -> 76, 96 -> 77. 8 streams: 127 -> 115, 136 -> 116; 64 -> 55, 69 -> 56. 16 x 8 rows: 303 -> 272, 339 -> 275; 150 -> 136, 165 -> 136. Chunk of 256 rows (2,048 GEMM rows): 481 -> 432, 537 -> 439 (shared-memory kernel: 570, 576) [M, a5] | yes | no pair tables (0 MB more than idea 16); `hf` has the speed of `exact` | adopted as the rule variant. The pair-table variants stay in the benchmark only |
| 26 | Other CTA forms with the tables of single values: 16 x 64 with 8 warps (n16w8c1n), 16 x 256, 4 warps | 16 streams gate_up, hf, without idea 23: 175 (16 x 128) against 174 (16 x 64, 8 warps), 196 (16 x 256), 206 (4 warps, 16 x 64), 183 (4 warps, 16 x 128) [M, a5] | yes | - | rejected (equal or slower) |

## 12. Rule of the engine after part 2 (src/engine/fast_plan.hpp)

Experts (`FastPath::expert`), with tiles16 = sum over the experts of ceil(rows / 16) and used = experts with rows:
1. NVFP4 and tiles16 <= 2.5 x used (`nv16_rule_id`; the limit is the switch `MX_FAST_NV16_TILES` in percent,
   default 250, see idea 27; the switch `MX_FAST_NV16=0` turns the kernel off): the 16-row kernel n16w8c2nb
   (plain and speculative decode rounds, prefill chunks up to 256 rows).
2. MXFP8 and tiles16 <= 1.125 x used (`expert_shape2_rule`): w4yk128 (4 warps, 16 x 64, plain loads, K step 128).
3. Else the rule of part 1 (`expert_shape2_id`).
Both weight definitions of NVFP4 use the same variants; `hf` and `bf16` read the per-expert tables of idea 16.
A caller that sets `FastPath::force_expert2` to a variant gets that variant of the shared-memory kernel and
not the 16-row kernel.

Dense: not changed in part 2.

## 13. Closed doors of part 2

| Idea | Closed by | Evidence | Reopen if |
|---|---|---|---|
| Table of byte pairs in the shared-memory kernel (idea F as planned in part 1) | isolated test, clean | a3: 2 to 3 times slower on all prefill shapes | a kernel form with less than about 8 KB of shared memory for each CTA, or a device with separate L1 storage |
| Per-expert pair tables in a kernel with more than 4 CTAs for each SM | isolated test | a2, a3: 4-warp CTAs 3 times slower with `hf` | - |
| 16-warp CTA with one decode for 256 rows (idea D in this form) | launch error and isolated test | a4: more than 65,536 registers (NVFP4, dense); MXFP8 7 to 18 % slower | a decode shared by two CTAs (not possible with shared memory of one CTA), or a kernel form with 64 registers or less for each thread |
| 16-byte stores of the decoded blocks | isolated test, two batches | a3, a5: 1 to 3 % | never as a single change (below the threshold) |
| Touch of the next K step (prefetch by a read) | isolated test | a4, a5: 0 % | - |
| Synthetic NVFP4 weights with 104 equal scale codes for speed tests of table variants | measurement of the checkpoint | the checkpoint has 25 to 43 codes for each expert matrix | another checkpoint |
| Repeated decode-round calls without `--cold` | measurement | a2: faster than the byte floor | - |

## 14. Next ideas after part 2, ranked by expected value

| # | Idea | Attacks | Expected value | Exactness | Cheapest test |
|---|---|---|---|---|---|
| B | Dense big tile: 6 tensor-core warps (2 x 3 warps of 64 x 32, tile 128 x 96) and 2 copy warps that issue all cp.async copies of the CTA (the same 8 warps and registers, so 2 CTAs for each SM stay). Part 2 measured that the copy cost is the copy instructions and their waits, not the transport (section 10) | attn_wq, attn_wo, attn_wk at 2,048 rows and more: 475 us (8,192 rows) with 316 us without copies | 8,192 rows: 475 -> about 350..380 us (62..68 % of the peak) [E]; in situ about 4 % of a chunk of 2,048 rows | same operands, same order | one dense variant in a new kernel file; the ablation exists |
| G | NVFP4 decode rounds: what the 16-row kernel waits for. It is at 142..160 % of the byte floor (cold) and its instruction rate is 6 times below the plain-instruction peak. Candidates: activations by direct loads (no shared memory, no barrier in the K step); 2 K steps of stored bytes in registers (needs a form with 64 registers); tile lists sorted so that one SM gets CTAs of one expert | the 44 NVFP4 layer applications of a decode round: about 10.7 ms of expert time at 16 streams (hf) against a floor of 7.1 ms [C from M] | to 130 % of the floor: -1.5 ms for each round at 16 streams [E] | same operands | ablations of `k_nv16` in the benchmark (no barrier, no stored-byte read, no tensor-core instruction) |
| H | Experts with 17 to 127 rows (chunks of 512 to 2,048 rows): the shared-memory kernel is at 290..400 % of its floor. A 16-row-kernel form for 32 or 64 rows (2 or 4 row tiles for each warp, decode one time for each warp) | prefill chunks of 512..2,048 rows: experts are 46 % of the chunk time | NVFP4 gate_up at 2,048 chunk rows 1,340 -> about 900 us [E] | same operands | variant of `k_nv16` with RT = 2 and 4 |
| A | Rule from a cost model (part 1) | dense mid shapes | 5..20 % on about 6 of 45 dense shapes | no kernel change | host table test and one batch |
| C | Fewer ldmatrix and barriers in the dense K step (part 1) | dense | up to 0.05 ms at 8,192 rows | same operands | one variant |

## 15. Evidence of part 2

`~/.ai-tmp/maxout-g4/n3/res/aN/` (JSON lines of each job, `status` with the lock mode and the processes on the
card before and after each timing job), `~/.ai-tmp/maxout-g4/n3/res/schist.log` (scale code count of the
checkpoint), `~/.ai-tmp/maxout-g4/n3/vm/` (chain scripts and job lists), `~/.ai-tmp/maxout-g4/n3/scr/` (table
scripts). The node result has the final tables.

## 16. Final numbers of part 2 (batches a7, a8, a9; all timing jobs clean, exclusive card lock)

Idea 27 (adopted): limit of the 16-row NVFP4 kernel from 150 % to 250 % (tiles16 <= 2.5 x used). In situ, `hf`,
ms for each prefill chunk, source of each batch, one run each and one repeat where two values are given [M]:

| Chunk rows | limit 150 % | 200 % | 250 % | 400 % | always | 16-row kernel off |
|---|---|---|---|---|---|---|
| 16 | 34.15 (a8) | - | - | - | - | 39.09 (a8) |
| 64 | 43.2 (a8; the limit has no effect at this size) | - | - | - | - | 50.9 (a8) |
| 256 | 65.57, 65.18 (a9) | 62.77 (a9) | 60.83, 60.82 (a9) | 61.84 (a8) | 61.07 (a8) | - |
| 512 | 83.17, 83.14 (a9) | 83.11 (a9) | 83.20, 83.17 (a9) | 86.05 (a8) | - | - |
| 1,024 | 129.80 (a9) | - | 129.56 (a9) | - | - | - |

At 256 chunk rows the expert nodes go from 23.4 + 10.1 ms to 19.7 + 9.4 ms. 400 % is slower at 512 chunk rows,
so the limit is 250 %. Output: bit-equal (same kernel, other calls).

In situ with the final source (a9, clean, one run each, ms for each prefill chunk) [M]:

| Chunk rows | `hf` (default) | `exact` | part 1 state (`MX_FAST_EXPERT_NVFP4=0`, `hf`) |
|---|---|---|---|
| 256 | 60.83 | 60.81 | 252.90 |
| 2,048 | 231.67 | 230.80 | 564.34 |

Decode round of 1 row at a context of 256 rows: 31.8..32.0 ms, experts 2.28 + 1.36 ms (part 1 state: 39.56 ms,
experts 7.26 + 4.05 ms; 16-row kernel off, a7: 35.82 ms).

One layer application at decode-round routing, isolated, cold L2, real scale codes, 20 rounds, two runs that
agree within 1 % (a7), us, before (rule of part 1) -> after, and percent of the byte floor at 1,536 GB/s [M]:

| Case (experts used, GEMM rows) | NVFP4 `hf` gate_up | NVFP4 `hf` down | MXFP8 gate_up | MXFP8 down |
|---|---|---|---|---|
| 8 streams (37, 64) | 187.8 -> 116.5 (162 %) | 90.2 -> 55.5 (154 %) | 176.7 -> 166.4 (126 %) | 95.4 -> 88.3 (134 %) |
| 16 streams (55, 128) | 276.6 -> 168.2 (157 %) | 122.3 -> 74.4 (139 %) | 250.5 -> 233.9 (119 %) | 131.1 -> 117.8 (120 %) |
| 8 streams x 8 rows (78, 512) | 368.0 -> 224.3 (148 %) | 158.8 -> 97.7 (128 %) | 337.4 -> 323.0 (116 %) | 174.4 -> 166.2 (119 %) |
| 16 streams x 8 rows (90, 1,024) | 413.8 -> 272.4 (155 %) | 179.1 -> 127.6 (143 %) | 385.8 (120 %, not changed) | 200.4 (124 %, not changed) |

`exact` is within 1 % of `hf` in each NVFP4 case. The target of 130 % of the byte floor is reached for MXFP8
(but 8 streams down: 134 %) and for NVFP4 down at 8 streams x 8 rows. It is not reached for the other NVFP4
cases (139..162 %): idea G of section 14 is the next step for them.

Dense ablation of section 10, repeated clean (a5), attn_wq at 8,192 rows, tile 128 x 128: full 475 us, no copies
after the first stage 316 us, copies that read hot bytes 540 us. Idea B was not built in this node.

Verification of the final source (a9): section "Verification" of the node result.

# Part 3 (nodes N5 and N5c, 2026-12-10, 00:36Z to 05:56Z): NVFP4 row tiles of 16 RT rows, copy warps, the loads of the 16-row kernel

Scope of part 3: the new kernels `kernels/fast_gemm_rowsn.cuh` (`k_nvr`) and `kernels/fast_gemm_cw.cuh`
(`k_gemm2cw`), the switches `MX_FAST_NVR` and `MX_FAST_CW`, the options `--nvr`, `--cw`, `--nvr-map`, `--cw-rule`
of `tools/mx_bench_kernels`. Parts 1 and 2 are not changed.

Labels as in part 1. "clean" as in part 2. All expert numbers of part 3: NVFP4, weight definition `hf`, real
scale codes, cold L2 (`--cold`), isolated = one layer application in `tools/mx_bench_kernels`. Batches: b1
(00:56Z), c1 (04:04Z), c2 (04:33Z), c3 (05:30Z), c4 (05:42Z); all timing jobs clean. Evidence: section 23.

## 17. Limiting factors found in part 3

1. Decode rounds, 16-row kernel (16 streams, 55 experts, gate_up; us) [M, b1, clean]: full 169.7; no table read
   167.4; stored bytes of K step 0 again 118.8; no stored-byte load after step 0: 129.2; the same and no table
   read 50.8; byte floor 107.0. The time is the transport of the stored bytes at 0.96..1.03 TB/s (gate_up) and
   1.02..1.21 TB/s (down) at all four round shapes, against the read peak of 1.536 TB/s. The table reads (78 us
   when the bytes are hot) are hidden below the wait for the bytes. The MXFP8 kernel of the same rounds (stored
   bytes through shared memory, each thread loads another 16-byte piece) moves 1.22..1.29 TB/s (part 2).
2. Not the cause of the 0.98 TB/s [M, c1, c2]: the number of K steps of stored bytes in flight (touch 1, 2 and
   4 steps ahead: 0 %; loads one step ahead: 0 % for gate_up), the table reads (no table read: -1 %), the
   activation staging (staged for step 0 only: 0 %).
3. Prefill, experts with 17 to 512 rows, the new form r4w8c2 (64 x 128, K step 128; gate_up, 2,048 chunk rows;
   us) [M, b1]: full 1,511; no table read 1,229; stored bytes of step 0 again 1,424; no stored-byte load after
   step 0: 1,173; the same and no table read 615. The table reads are the largest part, and their cost depends
   on the shared memory of the CTAs on the SM: 4.9 ns for each warp read and SM here against 1.6 ns in the
   16-row kernel [C]. The same tile with a K step of 64 (half the staged activation bytes) is 24 % faster.
4. The best form (r4w8c2k64; gate_up, 2,048 / 8,192 chunk rows; us) [M, c2]: full 1,139 / 3,459; no table read
   902 / 2,593; no stored-byte load after step 0 and no table read 639 / 2,095; tensor-core floor 372 / 1,488.
   With no weight work at all the kernel is at 140..170 % of the tensor-core floor: each of the 18 column CTAs of
   a row tile stages the same 64 activation rows again (1.36 GB of activation bytes for 75 MB of activations at
   2,048 chunk rows [C]) and has two barriers for each K step.
5. Reads of shared memory with a different address for each lane are slow [M, c1]: the table reads of r4w8c2
   cost 558 us from device memory and 1,622 us from a table in shared memory (bank conflicts).
6. Dense big tile [M, b1]: no copies after the first stage: big2h 157.6 -> 114.0 us (attn_wq, 2,048 rows); the
   copy warps do not remove this cost (cw8c2 159.7 -> 134.5).

## 18. Idea table of part 3

Times in us. All kept ideas are bit-equal to the reference kernels on the card (kernel benchmark: 922 cases in
b1, 185 in c1, 77 in c2; each timed line compares its output; end-to-end dumps: section 22).

| # | Idea | Isolated before -> after (same batch) | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 28 | Idea H: `k_nvr`, the form of the 16-row kernel with RT instruction tiles of 16 rows for each warp: one read and one decode of the stored weights of a column block for 16 RT rows, no weight tile in shared memory. Forms: RT 1, 2, 4, 8; 4 or 8 warps; 64 or 128 columns; K step 64 or 128 | against the rule (mid2hk64 or big2h): 512 chunk rows -21 % / -20 % (r2w4c2); 1,024: +1..+3 % / -10 %; 2,048: 1,317.5 -> 1,144.0 / 699.0 -> 570.2; 4,096: 2,320.5 -> 1,902.3 / 1,217.7 -> 950.1; 8,192: 4,119.6 -> 3,465.3 / 2,193.2 -> 1,867.1 (r4w8c2k64) [M, b1, c1, two runs each] | yes | 56 registers for each thread, 9 to 18 KB of shared memory for each CTA | adopted with ideas 31 and 32: the map of section 19 |
| 29 | `k_nvr` forms that lost: RT 8 (r8w8c1, r8w8c2, r8w8c2k64, r8w8c1k64), 64 columns (r4w8c1, r4w8c1k64), K step 128 at 64 rows (r4w8c2, r4w4c2), RT 2 above 512 chunk rows | all slower than r4w8c2k64 at 2,048 chunk rows and more (1,330..2,053 against 1,144) [M, b1] | yes | - | rejected |
| 30 | Activation operands by direct loads (no shared memory, no barrier in the K loop; `d`) | 16 streams: 169.3 -> 240.9 (gate_up), 74.6 -> 142.8 (down) [M, b1] | yes | - | rejected: +50..+120 % |
| 31 | Stored bytes of K step s + 1 loaded before the instructions of step s (`p`) | rounds, down: -3..-5 % at all four shapes in 3 batches; rounds, gate_up: 0 %. Prefill: r4w8c2k64 1,138.6 -> 1,069.4 (2,048), 3,458.7 -> 3,344.7 (8,192); r2w8c2s 495.0 -> 462.7 (512) [M, b1, c1, c2] | yes | 36 registers live over the instructions | adopted in the prefill map. Not adopted for rounds (section 19) |
| 32 | ldmatrix of a row tile directly before its instructions (`s`; 4 activation operand registers live in place of 4 RT) | r4w8c2 1,511 -> 1,371; r8w8c2 1,544 -> 1,309; r2w8c2 663 -> 495 (512 chunk rows); with `p` on r4w8c2k64: 1,069.4 -> 1,040.4 (2,048), 3,344.7 -> 3,361.9 (8,192) [M, c1, c2] | yes | 0 | adopted in the prefill map |
| 33 | Table rows of the scale codes 64..127 of the expert in the shared memory of the CTA (`m`; a code outside the range is read from device memory) | prefill: r4w8c2 1,511 -> 1,809, r4w8c2k64 1,146 -> 1,188; rounds: down +10..+14 %, gate_up -6..+7 %; with `p`: gate_up of rounds -2.5..-6 % at all four shapes in two batches, down +4..+17 % [M, c1, c2] | yes | 2 KB of shared memory | rejected: limiting factor 5 |
| 34 | Touch of the stored bytes 2 or 4 K steps ahead (`u2`, `u4`) | rounds: 0 % at all 8 cells [M, c1] | yes | 0 | rejected |
| 35 | Table row of a block in registers (`g`: two 16-byte loads for each block, 8 addresses for each warp read, the 4 values of a lane by select and shift) | r4w8c2k64 1,138.6 -> 2,037.5; with `p` and `s` 1,040.4 -> 1,242.6; rounds 166.8 -> 225.6 [M, c2] | yes | - | rejected: the plain instructions cost more than the 4 reads |
| 36 | Row tiles of 32 rows in rounds (r2w4c2, r2w8c2) | 16 x 8 rows: 270.6 -> 273.5 / 128.1 -> 136.4 (r2w4c2); the other shapes +7..+60 % [M, c1] | yes | - | rejected: the 16-row kernel stays the rule of the rounds |
| 37 | Idea B: dense kernel with copy warps (`k_gemm2cw`: 6 or 8 tensor-core warps and 1, 2 or 4 copy warps) | attn_wq: 166.3 -> 170.2 (2,048 rows), 259.0 -> 263.6 (4,096), 483.0 -> 482.1 (8,192) (cw8c2, best form); two lines of big2h in the same job differ by up to 7 % [M, b1] | yes | 2 CTAs for each SM as before | rejected: no gain above the noise |
| 38 | Review R1, finding N1: the copy ring of `k_gemm2` refuses NVFP4 with a K step of 128 (`gemm2_ring_scales_ok`, static_assert) | - | - | - | adopted (no variant used it) |

## 19. Rule of the engine after part 3 (src/engine/fast_plan.hpp)

Experts, NVFP4 (`FastPath::expert`), in this order:
1. The 16-row kernel n16w8c2nb when the 16-row tiles are at most 2.5 x the experts with rows (part 2; not
   changed). This is the rule of all round shapes; no variant of part 3 is faster there by more than 5 %, and a
   caller needs no forced variant (`FastPath::force_expert2` stays -1; a value of 0 or more still skips the
   16-row kernel and `k_nvr`, as in part 2: it is a benchmark tool).
2. Else `k_nvr` by the map of `MX_FAST_NVR` ("variant:mean,...": the first entry whose mean is at least the
   mean rows of the experts with rows). Default "37:40,36:1000000": r2w8c2ps (32 x 128, K step 128) up to a
   mean of 40 rows, r4w8c2k64ps (64 x 128, K step 64) above. "0": off.
3. Else (K is not a multiple of the K step, or the map is off) the rule of part 2.
MXFP8 and dense: not changed. `MX_FAST_CW` (copy warps): default -1 = off.

Not adopted for rounds: r1w8c2pm for gate_up and r1w8c2p for down give -2.2 % (16 streams) to -4.9 % (8 x 8
rows) of the expert time of a layer [C from M], about 0.2..0.4 ms of a round at 16 streams. It needs one
variant for each matrix and no cause is known for the sign of the effect; reopen with an in-situ round test.

## 20. Closed doors of part 3

| Idea | Closed by | Evidence | Reopen if |
|---|---|---|---|
| Decode table in the shared memory of the CTA, read with one address for each lane | isolated test and ablation, clean | c1: table reads 558 us (device memory) against 1,622 us (shared memory) | a read form with no bank conflict (not known) |
| Prefetch by a read 1, 2 or 4 K steps ahead in the 16-row form | isolated test, 3 batches | a5 (part 2), c1: 0 % | - |
| Decode by select and shift from a table row in registers | isolated test | c2: +19..+90 % | - |
| Activation operands by direct loads | isolated test | b1: +50..+120 % | - |
| Row tiles of 128 rows (RT 8) in `k_nvr` | isolated test | b1, c1: slower than RT 4 with K step 64 at each size | a form with fewer live registers |
| Copy warps apart from tensor-core warps in the dense big tile | isolated test and ablation | b1: inside the noise; the copy cost stays (134.5 against 114.0 with no copies) | - |
| Row tiles of 32 rows for round shapes | isolated test | c1 | - |

## 21. Next ideas after part 3, ranked by expected value

| # | Idea | Attacks | Expected value | Exactness | Cheapest test |
|---|---|---|---|---|---|
| J | Prefill experts: stage the activation rows of a row tile one time for more columns (CTA of 64 x 256 with 4 column tiles for each warp needs 64 accumulator registers more: test RT 2 x CT 4; or two column blocks in sequence in one CTA with the staged activations kept for the second pass when K fits the shared memory) | limiting factor 4: 140..170 % of the tensor-core floor with no weight work | 2,048 chunk rows: 1,040 -> about 850 us [E] | same operands | one variant of `k_nvr` with CT 4 and RT 2; the ablation 17 exists |
| K | Rounds: the cause of the 0.98 TB/s of the stored bytes in the 16-row form is not found. Measured after the table was written (c3, 16 streams, us): full 169.9 / 74.5; a quarter of the load instructions for the same bytes (ablation 32) 160.0 / 71.5; the same and no table read (ablation 33) 156.4 / 65.2. So loads of one 16-byte piece for each thread (the form of the MXFP8 kernel, stored bytes through shared memory) can give 6 % at most, before the cost of the way through shared memory | limiting factor 1 | gate_up 168 -> 158 us at most [C from M]; low | same operands | a variant with raw stored bytes in shared memory (row stride with padding against bank conflicts) |
| M | Limit of the 16-row kernel of 150 % in place of 250 % now that `k_nvr` takes the calls above it: in situ at a chunk of 256 rows 55.99 -> 51.31 ms (c3, one run, `MX_FAST_NV16_TILES=150` with the default map; experts 19.74 + 9.76 -> 16.62 + 8.13 ms); isolated at 256 chunk rows: n16w8c2nb 434.7 / 193.8 against r2w8c2ps 385.5 / 194.1 | prefill chunks and prompt tails of about 128..384 rows | -8 % of such a chunk [M, one run] | same kernels, other calls | not adopted: a round of 16 streams x 8 rows has a mean of 11 rows for each expert, and row tiles of 32 rows with 8 warps are 35 % slower there (idea 36). Test first: `MX_FAST_NV16_TILES=150` in rounds of 16 x 8 rows with real routing (the kernel that each layer gets, and the round time) |
| L | Rounds: r1w8c2pm for gate_up and r1w8c2p for down | expert time of a round | -2..-5 % of the expert time [M isolated] | same operands | in-situ round with a switch for the rule kernel of each matrix |
| A, C | part 1 and 2 | dense | as before | - | - |

## 22. Final numbers of part 3 (batches c3 and c4; all timing jobs clean, exclusive card lock)

In situ, `hf`, ms for one prefill chunk (unprofiled wall of `mx_ref --profile`), default of part 2
(`MX_FAST_NVR=0`) against the map of section 19, same batch c3 [M, in situ, clean]:

| Chunk rows | part 2 | map | Change | Experts gate_up + down in the profile |
|---|---|---|---|---|
| 256 | 55.99 | 55.93 | 0 % (the 16-row kernel does these calls) | 19.74 + 9.76 -> 19.94 + 9.84 |
| 512 | 78.92 | 72.61 | -8.0 % | 28.78 + 14.19 -> 25.89 + 11.68 |
| 1,024 | 116.29 | 108.73 | -6.5 % | 39.60 + 20.74 -> 35.18 + 17.17 |
| 2,048 | 205.12, 205.15 | 179.25, 179.12 | -12.6 % (two runs) | 70.23 + 37.74 -> 53.73 + 28.22 |
| 8,192 | 751.39 | 696.11 | -7.4 % | 209.78 + 114.94 -> 175.34 + 94.14 |

The decode round of 1 row in the same profiles is not changed (2,048: 55.52 -> 55.03 ms; experts 2.29 + 1.66 ms).
Final source with no environment setting (c4, one run): 2,048 chunk rows 184.03 ms (experts 55.69 + 29.12);
the difference to 179.2 is between two batches (no part 2 run in c4).

Output [M]: logit dumps byte-equal to MX_REF=1 (cmp of the npz files) at chunks of 256, 512 and 2,048 rows for `hf`
and `exact` with the map (c3) and for `hf` with the final source and no environment setting (c4); counters:
nvr_calls 10 / 174 / 90, fallbacks 0, v2_to_v1 0. Kernel benchmark with the final rule (c4): 24 NVFP4 cases at
16..8,192 chunk rows and 16 cases at the four round shapes, `hf` and `exact`: all bit-equal; the rule gives
n16w8c2nb at 16 and 256 chunk rows and at all four round shapes, r2w8c2ps at 512, r4w8c2k64ps at 1,024 to 8,192.

Isolated, one layer application, the rule of part 2 against the rule of part 3 (us, percent of the floor) [M]:

| Chunk rows | gate_up | down |
|---|---|---|
| 512 | 615.3 -> 462.7 (185 %) | 311.1 -> 226.3 (173 %) |
| 1,024 | 752.1 -> 762.4 (303 %) | 383.5 -> 337.1 (247 %) |
| 2,048 | 1,325.2 -> 1,040.4 (280 %) | 700.6 -> 530.5 (285 %) |
| 8,192 | 4,125.3 -> 3,361.9 (226 %) | 2,185.0 -> 1,716.8 (231 %) |

The target of 150 % of the floor for 1,024 to 4,096 chunk rows is not reached (226..303 %). Limiting factor 4
of section 17 and idea J are the next step. At 1,024 chunk rows r2w8c2ps (696.2 / 369.6) is faster for gate_up
than r4w8c2k64ps (762.4 / 337.1): the sum is equal within 3 %, so the map has one limit.

Rounds: not changed in part 3 (16 streams: 168.0 / 75.1 us, 157 % / 140 % of the byte floor).

## 23. Evidence of part 3

`~/.ai-tmp/maxout-g4/n5c/b1/b1/` (batch b1), `~/.ai-tmp/maxout-g4/n5c/res/c1/`, `c2/`, `c3/`, `c4/` (JSON lines of each
job, `status` with the lock mode and the processes on the card before and after each timing job, `e2e_*` with the
byte compare of the dumps, `prof*` with the in-situ profiles), `~/.ai-tmp/maxout-g4/n5c/vm/` (chain script and job
lists), `~/.ai-tmp/maxout-g4/n5/scr/tab.py` (table script). The node results have the tables of each batch.

# Part 4 (node N6, 2026-12-10, 05:53Z to 09:00Z): the stored bytes of the 16-row kernel in verify rounds, load forms, real routing

Scope of part 4: the read-only kernel `kernels/fast_gemm_rd.cuh` (`k_nv_rd`, benchmark only), the new kernel
`kernels/fast_gemm_rowsl.cuh` (`k_nvl`), the switches `MX_FAST_NVL` (default 11) and `MX_FAST_NVL_TILES` (250), the new
default 150 of `MX_FAST_NV16_TILES`, the tool switch
`MX_FAST_ROUTE_DUMP`, the options `--routes`, `--rd`, `--rd-flags`, `--nvl` of `tools/mx_bench_kernels`, the
`k_nvr` variants 44 to 46. Parts 1 to 3 are not changed.

Labels as in part 1. "clean" as in part 2. All expert numbers of part 4: NVFP4, weight definition `hf`, real
scale codes, cold L2 (`--cold`), isolated = one layer application in `tools/mx_bench_kernels`, 10 rounds, switches
at the defaults of part 3. Batches: r1 (06:36Z), r2 (07:05Z), r3 and r4 (07:36Z), g1 (07:53Z), g2, g3 (08:28Z);
all timing jobs clean; base tree = snapshot of the live tree of 05:56Z. Evidence:
section 30.

## 24. Real routing of speculative verify rounds [M, r1, one run of mx_decode_pt --bench --spec at 0.65K]

| Round | experts used (mean) | 16-row tiles (mean) | tiles / experts (p50, p90, max) | most rows of one expert | experts with 1..4 / 5..16 / 17..32 / 33..64 / 65 and more rows |
|---|---|---|---|---|---|
| 16 streams x 8 rows (1,024 GEMM rows), 880 NVFP4 calls | 95.2 | 123.8 | 1.31, 1.41, 1.85 | 128 | 38.3 / 38.3 / 12.9 / 4.8 / 1.0 |
| 8 streams x 8 rows (512 GEMM rows), 880 calls | 77.8 | 86.3 | 1.11, 1.18, 1.49 | 64 | 43.1 / 28.0 / 5.4 / 1.4 / 0.0 |
| plain 16 rows / 8 rows, 440 calls each | 56.4 / 38.6 | 56.4 / 38.6 | 1.00 | 16 / 8 | - |
| prefill chunk of 256 rows (2,048 GEMM rows), 2,816 calls | 94.8 | 183.8 | 1.97, 2.22, 3.12 | 256 | - |

- The rule (16-row tiles <= 2.5 x experts) gives the 16-row kernel n16w8c2nb to each NVFP4 call of the verify
  rounds. With a limit of 150 % (idea M of part 3) 62 of 880 calls of the 128-row rounds and no call of the 64-row
  rounds go to `k_nvr`.
- The benchmark has these routings now: `--routes FILE` (cases vr128m, vr128h, vr64m, vr64h = the calls with the
  median and the 90th percentile of the used experts; vr128x, vr128y = calls with a tile ratio of 1.85 and 1.51).
  The synthetic case spec16 of part 2 (90 experts) has more experts with 1 to 4 rows than the real rounds.

## 25. Limiting factors found in part 4

1. The byte transport of the 16-row kernel is limited by the FORM OF ITS LOAD INSTRUCTIONS. One load
   instruction of a warp of n16w8c2nb reads 16 bytes of each of 8 weight rows (the 4 lanes of a row read the same
   address). Read-only kernel `k_nv_rd` (the grid, the tiles and the CTA of 8 warps of the kernel; loads of the
   stored bytes only), GB/s of distinct stored bytes [M, r1, clean]:

   | Pattern: bytes of one row in one load instruction of a warp; rows in it; loads back to back | dec16 gate_up | the same with scale loads and 2 barriers for each burst | dec16 down |
   |---|---|---|---|
   | dup32: 16 B; 8 rows; 2 loads | 501 | 522 | 717 |
   | dup64 = the kernel: 16 B; 8 rows; 4 loads | 948 | 828 | 1,221 |
   | dup128: 16 B; 8 rows; 8 loads | 894 | 808 | 1,068 |
   | dup256: 16 B; 8 rows; 16 loads | 798 | 738 | 1,069 |
   | dist64 (ablation 32 of part 3): 64 B; 8 rows; 1 load | 977 | 939 | 1,240 |
   | row4x64: 64 B; 4 rows; 1 load | 987 | 940 | 1,185 |
   | dist128: 64 B; 8 rows; 2 loads = one line | 1,193 | 1,272 | 1,223 |
   | row4x128: 128 B = one line; 4 rows; 1 load | 1,394 | 1,367 | 1,292 |
   | row1x512: 512 B; 1 row; 1 load | 1,379 | 1,418 | 1,217 |

   The full kernel moves 0.98 TB/s: the rate of its own load pattern in the read-only kernel (0.83..0.95). The
   rate goes with the bytes of one row (one line of 128 bytes) that one load instruction of a warp reads: 16 B
   0.8..0.95, 64 B 0.98, two instructions of 64 B back to back 1.19..1.27, 128 B 1.37..1.39 TB/s. This closes
   item K of part 3 and agrees with the hardware probe (`p_mem_bw` gather of 8 pieces of 64 bytes 1,043 GB/s, 4
   pieces of 128 bytes 1,506 GB/s).
2. Not the cause [M, r1]: the number of rows in one load instruction (row4x64 = dist64); bursts over more K
   steps with the same instruction form (dup128, dup256 are slower than dup64); the scatter of the used experts
   over the 0.57..1.05 GB of a layer and the TLB reach (tiles read adjacent experts: dup64 967 against 948,
   row4x128 1,411 against 1,394).
3. `down` (weight rows of 576 bytes: each second row starts in the middle of a line) is less sensitive to the
   pattern: 1,221 -> 1,292 GB/s.
4. The plain instructions of the decode are a limit of the same size as the transport [M, r1, r2]. Synthetic
   verify routing vs128 (96 experts, 135 tiles), gate_up, us: full 301.6; no table read 269.2; the stored bytes
   of K step 0 again (no transport) 239.9; the read-only kernel with the load pattern of the kernel alone 251.5
   (320.6 with the scale loads and barriers); byte floor 187.0. The two parts overlap: each one alone is 80 % and
   more of the full time. A control kernel with the loads of the rule kernel and about 70 more plain instructions
   for each K step and thread (l1w8c2 of idea 39) is 13 % slower (283.1 -> 320.2 at vr128m). So a better load
   form gives time only when it does not add instructions, and the instruction count of the decode (two table
   reads and about 8 plain instructions for each operand register) is the next limit: with no transport the
   kernel is at 128 % of the byte floor.
5. Register budget [M, ptxas]: n16w8c2nb uses 128 registers for each thread = the limit for 2 CTAs of 8 warps on
   one SM (65,536 registers for each SM). One register more gives 1 CTA for each SM and about 2 x the time
   (q2w8c2 with 134 registers: 573.9 us against 283.1). Variants with CT = 1 have 56..80 registers (3 or 4 CTAs).
   The ablations 16 and 17 of `k_nvr` (part 3) have 198 and 62 registers, so they do not have the occupancy of the
   product kernel: their times are not comparable with the full kernel (ablations 1, 2 and 32: 124, 128, 96).
6. With line loads the table reads are the limit that is left [M, r4]. x2w8c2 (idea 41) without table reads:
   214.5 us at vr128m gate_up = 116 % of the byte floor (n16w8c2nb without table reads: 270.1); with table reads
   292.2. So the transport is solved by the load form; the 64 table reads for each K step and thread (one read
   for each value, each lane another address) cost 27 % of the kernel then.
7. A second and later 16-row tile of an expert reads its stored bytes from the L2 cache. So the gain of a better
   load form falls with the ratio tiles / experts: x2w8c1 against the rule, gate_up: -10 % / -11 % at a ratio
   of 1.10 (vr64m, vr64h), -6 % at 1.18 (vr128h), +5 % at 1.31 (vr128m), +7 % at 1.85 (vr128x) [M, r4].

## 26. Idea table of part 4

Times in us (gate_up / down). All lines are bit-equal to the reference kernels on the card (each timed line
compares its output: r2 116 lines, r3 60, r4 72). Real routes of section 24.

| # | Idea | Isolated before -> after (same batch) | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 39 | `k_nvl`, load forms 1 and 2: the lanes of a warp load different 16-byte pieces of a weight row (form 1: 64 B of a row in one instruction, d1 = one K step, d2 = the two halves of a line back to back; form 2: 128 B of a row in one instruction, q2) and get the pieces of their row by warp shuffles | vr128m: 283.1 / 134.8 (rule) -> d1w8c2 326.4 / 164.2, d2w8c2 301.2 / 158.0, d2w8c1 295.5 / 157.8, d2w4c2 290.1 / 152.8, q2w8c1 341.6 / 182.2, q2w8c2 573.9 / 299.5. vr64h: 288.8 / 128.7 -> d2w8c1 265.1 / 141.8. dec16: 168.2 / 75.0 -> d2w8c1 155.0 / 83.1 [M, r2] | yes | registers: d2w8c2 128, q2w8c2 134 (1 CTA for each SM), d2w8c1 72 | rejected: the shuffles (16 to 32 for each column tile and K step) cost more than the transport gives; q2w8c2 is above the register limit |
| 40 | A lane keeps only its 2 bytes of each block (one register for each 16-byte piece) in place of the loaded 16 bytes (l1w8c2: the loads of the rule kernel) | vr128m 283.1 / 134.8 -> 320.2 / 151.6; dec16 168.2 / 75.0 -> 175.4 / 83.5 [M, r2] | yes | registers 128 -> 106 (still 2 CTAs for each SM) | rejected: +4..+13 %; about 70 more plain instructions for each K step and thread, and the register gain does not reach 3 CTAs |
| 41 | `k_nvl`, load form 3: the loads of form 2 (128 B of a row in one instruction), the pieces go to shared memory of the warp (144 bytes for each row, no barrier), each lane reads its 2 bytes of each block with byte loads (x2w8c2, x2w8c1, x2w4c2, x2w4c4) | gate_up: vr64m 228.5 -> 206.2 (x2w8c1), vr64h 284.5 -> 254.3, vr128h 333.7 -> 313.7, vr128m 273.2 -> 286.2, vr128y 264.2 -> 268.7, vr128x 218.7 -> 234.1; x2w8c2: 292.2 at vr128m. Plain rounds: dec16 169.0 -> 142.3 (x2w8c1; 133 % of the floor), 155.3 (x2w8c2); dec8 116.0 -> 104.8. down: +5..+15 % in each cell (x2w8c1: 134.6 -> 153.0 at vr128m). Without table reads, x2w8c2: 214.5 at vr128m gate_up (rule 270.1) [M, r4] | yes | registers 94 (x2w8c2) and 72 (x2w8c1: 3 CTAs for each SM); shared memory of a CTA 22.9 KB and 13.7 KB (rule: 4.5 KB) | adopted: `MX_FAST_NVL=11` (default) runs x2w8c1 for the calls of the 16-row kernel with line-aligned weight rows (K / 2 a multiple of 128: gate/up); `MX_FAST_NVL_TILES` (default 250) can limit it by the tile ratio. In situ: sections 29 and 30 (verify round of 64 rows -4.4 %, plain round of 16 rows -6.6 %). The other forms stay benchmark variants |
| 42 | Round test of idea M of part 3: row tiles of 32 rows with 128 registers at the real verify routing (r2w8c2ps = variant 37, the variant that the map gives to calls above the 16-row limit; r2w8c2s; r2w4c2; r4w8c2k64ps) | r2w8c2ps against the rule: vr128x (ratio 1.85) 218.7 / 111.0 -> 198.7 / 108.6; vr128y (1.51) 264.7 / 131.0 -> 237.9 / 128.8; vr128h (1.18) 335.0 / 153.8 -> 323.4 / 168.4; vr128m (1.31) 273.2 / 134.7 -> 278.7 / 145.3; vr64m 226.4 / 104.7 -> 225.9 / 115.4. r4w8c2k64ps: 502.4 / 158.1 at vr128m [M, r3] | yes | 0 | adopted: the limit of the 16-row kernel is 150 % (`MX_FAST_NV16_TILES`). Only calls with a ratio above 1.5 change kernel in rounds (7 % of the calls at 128 rows, none at 64 rows), and these gain 9..10 % (gate_up) and 2 % (down). Below a ratio of 1.5 the 16-row kernel is right for `down` (+8..+13 % with row tiles of 32 rows). In situ: section 29 (prefill chunk of 256 rows -8.4 %) |
| 43 | Idea J of part 3: `k_nvr` with 4 column tiles for each warp (variants 44 r4w8c4k64ps, 45 r2w8c4k64ps, 46 r2w8c4ps: the activation rows staged one time for 256 columns) | prefill, synthetic routing of part 3, rule r4w8c2k64ps against 44 / 45 / 46: 2,048 chunk rows 1,040.3 -> 1,269.0 / 1,646.4 / 1,421.6 (gate_up), 537.3 -> 684.5 / 897.6 / 767.7 (down); 1,024 chunk rows 761.7 -> 830.2 / 963.5 / 811.0, 340.6 -> 402.1 / 511.2 / 442.6 [M, r3, clean, 6 rounds; the forced rule variant repeats the rule within 1 %] | yes (24 lines) | registers 202 / 156 / 255: 1 CTA for each SM (the rule variant r4w8c2k64ps: 128, 2 CTAs) | rejected: +9..+58 %. The 16 or 32 more accumulator registers put the CTA above 128 registers, and half the CTAs for each SM cost more than the saved staging. Idea J needs a form with 128 registers or less (for example two column blocks in sequence in one CTA with the staged activations kept) |
| 44 | Tools: read-only kernel `k_nv_rd` (`--rd`), real routes in the benchmark (`--routes`), routing dump of the engine (`MX_FAST_ROUTE_DUMP=FILE`) | - | - | 0 (the dump runs no statement when the switch is not set) | kept (measurement only) |

## 27. Closed doors of part 4

| Idea | Closed by | Evidence | Reopen if |
|---|---|---|---|
| TLB reach or scatter of the used experts as the cause of the round rate | read-only kernel | r1: adjacent experts +1..2 % | - |
| Bursts over more K steps with the load form of k_nv16 (each lane loads all pieces of its row) | read-only kernel and kernel | r1: dup128 894, dup256 798 against dup64 948 GB/s; r2: l2w8c2 336.5 against l1w8c2 320.2 | - |
| Exchange of loaded pieces between lanes by warp shuffles | isolated test | r2: idea 39 | a form with fewer than about 4 shuffles for each column tile and K step |
| Packing the bytes of a lane into fewer registers to get below a register limit | isolated test | r2: idea 40, +13 % | the packed form reaches the next CTA count (85 registers for 3 CTAs of 8 warps) |
| One more register above 128 in an 8-warp CTA of the round kernels | isolated test | r2: q2w8c2 (134 registers) 2.0 x the time | - |
| Line loads for `down` (weight rows of 576 bytes) | isolated test | r2, r4: each line form +5..+17 % | weight rows padded to a multiple of 128 bytes in device memory (a resource trade: +11 % of the stored bytes of `down`) |
| Row tiles of 32 rows for `down` below a tile ratio of 1.5 | isolated test, real routes | r3: +8..+13 % | - |
| `k_nvr` with 4 column tiles for each warp (idea J by template arguments) | isolated test, register count | r3: idea 43, +9..+58 %, 156 to 255 registers | a form of idea J with 128 registers or less |

## 28. Next ideas after part 4, ranked by expected value

| # | Idea | Attacks | Expected value | Exactness | Cheapest test |
|---|---|---|---|---|---|
| N | Fewer table reads for each decoded value in the line-load form: the kernel without table reads is at 116 % of the byte floor (214.5 against 292.2 us at vr128m gate_up). Candidates: (a) a table of byte pairs for the 16 most frequent scale codes of the expert only (4 KiB for each expert in place of 16 to 48 KiB; the other codes use the tables of single values), one read for each operand register; (b) the scale codes through the exchange area too (2 loads fewer for each column tile and K step); (c) x2w8c2 with 85 registers or less (3 CTAs for each SM; it has 94) | limiting factor 6 | gate_up of verify rounds 283 -> about 230..250 us (125..135 % of the floor) [E from the ablation]; about -2 ms of a verify round of 128 rows [E] | the table holds the result of the same expression | one variant of `k_nvl` and the "no table read" ablation again |
| O | Line loads for `down`: weight rows of `down` at a stride of 640 bytes in a second copy of the stored bytes of `down` (+11 % of these bytes, about +0.3 GB for the 40 NVFP4 layers [C]) or a load plan that reads line by line across row ends | limiting factor 3 | down 1,221 -> about 1,390 GB/s by the read-only kernel (-12 % of the transport) [E] | same bytes | read-only kernel with a padded copy |
| L, A, C | parts 1 to 3 | as before | as before | - | - |

## 29. In-situ numbers of part 4 (batch g1; one exclusive lock hold, clean, A/B/A)

mx_decode_pt --bench --spec, 16 streams x 0.65K then 8 streams, `hf`, chunk 256, 12 timed rounds after 4 warm
rounds; the same tokens for each stream round in each run. Round p50 in ms [M, in situ, one run for each line]:

| Configuration | 16 streams x 8 rows | 8 streams x 8 rows | plain, 16 rows | plain, 8 rows | experts gate_up + down, 16 / 8 streams |
|---|---|---|---|---|---|
| default of part 3 (first) | 46.996 | 39.047 | 24.043 | 19.953 | 15.60 + 6.99 / 13.51 + 5.61 |
| `MX_FAST_NVL=11`, `MX_FAST_NVL_TILES=125` | 46.593 | 37.372 | 22.446 | 18.815 | 15.31 + 6.98 / 11.89 + 5.59 |
| `MX_FAST_NVL=11`, `MX_FAST_NVL_TILES=250` | 46.387 | 37.324 | 22.424 | 18.768 | 15.13 + 6.99 / 11.85 + 5.60 |
| `MX_FAST_NV16_TILES=150` | 46.846 | 39.054 | 24.052 | 19.934 | 15.51 + 6.93 / 13.50 + 5.60 |
| default of part 3 (last) | 46.981 | 39.083 | 23.989 | 19.897 | 15.59 + 6.98 / 13.53 + 5.60 |

- Idea 41 (x2w8c1 for gate/up): -4.4 % of a verify round of 64 rows, -6.7 % of a plain round of 16 rows, -5.9 %
  of a plain round of 8 rows, -1.3 % of a verify round of 128 rows. The noise of the round time is 0.06 ms.
- The tile limit of idea 41: in situ no limit (250 %) is better than 125 % at 128 rows (46.387 against 46.593),
  against the isolated cold benchmark (limiting factor 7). The isolated benchmark reads 192 MiB of other memory
  before each round; in the round the L2 state is another one. Rule: the in-situ result decides.
- Idea 42 (limit of the 16-row kernel 150 %): -0.3 % of a verify round of 128 rows, 0 elsewhere in rounds; one
  prefill chunk of 256 rows (mx_ref --profile, unprofiled wall): 57.352 -> 52.546 ms (-8.4 %; default again
  57.127).
- End to end (g1, shared lock): plain decoding and speculative decoding at 16 slots with `MX_FAST_NVL=11` give the
  trace files of plain decoding with the default kernels (8 of 8 each: each token and the hash of its full logit
  row; nvl_calls 4,935 and 1,679; verify rounds of up to 64 rows).

## 30. Rule of the engine after part 4 (src/engine/fast_plan.hpp)

Experts, NVFP4 (`FastPath::expert`), in this order (tiles16 = 16-row tiles, used = experts with rows):
1. tiles16 <= 1.5 x used (`MX_FAST_NV16_TILES`, default 150 now; 250 in parts 2 and 3): a 16-row kernel.
   a. `k_nvl` variant `MX_FAST_NVL` (default 11 = x2w8c1: 8 warps, 16 x 64, line loads through shared memory of
      the warp) when the weight rows are a multiple of 128 stored bytes (K / 2 % 128 = 0: gate/up) and tiles16 <=
      `MX_FAST_NVL_TILES` percent of used (default 250: no limit below that of step 1; in situ 250 is better
      than 125, section 29). `MX_FAST_NVL=-1`: off.
   b. else n16w8c2nb (`down`).
2. Else `k_nvr` by the map of `MX_FAST_NVR` (part 3; not changed). With the limit of 150 % this takes the prefill
   chunks from about 128 rows up, and the 7 % of the calls of a verify round of 128 rows that have a tile ratio
   above 1.5.
3. Else the rule of part 2.
MXFP8 and dense: not changed. A caller needs no forced variant. `FastPath::force_nvl` (-1 rule, -2 never, 0.. a
variant of kNvl) is a benchmark tool.

Gate of this rule (batch g3, source with these defaults and no environment setting; batch g2: the same with a
tile limit of 125, same result) [M, card, shared lock]: plain decoding and speculative decoding at 16 slots give
the trace files of the old rule (`MX_FAST_NVL=-1 MX_FAST_NV16_TILES=250`): 8 of 8 each (speculative: nvl_calls
1,921, nvr_calls 1,614, each fallback counter 0); prefill logit dumps byte-equal to `MX_REF=1` at chunks of 256
rows (nvr_calls 264), 16 rows (nvl_calls 176) and 1 row (nvl_calls 1,056). Kernel benchmark: each `k_nvl` variant at the 4 round cases of part 2 and the 6 real
route cases, `hf` and `exact`: 600 of 600 lines bit-equal (g1); the quick list and 16 / 256 chunk rows: all equal.

In situ, the source with these defaults and no setting against the old rule (batch g3, one exclusive lock hold,
clean, old / new / old; mx_decode_pt --bench --spec as in section 29; round p50 in ms) [M]:

| | 16 streams x 8 rows | 8 streams x 8 rows | plain, 16 rows | plain, 8 rows | experts gate_up + down, 16 / 8 streams |
|---|---|---|---|---|---|
| old rule (first) | 46.950 | 39.067 | 24.044 | 19.943 | 15.60 + 6.98 / 13.51 + 5.60 |
| new defaults | 46.234 (-1.5 %) | 37.335 (-4.4 %) | 22.455 (-6.6 %) | 18.782 (-5.8 %) | 15.06 + 6.93 / 11.86 + 5.61 |
| old rule (last) | 46.916 | 39.058 | 24.054 | 19.978 | 15.59 + 6.98 / 13.53 + 5.61 |

One prefill chunk of 256 rows (mx_ref --profile, unprofiled wall, one run each): 55.662 -> 51.330 ms (-7.8 %).

## 31. Evidence of part 4

`~/.ai-tmp/maxout-g4/n6/res/r1/` .. `r4/`, `g1/`, `g2/`, `g3/` (JSON lines of each job; `status` with the lock mode
and the processes on the card before and after each timing job; `route_16.txt` = the routing dump; `insitu/`,
`e2e/`, `e2e0/`, `fin/` = the in-situ logs and the gates), `~/.ai-tmp/maxout-g4/n6/vm/` (chain script, job lists,
`routes_real.txt`, `extra_*.sh`, `sum.py`), `~/.ai-tmp/maxout-g4/n6/nvcc_*.log` (container builds with the register
counts of ptxas), `~/.ai-tmp/maxout-g4/n6/stage_g2` (the gated source). The node result
(`tasks/T5/res-n6.md` of the run directory) has the tables of each batch.
