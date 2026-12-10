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
