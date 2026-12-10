# Idea log of node D1: the small launches of a decode round

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. Each time says isolated or in situ, clean or disturbed.
Sources: `kernels/decode_fused.cuh`, `src/engine/round_fused.hpp`, `src/engine/round_fused.cuh`, `src/engine/round_fused_hooks.cuh`, `tests/cpp/test_round_fused_emu.cpp`, `tests/cpp/test_round_fused_card.cpp`, `cmake/d1.cmake`. Hook blocks in `src/engine/ref_engine.cu`: mark `D1 hook`.
Tools: `mx_decode_pt --bench` (round time in situ), `test_round_fused_card` (bit compare and time of one kernel or launch sequence on synthetic inputs with the shapes of the model; lines `split`, `ab`, `launch`, `chain`).
All in-situ numbers: context 0.65K, 16 streams open, launch graphs on, exclusive card lock, no other process on the card (`card_before=[]`), a private copy of the snapshot tree of 2026-12-10 03:40 UTC with the hook blocks. Expert weights `exact` if no other word is given.

## 1. Result

Kept: 4 changes (ideas 2, 3, 5, 7). Plain round p50 [M, in situ, clean, 2 runs per side, the runs of one side agree within 0.5 % except one of 1.6 %]:

| rows | before ms | after ms | change | rival (plain vLLM round) ms |
|---|---|---|---|---|
| 1 | 16.88, 16.91 | 12.77, 12.83 | -24 % | 6.83 |
| 4 | 21.76, 21.78 | 17.41, 17.28 | -20 % | 10.13 |
| 8 | 24.03, 24.04 | 19.72, 19.62 | -18 % | 13.0 |
| 16 | 28.85, 28.39 | 24.28, 24.14 | -15 % | 17.1 |
| 1, `hf` | 16.98 | 12.85 | -24 % | |
| 16, `hf` | 27.65 | 23.60 | -15 % | |

The round is still 1.4 times (16 rows) to 1.9 times (1 row) slower than the rival. Launches per round: 1,012 before, 916 after (idea 5 replaces 3 launches by 1 in each of the 48 layer applications; the other kept ideas change what a launch costs, not the count).

## 2. Limiting factor of the small kernels

1. **One SM gets about 24 GB/s from the L2 cache** [M, isolated]. A kernel that reads its weight bytes in few CTAs is bound by this rate. The controller down projection (590 KB, 64 columns, K = 4,608) took 24.6 us in the fast dense kernel, and the same in a kernel that held the complete controller in one CTA (idea 1): 590 KB / 24.6 us = 24 GB/s. All 188 SMs together get 1,762..1,864 GB/s through the L2 cache (hardware README), which is 9.4..9.9 GB/s per SM. So a small GEMM must give its bytes to many SMs.
2. **Work that is in one CTA is bound by that SM.** The block mix with all queries of a row in one CTA was slower than the present kernel with one CTA per (row, query) (idea 4). The same holds for instructions as for bytes.
3. **A chain in one thread or one warp costs its latency.** The router top-8 kernel had one thread per row with 128 exponentials and 8 passes over 128 values: 41 us for any row count. A GEMM tile is a chain of K / 16 tensor-core instructions; with about 30 statements per instruction (conditions and address arithmetic per load) one warp needed 16.4 us for K = 4,608; with 7 statements per instruction 12.3 us or less (idea 2). Section 6 has the time of the instruction alone.
4. **A launch is not the unit of cost.** Idea 1 removed 192 launches per round and did not change the round time. One launch in a recorded graph costs 0.57 us (empty kernel) to 0.90 us (small kernel) [M, isolated: 1,000 launches of one stream]; a direct launch costs 2.38 us of host time. The times of direct launch sequences in the `split` and `ab` lines are multiples of about 2.05 us for this reason; the graph-mode times (section 6) do not have this step.

## 3. Ideas

Isolated: us per launch sequence, direct launches, minimum of 3 x 300 sequences (multiples of 2.05 us), present -> new, at 1 row and at 16 rows. In situ: round p50 ms at 1 row and 16 rows with only this idea on; the baseline of the same batch is in the first line of each batch.

| # | Idea | Isolated [M, clean] | In situ [M, clean] | Output | Verdict |
|---|---|---|---|---|---|
| | baseline of batch D (2 runs) | | 16.33, 16.32; 27.43, 27.49 | | |
| 1 | The complete loop controller (message mix, pair norm, down GEMM, gain and forget GEMMs, blend) in one launch, one CTA per 2 rows and stream | 3 streams: 44.9 -> 43.4; 57.4 -> 45.1. 1 stream: 43.2 -> 43.3; 43.2 -> 45.1 | (batch B, baseline 16.33, 16.37; 27.41, 27.47) 16.37, 16.45; 27.23, 27.28. Launches 1,012 -> 820 | bit-identical (card check 1..128 rows; gate `exact` N = 4, 16) | KILLED: no gain. One CTA reads 1.18 MB of weights (fact 1). Code removed |
| 2 | Dense GEMMs of a round with one small tile per CTA (`k_fu_mgemm`): output projection, router, the 3 GEMMs of the expert-input controller. Tile shape from a byte model (`fu_tile_shape`); a zero operand for lanes without a row or a column, so that no load has a condition; two load blocks in turn | down K=4608 N=64: 24.6 -> 12.3; 24.6 -> 12.3. router K=2304 N=128: 14.3 -> 8.2; 14.3 -> 8.2. output projection K=3072 N=2304: 24.6 -> 12.3; 18.4 -> 18.5. gain K=64: 4.1 -> 4.1 | first form (conditions per load): 15.98; 27.35. final form (batch F, baseline 16.33; 27.43): 15.20 (-6.9 %); 26.78 (-2.4 %) | bit-identical (card check: 5 shapes x 7 row counts; gates) | KEPT |
| 3 | Router top-8 with one thread per expert: the place of an expert is the count of the experts before it in the order (value descending, index ascending) (`k_fu_route`) | 41.0 -> 4.1; 43.1 -> 4.1 | 14.36 (-12.0 %); 25.33 (-7.7 %) | bit-identical (card check with and without equal values; gates). Condition: no NaN in the selection values | KEPT |
| 4 | Block mix with one CTA per row for all queries, sources in registers, one sum of squares per source | first form: 8.1 -> 26.6; 18.4 -> 32.8 (arrays with a run-time index were not in registers). Corrected: 8.1 -> 12.3; 9.7 -> 12.3; 14.3 -> 14.4; 18.4 -> 20.5 | first form: 17.51; 29.41. corrected: 16.70 (+2.3 %); 28.08 (+2.4 %) | bit-identical | KILLED: slower in both forms (fact 2). Code removed |
| 5 | Query clip, relative clip and relative logits in one launch, one CTA per (row, head); the projection values of a thread are loaded at the start (`k_fu_qr`) | 16.4 -> 4.1; 26.7 -> 7.4..7.8 | 15.74 (-3.6 %); 26.48 (-3.5 %) | bit-identical (card check with and without tau, 1..128 rows; gates) | KEPT |
| 6 | The attention projections (6 or 8 GEMMs) in one launch of `k_fu_mgemm` in place of `k_dec_mgemm` (4 warps per CTA) | 18.4 -> 16.4; 30.7 -> 27.7 | 16.36; 27.47 (no change) | bit-identical (gate `exact` N = 4, 16 with it on) | KILLED: no gain in situ. Code removed |
| 7 | The 3 down GEMMs and the 6 gain and forget GEMMs of the attention-input controllers as two launches of `k_fu_mgemm` (`d1_blend3` in place of `n1_blend3`; pair norms and blends are the kernels of N1) | down3: 19.2 -> 14.4; 30.7 -> 14.4. gain and forget: 4.1 -> 4.1; 6.2 -> 6.2 | 16.04 (-1.8 %); 27.05 (-1.4 %) | bit-identical (gates) | KEPT (small; the two baselines of the batch differ by 0.06 %) |
| 3+5 | | | 13.83; 24.33 | | |
| 2+3+5+7 | final set (batch G, baseline in section 1) | | 12.77, 12.83; 24.28, 24.14 | gates of section 4 | |

Not done (ranked by the time that they can give, section 5): the mixes; the pair norm and blend kernels; one launch for the router GEMM and the top-8; the expert plan on the device.

## 4. Correctness

- Host emulation (`test_round_fused_emu`, in ctest): `k_fu_mgemm` against `mxk::k_gemm_mma` for 10 tile shapes, several jobs in one launch, 1 and 4 warps per CTA, K with and without a rest after the load blocks; `k_fu_route` against `mxk::k_route` with random values and with equal values; `k_fu_qr` against 2 x `mxk::k_l2_clip` and `mxk::k_rel_logits` with and without tau, with an active and an inactive clip and with a zero row; the shape rule; the switches and the counter line. 847 checks, 0 failed [M, host and VM].
- Card (`test_round_fused_card`): each kernel against the kernel of the present round path on synthetic inputs with the shapes of the model: 45 of 45 cases SAME [M].
- Gate of `tools/card_decode.sh` with the final set on [M]: traces byte-equal to the single-stream reference path (MX_REF=1; reference traces of node N1) for `hf` and `exact` at N = 1, 4, 8, 16, fast kernels: 8 of 8 PASS, 20 of 20 traces each. Launch-graph gate: see the result file of the task.
- The tile of `k_fu_mgemm` has 1 to 16 rows and 1 to 8 columns of the GEMM at any place of the 16 x 8 operands, and zeros in the other rows and columns. That a value does not depend on its place is hypothesis H1 of docs/ARCHITECTURE.md; the gates above confirm it for these tiles on this card.

## 5. Split of the round and what remains

Isolated time of each small kernel of the round path at the start [M, isolated, clean, direct launches]:

| kernel (launches per round) | us at 1 row | us at 16 rows | ms per round at 1 row [C] | after this node |
|---|---|---|---|---|
| router top-8 (48) | 41.0 | 43.1 | 1.97 | 4.1 (idea 3) |
| attention, local layer, 650 keys (48) | 32.8 | 32.8 | 1.57 | not in this node |
| output projection GEMM (48) | 24.5 | 18.4 | 1.18 | 12.3; 18.5 (idea 2) |
| controller of the expert input: pair 4.1, down 24.8, gain 4.1, forget 4.1, blend 6.2 (24 x 5) | 43.0 | 43.1 | 1.03 | down 12.3 (idea 2) |
| controllers of the 3 attention inputs: pair3, down3, gain and forget, blend3 (24 x 4) | 36.5 | 49.2 | 0.88 | down3 14.4 (idea 7) |
| attention projections, one multi-GEMM launch (48) | 18.4 | 30.7 | 0.89 | no change |
| q clip 6.2, r clip 2.1, relative logits 8.2 (48 x 3) | 16.4 | 26.7 | 0.79 | 4.1; 7.4 (idea 5) |
| router GEMM (48) | 14.3 | 14.3 | 0.69 | 8.2 (idea 2) |
| block mixes: message 8.1 (24), expert input 9.7..14.3 (48), next layer 11.4..18.4 (47) | 8..18 | 8..18 | about 1.4 | no change |
| K/V convolution + finish + write (48) | 4.1 | 4.1 | 0.20 | no change |
| combine + convolution after the experts (48) | 3.9 | 4.1 | 0.19 | no change |
| convolution after the attention (48) | 2.1 | 2.1 | 0.10 | no change |

Per node in situ with the profiler on (it adds a device synchronisation before and after each node group), final set against baseline, ms per round at 1 row; 16 rows [M, batch F, the run with ideas 2..7 on]: router 3.78 -> 1.45; 3.84 -> 1.48. attention projections 4.34 -> 3.14; 4.94 -> 3.87. controllers 3.03 -> 2.68; 3.25 -> 2.93. Not changed: attention 2.21; 2.68. expert gate/up 2.28; 9.56. expert down 1.25; 3.86. norms and mixes 1.43; 1.46. short convolutions 0.90; 0.95. K/V 0.50; 0.52. unembedding 0.63; 0.64.

What remains in a round of 16 rows (24.2 ms), ranked [C from M]:

1. Experts: 13.4 ms (floor 8.2 ms at 55 distinct experts, node table). Other node (N5).
2. Attention: 2.7 ms at 0.65K context. Other node. Hint from fact 1: `k_dec_attn_blk` has one CTA per (row, key group) that reads 333 KB of keys and values at 650 keys: 13.9 us at 24 GB/s per SM of its 32.8 us. More CTAs per (row, key group) for the logits (independent per key) and for the value sum (independent per value dimension) spread these bytes.
3. Attention projections: 30.7 us per layer application at 16 rows = 1.5 ms. Each tile warp reads the 16 input rows again (16 x 4,608 B per tile); a kernel that stages the input rows one time per CTA for several jobs is the next step (the multi-job form of the staged dense kernel of N5). Floor: 39.7 MB per layer application = 22 us at the L2 rate, 26 us at 1,536 GB/s.
4. Block mixes: about 1.4 ms. One CTA per (row, query) stays; what can go is the second and third read of each source (keep the 9 values per thread in registers, as idea 4 did, but with one CTA per (row, query)). Not tested.
5. Controller chains: down GEMM 12.3..14.4 us x 48 = 0.6..0.7 ms: a chain of 288 tensor-core instructions (section 6); pair and blend kernels 4..6 us x 96.
6. Router: GEMM 8.2 us + top-8 4.1 us + host step (copy of the ids, sort on the host, copy of the row maps, one synchronisation) about 8..10 us [E] per layer application = about 1 ms. The host step goes only when the expert kernels take the row plan from the device (their launch grid depends on the plan now).
7. Launch step: 916 launches x 0.6..0.9 us = 0.5..0.8 ms.

## 6. Graph-mode times and the tensor-core instruction alone

[M, card, synthetic inputs, 16 rows, us, direct launch / launch from a graph, present kernel -> new kernel]

- Controller down GEMM (K 4608, N 64): 24.62 / 23.74 -> 12.33 / 11.74.
- Router GEMM (K 2304, N 128): 14.36 / 12.52 -> 8.23 / 6.71.
- Router top-8: 43.06 / 42.41 -> 4.13 / 2.36.
- Output projection (K 3072, N 2304): 18.45 / 16.44 -> 18.47 / 17.68.
- Q projection (K 2304, N 3072): 14.36 / 12.67 -> 16.41 / 14.96 (slower; idea 6 is killed).
- Controller gain GEMM (K 64, N 2304): 4.12 / 1.89 -> 4.13 / 3.32. In graph mode the present kernel is faster. Not tested: idea 7 with the present kernel for gain and forget; possible gain [E] 0.13 ms per round.
- Tensor-core chain alone: 12.2 ns per instruction (1 warp per CTA), 13.5 ns (8 warps per CTA). 288 instructions = 3.5 us. This is the floor of a GEMM with K 4608 under the reference order; the loads are the other 8 us of the down GEMM.
