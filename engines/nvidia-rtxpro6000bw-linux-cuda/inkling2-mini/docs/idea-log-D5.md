# Idea log of node D5: attention of decode rounds and verify rounds under attention numerics version 2

Date: 2026-12-10, 10:12 to 10:45 UTC. Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis.
State: the kernels exist as an ISOLATED unit only (private tree, section 6). They are NOT in the engine and NOT in this tree: the hypothesis of the node failed and the task says to stop before the engine work in that case.

All timings: isolated (`tests/cpp/test_round_attn_v2_card`, synthetic data, 3 timed launch sets after 1 warm-up), clean (exclusive card lock, no other process on the card), ms per layer application. "Run" = the rows of one stream in a round. One-read byte floor = runs x keys x 8 key groups x 256 B x 2 sides / 1,536 GB/s.

## 1. Hypothesis and verdict

[H] One global layer application at 16 runs x 8 rows x 83,000 keys runs within 1.25 times the one-read byte floor (3.541 ms) on the tensor cores.

Verdict: FALSE. Measured 5.149 ms = 145.4 % of the floor (repeats 5.147, 5.146, 5.150), bit-identical to `k_attn_v2`. Version 1 in the same hold: 8.531 ms = 240.9 %.

Why (the limit is the bytes, not the arithmetic):
- The tensor-core part is small, as the hypothesis said: the logit launch with no key load (all score instructions, logits, stores) is 0.433 ms [M].
- The softmax needs the maximum m of all logits before the sum S, and S before the first probability. So the logits of the 24 queries of a run and key group (48 B per key and key group, 0.510 GB per layer application) are written one time and read two times (for S, for the probabilities). Bytes of the launches [C]: 2.720 keys + 0.510 logit write + 0.510 logit read + 0.064 block sums + 0.510 logit read + 2.720 values = 7.03 GB = 4.58 ms at 1,536 GB/s = 129 % of the one-read floor.
- The least for ANY exact design that keeps the logits in memory is 6.97 GB = 4.54 ms = 128.2 % [C], above 125 %. A design with no logit store (three score sweeps, as the prefill kernel `k_fast_attn3r`) reads the keys 3 times: 200 %.
- The launches are at 102 to 115 % of their own byte time [M] (section 3). The rest is the serial sum chain (0.169 ms).

## 2. Design (6 launches, then 5)

Query q of a run and key group = (row q / 3, head q mod 3): at most 24 queries = two A operands (16 + 8 rows).
- `k_v2_logits`: CTA = (run, key group, stripe of key tiles), 8 warps. A warp reads 8 keys from device memory as the B operand (4 B per lane and load, no shared memory) and makes 2 x 8 score instructions; BF16 logits to the scratch in the layout `[tile of 8 keys][query][key]` (the word that a lane writes is the word that the same lane needs in the A operand of the value instruction); stripe maxima.
- `k_v2_max`: m per query. `k_v2_bsum`: block sums (stripes). `k_v2_sum`: S per query (ascending blocks).
- `k_v2_values_st<PF = 1>`: CTA = (run, key group), 16 warps: 4 value warps (4 tiles of 8 dimensions x 2 A operands), 4 loader warps (16-byte loads of the values, transposed into the B operand layout in shared memory), 8 warps that make the probabilities of the next stage from the logits. Stages of 8 blocks, two buffers, one barrier per stage.
- The first and the last block of a run: a row keeps its accumulator when the block is not a block of the row (no add of zero products).

## 3. Numbers [M, one hold, 10:37 UTC]

| runs x rows, keys | version 1 (same hold) | version 2 | floor | % of floor v1 -> v2 |
|---|---|---|---|---|
| 16 x 8, 83,000 (global, verify) | 8.531 | 5.149 | 3.541 | 240.9 -> 145.4 |
| 8 x 8, 19,000 (global, verify) | 1.081 | 0.767 | 0.405 | 266.7 -> 189.3 |
| 16 x 1, 83,000 (global, plain) | 3.818 | 4.035 | 3.541 | 107.8 -> 113.9 |
| 16 x 8, local window 1,024 | 0.162 (hold of 10:32) | 0.076 | 0.044 | 371 -> 174 |
| 8 x 8, local window 1,024 | 0.097 (hold of 10:32) | 0.062 | 0.022 | 442 -> 283 |
| 16 x 1, local window 1,024 (plain) | not measured | 0.062 | 0.044 | - -> 142 |

Launches at 16 x 8 x 83,000 (ms; bytes GB; byte time ms; % of byte time): logits 2.407 (3.230; 2.103; 114), max 0.006, block sums 0.428 (0.574; 0.374; 114), sum 0.169 (serial chain of 5,188 adds per query), values 2.138 (3.230; 2.103; 102).
Geometry: logit stripes 32 (8 warps) at 16 runs, 16 at 8 runs, 2 for a local layer; from 8 to 48 stripes the time at 16 runs is 2.39 to 2.51 ms.

## 4. Idea table

| # | Idea | Before -> after at 16 x 8 x 83,000 [M] | Same bits | Status |
|---|---|---|---|---|
| 1 | 6 launches; value launch with 2-byte loads from device memory (no shared memory), 4 / 8 / 16 warps per CTA | all 11.61; value launch 7.59 / 5.19 / 4.92 | yes | value launch rejected: a warp waits for each of its 22 loads of a block (424 GB/s) |
| 2 | Value launch with staged operands (16-byte loads by loader warps, B operand layout in shared memory) | value launch 7.59 -> 2.145; all 11.61 -> 6.19 | yes | kept |
| 3 | Probabilities made inside the value launch (no probability launch: -1.02 GB) | probability launch 0.85 (0.76 with 4 stripes) gone; value launch 2.150 -> 2.138 | yes | kept |
| 4 | More logit stripes (4 -> 32) | logits 2.572 -> 2.407; all, with idea 3: 6.19 -> 5.149 | yes | kept |
| - | 12 probability warps (768 threads) | launch error: the kernel has 106 to 126 registers | - | 8 probability + 4 loader warps (512 threads) |

Not built (bounds [C] / [E]): (a) block sums and S inside the value launch (its warps are free before the first stage): -0.25 ms [E], 2 launches less; (b) logit launch at its byte time: -0.3 ms [C]; with (a) and (b) about 4.6 ms = 130 %.

## 5. Bit identity

Card check against `k_attn_v2` (one chunk of len rows per run): 66 comparisons, 0 differ: 11 run sets (positions 0 to 82,999; runs of 1 to 8 rows; plain rounds; runs across block edges of 16; the edge of the relative term; cache full; 16 runs; larger queries; local layers with the window not full, full, the ring wrapped) x 6 geometries. Each timed shape was compared too (16 x 8 x 83,000, 8 x 8 x 19,000, 16 x 1 x 83,000, the local shapes): equal.
Not done: host emulation test; engine in situ; real model data (the synthetic outputs have no zero value).

## 6. Files (private tree, not in this tree)

`/Users/jolu/.ai-tmp/maxout-g4/d5/tree/`: `kernels/decode_attn_v2.cuh`, `src/engine/round_attn_v2.hpp`, `src/engine/round_attn_v2.cuh`, `tests/cpp/test_round_attn_v2_card.cpp`, `cmake/d5.cmake`, one line in `CMakeLists.txt` (D5 hook).

## 7. Hardware facts for other nodes [M]

- A warp that reads its tensor-core B operand from device memory with 4 B per lane (8 rows of 256 B, 16 loads) reaches 1,130 GB/s with 8 warps per CTA and many CTAs: no shared memory is needed for the score product.
- 2-byte loads from device memory in a serial chain: 424 GB/s at 4 warps per SM; the warp waits for each load.
- 16 x 8 x 83,000 x 24 heads on the tensor cores: all instructions of the score product take less than 0.43 ms.

## 8. Second part of the node (2026-12-10, 10:42 to 10:52 and 18:05 to 18:10 UTC): engine switch written, not on the card

State: PARTIAL. The engine switch and the host emulation test exist in a private tree only. No card run. Nothing of it is in this tree.

- Switch: `BatchOptions::attn_def = 2` (default 1); tools `mx_decode --attn-def 2`. Prefill chunks: the version 2 kernels of the single-stream engine. Decode rounds and verify rounds: the 5 launches of section 2 for each layer application (a plain round is a set of runs of 1 row). The reference of a gate is `MX_REF=1 mx_decode --ref-single --attn-def 2` (`k_attn_v2`).
- Plan rule (from the numbers of section 3; not measured in situ): local layer or global layer below 2,048 positions: 2 logit stripes and 4 block sum stripes; global layer at long context: 32 and 4 for 12 runs or more, else 16 and 8.
- Host emulation test `tests/cpp/test_round_attn_v2_emu.cpp` against `k_attn_v2` [M, host]: 114 checks, 0 failed (19 cases; zero outputs, zero maximum, keys not a multiple of the block, runs of 1 to 8 rows, ring wrap, last position of the context, plain rounds).
- Container compile check with the card compiler version: exit 0.
- Not done: gates on the card (version 2 against the reference, speculative gate, version 1 unchanged), timing in situ, the two kernel ideas of section 4.
- Files: `/Users/jolu/.ai-tmp/maxout-g4/d5b/` (`tree2`, `pk/apply_hooks.py`, `pk/d5b_new_files.tgz`, `pk/chain_1.sh`).
