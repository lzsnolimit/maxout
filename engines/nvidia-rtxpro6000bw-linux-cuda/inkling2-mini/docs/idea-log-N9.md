# Node N9: the local-layer kernel of node N8 toward its target, and the far-key kernels (idea log and state, 2026-12-11)

Labels: [M] measured (the source is given), [C] computed, [E] estimate, [H] hypothesis, [F] read in a source file, a toolkit header or the machine code.
All numbers: `--attn-def 2`, chunk of 2,048 rows, 40 local layer applications per chunk, window 1,024.

**State of this file: analysis only. The node stopped before code: no design passed the stop limit of 5 ms per chunk. No kernel of the tree changed. The node did not use the card. Card numbers in this file come from the card run of node N8.**

## 1. Conclusion

- The idea "give `k_fast_attn5` 112 registers in place of 96" (`docs/OPEN_WORK.md` section 1a, `docs/idea-log-N8.md` section 10 row 1) is CLOSED: a CTA of 576 threads with more than 96 registers does not launch on this card (section 3). The compiler value of 96 is the hardware limit, not a compiler weakness.
- What limits `k_fast_attn5`: sweep 3 (64 % of the kernel) has 21 stack operations (local memory) for each thread and block of 16 keys, because its inner loop needs about 112 registers. Sweeps 1 and 2 run at the instruction rate of the far kernels (section 2).
- With 18 warps on one SM and 102,400 B of shared memory, the stack operations can go from 21 to about 8 for each block, not to 0. Predicted gain 2.2 to 4.2 ms per chunk [E, H]: below the stop limit. Not built.
- Far keys: no new idea passes the arithmetic (section 5).

## 2. Limiting factor of `k_fast_attn5` (machine code and measured sweep times)

Sweep times [M, card run of node N8, isolated, 2,048 rows, position 16,384, one application]: all 0.620 ms; stop after sweep 1: 0.113; stop after sweep 2: 0.223. So sweep 2 = 0.110 and sweep 3 with the output = 0.397 ms [C]. Shape 3 (value stage of 48 keys): 0.112 / 0.109 / 0.429.

Machine code [F]: the device code of the tree, read with the vendor disassembler (the same release line as the compiler). Counts are instructions of ONE warp for ONE block of 16 keys on the hot path (near block, no fallback); the stage code (loads, stores, barriers) is divided over the blocks of a stage.

| Kernel, sweep | Instructions per block [F] | Tensor-core instructions | Stack loads + stores per block [F] | Time [M] | ns per instruction of one warp [C] |
|---|---|---|---|---|---|
| far `k_fast_attn4f<2, 6, 6>`, sweep 2 | 239 | 16 | 0 | 1.086 ms per 16,320 keys | 4.4 |
| far `k_fast_attn4f<3, 6, 3>`, sweep 3 | 436 | 32 | about 7 + 1 (4 loads of 2 scalars; the second load job of a stage goes through the stack one time per stage) | 2.237 ms per 16,320 keys | 5.0 |
| local `k_fast_attn5<6, 6, 2>`, sweep 2 | 335 | 16 | 0.5 + 0 | 0.110 ms | 5.1 |
| local `k_fast_attn5<6, 6, 2>`, sweep 3 | 560 | 32 | 12 + 9 | 0.397 ms | 10.3 |
| local `k_fast_attn5<6, 6, 3>`, sweep 3 | about 550 | 32 | 15 + 11 | 0.429 ms | about 11.5 |

Reading:

1. Sweeps 1 and 2 of the local kernel are at the instruction rate of the far kernels. The 8 loads of relative terms per block cost at most 16 % there. The relative terms and the bytes do not bound the kernel.
2. Sweep 3 takes 2.05 times as long per instruction as the far sweep 3, with the same share of tensor-core instructions. The instruction count explains 0.223 ms of the 0.397 ms; 0.174 ms per application (7.0 ms per chunk) has another cause [C].
3. The hot path of sweep 3 holds two of the 16 groups of value accumulators (8 FP32 values) on the stack: 4 loads of 8 bytes before the last two value instructions of each block and 4 stores after them; one more register pair is stored and loaded around them; `1 / S` of both rows and two more values are loaded or stored in each half block [F].
4. The stack is local memory and goes through the L1 cache of the SM. The CTA takes 98,304 B of the L1 / shared-memory block; the 576 stacks are 55 KB, and each warp reads relative terms from 16 lines that move on [C]. Hypothesis [H]: the stack lines do not stay in L1 in this kernel, so a stack operation costs a round trip to L2. It fits each measured number: the far sweep 3 (few stack operations, no relative terms) and sweep 2 of the local kernel (relative terms, no stack operations) are fast; sweep 3 of the local kernel (both) is slow.
5. Cost of one stack operation in this kernel [C from M, H for the model]: at most 127 ns (0.174 ms / (65 blocks x 21)); 98 ns from the two shapes (shape 3 has 5 more operations for each block and is 0.032 ms slower, if the stage count has no effect).

**Node N9 in one sentence: sweep 3 of `k_fast_attn5` is limited by stack traffic in its inner loop, because the loop needs about 112 registers and a CTA of 18 warps can have 96; shown by the machine code [F] and by the time per instruction [C from M]; the size of the effect (0.13 to 0.17 ms per application) is a hypothesis until a card run.**

## 3. Registers: what the card permits [F, M]

Rule of the device [F, `cuda_occupancy.h` of toolkit 13.0, function for the register limit; compute major 12]:
- registers are given to warps in units of 256 (8 for each thread); one SM has 4 sub-partitions of 16,384 registers;
- the hardware check of a launch takes the warps of the CTA rounded UP to a multiple of 4: `32 x R x roundup(warps, 4) <= 65,536`;
- warps of one SM = 4 x floor(16,384 / (32 x R)).

| Warps of one CTA | Most registers per thread [C] | Warps on one SM at that count |
|---|---|---|
| 9 to 12 | 168 | 12 |
| 13 to 16 | 128 | 16 |
| 17 to 20 | 96 | 20 |
| 21 to 24 | 80 | 24 |
| 25 to 28 | 72 | 28 |

The compiler follows this rule [M, device compiler, 4 probes with `__launch_bounds__(T, 1)`]: T = 448 -> 128 registers, 512 -> 128, 544 -> 96, 576 -> 96. It agrees with the card: 158 to 160 registers and 6 warps for each CTA give 12 warps on one SM [M, `docs/idea-log-P2.md` section 24]; the near kernel `k_fast_attn4n<3>` with 163 registers [M, compiler] has the time of 12 warps on one SM [C from M, `docs/idea-log-N7.md` section 6].

The attribute `__maxnreg__(R)` (in place of the launch bounds) makes the compiler use R registers [M: 104, 112, 120]. With R above 96 a CTA of 576 threads fails the hardware check (20 x 32 x 112 = 71,680 registers): the launch fails. NOT tried on the card; the rule is the vendor's.

One wave for 2,048 rows needs 3,072 warps (128 tiles x 24 heads) on 188 SMs = 16.34 warps for each SM. With 128 registers one SM holds 16 warps: 3,008 places, 64 too few (2 %); each CTA plan with 16 warps or less has 192 CTAs or more, so 4 or more CTAs run as a second wave and the launch takes two CTA times. So the kernel must have 17 to 20 warps on one SM, and 96 registers. A chunk of 1,952 rows or less (122 tiles) would fit CTAs of 16 warps at 128 registers; the chunk size is not in the scope of this node.

Unused today: a CTA of 18 warps is checked as 20 warps. Two more warps in the CTA cost no register capacity.

## 4. Stack use of sweep 3 against the register count and against changes of the text [M, device compiler; F, machine code]

Shape 0 (`k_fast_attn5<6, 6, 2>`). "Hot" = stack loads + stores for each block of 16 keys on the near path of sweep 3. Each row is a compile; the rows with a probe are compile-only texts (they do not give the right output).

| Form | Registers | Stack frame, B | Hot stack loads + stores | Can it run |
|---|---|---|---|---|
| the kernel of the tree | 96 | 96 | 12 + 9 | yes |
| `__maxnreg__(104)` | 104 | 56 | 7 + 3 (no accumulator on the stack) | no (hardware check) |
| `__maxnreg__(112)` | 112 | 24 | 0 + 0 | no (hardware check) |
| CTA of 80 rows, 15 warps (`__launch_bounds__(480, 1)`) | 128 | 40 | 0 + 0 | yes, but 208 CTAs: a second wave for 2,048 rows |
| probe: sweep 3 with no load and no store of the next stage in the compute threads | 96 | 104 | 10 + 5 | - |
| probe: the same, and S of sweep 3 in shared memory | 96 | 96 | about 11 + 7 | - |
| probe: S in shared memory, 2 accumulator groups (8 values, 18.4 KB for the CTA) in shared memory, loads kept | 96 | 72 | about 6 + 2, and 2 + 2 shared-memory operations of 16 bytes | needs 19.6 KB: only with a value stage of 16 keys |
| probe: S in shared memory, 4 accumulator groups (36.9 KB) in shared memory, loads kept | 96 | 80 | about 6 + 3 | no (shared memory) |
| probe: no loads in the compute threads, S and 4 accumulator groups in shared memory | 96 | 56 | about 1.5 + 0 | no (36.9 KB; the CTA has 28.7 KB for the stage and such data) |

The register allocator does not answer in a regular way: 10 registers less (no load ahead, S in shared memory) change nothing; only the last row is clean, and it needs shared memory that the CTA does not have.

## 5. Idea table

One instruction less for each block of one sweep is worth about 14 us per chunk at 5.4 ns (28 us in sweep 3 at its present rate) [C].

| # | Idea | Bound or prediction | Same bits | Verdict |
|---|---|---|---|---|
| 1 | The same kernel text with 112 registers (`__maxnreg__`), selected when the device reports the CTA count | before the check of section 3: 3.6 to 8.3 ms per chunk [E] | by construction | CLOSED: does not launch (section 3) |
| 2 | 96 registers; S of sweep 3 and 2 accumulator groups in shared memory; value stage of 16 keys (to have the 19.6 KB) | 13 stack operations less for each block x 98 to 127 ns = 3.3 to 4.3 ms; minus 4 shared-memory operations (0.1 ms [E]) and 70 stages in place of 35 (0 to 1 ms [E], node N7 measured 0 to 6 % for a stage step) = 2.2 to 4.2 ms per chunk [E]; 0 if hypothesis 2.4 is false. The exact form (16-key stage) was not compiled. | by construction (same statements) | not built: below the stop limit in the best case |
| 3 | Two helper warps in the CTA (the 2 free places of section 3) that load the next stage; compute warps with no load code | the helper warps execute the load and store instructions that the compute warps do not: the instruction count of the SM stays. The stack is not clean (section 4, probe rows 5 and 6). Needs a second stage buffer (16-key stages). 0 to 1 ms [E] | by construction | not built |
| 4 | CTAs of 16 or 17 warps over all 188 SMs (now 176 CTAs of 18 warps, 12 SMs idle), for the local kernel and the far kernels | a CTA of 17 warps still sets the time: at most 17 / 18 = 5.6 % if the time follows the warp count (1.4 ms local, 4.6 ms far per mean chunk of the 83K cell); the card gives about 3 % for one warp less at most [C from M, the 9-warp and 18-warp numbers of row 10], and 12 more busy SMs cost time (18 warps on 88 / 128 / 176 SMs: 4.80 / 5.38 / 5.73 ms [M, same table]): 2 to 3 ms for both [E]. CTAs of 16 warps: 192 CTAs, second wave | by construction | not built: below the stop limit |
| 5 | Two launches: sweeps 1 and 2 on the present kernel, sweep 3 on CTAs of 16 warps with 128 registers | 192 CTAs: 4 run as a second wave, sweep 3 takes two CTA times [C]: no gain | by construction | closed by arithmetic |
| 6 | Sweep 1: one rounding of the row maximum in place of one for each value (the rounding is monotone) | 32 instructions of about 232 for each block in sweep 1: 0.45 ms [C] | needs a proof for NaN and infinity | not built: below the stop limit |
| 7 | Less stage code in sweep 3 (the ring and range tests of each load job: about 75 instructions for each block) | half of it: 1 ms [E] | by construction | not built |
| 8 | Lean arithmetic with a mask for the 2 general blocks of 65 | 2 blocks at about 1.7 times the instructions: 0.3 to 0.6 ms [C] | new proof | not built |
| 9 | Far sweep 3 with 112 registers (4 stack loads for each block [F]) | upper bound: far sweep 3 at the time per instruction of far sweep 2: 12 % of sweep 3 = 0.13 ms per 1,000 key positions = 5.4 ms per mean chunk of the 83K cell [C]; centre below 2.5 [E] | by construction | CLOSED: the far kernels also have 576 threads (section 3) |
| 10 | Far sweep 3: two helper warps for the stage loads (about 90 of 436 instructions for each block are stage code [F]) | upper bound, if the time follows only the instructions of the compute warps: 13 % of sweep 3 = 0.14 ms per 1,000 key positions = 5.9 ms per mean chunk of the 83K cell [C]. Lower bound 0: the helper warps execute the same load and store instructions, so the instruction count of the SM stays. The card is between the two [M, `docs/idea-log-N7.md` section 6: one application of 16,384 far keys takes 4.20 ms with 176 CTAs of 9 warps (one for each SM, if the device spreads them) and 4.80 to 5.73 ms with CTAs of 18 warps]. Expected 1 to 3 ms [E]; a stage of 16 keys (for the second buffer) has more barriers | by construction | not built: below the stop limit |

Stop reason: no idea has a predicted gain of 5 ms per chunk; the one idea above it (row 1) cannot launch.

Ideas outside the quality rule: none.

## 6. What a card run could still decide (not asked for; about 20 card seconds)

The cost of the stack traffic (hypothesis 2.4) is not measured. A direct test: the text of `k_fast_attn5` with `__launch_bounds__(480, 1)` and 5 row tiles (15 warps, 128 registers, no stack operation in sweep 3 [M, compiler]) against shape 0, both at 1,840 rows (184 and 160 CTAs: one wave each), with the stops after sweep 1 and 2. If sweep 3 of the 15-warp form takes about 0.6 of the time of shape 0 (0.83 if the stack has no cost), the hypothesis holds. It would reopen row 2 and a smaller prefill chunk (section 3). It would not change the verdict of rows 1, 4, 5 and 9.

## 7. Tools (for the next node)

- Machine code: the vendor publishes the disassembler of each toolkit release as an archive on its redistributable site (`cuda_nvdisasm`). Compile one file with `nvcc -c --keep --keep-dir DIR -Xptxas -v` and the flags of the engine, then run the disassembler with `-c` on the `.cubin` file of DIR.
- The compiler report line "bytes spill stores / loads" counts instructions in the whole kernel, not in the hot path: shape 0 has 192 / 268 B in the report and 21 operations for each block; the far sweep 3 has 140 / 180 B and 8.
