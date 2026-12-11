# Node N8: attention of the local layers in a prefill chunk, numerics version 2 (idea log and state, 2026-12-11)

Labels: [M] measured (the source is given), [C] computed, [E] estimate, [H] hypothesis, [F] read in a source file.
All numbers: `--attn-def 2` (attention numerics version 2, `docs/ARCHITECTURE.md` section 4.1), chunk of 2,048 rows, 40 local layer applications per chunk (window 1,024, relative term for the distances 0 to 1,023, ring of 1,024 cache slots).

**State of this file: the kernel is built and checked on the host and with the device compiler. It did NOT run on the card. No time in this file is a measurement of the new kernel; each such line has the label [E] or [H]. The card script of the node gives the measured numbers (section 8).**

## 1. Where the time goes before this node

- A local layer with version 2 runs on `mxn::k_fast_attn3r<0>` (`FastNodes::attn_v2` in `src/engine/fast_nodes.cuh`), one launch per layer application [F].
- Time [M, `docs/idea-log-N7.md` section 6]: 34.25 ms per chunk at position 16,384 (34.28 at 32,768) = 0.856 ms per application. At position 0 all 48 applications take 31.3 ms.
- What bounds `k_fast_attn3r` for a local layer:
  1. One CTA = 32 rows, 6 warps, 160 registers per thread [M, compiler report of this node]: 2 CTAs = 12 warps on one SM. 2,048 rows are 512 CTAs for 376 places, so 136 CTAs run as a second wave (+21 to 24 % [M, `docs/idea-log-P2.md` section 24]).
  2. Each CTA of 32 rows reads the keys of its window again: 3 key sweeps and 1 value sweep of 1,056 keys for 64 CTAs per KV group [F].
  3. A stage of 32 keys is loaded from device memory after the products of the stage before it; about 2,500 to 3,000 clock cycles per stage [M, `docs/idea-log-P2.md` section 24].
  4. Each key of a local layer has a relative term: one 2-byte load per value in each sweep, and the helpers of the reference kernel per value (a NaN test at each of the 3 roundings, `expf`, one FP32 division) [F].
  5. Block kinds per warp of 16 grid rows [C]: 63 of the 65 blocks of 16 keys are in the key range of all 16 rows; 2 blocks (the window edge and the block of the rows) need a test per key.

## 2. Bound (computed before the code)

One chunk of 2,048 rows at a position of 1,023 or more:

| Quantity | Arithmetic [C] | ms per chunk |
|---|---|---|
| Products | 2,048 rows x 24 heads x 1,024 keys x 128 x 2 = 1.288e10 FLOP per product; 4 products (3 score sweeps, 1 value sweep) x 40 applications at 467.6 TFLOPS | 4.41 (4.48 with whole blocks: 65 per tile) |
| Bytes, each one time | per application: relative terms 100.7 MB, keys and values 2 x 12.6 MB, queries, gates, output 12.6 MB each = 151 MB; x 40 at 1,536 GB/s | 3.93 |
| Bytes, relative terms in each of the 3 sweeps | 352 MB per application | 9.18 |
| Launches | 40 x 1.9 us of host time | 0.08 |

- The buffers of one application (151 MB) are a little above the L2 cache (128 MiB), so the second and third read of the relative terms come from the L2 cache only in part [H].
- Floor: 4.4 ms if the bytes hide behind the products; 8.3 to 13.6 ms if they add. Before this node: 34.2 ms.
- Rate that the same card reached with the planned structure [M, `docs/idea-log-N7.md` sections 3 and 6]: the far kernels of node N7 take 0.25 ms per 1,000 keys per application for the 3 sweeps, bound by the instruction rate of the SM. A CTA of 96 rows of a local layer walks 70 blocks = 1,120 keys: 0.25 x 1.12 x 40 = 11.2 ms per chunk [C from M]. The relative term adds one 2-byte load, one add and one rounding per value in each sweep, and sweep 1 cannot use the maximum of the raw dots: +30 % [E] = 14.6 ms.
- **Refined target: 13 to 17 ms per chunk (now 34.2), a gain of 17 to 21 ms [E].** If the loads of the relative terms are a second bound (+7.9 ms): 20 to 22 ms, a gain of 12 ms. Each reading is above the stop limit of the task (5 ms), so the kernel was built.

## 3. Design (`kernels/fast_nodes_attn5.cuh`, `mxn::k_fast_attn5<RT, NBA, NBV>`)

- One launch per layer application (as before). One CTA = (KV group, 16 RT positions of the ABSOLUTE position grid), 3 RT warps; one warp = one head x one tile of 16 positions `16 n .. 16 n + 15`. Default for 2,048 rows: RT = 6, 18 warps, one CTA on one SM, 8 x 22 = 176 CTAs for 188 SMs: one wave.
- The three sweeps of the definition (m; S; probabilities and the value product) are in the one launch; m and S stay in registers. No buffer of this node in device memory.
- The stage layouts and the load order of the far kernels of node N7: the keys (and in sweep 3 the values) of the NEXT stage go into registers before the products of the present stage; the query operand is in shared memory (one 16-byte load per step); the key operand of one score instruction is one 8-byte load; the value operand of two value instructions is one 16-byte load. Stages are on the absolute key grid; a key outside the keys of the CTA is loaded as zero (no read of a cache slot that the CTA does not own).
- Block kinds per warp. A block is NEAR when each of its 16 keys is in the key range of each of the 16 grid rows of the tile and has a relative term. A near block has no test per key and the lean arithmetic below. Each other block runs on the helpers of `k_fast_attn3r` for a general block (`a3r_max`, `a3r_sum`, `a3r_probs` with the kind `kA3rGeneral`): the window edge, the block of the rows, the first 1,023 positions of a sequence, a window that is not a multiple of 16, an extent below the window.
- A warp makes only the blocks of its tile (`clo .. chi`), in ascending block; the CTA walks the union of the blocks of its tiles (70 blocks for 96 rows; a warp is idle in 5 of them).
- Lean arithmetic of a near block (`a5_logits`, `a5_max`, `a5_sum`, `a5_probs`):
  1. Rounding with `mxn::a4_rne` (no NaN test). The logit is `bf16(y)`, `y = bf16(bf16(dot) * scaling) + rel`. When the dot is not a NaN and the scaling is positive and finite, the two first roundings cannot make a NaN; `y` is a NaN only when `rel` is a NaN or the add is infinity - infinity. One sum of the 4 dots and the 4 values `y` of a lane and tile is the test (a NaN in one of them makes the sum a NaN); when it fails, `mxk::attn2_logit` runs for the 4 values.
  2. The probability by rule (3) of `kernels/fast_nodes_attn4.cuh` with no change: the product with 1 / S, and the true division near a rounding point and for each value that is not finite.
- Hypotheses H1 and H2 of `docs/ARCHITECTURE.md` are used as in `k_fast_attn3r` (a dead row of a tile; a key with p = +0 and a finite value operand). The sign of a zero maximum can differ from the reference kernel, as in `k_fast_attn3r`; `expf(l - m)` does not depend on it.
- Shapes (`mx::attn5_rt`, `attn5_nba`, `attn5_nbv`; `MX_N8_SHAPE`): 0 = 96 rows per CTA, stages of 96 keys (sweeps 1, 2) and 32 keys (sweep 3); 3 = 96 rows, stages 96 and 48 (the stage plan of the far kernels); 1 = 48 rows, 2 CTAs on one SM, stages 32 / 16; 2 = 32 rows, 3 CTAs on one SM, stages 32 / 16. The engine takes the shape from the row count with the limits of node N7 (`mx::attn5_shape`: above 1,104 rows shape 0, above 736 rows shape 1, else shape 2). These limits are NOT measured for this kernel.

## 4. Compiler report (device compiler in a container, `sm_120a`; no card) [M]

| Kernel | Threads per CTA | Registers | Stack frame, B | Stack stores / loads in the code, B |
|---|---|---|---|---|
| `k_fast_attn3r<0>` (before) | 192 | 160 | 0 | 0 / 0 |
| `k_fast_attn5<6, 6, 2>` (shape 0) | 576 | 96 | 96 | 192 / 268 |
| `k_fast_attn5<6, 6, 3>` (shape 3) | 576 | 96 | 136 | 448 / 440 |
| `k_fast_attn5<3, 2, 1>` (shape 1) | 288 | 96 | 88 | 136 / 168 |
| `k_fast_attn5<2, 2, 1>` (shape 2) | 192 | 96 | 152 | 232 / 292 |
| `k_fast_attn4f<3, 6, 3>` (node N7, far sweep 3, for comparison) | 576 | 96 | 104 | 140 / 180 |

- The compiler gives 96 registers to each shape (576 threads on one SM). With no limit the kernel takes 146 registers (shape 3) and 128 to 144 (shapes 1 and 2): sweep 3 holds 64 value accumulators, the loads of the next stage (8 or 16 registers) and the arithmetic. So a part of the values of sweep 3 is on the stack. The measured far sweep 3 of node N7 has the same kind of stack use (104 B).
- Shape 3 has 2 load jobs per thread in sweep 3 (16 registers) and about 2 times the stack loads of shape 0 (1 job, 8 registers). For this reason shape 0 is the default for more than 1,104 rows [H: fewer stack loads are worth more than the larger stage; node N7 measured 0 to 6 % for the stage size]. The card script times both.
- A variant with no general blocks had the same stack use (460 / 624 B for shape 3), so the cause is not the general path.
- The machine code was not read (the container has no disassembler).

## 5. Idea table

| # | Idea | Before -> after | Same bits | Status |
|---|---|---|---|---|
| 1 | CTAs of 96 rows on the absolute position grid, one wave, three sweeps in one launch, loads of the next stage ahead | 34.2 ms per chunk [M] -> 13 to 17 [E] | host emulation: yes; device: not run | built, default ON, not timed |
| 2 | Near blocks with no test per key; lean logit with the relative term (one test per 4 values) | part of 1 | host: 600,000 tiles value by value against `mxk::attn2_logit` | built |
| 3 | Probability as a product with 1 / S (rule of node N7) in the near blocks | part of 1 | host: 400,000 blocks against `mxk::attn2_prob` | built |
| 4 | Stage of 32 keys in sweep 3 (one load job per thread) | compiler: stack loads 440 -> 268 B | same kernel text | default (shape 0); shape 3 kept for the timing |
| 5 | Row count sets the CTA size (limits of node N7) | not measured | each shape: host emulation | built; the limits are a guess for this kernel |

Killed without code:
- A separate launch per sweep (the six-launch form of node N7): a local layer has no far part, so the state between launches (2 floats and 128 accumulators per (row, head)) would only add traffic.
- Relative terms of a stage in shared memory: 96 rows x 3 heads x 48 keys x 2 B = 27.6 KB per stage on top of 98,304 B that the CTA uses of 102,400.
- One 4-byte load for the relative terms of 2 keys: the pair `rel[d - 1], rel[d]` is at an address that is not a multiple of 4 for each second row.
- The maximum of the raw dots in sweep 1 (node N7): not valid with a relative term per key.

## 6. Bit identity: what was checked [M, host]

- Host emulation test `fast_attn5_emu` (`tests/cpp/test_fast_attn5_emu.cpp`): the kernel against `mxk::k_attn_v2`, each output value, in the 4 shapes: window 128 with a ring of 127 slots (two CTAs, a chunk start off the grid, fewer rows than one tile, the start of a sequence, the first row with a window edge, a full CTA, more rows than ring slots); two KV groups with a window of 112 and an extent of 64 (keys with no relative term); an extent above the window with a ring of exactly `window` slots; a window of 48; the window, extent and ring of the model (1,024 each, 100 rows at an off-grid position, the two shapes with CTAs of 96 positions); values that are not finite in keys, relative terms and a query (a NaN is compared as a NaN of any bits there); a relative term of -infinity in each row. The lean helpers value by value against `mxk::attn2_logit` and `mxk::attn2_prob` (plain values, zeros, infinities, a NaN, infinity - infinity, a scaling that is not usable). The host rules and the switches. Result: 94 checks, 0 failed; all 40 host tests of the tree: 37 passed, 3 skipped (files or numpy not on the test host), 0 failed.
- Power of the test: a kernel with a wrong index of the relative term in ONE near block of each tile fails 26 of 76 checks (the test before the last two cases were added).
- The emulation uses the host math library and a model of the tensor-core instruction. It shows the index maps, the stage layouts, the block kinds and the statement order. It does NOT show the bits of the card.
- Device compiler: all targets of the tree compile; no warning names a file of this node, and the set of warnings (file, line, text) is the set of the tree before this node.

## 7. Callers and shapes

One caller: `RefEngine::forward` (`src/engine/ref_engine.cu`, the call of `nodes.attn_v2`), only with `--attn-def 2` and a chunk of 32 rows or more. The new kernel takes each such call of a LOCAL layer when `mx::attn5_ok` holds (ring of 96 slots or more; the engine has 1,024). Shapes that reach it: each chunk size from 32 rows (cold prefill 2,048; warm turns with few rows), each position (also off the grid of 16), positions below 1,023. A global layer (`window == 0`) keeps its path (node N7). Version 1 does not reach `attn_v2`: no change, no new launch, no new allocation. A decode round (below 32 rows) keeps `k_attn_v2`.

## 8. Switches, counters, files, hooks

- `MX_N8` (default 1): 0 = `k_fast_attn3r` as before. `MX_N8_SHAPE` (not set: the shape from the row count): 0..3, same output. Both act only with `--attn-def 2`. `MX_REF=1` turns the attention kernels off as before. The kernel does not run with `MX_FAST_ATTN3_REG=0`, `MX_FAST_ATTN3_SPLIT=1` or `MX_FAST_ATTN_ABL`.
- Counters: the calls and launches are in the `ATTN` counters as before. With `MX_FAST_STATS=1` one more line: `{"mx_n8_stats": 1, "on", "shape", "calls", "launches", "fallback_switch", "fallback_global", "fallback_shape"}` (calls of version 2 that went to the path before this node, by reason; `fallback_global` is the count of global-layer calls that the far kernels did not take). `MX_FAST_CHECK=1` compares the kernel with `k_attn_v2` on the device.
- New files: `kernels/fast_nodes_attn5.cuh`, `src/engine/fast_nodes_attn5.hpp`, `src/engine/fast_nodes_attn5.cuh`, `tests/cpp/test_fast_attn5_emu.cpp`, `tests/cpp/test_fast_attn5_card.cpp`, `tools/mx_n8_insitu.cpp`, `cmake/n8.cmake`, this file.
- Hook blocks "N8 hook": `src/engine/fast_nodes.hpp` (two switches and their read), `src/engine/fast_nodes.cuh` (one include, one counter line, the call in `FastNodes::attn_v2`, `n8_try` and the counters), `CMakeLists.txt` (one include line).
- Card tools: `test_fast_attn5_card` (bits against `k_attn_v2`, isolated time old / new / old, stops after sweep 1 and 2) and `mx_n8_insitu` (prefill of a long prompt with `MX_N8` 0 / 1 / 0, time of each chunk, logit bytes after the prompt).

## 9. Not verified, limits

- No device run: no bits of the card, no time. The device compare (`test_fast_attn5_card`, `MX_FAST_CHECK=1`, the end-to-end dump against `MX_REF=1`) is the gate before the kernel is used.
- The target of section 2 is an estimate from the measured rate of the far kernels of node N7. The cost of the stack loads of sweep 3 and of the loads of the relative terms is not known.
- The shape limits by row count are the limits of node N7 and are not measured here. A chunk with few rows can be slower than on `k_fast_attn3r`; the card script times 256 and 1,024 rows with each shape. If a shape loses, `mx::attn5_shape` or `n8_skip_reason` needs one line for a row limit.
- The rule of the lean logit is a proof in the kernel file and a host test of 600,000 tiles, not a test of all values. It needs IEEE rounding of the FP32 multiply and add on the device and `-fmad=false`.
- A value operand that is not finite for a key with p = +0 (H2) and a NaN: as in `k_fast_attn3r`; the host test compares a NaN by class.
- The machine code was not read. No independent review.
- The global layers, 8 to 16 streams, the server and the decode rounds are not in the scope of this node.

## 10. What remains, ranked [E]

| # | Part | Floor [C] | First idea |
|---|---|---|---|
| 1 | Stack loads of sweep 3 (146 registers wanted, 96 given) | 0 | sweep 3 with no load ahead (8 registers less), or CTAs of 80 rows (136 registers, 208 CTAs: a small second wave); measure the three forms |
| 2 | Relative terms: 3 reads of 100.7 MB per application | 1 read = 2.6 ms per chunk | keep `bf16(rel)` terms of a tile in shared memory for sweeps 2 and 3 only if the card shows the loads as a bound |
| 3 | Near part of the global layers (13.7 ms per chunk, `docs/idea-log-N7.md` section 7 row 3) | about 1.8 ms | this kernel with a first key (the general path already handles keys with no relative term) |
| 4 | Idle warps in 5 of 70 blocks; 2 general blocks of 65 | below 5 % | none planned |
