# Node A3: attention numerics definition 3, the one-pass attention of the rival (idea log and state, 2026-12-11)

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis, [F] read in a source file.
Definition: `docs/ARCHITECTURE.md` section 4.2. This node had NO card: each [M] of this node is a host result
(emulation `tests/cpp/cuda_emu.hpp`, or the output of the card compiler in a local container). Card numbers of
other nodes are named with their node. (The name `A3` was used before for the speculative rounds behind the
server: `cmake/a3.cmake`, `src/sched/real_engine_spec.*`. The files of this node have `attn_v3` in their names.)

## 1. State

- Definition 3 is written (section 4.2), with each rounding point, the block, the order of the sums, the relative
  term, the window and the sink, and with a table of what is copied from the rival and what is fixed here.
- Option: `EngineOptions::attn_def = 3`, `BatchOptions::attn_def = 3`; tools `mx_ref`, `mx_decode`,
  `mx_q1_prefill` and the server `mx_server`: `--attn-def 3`. No default changed (engine and tools 1, server 2).
- Reference kernels (`kernels/attn_v3.cuh`): `k_attn_v3` (chunk) and `k_attn_v3_round` (decode round, verify
  round). They need no key scratch.
- Fast kernels of a prefill chunk (`kernels/fast_attn_v3.cuh`), switch `MX_A3` (default 1; 0 = the reference
  kernels of definition 3): `k_fast_attn_v3f` (far keys of a global layer, one pass) and `k_fast_attn_v3t` (the
  other keys; all keys of a local layer). Bits on the host emulation: equal to `k_attn_v3` (section 5).
- Rounds: the reference kernel `k_attn_v3_round` only. A request with `--attn-def 3` runs definition 3 in the
  prefill, in the decode rounds and in the verify rounds (one definition per request), but its rounds are slow.
- NOT READY as a default: (1) no fast round kernel; (2) nothing ran on the card (no device bit check, no time);
  (3) no quality review and no parity check against the rival. The card script of the node gives the data for
  (2) and the first data for (3).

## 2. Bound (written before the code)

Now, version 2, chunk of 2,048 rows [M, node N7 and node N8]: far keys 2.0 ms per 1,000 key positions (sweeps
0.36 + 0.53 + 1.10; 43 % of the 4-product floor 0.861), near keys 13.2 ms per chunk, local layers 24.8 ms.

Floor of one pass [C]: products 2 x 0.215 = 0.431 ms per 1,000 key positions (1.258e10 FLOP per product and
application at 467.6 TFLOPS, 8 applications). Bytes: 0.72 GB per 1,000 key positions (each CTA of 96 rows reads
each key and value of its group one time) = 0.47 ms at 1,536 GB/s when no byte comes from the L2 cache (version
2: 1.44 GB). Launches: 6 -> 2 per global application.

Prediction on a measured rate: the far kernel is the kernel of N7 sweep 3 (2.237 ms per application for 16,320
far keys [M] = 1.10 ms per 1,000 keys; two products at 39 % of the peak) with another block arithmetic: about 22
to 28 instructions per value [E] in place of about 30 [M, N7]. Predicted 1.05 +- 0.15 ms per 1,000 key positions
[C from M and E] (version 2: 2.0). If the two products ran at the rate of N7 sweep 1 (59 % of the peak) the value
would be 0.73: this is the lower end, not the prediction. The floor 0.43 is NOT predicted: the bound of these
kernels is the instruction rate of the SM (N7 section 3).

Gain per chunk [C]: 0.9 ms per 1,000 far keys: 14 ms at position 16,384, 29 ms at 32,768, 58 ms at 65,536
(with the 60 % rule of the last round: 8, 17, 35). Kill test: far part above 1.6 ms per 1,000 key positions at
16,320 far keys (`A3_card.sh`, step b_time).

No prediction of a gain for the tile kernel (near keys and local layers): it is a first form with no measured
kernel of the same structure. Its instruction count is about 50 per value [C: 96 loads, 32 tensor-core
instructions and the block step per lane and block of 8 values]. At the instruction rate of the N7 far kernel
(about 1.1e13 thread instructions per second [C from M]) this is about 0.25 ms per local application (10 ms per
chunk; version 2: 24.8) and about 0.5 ms per global application for the near keys (4 ms per chunk; version 2:
13.2). But its loads go from device memory into the instruction operands with no stage, so the warps can wait
for the loads and the real time can be much higher [H]. The card decides.

## 3. Design

Far kernel `k_fast_attn_v3f<RT, 3>`: CTA = (KV group, 16 RT rows), stages of 48 keys with the loads of the next
stage ahead (the structure and the helpers of `kernels/fast_nodes_attn4.cuh`), far key count a multiple of 48.
Per block of 16 keys and lane: 16 score instructions, the block step `a6_block`, 16 value instructions. State
of a row after the far keys: m, l (2 floats) and 128 accumulators, in device memory for the next launch
(25 MiB for 2,048 rows; made at the first far launch, outside the memory plan of the engine).

Block step for the two rows of a lane (`a6_block`), the statements of `mxk::attn3_block`:
1. `s = dot * scaling` (no rounding).
2. Block maximum of a row: 3 `fmaxf` in the lane, 2 lane exchanges.
3. Only when the maximum of a row went up: `expf(m - mb)`, the sum and the 32 accumulators of the row in this
   lane times alpha. A multiply by 1 is exact, so "only when it went up" gives the bits of "each block". For
   random key order the maximum goes up about ln(n) times per row.
4. `e = expf(s - m)`; block sum with 2 lane exchanges (the order of `mxk::attn3_sum16` puts the 4 places of a
   lane first: version 2 needs 4 exchanges for the same block).
5. `p = bf16(e)` with `a4_rne` (one NaN test for the 8 values of the lane).

Tile kernel `k_fast_attn_v3t`: CTA = (KV group, 16 rows), 3 warps, keys and values read from device memory per
instruction operand (4 bytes and 2 bytes per load; no stage). Each row has its key range (window, causal edge)
and its relative term in the block step `a7_block`. A row whose block range does not hold the block keeps its
accumulators (no add of zero products). It starts from the state of the far kernel, or from zero.

Engine (`src/engine/attn_v3.cuh`, `AttnV3`): chunk: far kernel + tile kernel (2 launches), or tile kernel (1), or
`k_attn_v3` (MX_A3=0, MX_REF=1, MX_FAST_ATTN=0, a shape that the tile kernel cannot run). Round:
`k_attn_v3_round`. Compare mode `MX_FAST_CHECK=1`: `k_attn_v3` for all keys after each fast application and a
device compare. Counter line (`MX_FAST_STATS=1`): `{"mx_a3_stats": 1, ...}` with calls, far_calls, tile_calls,
round_calls, launches, the skip reasons of the far kernel, check_runs, check_diffs.

Register count and stack of the card compiler [M, static, `-Xptxas=-v`]: far kernel 96 registers (112 allowed
for the shape of 96 rows), stack 88 B, 164 B spill stores (shape of 96 rows); tile kernel 168 registers (170
allowed at 4 CTAs per SM), no spill; `k_attn_v3` 78; `k_attn_v3_round` 90.

## 4. Idea table

| # | Idea | Before -> after | Same bits as `k_attn_v3` | Status |
|---|---|---|---|---|
| 1 | One pass over the far keys (running maximum, scaled accumulators) | far keys 2.0 -> 1.05 +- 0.15 ms per 1,000 key positions [C, prediction; NOT measured] | yes [M, host emulation] | built, default with `--attn-def 3` |
| 2 | Scale the accumulators only when the maximum went up | 8 multiplies per value less [C] | yes (part of the definition) | built |
| 3 | Block sum order with the places of a lane first | 2 lane exchanges per row and block in place of 4 [C] | part of the definition | built |
| 4 | Tile kernel for the near keys and the local layers | not predicted (section 2) | yes [M, host emulation] | built, first form |
| 5 | Reference kernels with no key scratch | a chunk of any row count and a round run the reference; the key scratch of the engine (13.3 GiB at 67,648 positions [M, N7]) is not used by definition 3 | - | built; the engine still allocates the scratch (follow-up 4) |
| 6 | Fast round kernels (plain and verify) | no gain against version 2 predicted (see below); they are the cost of one definition per request | - | NOT built (deadline); the rounds run `k_attn_v3_round` |

Why a round gets no gain from definition 3 [C, from the structure of node D5]: the round kernels of version 2
already make each dot product ONE time (the logits go to the key scratch; the maximum, the sum and the
probabilities are sweeps over the scratch, not over the keys), so a round has 2 products per key with version 2
and with definition 3. The prefill kernels of version 2 keep the logits in registers and make the dot products
again in each sweep: only there definition 3 removes products. A round kernel set for definition 3 has the
structure of D5: logits (FP32: 4 B per key in the scratch in place of 2) and block maxima in stripes; a prefix
maximum per block; probabilities and block sums in stripes (each needs only the logit and the running maximum of
its block); then the chain of the sum and of the value instructions with the scale events. Predicted time: that
of version 2 (attention 14 ms of a verify round of 128 rows at 16 x 19K [M, OPEN_WORK]) within about 10 % [E].
The predicted gain is below the 3 ms rule, so there is no speed reason for this work; the reason is the rule
"one definition per request".

Killed with no card run:
- The block of the rival (64 or 128 keys): its size comes from the rival's tile shape, so it is not a property of
  the numerics; a stage of 64 keys with keys and values needs 106 KiB of shared memory for a CTA of 96 rows
  (limit about 99 KiB) [C].
- Two passes (the exact maximum first, then one pass with no scaling): 3 products, floor 0.65 ms per 1,000 key
  positions, predicted about 1.4 (N7 sweep 1 + the one-pass kernel) [C]: above idea 1, and not the rival's form.
- Base 2 with the `ex2` instruction (the rival's units): no host model of an approximate instruction, so no
  host test of the bits; `expf` of this path is 9 instructions with one `MUFU.EX2` [M, N7].

## 5. Checks of this node (host only)

- `attn_v3_emu` (ctest, 153 checks, 0 failed [M, on the Mac (arm64) and on x86 in the compiler container]):
  - `k_attn_v3` and `k_attn_v3_round` against a scalar model of the definition that is written in the test
    (statement by statement; products with the instruction model of the emulation): 9 chunk shapes (global and
    local, ring caches, chunk starts off the grid, 1 row, 2 key groups, extent 8 and 24, a window of one block
    and below one block, a part tile), 4 round shapes (decode and verify, global and local, 2 streams with their
    own caches). 13 rows as one chunk and as chunks of 5, 7 and 1 rows: equal bytes.
  - `k_fast_attn_v3t` for all keys against the model: the same 9 chunk shapes, the BF16 output and the FP32
    state (m, l, 128 accumulators of each (row, head); test mode of the kernel).
  - `k_fast_attn_v3f` (CTAs of 32, 48 and 96 rows; a part tile; two CTAs): its FP32 state against the model; then
    `k_attn_v3` and the tile kernel from its state against `k_attn_v3` for all keys: 7 shapes; rising maxima
    (many scale events); a key with a dot of -infinity; a far part smaller than it can be.
  - The helpers of the definition against the statements written again in the test, FP32 bits, 200,000 random
    cases; the host rules of `src/engine/attn_v3.hpp`; the measurement modes of the fast kernels (run only).
  - Why the FP32 state: the BF16 output hides most differences of one FP32 step. The first form of the test
    (output only) did not find two mutants that changed the order of a sum; with the state compare it finds them.
- Mutation check of that test [M]: 13 changed statements in the kernel files (order of the block sum in the
  reference, the far and the tile kernel; no scaling in the reference and in the far kernel; the first key of a
  row; the relative term; the key rule of a verify round; a rounded logit; the state between the launches, 2
  cases). The test found 12. Not found: "the tile kernel takes the instruction result of a row also for a block
  outside the block range of the row". This change gives the same bits for finite values (the sum of an
  accumulator and zero products is the accumulator; an accumulator is never -0), so it is an equivalent change
  on valid inputs; the statement stays for values that are not finite.
- Line coverage of the test [M, llvm-cov]: 100 % of the lines of `src/engine/attn_v3.hpp` (49),
  `kernels/attn_v3.cuh` (157) and `kernels/fast_attn_v3.cuh` (372). No host test runs `src/engine/attn_v3.cuh`
  and the hook lines of the engine (device code).
- `tests/test_attn_def_option.py` (pytest, 8 passed): `mx_server` refuses `--attn-def 0|4|33|3x|""` and refuses 2
  and 3 with the fake engine. `srv_protocol`: the option text "3". (cmake adds the pytest as the ctest
  `attn_def_option` when its Python has pytest.)
- Host ctest, all tests of the tree: pass (the same tests are skipped as before: tokenizer file, numpy).
- Card compiler in a local container (CUDA 13.0.88): all targets compile; no warning in the new files.

### 5.1 Unit-level deviation of the three definitions on synthetic inputs [M, host emulation; NOT model data]

The three reference kernels on the same chunk (16 rows x 3 heads, uniform random BF16 inputs; "peaked" = queries
3 times larger). Share of output values (BF16) that differ, and the relative L2 distance:

| Inputs | 2 against 1 | 3 against 1 | 3 against 2 |
|---|---|---|---|
| global, 600 keys, flat | 78.5 %, 8.3e-3 | 36.1 %, 2.1e-3 | 78.6 %, 8.4e-3 |
| global, 600 keys, peaked | 82.3 %, 1.41e-2 | 17.5 %, 1.2e-3 | 82.0 %, 1.41e-2 |
| local, window 128, flat | 76.4 %, 1.00e-2 | 33.1 %, 2.1e-3 | 77.9 %, 1.00e-2 |
| local, window 128, peaked | 78.9 %, 1.42e-2 | 16.9 %, 1.2e-3 | 78.7 %, 1.42e-2 |

Reading: on these inputs definition 3 is 4 to 12 times nearer to definition 1 (FP32 logits and probabilities)
than version 2 is. The cause is the logit: version 2 rounds it to BF16 three times, definition 3 does not round
it. For comparison [M, card, section 5 of the architecture file]: the attention output of application 0
after the output projection, definition 1 against the rival (BF16 activations), differs in 32 % of the values
with a relative L2 distance of 1.8e-3: the same size as "3 against 1" here (not a proof of anything). Limits: random inputs are not attention inputs of the model; the instruction model
of the emulation is not the card; one layer application, no effect through 48 applications. This is a unit
number for the quality reviewer, not a quality result.

## 6. Not verified, limits

- NOTHING ran on the card. Not known: the device bits of the fast kernels against `k_attn_v3`; the time of each
  kernel; the time of the reference kernels (a chunk of 2,048 rows on `k_attn_v3` can be slow: one CTA per (row,
  head), three barriers per block); the in-situ effect; the memory of a run.
- The host emulation uses the host math library and a model of the instruction. It shows index maps, orders and
  the state between launches. It does not show the bits of the card. H1 and H2 of the architecture file are used.
- The engine hook (`ref_engine.cu`, `batch_engine.cuh`) has no host test (device code): the first check is the
  card script (dumps against `MX_REF=1`, traces of `mx_decode`).
- Values that are not finite: a key with a dot of -infinity is tested (host). A NaN or +infinity in a logit gives
  a NaN in the reference and in the fast kernels; the NaN bits were not compared. A zero maximum can have another
  sign in the fast kernels than in the reference (the functions that read it do not depend on the sign [C]).
- A value operand that is not finite at a place with p = +0 changes the result of the fast kernels and not of the
  reference (H2, as for version 2).
- Quality: no data. Parity with the rival: not measured. The reading "rule 1 of CONTRACT.md" in section 4.2 is
  the reading of this node, not a review verdict.
- The draft model keeps its own attention (the rival runs its one kernel there too).
- No independent review of the code.

## 7. Follow-ups, ranked

1. Card run of `A3_card.sh` (15 card minutes at most): device bits, the kill test of the far kernel, the first
   in-situ numbers, the first NLL numbers.
2. Fast round kernels for definition 3 (plain and verify), with the structure of node D5 (section 4, the text
   after the table). Needed before definition 3 can be a default; no round gain predicted. Check first that the
   FP32 logits of a run fit in the key scratch (`mxv2::v2_fits` counts 2 B per key).
3. The tile kernel with staged operands (the structure of the far kernel) when the card shows that it is behind
   the N8 kernel or the near launches of version 2. Floor of the local layers with 2 products: about 2.6 ms per
   chunk [C]. First step with no new structure: the 64 conditional copies per lane and block (a row keeps its
   accumulators outside its block range) only in the blocks at the edge of a tile.
4. No key scratch in the memory plan when the engine runs definition 3 (13.3 GiB at 67,648 positions in the
   single-stream engine [M, N7]): a larger KV pool or a longer prompt in the same limit.
5. Far kernel: 96 registers and 164 B of spills [M, static]: stages of 96 keys with the query operand of a part
   of the warps in registers (N7 follow-up 2); the accumulators of a row are scaled in 4 lanes (one `expf` per
   lane and event).
6. Quality gate (rule 1 of CONTRACT.md): g1 = one dump of the 24 fixed sequences with `--attn-def 3` against the
   vLLM dumps (about 3 card minutes [E] when the tile kernel is not slower than version 2); g2 = 16 texts of
   32,768 tokens, definition 3 and two order-only controls of the present default (version 2 at chunk 256 and
   1,024): 48 runs, about 56 card minutes at the rate of test X5 (1.16 card minutes per run [M, X5]) plus 16
   runs of version 2 at chunk 512 when the X5 texts are not on the VM (19 minutes). This run resolves about
   1.2e-2 nats per token (half-width at 16 texts [M, X5]); it can find a drop and it cannot show equality below
   that. A run that resolves 0.3 % of the NLL needs about 400 texts, about 9 card hours [E, review of 2026-12-10].

## 8. Switches, files, hooks

- `MX_A3` (default 1): 0 = the reference kernels of definition 3 in each chunk. It acts only with `--attn-def 3`.
  `MX_REF=1` and `MX_FAST_ATTN=0` also give the reference kernels. With `--attn-def 1` or `2` no code of this
  node runs and no device memory of it is allocated.
- New files: `kernels/attn_v3.cuh`, `kernels/fast_attn_v3.cuh`, `src/engine/attn_v3.hpp`,
  `src/engine/attn_v3.cuh`, `tests/cpp/test_attn_v3_emu.cpp`, `tests/cpp/test_attn_v3_card.cpp`,
  `tests/test_attn_def_option.py`, `cmake/attn_v3.cmake`, this file.
- Hook blocks "A3v3 hook": `src/engine/ref_engine.cu` (one include, one member, the scratch test, the call in
  `attention`), `src/engine/ref_engine.hpp` and `src/engine/batch_engine.hpp` (comment), `src/engine/batch_engine.cuh`
  (the valid values), `src/server/protocol.hpp` (the option text), `tools/mx_server.cpp`, `tools/mx_ref.cpp`,
  `tools/mx_decode.cpp`, `tools/mx_q1_prefill.cpp` (the valid values), `tests/cpp/test_srv_protocol.cpp` (the
  value 3), `CMakeLists.txt` (one include line), `docs/ARCHITECTURE.md` (section 4.2), `docs/SERVER.md` (one
  sentence).
