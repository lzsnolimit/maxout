# Node Q1: the attention projections of a prefill chunk in one launch (idea log and state, 2026-12-11)

Labels: [M] measured (the source is given), [C] computed, [E] estimate, [H] hypothesis, [F] read in a source file.
Engine for one NVIDIA RTX PRO 6000 Blackwell 96 GB and Inkling 2 Mini. This node was built with no card: each
time of the new path in this file is [C] or [E]. The card chain of section 9 measures them.

## 1. State

- New: one layer application of a prefill chunk makes its attention projections (q, gate, r, k, v, sink, and the
  two tap projections of a global layer) in ONE launch of the stacked dense GEMM `mxf::k_gemm_stack`
  (`kernels/fast_gemm_stack.cuh`). Before: 6 launches (8 in a global layer) of the dense kernel.
- Switch `MX_Q1` (default 1). `MX_Q1=0` and `MX_REF=1` give the present launches. A decode round and a verify
  round do not use the node.
- Bits: equal to the present path by construction (section 4). Checked on the host with the CUDA emulation.
  NOT checked on the card (section 7).
- Speed: not measured. Prediction [C from M, section 2]: 8.1 ms less for each chunk of 2,048 rows (isolated
  rates), node `attn_proj` 36.1 -> about 28 ms. The first card step is the kill test of this prediction.
- Device memory: 0 (no weight is copied).

## 2. Bound (before any code)

Where the time goes now. The profiler node `attn_proj` of a chunk of 2,048 rows is 36.1 ms [M, `NODE_TABLE.md`
section 10]. It holds the q and r clip (1.86 ms) and the relative logits (3.46 ms) [M, `idea-log-P2.md`
section 12], so the GEMM launches are 30.8 ms in situ [C from M].

Isolated times of the present launches at 2,048 rows, K = 2,304 [M: the rate table of the vendor-library unit
test of 2026-12-10 for wq and wk, the final batch of node P1 for the others; both clean]:

| Projection | Input | N | Variant (rule of `fast_plan.hpp`) | CTAs | us |
|---|---|---|---|---|---|
| wq | q input | 3,072 | big2h, 128 x 128, 2 CTAs for each SM | 384 | 159.9 |
| wgate | q input | 3,072 | big2h | 384 | 159.9 |
| wr | q input | 384 | mid2yk64, 64 x 64 | 192 | 35.2 |
| wsink | q input | 24 | low2h, 32 x 64 | 64 | 15.7 |
| wk | k input | 1,024 | mid2yk64 | 512 | 52.6 |
| wv | v input | 1,024 | mid2yk64 | 512 | 52.6 |
| tap projections (global layer) | k, v input | 32 each | low2h | 64 each | 15.9 each |

One local application: 475.9 us. Chunk: 48 x 475.9 + 8 x 31.8 = 23.1 ms isolated [C from M]. The in-situ value is
7.7 ms higher; the cause is not measured ([H]: the isolated benchmark reads warm weights from the L2 cache, a
chunk reads 39.6 MB of new weights from device memory in each layer application).

Floors [C]:

- Arithmetic: 2 x 2,048 x 2,304 FLOP for each output column; 8,600 columns (local) or 8,664 (global); chunk
  3.9005e12 FLOP = 8.34 ms at 467.6 TFLOPS.
- Bytes: weights 1.90 GB for each chunk = 1.24 ms at 1,536 GB/s. Inputs and outputs of one application (63.5 MB)
  stay in the L2 cache. All bytes one time: 3.2 ms; this overlaps with the arithmetic [H].
- Launches: 304 for each chunk now, 48 after. Host time 1.9 us for each launch [M], of which 7 to 9 % is on the
  critical path [M, `idea-log-P2.md` section 18]: about 0.05 ms. Not a bound.

Wave model of the dense kernel big2h [C from M, 5 points]. 2 CTAs run on each SM, so 376 CTAs run at one time.

- One full wave of 376 CTAs with K = 2,304: T_w = (472.6 - 159.9) / 3 = 104.2 us (wq at 8,192 rows = 4 waves + 32
  CTAs; wq at 2,048 rows = 1 wave + 8 CTAs). Rate inside a full wave: 272 TFLOPS = 58 % of the peak.
- A small rest of a wave costs 55.7 us. wq and wgate at 2,048 rows have 384 CTAs each: the 8 CTAs above one wave
  make each of the two launches 53 % longer.
- Points that were not used for the fit: wo at 2,048 rows (288 CTAs, K = 3,072): model 138.9 us, measured 132.2
  and 140.4. wk at 8,192 rows (512 CTAs): model 208.4, measured 209.4. wo at 8,192 rows (1,152 CTAs): model 491,
  measured 462.6 and 498.4.

Split of the 23.1 ms [C]: arithmetic at the peak 8.34; loss of the kernel inside full waves 5.98; loss from the
split into 6 to 8 launches (rests of waves and small launches that do not fill the card) 8.78.

Target. One launch of 128 x 128 tiles: 68 column tiles x 16 row tiles = 1,088 CTAs (local), 70 x 16 = 1,120
(global): 2 full waves and one nearly full wave. Model: 312.6 us for each application (301.5 with no wave
edges) = 15.0 ms for each chunk. **Refined gain: 8.1 ms for each chunk of 2,048 rows [C from M; the wave model
for a launch of 1,088 CTAs is H].** Lower value if the wave model is false and only the small launches get
faster: 1.6 ms [C]. With a linear model in place of the wave model (time = 55.7 us + 0.271 us for each CTA, from
the two wq points; it does not fit wo at 2,048 rows: 178 us against 132 to 140 measured) the stacked launch is
351 us and the gain is 6.0 ms [C]. The isolated timing of section 9 (step b) decides before any in-situ run.

After the node: 15.0 ms against the floor of 8.34 ms (180 %). The rest is the rate of the dense kernel inside a
full wave (58 % of the peak), which is node P1.

## 3. Design

A "part" is one projection: input, weight matrix, output, N. The grid of the launch is (column tiles of all
parts, row tiles of the chunk). The parts keep their own weights, inputs and outputs:

- "Stacked" is the launch, not the storage. The rival holds one stacked weight tensor and makes one call [F,
  rival source `models/inkling2/nvidia/model.py:538-548`, `attention.py:333-358`, `ops/ll_gemm_sm120.py:107-163`].
  This engine gets the same launch structure with a table of up to 8 parts in the kernel arguments. A physical
  stack would cost 0.95 GiB of device memory for the 24 layers, or a change of the loader; the table costs none.
- A column tile is in one part only, so each CTA has one input, one weight matrix and one output. A CTA finds
  its part with at most 7 compares at its start. After that its code is the dense path of `mxf::k_gemm2` with
  the template arguments of the variant big2h (8 warps of 64 x 32, K step 32, copy ring of 2 stages, addresses
  computed before the K loop, output in pairs). Shared memory 41,984 B for each CTA.
- Registers [M, compiler of the card, `-Xptxas -v`]: 128 for each thread, no spill, the same as big2h. So 2 CTAs
  of 256 threads run on one SM (65,536 registers), as for the present kernel. A variant with more registers
  would run one CTA on each SM and lose the node.
- Order of the parts: wq, wgate, wr, wk, wv, then the parts with one partial tile (wsink; the tap projections).
  The three inputs (q, k, v input) can be three buffers or one.
- Rule of the hook: prefill chunk (not a round), no scalar check GEMM, at least `MX_Q1_MIN_ROWS` rows (default
  256), the address and size conditions of the fast dense kernel for each part. Else the present launches run
  and the reason is counted.
- The engine already has the same idea for decode rounds of up to 16 rows (`k_dec_mgemm`, node N1). This node is
  the prefill form with the tile of the prefill kernel.

Why not the vendor GEMM [M, vendor-library unit test of 2026-12-10]: the no-split form of the library is
bit-equal on the 16 shapes that were measured and 1.38 to 1.47 times faster than the own kernel at 2,048 rows
(wq 110.0 us, wk 38.0 us). Six library calls would be about 336 us for each application [E], a gain of about
6.7 ms for each chunk: the same order as this node. It was not built here: its bits are stated for one toolkit
version and its kernel choice depends on the row count, so each chunk size of a prompt tail needs a device bit
check before use; wr, wsink and other row counts were not measured; and it has no host emulation. The two are
not exclusive: a faster dense kernel can run the same stacked grid later.

## 4. Bit identity

Reference: `mxk::k_gemm_mma` (one FP32 accumulator for each output value through one tensor-core instruction
`mma_bf16` for each group of 16 values of k, ascending k, then one rounding to BF16).

1. A CTA of part p gives each warp instruction the operand registers that the same CTA of
   `mxf::k_gemm2<kFmtBf16, 2, 4, 4, 4, 32, 2, 5>` (big2h) gives it in a launch for part p alone: the same tile cut
   from column 0 of the part and row 0 of the chunk, the same copies of the last row and the last column in the
   unused places of a partial tile, the same instruction order. The output statements are the same.
2. That kernel is bit-equal to the reference kernel on the card [M, node P1: all dense variants, all batches].
3. The present path uses other variants for wr, wk, wv (tile 64 x 64) and wsink (tile 32 x 64). They are bit-equal
   to the reference kernel on the card [M, node P1], so they are bit-equal to the stacked kernel. This step uses
   the standing hypothesis H1 of the engine (one output value of the instruction does not depend on the other
   values of its tile); the GEMM self test of the engine checks it (row and column position differences 0).

## 5. Idea table

| # | Idea | Isolated before -> after (us for each layer application, 2,048 rows) | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 1 | One launch for all projections of a layer application, tile of big2h, part table in the kernel arguments | 475.9 [M, sum of the present launches] -> 312.6 [C, wave model]; not measured | host emulation: yes (5 cases, 24 parts, against big2h, mid2yk64, low2h, the reference kernel and the model); card: not checked | 0 | built, default on; the card chain decides (section 9) |
| 2 | A physical stacked weight for each layer, built at load (the form of the rival) | the same launch as 1 | - | 0.95 GiB of device memory, or a loader change | not built: the part table gives the same grid with no memory |
| 3 | Vendor GEMM (no split along K) for each projection | 475.9 -> about 336 [E from M for wq and wk] | bit-equal on 16 measured shapes [M]; not for other shapes | library handle and work space | not built here: section 3 |
| 4 | Join only wq and wgate (same input, 768 CTAs = 2 waves + 16) | 319.8 -> about 264 [C] for the two | as 1 | 0 | not built: idea 1 holds it and gains more |
| 5 | Record the launches of a chunk as a graph | launch calls on the critical path about 0.05 ms for each chunk [C from M] | - | - | not built: below the stop value |
| 6 | Row tiles of another size so that the last wave is full | at most 3.5 % of the stacked launch (1,088 of 1,128 CTA places are used) [C] | - | - | not built: below the stop value |

Stop reason: the node has one idea above the stop value; its card test is open.
Ideas outside the quality rule: none.

## 6. Checks that were made (no card)

| Check | Cases | Result |
|---|---|---|
| Host test `attn_proj_stack_emu` (CUDA emulation), kernel part | 5 stacked launches with 1, 6, 6, 8 and 3 parts: 1, 17, 33 and 130 rows; K 64, 128, 192; N from 1 to 136 with full and partial tiles and an odd N; three inputs with different strides; output rows wider than N. Each part against big2h alone, the reference kernel and a plain host sum (and mid2yk64 and low2h in 2 launches); the count of warp instructions against the big2h launches; a CTA outside the plan writes nothing | 0 failed |
| The same test, host rules | switches (values, errors, `MX_REF`), the override of the measurement tool, counters line, plan (tiles of the model: 68 and 70 column tiles, 16 row tiles; each fallback reason), compare kernel | 0 failed |
| Mutation check of that test | 12 changes of the kernel (part choice, column and row offsets, strides, K step of the copies, input choice, pair output, row clamp) | each change makes the test fail |
| Compile check with the compiler of the card (CUDA 13.0.88, all targets, in a container on the development host) | the tree with this node | builds; no warning at a line of a new file or in a new template. The new card test includes `src/engine/fast_path.cuh` and so repeats warnings that the base tree has (the same file, line and number) |
| All host tests (`ctest`), host build with `-DMX_BUILD_CUDA=OFF` | 40 tests | 40 passed (3 of them report "skipped", as in the base tree) |

## 7. Not checked

- No run on the card: the bits of the stacked launch on the device, its time, the in-situ gain, the end-to-end
  dumps.
- The wave model for a launch of 1,088 CTAs [H].
- Row counts other than 2,048 in time. At 256 rows the stacked launch has 136 CTAs (less than one wave): the
  model gives at most 104 us against about 150 us now [E]; the card step b times 256 rows. If it is slower, set
  `MX_Q1_MIN_ROWS` above 256.
- 8 to 16 streams: the prefill of the multi-stream engine uses the same hook (`prefill_chunk`); not run.
- The emulation cannot show the bits of the real instruction (its arithmetic is a model).

## 8. Switches, counters, files, hooks

| Variable | Meaning |
|---|---|
| `MX_Q1=0` | the present launches (default 1) |
| `MX_REF=1` | the reference path: the node is off |
| `MX_Q1_MIN_ROWS=N` | a chunk with fewer rows takes the present launches (default 256) |
| `MX_Q1_CHECK=1` | compare mode (slow): after each stacked launch the present launches run on the same input, and the device counts the output values that are different. With `MX_FAST_DENSE=0` the present launches are the reference kernel |
| `MX_FAST_STATS=1` | one more JSON line (`mx_q1_stats`) on stderr when the engine is destroyed: on, min_rows, calls, launches, parts, ctas, fallback_switch, fallback_rows, fallback_shape, fallback_align, check_runs, check_diffs |

The output has the same bits for each value of these variables. `mx::q1_force()` is a process switch for the
measurement tool `mx_q1_prefill` only (off / on / off in one process); the engine and the server do not set it.

Files (all new): `kernels/fast_gemm_stack.cuh` (kernel, compare kernel), `src/engine/attn_proj_stack.hpp` (host
rules), `src/engine/attn_proj_stack.cuh` (launch code, class `AttnProjStack`), `src/engine/attn_proj_stack_hooks.cuh`
(the hook body), `tests/cpp/test_attn_proj_stack_emu.cpp`, `tests/cpp/test_attn_proj_stack_card.cpp`,
`tools/mx_q1_prefill.cpp`, `cmake/q1.cmake`.

Hooks, each with the mark `Q1 hook`: `CMakeLists.txt` (1 line: the include of `cmake/q1.cmake`, after that of
`cmake/p2.cmake`); `src/engine/ref_engine.cu` (5 lines: the include of the launch code after that of
`engine/fast_path.cuh`; the member `q1` and the declaration of `q1_attn_proj`; one `else if` before the present
projection launches in `attention`; the include of the hook body after that of `engine/batch_engine.cuh`). The
present statements are not changed.

## 9. Card procedure (about 3 card minutes expected, hard limit 5)

The chain `Q1_card.sh BUILD_DIR MODEL_DIR IDS_JSON OUT_DIR` (delivered with the node result) writes one line for
each step to `OUT_DIR/status.txt`:

| Step | What | Pass rule |
|---|---|---|
| a_bits | `test_attn_proj_stack_card --no-bench --rows 2048,300,1`: the stacked launch and the present launches against the reference kernel, local and global part list, model sizes, synthetic data; the compare mode | 0 different values in 18 compares; the compare mode counts a changed value |
| b_time | `test_attn_proj_stack_card --rows 2048,256 --reps 30`, exclusive lock: present / stack / present with warm and with cold weights | kill test: at least 104 us saved for each layer application at 2,048 rows with cold weights (= 5 ms for each chunk) |
| c_insitu | `mx_q1_prefill`: a prompt of 67,584 tokens in chunks of 2,048 rows, node off / on / off in one process, `--attn-def 2` | last logits of the 3 runs byte-equal; hidden states, sublayer dump and chunk logits of a prefill of 6,144 tokens byte-equal; the counters show stacked launches and no shape or address fallback |
| c_gain | the chunk times of c_insitu at position 0 (and at 65,536, reported) | at least 5.0 ms saved for the chunk at position 0 |
| c_ref | `mx_ref --dump-logits` of 2,304 tokens with `MX_REF=1` and with the defaults, `--attn-def 2` | all arrays byte-equal; 96 stacked launches (0 with `MX_REF=1`) |
| c_check | `MX_Q1_CHECK=1 mx_ref --profile` at 2,048 rows | 912 compare runs, 0 different values |

If b_time fails, the node is killed (set the default of `MX_Q1` to 0 or do not merge) and the result goes into
the table of section 5. If a_bits, c_insitu, c_ref or c_check fails, the node must not be merged.

## 10. What remains

| Rank | Part | Now (after this node, [C]) | Floor [C] | Limit | Next step |
|---|---|---|---|---|---|
| 1 | Rate of the dense kernel inside a full wave | 15.0 ms for each chunk | 8.34 | copies to shared memory and the instruction count of a K step (node P1: 58 % of the peak) | a faster dense kernel for the stacked grid (the vendor kernels reach 56 to 77 % of the peak on single shapes [M]) |
| 2 | In-situ excess over the isolated times | 7.7 ms before this node [C from M] | 1.24 (weight bytes) | not measured ([H] cold weights) | the cold lines of the card step b; `test_attn_proj_stack_card --abl` gives the time of the stacked launch with no tensor-core instruction |
| 3 | Clip and relative logits (in the same profiler node) | 5.3 ms [M] | - | node P2 | relative logit inside the attention kernel (`idea-log-P2.md` section 19) |
