# Product path, stage 1: prefill GEMM kernels and the KV pool layout

Engine for one NVIDIA RTX PRO 6000 Blackwell 96 GB and Inkling 2 Mini at the official precision. This file is the design of the product (fast) path next to the reference path (`docs/ARCHITECTURE.md`). Labels: [M] measured (source given), [C] computed, [E] estimate, [H] hypothesis.

**State: sections 1 to 5 are the design of stage 1, written before a card was available; their speed statements are floors [C] or hypotheses [H] of that time. After that the kernels were compiled with the compiler of the card and measured on the card (2026-12-09 and 2026-12-10): the measured numbers, the limiting factors, each kept and killed idea and the rule of the engine are in `docs/idea-log-P1.md` (parts 1 to 3). The outputs of the fast kernels were compared with the reference path on the card (kernel benchmark and end-to-end dumps, see that file). Section 6 is the current list of switches and counters.**

## 1. Rules

1. The reference path is the definition of the output. Each fast kernel gives output that is bit-identical to the reference kernel that it replaces, for a fixed configuration (same chunk split, same row grouping) (`CONTRACT.md`, quality rule).
2. Each fast kernel has a switch and a counter (section 6). `MX_REF=1` gives the pure reference path.
3. No change of the reference operation order is proposed in this stage. The fast GEMM keeps the order of the reference GEMM (section 5.2).
4. An idea that changes the output is described only (section 7.2). It is not built.

## 2. Memory layout for 94.38 GiB

Allocatable memory of one process: 94.38 GiB, largest block 96,640 MiB [M, hardware README].

### 2.1 Parts

| Part | Bytes | Source |
|---|---|---|
| Main weights as stored, on the device (no vision tower, embedding table on the host) | 17,963,039,904 B = 16.73 GiB [C] | `MODEL_FACTS.md`: 19,525,870,752 - 636,512,256 - 926,318,592 |
| Draft model | 635,795,744 B = 0.59 GiB [M] | `MODEL_FACTS.md` |
| Stream slab, per stream slot | 169,869,312 B = 162 MiB [C] | 40 rings x 1,024 slots x 4,096 B = 167,772,160 B, plus the convolution state 48 x 39,936 B = 1,916,928 B, rounded up to 2 MiB |
| Scratch per row of a chunk or round | 355,928 B [C] | the buffer list of `RefEngine::Impl::alloc_buffers` without the attention key scratch and without the logits |
| Logits per decode row | 804,096 B [C] | 201,024 x 4 B (FP32) |
| Reserve (allocator loss, later buffers) | 256 MiB [E] | |
| Global KV pool | all that is left, in pages | section 2.2 |

Not a part: a weight scratch for dequantised experts. The fast expert kernel decodes the stored weights inside the kernel (section 5). The reference path keeps its scratch of 1.36 GB [C] only when it runs.

The scratch per row is the list of the reference path as it is. The product runner can use less (some buffers can share memory) [H]; each GiB of scratch that is saved adds 32,768 pool tokens [C].

### 2.2 Pool size formula

```
page_bytes   = page_tokens x token_bytes                      token_bytes = 32,768 B (8 global applications x 4,096 B)
scratch      = max(chunk_rows, round_rows) x 355,928 + round_rows x 804,096
fixed        = weights + draft + N x 169,869,312 + scratch + reserve
pages        = floor((free - fixed) / page_bytes)
pool tokens  = pages x page_tokens
```

Code: `mx::plan_pool` in `src/cache/kv_pool.hpp`. The values below come from this function; the host test `kv_pool` checks 6 of them. Conditions: free = 96,640 MiB [M], page of 256 tokens = 8 MiB, decode round of 256 rows.

| Streams N | Prefill chunk rows | Pool tokens at 32,768 B per token [C] | Pool tokens at 36,864 B per token [C, H] |
|---|---|---|---|
| 16 | 2,048 | 2,405,120 | 2,137,856 |
| 16 | 4,096 | 2,382,848 (9,308 pages) | 2,118,144 (8,274 pages) |
| 16 | 8,192 | 2,338,304 (9,134 pages) | 2,078,464 |
| 8 | 4,096 | 2,424,320 | 2,155,008 |
| 8 | 8,192 | 2,379,776 | 2,115,328 |

- Expected value of this design: **2.38M tokens at 16 streams** with a chunk of 4,096 rows [C]. The target of 2.1M is met in each row at 32,768 B per token.
- 36,864 B per token is the case in which the draft model keeps one global cache of its own [H, `NODE_TABLE.md` section 5]. It is not known yet (the draft model is the next stage). In this case a chunk of 8,192 rows at 16 streams gives 2.08M, below 2.1M; a chunk of 4,096 rows gives 2.12M.
- Each 1,024 rows of chunk size cost 0.34 GiB of scratch = 11,100 pool tokens [C]. This is a trade between prefill speed and pool size; the expert GEMM is bound by the tensor core from about 1,370 rows per chunk (section 5.4), so a chunk of 2,048 to 4,096 rows is the planned default [H].

### 2.3 Global KV in pages

- One page holds `page_tokens` positions of all 8 global applications. Inside a page, each application and side (K, V) is one contiguous block `[page_tokens][8 heads][128]` BF16: offset `((app x 2 + side) x page_tokens + token) x 2,048 B` (`mx::page_side_offset`). With 256 tokens per page, one side of one application is 512 KiB contiguous [C], so an attention kernel reads long runs.
- A stream has a page table (page number per 256 positions). Position `p` is in page `table[p / 256]` at token `p mod 256`.
- Pages have reference counts. `KvPool::fork` gives a new stream the full pages of a prefix of another stream (prefix cache hit) with no copy. A partial last page is not shared: the new stream gets its own page and the caller copies the positions. A stream that was cut (`truncate`) into a shared page gets a new page at the next `append` (copy on write).
- Admission: a stream is opened with a reservation in tokens. A request is admitted when `pages needed <= free pages - promised pages`. An admitted stream can always grow to its reservation; growth above it uses pages that are free and not promised, and fails with no change when there are none (counter `pool_full`).
- Positions of a running round are not in the pool. A round reads its own keys from the round buffer, as the reference path does for a chunk, and commits accepted positions after the round. So a rejected speculative row needs no rollback of the pool, the rings or the convolution state.
- Counters: pages total, free, promised, shared, peak; tokens; open streams; page allocations and frees; admitted and rejected requests; pool-full events; forks; shared page references; copy pages.

### 2.4 Per stream

- 40 local rings of 1,024 slots, slot = position mod 1,024 (`src/cache/kv_ring.hpp`): `mx::ring_offset(local_app, side)` in the slab.
- Convolution state of the 48 applications (K, V, attention output, expert output; the last 3 inputs each): `mx::conv_offset(visit)`.
- `mx::global_app_index(visit)` and `mx::local_app_index(visit)` map the 48 applications to the 8 page blocks and the 40 rings.

## 3. Batch model

- A **round** is M rows from N streams. A row is (stream, position, input token). All rows of a round go through each kernel together; the weights are read one time for all rows.
- **Prefill**: a chunk of T rows of one stream, T = 256..8,192. This stage wires the fast kernels for this case only (the reference engine has one stream).
- **Plain decode** (next stage): M = N rows, 8 to 16.
- **Speculative decode** (next stage): M = N x 8 rows (7 draft tokens and 1), 64 to 128 rows; up to 256 rows with wider drafts.
- Fixed configuration for the quality rule: chunk split of each prompt, row grouping of each round. The fast GEMM gives each output value the same bits for any grouping if hypothesis H1 is true (section 5.2), so the grouping can change the output only through kernels that are not GEMMs.

## 4. Kernel list of this stage

One kernel template, `mxf::k_fast_gemm<FMT, WR, WC, RT, CT, KC>` (`kernels/fast_kernels.cuh`), in three formats and two CTA shapes. Launch code: `src/engine/fast_path.cuh`.

| Name (switch) | Replaces (reference) | Weights | Shapes per call |
|---|---|---|---|
| `DENSE` | `k_gemm_mma` | BF16 `[N, K]` | M = T rows; N = 24..3,072 (201,024 for the unembedding); K = 64, 2,304, 3,072 or 4,608 |
| `EXPERT_NVFP4` | `k_dequant_nvfp4` + `k_gemm_group` | NVFP4 `[128, N, K / 2]` bytes + one E4M3 scale per 16 values | 8 T rows sorted by expert; gate and up: N = 2,304, K = 2,304; down: N = 2,304, K = 1,152 |
| `EXPERT_MXFP8` | `k_dequant_mxfp8` + `k_gemm_group` | MXFP8 `[128, N, K]` bytes + one scale per 32 values | as above (layers 20 to 23) |

CTA shapes (8 warps each, 256 threads):

| Shape | Warps | Tiles per warp | CTA tile | K step | Shared memory | Use |
|---|---|---|---|---|---|---|
| wide | 1 x 8 | 1 x 4 | 16 rows x 256 columns | 32 | 21,760 B [C] | 1..16 rows of one weight matrix |
| square | 2 x 4 | 2 x 2 | 64 rows x 64 columns | 64 | 18,432 B [C] | 17 rows and more |

Warps per SM: 8 per CTA (a multiple of 4, the least count that gave the tensor-core peak [M, hardware README]). 2 to 4 CTAs fit on one SM by shared memory and registers [H], which gives 16 to 32 warps per SM. Full overlap of tensor work with loads needs 32 warps per SM with the loads in other warps [M, hardware README]; in this kernel the same warps stage and compute, in two phases, and the overlap comes from CTAs of one SM that are in different phases [H until measured].

### 4.1 Operations, bytes and floors per call [C]

Floor = max(operations / 467.6 TFLOPS, read bytes / 1,536 GB/s) [peaks M, hardware README]. Read bytes: the stored weights that the call uses and the activation rows, one time each. "Limit" is the resource of the larger term [H until measured].

Expert GEMM, one layer application, all 128 experts used (T >= 256):

| Call | T | Rows | Operations | Weight bytes NVFP4 / MXFP8 | Floor NVFP4, ms | Floor MXFP8, ms | Limit NVFP4 / MXFP8 |
|---|---|---|---|---|---|---|---|
| gate and up (w13) | 256 | 2,048 | 21.7 GFLOP | 382.2 / 700.7 MB | 0.250 | 0.457 | memory / memory |
| gate and up (w13) | 2,048 | 16,384 | 173.9 GFLOP | same | 0.372 | 0.462 | tensor core / memory |
| gate and up (w13) | 8,192 | 65,536 | 695.8 GFLOP | same | 1.488 | 1.488 | tensor core / tensor core |
| down (w2) | 256 | 2,048 | 10.9 GFLOP | 191.1 / 350.4 MB | 0.128 | 0.231 | memory / memory |
| down (w2) | 2,048 | 16,384 | 87.0 GFLOP | same | 0.186 | 0.253 | tensor core / memory |
| down (w2) | 8,192 | 65,536 | 347.9 GFLOP | same | 0.744 | 0.744 | tensor core / tensor core |

The NVFP4 expert GEMM changes from memory-bound to compute-bound at about T = 1,370 rows per chunk [C].

Dense GEMM (two examples and the sum of one local application: 27,187,200 weights = 54.4 MB [C]):

| Call | T | Operations | Read bytes | Floor | Limit |
|---|---|---|---|---|---|
| `wq` 3,072 x 2,304 | 256 | 3.62 GFLOP | 15.3 MB | 10.0 us | memory |
| `wq` 3,072 x 2,304 | 2,048 | 29.0 GFLOP | 23.6 MB | 62.0 us | tensor core |
| `wq` 3,072 x 2,304 | 8,192 | 116.0 GFLOP | 51.9 MB | 248.0 us | tensor core |
| `router` 128 x 2,304 | 2,048 | 1.21 GFLOP | 10.0 MB | 6.5 us | memory |
| all dense GEMMs of one local application | 256 | 13.9 GFLOP | 54.4 MB | 35.4 us | memory |
| all dense GEMMs of one local application | 2,048 | 111.4 GFLOP | 54.4 MB | 238 us | tensor core |
| all dense GEMMs of one local application | 8,192 | 445.4 GFLOP | 54.4 MB | 953 us | tensor core |

Whole chunk, these two nodes only (48 applications; expert weights 29.4 GB, dense weights 2.78 GB per chunk) [C]:

| T | Experts: compute / bytes, ms | Dense: compute / bytes, ms | Sum of the larger terms | Reference path now |
|---|---|---|---|---|
| 256 | 3.4 / 19.2 | 1.5 / 1.8 | 21.0 ms | experts 267 ms, attention projections 31 ms, controllers 12 ms of 333 ms [M, `ARCHITECTURE.md` section 9] |
| 2,048 | 26.8 / 19.2 | 12.2 / 1.8 | 39.0 ms | not measured |
| 8,192 | 107.1 / 19.2 | 48.7 / 1.8 | 155.9 ms | not measured |

These are floors of two nodes, not a forecast of the engine. At T = 256 the expert node is bound by the weight bytes; a small chunk cannot reach the compute floor of the prefill.

## 5. The fast GEMM kernel

### 5.1 Structure

Per K step of KC values, all 256 threads of the CTA stage two tiles in shared memory as BF16 pairs in 32-bit words:

- activations `[MR, KC]`: rows through the row index (gather), 16 values per task with two 16-byte loads; rows above the row count of the tile are zero;
- weights `[NC, KC]`: 16 values per task. BF16: two 16-byte loads. NVFP4: one 8-byte load (16 values) and one scale byte, decoded with `mx::nvfp4_inner`. MXFP8: one 16-byte load and one scale byte, decoded with `mx::mxfp8_value`.

Then each warp runs KC / 16 instruction groups on its RT x CT tiles of 16 x 8 outputs. A staged row has KC / 2 + 4 words, so the 32 lanes of a warp read 32 different banks [C].

The grouped form reads the stored weights of the expert of each row tile directly. There is no weight scratch, no slot list and no dequantisation launch. Row tiles: the rows of one expert are cut into square tiles of up to 64 rows while more than 16 rows are left; a rest of 1 to 16 rows is one wide tile (`mx::make_fast_tiles`). One GEMM call is one or two launches.

### 5.2 Argument for bit identity

1. Reference order of one output value (`gemm_tile` in `ref_kernels.cuh`): FP32 accumulator = 0; one `m16n8k16` instruction per group of 16 values of k, groups in ascending k; then `acc * scale` when a scale is used; then one rounding to BF16, or the FP32 value.
2. The fast kernel gives each output value the same instruction through the same function (`mxk::mma_bf16`: one definition for both paths), the same groups in the same order, the same place of each k in the operands (pairs `k0 + 2 tid` and `k0 + 2 tid + 8`), the same scale statement and the same rounding function. The translation unit has `-fmad=false`.
3. The operands have the same bits. Activations and BF16 weights are copied. NVFP4 and MXFP8 weights are decoded with the same functions as the reference dequantisation kernels.
4. Different: the place of the output value in the 16 x 8 tile, the other rows and columns of the tile, and the source of the operands (shared memory). Hypothesis H1 of `ARCHITECTURE.md` says that the result does not depend on these; it was measured for the reference kernel (0 bit changes with the row or column position, 7,400 values [M]). `tools/mx_bench_kernels` checks it for the fast kernel on the card.
5. The reference MXFP8 kernel counts values that are not exact in BF16 (expected 0). The fast kernel does not count; it uses the same rounded value. With the fast path on, `mxfp8_inexact` of the engine stays 0.

### 5.3 Conditions and fallback

The fast kernel runs when: K is a multiple of 64; the activation rows, the weight rows and the weight base are at 16-byte addresses (`mx::fast_align_ok`); no scale in a dense call. All calls of the engine meet these conditions [C from the tensor shapes]. In any other case the reference kernel runs and the fallback counter of the reason (`switch`, `shape`, `align`) goes up.

### 5.4 Where the time goes [H until measured]

- T <= about 1,370: weight bytes. The staging must move 382 MB (NVFP4 w13) per call at the read peak, and decode 2.7e12 values/s; the measured peak of a 4-bit unpack is 12.6e12 values/s [M, hardware README], but this kernel does more work per value (one float product and one rounding).
- T large: tensor core. A wide tile of 16 rows decodes 128 values per instruction, which is above the unpack peak at the tensor-core peak rate [C]; so experts with few rows are bound by the decode, not by the tensor core. Square tiles decode 32 values per instruction.
- Each row tile of one expert decodes the weights again. They come from the L2 cache when the tiles of one expert run close in time (one expert w13 is 3.0 MB; L2 is 128 MiB [M]) [H].

First tuning steps after the first measurement, in this order [H]: a faster exact decode (table or bit operations in place of the float product), two staging buffers so that loads run during the instructions, a taller tile for experts with many rows.

## 6. Switches and counters

| Variable | Meaning |
|---|---|
| `MX_REF=1` | all fast kernels off: the pure reference path |
| `MX_FAST_DENSE=0` | dense GEMM on the reference kernel |
| `MX_Q1=0` | attention projections of a prefill chunk as separate launches (node Q1 off). `MX_FAST_DENSE=0` does NOT turn node Q1 off. `MX_Q1_MIN_ROWS` (default 256): smaller chunks take the separate launches |
| `MX_E2=0` | NVFP4 expert kernel of a prefill chunk with the table decode of the operand registers (node E2 off) |
| `MX_N8=0` | local-layer attention of a prefill chunk under attention version 2 on `k_fast_attn3r` (node N8 off). `MX_N8_SHAPE=0..3` forces one CTA shape (same output) |
| `MX_FAST_EXPERT_NVFP4=0` | NVFP4 expert GEMM on the reference kernels |
| `MX_FAST_EXPERT_MXFP8=0` | MXFP8 expert GEMM on the reference kernels |
| `MX_FAST_STATS=1` | one JSON line with the counters on stderr when the engine is destroyed |
| `MX_FAST_NV16=0` | no 16-row NVFP4 kernel (`kernels/fast_gemm_rows16.cuh`, node N3): NVFP4 expert calls with few rows for each expert then use the shared-memory kernel of version 2. Default 1 |
| `MX_FAST_NV16_TILES=P` | limit of the 16-row NVFP4 kernel in percent (100..100000, default 250): the kernel does an expert call when the count of 16-row tiles (sum of ceil(rows / 16) over the experts with rows) is at most P / 100 times the count of experts with rows. A larger value gives the kernel to calls with more rows for each expert. The value is in the JSON line (`MX_FAST_NV16_TILES`) |
| `MX_FAST_NVR=0` or `variant:mean,...` | NVFP4 expert calls that the 16-row kernel does not run: the kernel with row tiles of 16 RT rows (`kernels/fast_gemm_rowsn.cuh`, `k_nvr`, node N5). The value is a map of up to 4 entries with ascending `mean`: the first entry whose `mean` is at least the mean rows of the experts with rows gives the variant (index of `mx::kNvr`); a call above each `mean`, or with K not a multiple of the K step of the variant, uses the shared-memory kernel of version 2. `0`: off. Default `kNvrMapDefault` in `src/engine/fast_plan.hpp` (`37:40,36:1000000`: r2w8c2ps up to a mean of 40 rows, r4w8c2k64ps above). A bad text or a variant that does not exist is an error. The value is in the JSON line (`MX_FAST_NVR`) |
| `MX_FAST_CW=-1` or `V` | dense calls of the big tile on the kernel with copy warps (`kernels/fast_gemm_cw.cuh`, variant V of `mx::kDenseCw`, node N5). Default -1 = off (measured: no gain, `docs/idea-log-P1.md`, idea 37). The value is in the JSON line (`MX_FAST_CW`) |
| `MX_FAST_IMPL=1` or `2` | version of the fast GEMM kernels: 1 = `kernels/fast_kernels.cuh`, 2 = `kernels/fast_gemm_v2.cuh` (default 2, `kFastImplDefault`). Another value is an error. Version 1 has no NVFP4 kernel for the weight definitions `hf` and `bf16`: these calls then go to the reference kernels (counter `fallback_wdef`) |

Default: all fast kernels on. A value other than 0 or 1 is an error. `--scalar-gemm` of `mx_ref` always uses the scalar check kernel.

Counters (`mx::FastCounters`): per kernel the GEMM calls on the fast path, the launches per shape (wide, square), and the reference launches per reason. The profiler of the engine counts each fast launch in the node of the call.

Counters of version 2 in the same JSON line (nodes P1 and N3): per kernel `launches_wide2`, `launches_mid2`, `launches_big2` (version 2 launches by the rows of the CTA tile: up to 16, up to 64, more), `v2_to_v1` (calls that version 2 could not do and gave to version 1; 0 in all runs), `fallback_wdef` (NVFP4 calls with the outer scale inside the weight that went to the reference kernels because the version or variant has no per-expert value table); at the top level `nv_scaled_tables` (sets of per-expert NVFP4 value tables that the path made: one set of 128 tables, 1 MiB, for each NVFP4 expert matrix set when the weight definition is `hf` or `bf16`; made at the first call for the weights, or at load time with `FastPath::scaled_tables`), `nv16_calls` (NVFP4 expert calls that the 16-row kernel did; they are also in `launches_wide2`), `nv_pair_table_bytes` (device bytes of per-expert pair tables; 0 in the engine: only benchmark variants make them) and the values of `MX_FAST_NV16` and `MX_FAST_NV16_TILES`.

Counters of node N5 in the same JSON line: `nvr_calls` (NVFP4 expert calls that `k_nvr` did; they are also in `launches_wide2`, `launches_mid2` or `launches_big2` by the rows of the CTA tile: 16, up to 64, more) and `cw_calls` (dense calls that the copy-warp kernel did; also in `launches_big2`). `tools/card_stage2.sh` fails when a fast kernel that should run has 0 launches, when a fallback counter is above 0 or when `v2_to_v1` is above 0, and it compares the dumps by bytes.

NVFP4 weight definition (node N3): `FastPath::expert` has the last argument `scale_in_weight`. `false`: definition `exact` (weight = bf16(inner value), FP32 outer scale on the sum). `true`: weight = bf16(inner value x scale of the expert), no output scale: the bits of `hf` (default of `mx_ref`) and of `bf16`. There is no environment switch for this: the caller gives the definition of `--expert-weights`.

Hooks in `src/engine/ref_engine.cu` (the reference statements are not changed; with `MX_REF=1` the same statements run): one include; one member; one call of `fast.init` in `alloc_buffers`; a test at the top of `gemm`; an `if` around the three reference statements of each expert GEMM in `moe`; the new function `fast_expert`.

## 7. Later stages

### 7.1 Reuse in decode rounds (M = 16..256 rows)

- Dense: M <= 16 uses the wide shape (one row tile, 256 columns per CTA); M = 17..256 uses the square shape. The dense weights (2.79 GB per round [C, `NODE_TABLE.md`]) are the limit at each of these row counts, so the staging rate decides [H].
- Experts: a round of M rows has 8 M sorted rows. At M = 16 the rows per expert are about 2 (128 rows over 50 to 58 experts [M, `NODE_TABLE.md` section 9]): wide tiles only. At M = 128..256 most experts have 8 to 16 rows: wide tiles, some square tiles. The same plan function and the same kernels apply; the row tiles need no change.
- The draft model (3 layers, BF16 dense) uses the `DENSE` kernel.
- New in the next stage: the runner for N streams, the attention kernel on pages and rings, the router and the sort of the rows on the device (the reference path copies the routed ids to the host in each layer application), one launch graph per round.

### 7.2 Native FP4 and FP8 activations (described only, default off, changes the output)

A later switch `MX_NATIVE_ACT=1` can run the expert GEMMs with the native block-scaled instructions (`m16n8k64` for NVFP4 at 1,870 TFLOPS, `m16n8k32` for MXFP8 at 935 TFLOPS [M, hardware README]). These need the activations in the narrow format too (one scale per 16 or 32 values per token, as `hf_quant_config.json` defines). The prefill expert floor falls from 13.1 to 3.5 us per token [C, `NODE_TABLE.md`]. The logits change: the native path of the generic engine has a top-1 agreement of 0.9766 against 0.984..0.985 between two BF16 evaluations [M, `ARCHITECTURE.md` section 9]. It is owner decision 4 of the contract and is not built in this stage.

### 7.3 Not in this stage

- The attention kernel, the short convolutions, norms, mixes, SwiGLU and combine: these stay on the reference kernels.
- The decode round for 8 to 16 streams and the draft model.
- The KV pool on the device: `KvPool` is host bookkeeping; the engine still uses the caches of the reference path.
- A product runner: the scratch of the reference attention kernel grows with chunk rows x context, so end-to-end checks of this stage use chunks up to 2,048 rows at a context of 4,096.
- Launch graphs, fewer launches, device-side routing.

## 8. Checks

| Check | Where | State |
|---|---|---|
| `kv_pool`: sizes, offsets, pool size (the table of section 2.2), allocation, reference counts, admission, pool-full, release, fork, copy on write, random operations | ctest, host | passed on the host |
| `fast_plan`: switches, shapes, conditions, row tiles, counters, floor arithmetic | ctest, host | passed on the host |
| `fast_kernels_emu`: the source of the fast kernel and of the reference GEMM kernels runs on the host in a CUDA emulation (`tests/cpp/cuda_emu.hpp`); fast = reference = a plain host sum, for dense, NVFP4 and MXFP8, both shapes, partial tiles | ctest, host | passed on the host. It tests index maps, staging, decode, tiles and the order of the groups. It does not test the bits of the real instruction, shared memory or the device compiler |
| Syntax of the device code with the clang CUDA front end and a stub of the CUDA header | host, not in the tree | passed; it is not a build |
| `tools/mx_bench_kernels`: each fast kernel against its reference kernel on synthetic inputs of the production shapes: bit equality, time, operations, bytes, percent of floor (JSON lines) | card | not run |
| `tools/card_stage2.sh`: build, ctest, kernel benchmark, GEMM self test, end-to-end prefill against the reference dump (`compare_logits.py` must report bit-equal top-64 logits), profile; a time limit on each step, logs in files | card | not run |
