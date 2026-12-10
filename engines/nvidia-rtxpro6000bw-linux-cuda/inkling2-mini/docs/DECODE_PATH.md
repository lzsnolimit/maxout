# Decode path: stream slots, KV pool on the device, plain decode rounds (node N1)

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. Each time says isolated or in situ, clean or disturbed.
Sources: `src/engine/batch_engine.hpp`, `src/engine/batch_engine.cuh`, `src/engine/stream_layout.hpp`, `src/engine/stream_vmm.hpp`, `kernels/decode_round.cuh`, `src/sched/real_engine.*`, `tools/mx_decode.cpp`, `tools/card_decode.sh`.

## 1. Design

### 1.1 One forward code

The multi-stream engine (`mx::BatchEngine`) uses the forward code of the reference engine (`RefEngine::Impl::forward` in `src/engine/ref_engine.cu`). The file `src/engine/batch_engine.cuh` is included at the end of `ref_engine.cu`. The forward code has small hooks (lines with the mark `N1 hook`). All hook values are zero in the single-stream engine, so `mx_ref`, `mx_spec` and `draft_ref.cu` run the statements that they ran before.

- A **prefill chunk** of one stream is the forward call of the reference engine with the state pointers of one slot (caches, convolution state, position). All fast kernels of the prefill path work with no change.
- A **decode round** is one forward call of R rows. Row r belongs to stream slot `s(r)` and has the position of that stream. Each kernel that works on rows only (norms, mixes, controllers, GEMMs, clips, router, SwiGLU, combine, soft cap) runs as for a chunk of R rows. Three places need the state of the stream of the row; there a round kernel of `kernels/decode_round.cuh` runs:

| Place | Reference kernels (chunk of 1 row) | Round kernel |
|---|---|---|
| Short convolutions (4 per layer application) | `k_sconv` + `k_state_update` | `k_dec_sconv` (1 launch) |
| Attention | `k_attn` | `k_dec_attn` (structure of the reference kernel) or `k_dec_attn_grp` (section 4, idea G1) |
| Cache write | `k_kv_write` | `k_dec_kv_write` |

  The positions of the rows are a device array. The scale tau of the global layers is computed per row from the position of the row.
- The greedy token of each row is computed on the device (`k_dec_argmax`: the largest soft-capped logit, the lowest index on a tie). The logits come to the host only when the caller asks for them.

### 1.2 State of the streams

All state has a fixed stride per slot, so a kernel finds the state of the stream of a row with one byte offset per row (`row_off[r]`), with no table lookup per key.

- **Slab region**: one allocation, slot s at `s x 169,869,312 B`. It holds the 40 local rings (1,024 slots each) and the convolution state of the 48 applications, in the layout of `src/cache/kv_pool.hpp` (`ring_offset`, `conv_offset`).
- **Global region**: slot s at `s x 16 x stream_ctx x 2,048 B`. For each global application (8) and side (K, V) it has one contiguous array `[stream_ctx][8][128]` BF16; position p is at slot p.
- The global region is **virtual address space** (`cuMemAddressReserve`). The page pool `mx::KvPool` of `src/cache/kv_pool.hpp` does the bookkeeping (admission, reservations, page tables, counters). A pool page holds 1,024 positions of the 8 applications and 2 sides: 16 physical blocks of 2 MiB (`cuMemCreate`). When the pool gives a page to a stream, the engine maps its 16 blocks at the place of these positions in the 16 arrays of the slot (`cuMemMap`, `cuMemSetAccess`); `release` unmaps them. So physical memory moves between streams in pages, and each attention kernel still reads a contiguous cache: the fast prefill attention kernel and the round kernels need no page table.
- The driver functions are found at run time in `libcuda.so.1` (`src/engine/stream_vmm.hpp`); a program that links the engine has no new link dependency. When the driver does not permit the mapping, the engine uses one fixed allocation per slot (`--kv-backend fixed`: pool = streams x stream_ctx).
- Page size: 1,024 positions (32 MiB), not the 256 positions of `PRODUCT_PATH.md` section 2.3: a mapped block must be a multiple of 2 MiB. The loss is at most one page per stream.

### 1.3 Interfaces

- `BatchEngine::open(slot, reserve_tokens)`, `release(slot)`, `prefill_chunk(slot, ids, n, want_logits)`, `decode_round(rows, R, greedy_out, host_logits)`.
- `mx::RealEngine` (`src/sched/real_engine.hpp`) gives the interfaces `mx::Engine` and `mx::KvPool` of `src/sched/engine.hpp` on a `BatchEngine`. `mx_server --real-engine --model DIR` uses it (in a build with `cmake/n1.cmake` and CUDA); `--fake-engine` is as before.
- **Speculative rounds (next stage), what is ready and what is not.** The row count of a round is general (`max_round_rows`). The cache write of a round is its own kernel with a flag per row (`k_dec_kv_write`, argument `write`), so a later stage can keep the K and V of a round in a round buffer and commit only the kept rows after its accept rule (`CommitPlan` of `src/spec/rollback.hpp`). Not built: rows of one stream at 8 positions in one round (a row must then read the keys and the convolution inputs of the earlier rows of its stream from the round buffer), and the round buffer for all 48 applications (now the K and V of a round live in `b_kc`, `b_vc` for one application). `decode_round` refuses two rows of one slot.

### 1.4 Limits of this stage

- `src/sched/engine.hpp` and `src/cache/kv_pool.hpp` both define a class `mx::KvPool`. A translation unit can include only one of them; `batch_engine.hpp` therefore hides the page pool.
- Prefix sharing (`KvPool::fork`) is not wired: it needs one physical block at two addresses, which was not tested.
- The penalties of the sampling parameters are not applied by `RealEngine` (the scheduler interface gives no token counts).
- The reference expert path keeps a scratch of 128 dequantised experts (1.36 GB) when the expert weight definition is `hf` or `bf16`. With `exact` and the fast expert kernels the engine allocates one slot only.

## 2. Correctness gate

See section 5 (results) and `tools/card_decode.sh` (commands).

Rule: for each sequence, the greedy tokens and the full logit row of each generated token (64-bit hash of the 200,058 FP32 values, and the bits of the largest logit) of the multi-stream engine are equal to those of the single-stream reference path (`RefEngine` with `MX_REF=1`, the same prefill chunks). The token of the first step comes from the prefill; all later tokens come from decode rounds.

## 6. Speculative rounds with the bundled draft model (node D2)

Sources: `src/engine/batch_engine.hpp` and `.cuh` (`verify_round`, `commit_round`, `attach_draft`, `draft_step`), `kernels/decode_round.cuh` (kernels `k_spec_*`), `src/spec/draft_batch.cuh`, `kernels/draft_batch.cuh`, `tools/mx_decode.cpp` (`--spec`), hooks marked `D2 hook` in `src/engine/ref_engine.cu`. Numbers and the idea log: the result file of node D2 (`res-d2.md` of the task) until they are copied here.

### 6.1 One round

1. **Draft step** (`draft_step`): one batched forward of the draft model for all decoding streams, S x 8 block rows, then 7 steps of the recurrent head for S rows; the draft tokens are picked on the device. It writes no state.
2. **Verify round** (`verify_round`): one forward of the target with S x 8 rows. The rows of one stream are a run of 8 successive positions (anchor, then the 7 drafts). Rows of different streams are independent. The forward code is that of a plain round with `n1.spec`:
   - short convolutions: the input of an earlier position comes from the earlier row of the run, or from the state of the stream (`k_spec_sconv`, `k_spec_kv`, `k_spec_combine_sconv`);
   - attention: the keys of the positions of the run come from the round buffer, the older keys from the cache of the stream (`k_spec_attn_blk`: one CTA per row and key group; `k_spec_attn_run`: one CTA of 8 x 128 threads per run and key group, which loads each key and value block one time for the 8 rows);
   - no kernel writes to the state of a stream. The convolution inputs and the finished K and V of all rows of the 48 layer applications go to round save buffers (107 MB at 128 rows).
3. **Accept rule** on the host: `mx::spec::accept_greedy` on the greedy tokens that the device gives.
4. **Commit** (`commit_round`): 2 launches write the kept rows only: `k_spec_kv_commit` (rings and global region; the pool gives pages for the kept positions only) and `k_spec_conv_commit` (new convolution state from the old state and the kept input rows). No reset and no replay. Then the context of the draft model for the kept rows (their 4 taps are in `taps_device()`).

### 6.2 Correctness rule and reference definition

Reference: plain greedy decoding of the multi-stream core (`mx_decode --batch`, fast kernels, the same expert weight definition), which section 2 gates against the single-stream reference path. Rule: each emitted token and the 64-bit hash of its full logit row are equal to the reference (`mx_decode --batch --spec` writes the same trace files; the comparison is `cmp`). The logit row of an emitted token is the verify row that gave it.

Row counts: a verify round has up to 128 rows; the dense GEMM kernels use another tile from 17 rows. The gate compares rows of rounds of 8 to 128 rows with plain rounds of 1 to 16 rows, so it also checks that the tile does not change the bits.

Gate results [M, card, 2026-12-10, fast kernels, `hf`, chunk 256, end token rule on]:

- 12 sequences decoded together: 6 short (630 to 645 tokens), 2 that pass position 1,024 inside the rounds (1,015 and 1,021 tokens), 2 longer than the window (1,500 and 2,300), 2 above 16,384 (16,500 and 17,001); 300 to 320 new tokens each, different start rounds; 3,663 tokens. Speculative decoding at N = 16, 8, 4 and 1 slots: 12 of 12 trace files equal each time. Rounds of up to 80, 64, 32 and 8 rows; joins after the first round 9 to 11; slot reuses 2 to 11; the device greedy token is the host argmax in all rows.
- Launch graphs (each second round with the logit hash, the other rounds from recorded graphs): 16 short streams that start together: 16 of 16; 4 streams of 16,500, 17,001, 1,500 and 1,015 tokens: 4 of 4.
- End token: with token 68014 as the end token (`--eos-id`; the texts do not hold the real end token) 10 of the 12 sequences end at the end token: 12 of 12 trace files equal at N = 16 and N = 4.
- Each attention form (rows per CTA 0, 4, 8) and each switch passed the gate alone or in a set; the form with 2 rows per CTA passed the host emulation only.
- Not run on the card: verify rounds with MX_REF=1.

### 6.3 Switches (the default values are the gated configuration)

| Variable | Default | Meaning |
|---|---|---|
| `MX_SPEC_GRAPH` | 1 | launch graphs for verify rounds in which each run has 8 rows (tool `mx_decode_pt`, engine library `mx_n1_engine`); 0: direct launches |
| `MX_SPEC_PAR` | 1 | launches with no data dependency get no edge in the launch graph (idea L2); 0: a chain |
| `MX_SPEC_FUSE` | 1 | fused K/V and combine + convolution launches (idea F4) |
| `MX_SPEC_MGEMM` | 1 | fused controller launches above 16 rows (idea F3a); 2: the projections too (slower, idea F3); 0: off |
| `MX_SPEC_ATTN` | rule | rows of a run per CTA of the attention kernel, for the local layers and for the global layers below 2,048 positions: 0 (`k_spec_attn_blk`), 2, 4 or 8 (`k_spec_attn_run`, ideas F5b and F5c) |
| `MX_SPEC_ATTN_LONG` | rule | the same for the global layers from 2,048 positions |
| `MX_DRAFT_ATTN` | 2 | draft attention: 0 one CTA per block row and key group, 1 one per stream and key group (idea F6), 2: 1 for the local layers and below 2,048 positions |

Rule of the attention kernel (rows of a run per CTA), from the measured cells: local layers and global layers below 2,048 positions: 8 rows (16 streams x 0.65K: 8 rows 46.47 ms, 4 rows 47.18 ms, 1 row about 1.0 ms above 8 rows). Global layers from 2,048 positions: 4 rows for rounds of 6 runs or more, else the one-row form (8 streams x 19K: 1 row 65.90 ms, 4 rows 64.64 ms, 8 rows 74.47 ms; 4 streams x 19K: 8 rows 21.7 ms above 1 row). Fewer rows per CTA load the cache of a stream more times; a CTA of 8 rows has 32 warps on one SM, and with few runs most SMs have no work. The form with 2 rows per CTA did not run on the card; no rule uses it. A recorded graph is dropped when the rule changes its kernel (a stream passes 2,048 positions).

All forms give the same bits (gate of section 6.2 for each form).

### 6.4 Ideas and their measured effect (16 streams x 0.65K unless a line says another cell)

All numbers [M, in situ, clean: exclusive card lock, no other process on the card], fast kernels, expert weights `hf`, chunk 256. Each A/B has its baseline in the same batch; the noise of the round time in a batch is 0.01 to 0.06 ms; between batches the level moved by up to 2 ms.

| Idea | Effect on the round | State |
|---|---|---|
| Batched draft step (in place of one reference draft step per stream) | draft 159.5 ms -> 3.8 ms | kept |
| Launch graphs for the verify round | -2.3 ms | kept |
| F3: projections and controllers above 16 rows in fused multi-job launches | +0.41 ms (projections 9.5 -> 10.8 ms: the multi-job GEMM is slower than 8 launches of the fast dense kernel) | killed; the controller part is F3a |
| F3a: fused controller launches above 16 rows | -1.43 ms | kept |
| F4: fused K/V and combine + convolution launches | -0.26 ms | kept |
| F5: attention, one CTA of 128 threads per run and key group | +0.67 ms | killed (128 CTAs do the work of 1,024) |
| F5b: attention, one CTA of 8 x 128 threads per run and key group, keys and values staged one time | -1.03 ms; at 4 streams x 19K +21.7 ms | kept for short contexts and local layers |
| F5c: the same with parts of 4 rows per CTA | +0.71 ms against F5b at 16 x 0.65K | not used at short context; rule for long context in section 6.3 |
| F6: draft attention, one CTA per stream and key group | -0.15 ms; at 4 streams x 19K +1.07 ms | kept for short contexts and local layers |
| L2: independent launches without edges in the launch graph | -3.31 ms (-3.19 ms on top of F3a and F5b); one more group (two mixes): about -0.7 ms (2 batches) | kept |

Limiting factors that these numbers show:

- A recording from one stream is a chain: each small kernel costs about 19 us of device time in sequence. L2 removes the edges between launches that have no data dependency (`cudaStreamUpdateCaptureDependencies`); the 6 or 8 projection GEMMs of a layer application then run at the same time. The plain rounds can use the same marks (`n1_par`); this stage turns them on for verify rounds only.
- The attention of a verify round in the one-row form loads the cache of a stream once per row: 352 MB per layer application at 16 streams x 0.65K (229 us at 1,536 GB/s [C]; measured 200 us per launch), 5 GB per global layer application at 8 streams x 19K. A CTA for 8 rows loads it one time, but its 32 warps are on one SM; with few runs most SMs have no work.
- The experts are the largest node of a verify round at short context: 22.7 ms of 43 ms. 128 rows route to 95.5 distinct experts per layer application (a plain round of 16 rows: 55); their weight bytes are about 16.7 ms per round at 1,536 GB/s [C].

### 6.5 Limits

- Greedy decoding only. The sampling accept rule of `src/spec/accept.hpp` is not wired to the multi-stream core.
- A stream needs 8 free positions below `stream_ctx` for a draft step.
- The draft model reads its context from fixed regions per slot (4,096 B per position of `stream_ctx` for its global layer), not from the page pool.
