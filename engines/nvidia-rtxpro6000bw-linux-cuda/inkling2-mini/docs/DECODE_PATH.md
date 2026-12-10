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
