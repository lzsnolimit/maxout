# Fast-path switches and launch counters

All fast paths of the first two tables give the same output bits as the path that they replace. The paths
that change output bits against the reference kernels have their own tables ("Paths that change output bits against the
reference kernels"); two of them (`INK4060_ATTN_TC_DECODE`, `INK4060_ROWCLASS16`) are on by default since 2026-12-09, the others are off by default. Each path has
an environment switch (read one time, at the first use) and a launch counter. The master switch `INK4060_REFERENCE_KERNELS=1` (a value that is not
0) forces the reference path of every kernel fast path and wins over each switch and each run-time override.

Two draft rules change no kernel and no output token, only the number of verify rows of a step or round:
`INK4060_SPEC_SMALL` (rounds of 2 and 3 streams with up to 16 rows) and `INK4060_DRAFT_CONF_RULE` (verify rows from
the confidence of the drafter). Since 2026-12-10 both are **on by default** (`INK4060_SPEC_SMALL=16` and
`INK4060_DRAFT_CONF_RULE=3` in force when the variables are not set), but only while one row class for decode
launches of 1..16 rows is in force (section "Row class guard of the draft rules") and the master switch is off.
`INK4060_SPEC_SMALL=0` and `INK4060_DRAFT_CONF_RULE=0` give the rules of before. The server prints the values in
force in one line at start (`[SCHED] draft rules in force: ...`), and `/metrics` has them
(`ink4060_spec_small_mode`, `ink4060_draft_conf_rule`).

The counters are printed by the CLI in the `[LAUNCH-COUNT]` line (`name=value`) and by the server in `/metrics`
(`ink4060_<name>_launches_total`; `_rounds_total` for `dspark_ingest_batch`, `_pairs_total` for `moe_pf_batch`, `pf_pair2` and `pf_self`, `_chunks_total` for `pf_embed_pre`). The list is in
`src/engine/launch_counters.hpp`. A CUDA graph capture counts one time; a graph replay does not count. A counter
that stays 0 while its path is selected shows a fallback (shape, alignment or device not supported).

Counters that only a fused multi-stream round raises: `decfix_kv_multi`, `d10_fuse` (rounds of 16 rows or fewer) and
`speck_fuse` (rounds of 17..32 rows). The perf gate (`scripts/perf_gate_baseline.json`) uses `decfix_kv_multi` and the
group `d10_fuse` + `speck_fuse` as the proof that the fused path ran; `decfix_local_attn` is also raised by
single-stream verify launches. The CLI line ends with `spec_deep_rounds`, `spec_split`, `ntile_mask` and
`ntile_selfcheck`; `/metrics` has `ink4060_spec_deep_rounds_total`, `ink4060_spec_split_launches_total`, the
per-position histogram `ink4060_dspark_pos<k>_proposed_total` / `_tested_total` / `_accepted_total` and
`ink4060_dspark_rounds_drafts<d>_total`.

## Kernel paths

| Path | Phase | Switch (default) | Off value gives | Counter | Off under master switch |
|---|---|---|---|---|---|
| Fast global k3v3 decode / verify attention | decode | `INK4060_ATTN_FAST` (on) | `0`: reference kernels | `attn_global_fast` | yes |
| Decode-round fast paths: bit 0 local attention, bit 1 KV write multi, bit 2 MoE scale table | decode | `INK4060_DECFIX=<mask>` (7) | `0`: reference launches | `decfix_local_attn`, `decfix_kv_multi`, `decfix_moe_tab` | yes |
| Local verify attention layout (wide V2) | decode | `INK4060_LOCAL_SPLIT` (3) | `2`: previous wide kernel; `1` / `0`: split / unsplit | `decfix_local_wide2` | yes (through `INK4060_DECFIX`) |
| Narrow kernel of the local verify attention (same output bits): bit 0 gives a block 1 or 2 rows when each block of the launch still gets an SM (each launch whose blocks with rows are at most the SM count of the device: all launches of 1 stream, 2 streams with up to 4 rows each, 3 or 4 streams with few rows), bit 1 the full-tile paths (chain without the rescale when no running maximum moved, softmax prefix maximum by shuffles, dot without validity tests). Used with `INK4060_LOCAL_SPLIT=3` and 4 rows for each block (no `INK4060_LOCAL_RPB`, or `INK4060_LOCAL_RPB=4`) | decode | `INK4060_LOCAL_NARROW=<mask>` (3) | `0`: wide kernel V2 for each launch | `decfix_local_narrow` (launches of the narrow kernel; `decfix_local_wide2` then counts only the launches that still use the wide kernel V2), `decfix_local_rowfit` (of these, launches with 1 or 2 rows for each block) | yes (through `INK4060_DECFIX`) |
| Local attention of a single-stream verify launch (step meta or verify block, 1..8 rows) through the launcher of the fused round (`launch_attn_k8v4_local_multi` with one stream; the fast kernel of `INK4060_DECFIX` bit 0) | decode: single-stream verify blocks; the decode step when `INK4060_ROWCLASS16=1` | `INK4060_SOLO_LOCAL_FAST` (on) | `0`: `launch_attn_k8v4_prefill` (FP32 reference kernel). With `INK4060_SOLO_FUSED` on (the default) a verify block of 2..8 rows runs the body of the fused round, which does not read this switch: the off value then acts on the decode step only, and for verify blocks it needs `INK4060_SOLO_FUSED=0` too | `solo_local_fast` (launches sent to the launcher; the kernel in it follows `INK4060_DECFIX` bit 0, and these launches also count in `decfix_local_attn` and in `decfix_local_narrow` (`decfix_local_wide2` with `INK4060_LOCAL_NARROW=0`), which so no longer show the fused round alone) | yes |
| Single-stream verify blocks of 2..8 rows on the body of the fused round with one stream (`enqueue_48_visits_multi`): the merged small-kernel launches of that body (node-d10 chains, ShortConv with the rewind save in the launch, no device copy nodes). About 1,100 launches for each step, not about 1,670. Same output bits. With it on, `solo_local_fast` counts only the decode step: the body of the fused round calls the local attention launcher directly | decode: single-stream verify blocks | `INK4060_SOLO_FUSED` (on) | `0`: the single-stream body (`enqueue_48_visits`) | `solo_fused` (one for each routed block; a graph capture counts once) | yes |
| The unembed (Q6 linear with N > 16384) of a 1-row decode launch on the m16 shared-memory kernel (`gemm_q6_g32_m16_smem_kernel<1>`, the tile of the dense linears) in place of the 64x64-tile kernel; same bits; 1 row only (slower at 16 rows) | decode: the plain decode step with `INK4060_ROWCLASS16` on | `INK4060_ROW1=<mask>` (2; bit 1 = this route; bit 0 is not used), bit 1 | `0`: `gemm_q6_g32_prefill_kernel` (64x64 tiles) | `row1` | yes |
| MoE m16 scale table selection | decode | `INK4060_MOE_M16_TAB=<mask>` (9) | `0`: no table | `decfix_moe_tab` | yes |
| moe2 MoE kernels for items of <= 16 rows (a warp owns two column tiles, wide weight loads, per-item scale table, two fragment pairs for each table lookup): bit 0 NVFP4 W2, bit 1 NF3 W13, bit 2 NF3 W2, bit 3 NVFP4 W13 (not faster, off) | decode (multi-row verify) | `INK4060_MOE2=<mask>` (7) | `0`: m16 kernels (then `INK4060_MOE_M16_TAB` applies) | `moe2` | yes |
| kmoe FP32 MoE kernels of launches with 1..15 rows (weight and scale decode through shared-memory tables, row count of an item in registers, SwiGLU of row r in lane r; same FP32 operation order as the kernels that they replace): bit 0 NVFP4 W13, bit 1 NVFP4 W2, bit 2 NF3 W13, bit 3 NF3 W2 (the `launch_moe_*_verify` launchers: decode verify launches and fused rounds below the m16 row class, prefill tails of 2..12 rows, and the rounds of 16 rows and more that `INK4060_MOE16=verify` sends to them), bit 4 the 1-row decode launchers (with the bit of the stage) | decode (1..15 rows), prefill tails | `INK4060_KMOE=<mask>` (31) | `0`: `moe_*_verify` kernels and the 1-row decode kernels | `kmoe` | yes |
| Small-kernel chain: bit 0 rel table, bit 1 router top-k / MoE plan / combine, bit 2 AttnRes, bit 3 fused verify launches, bit 4 prefill loop gate | decode and prefill | `INK4060_D10=<mask>` (31) | `0`: reference launches | `d10_rel`, `d10_moe`, `d10_ar`, `d10_fuse`, `d10_pf_gate` | yes |
| Prefill reference selection (staged global attention, table decode in MoE prefill, and the newer attention and MoE prefill paths below; not the dense GEMM) | prefill | `INK4060_PREFILL_REFERENCE` (off) | `1`: reference prefill kernels | `prefill_staged_attn`, `prefill_lut_moe` | yes (forced on) |
| Interleaved global prefill attention | prefill | `INK4060_PREFILL_ATTN_IL` (on) | `0`: cp.async-staged kernel | `prefill_il_attn` (also counted in `prefill_staged_attn`) | yes |
| Tail split of the interleaved global prefill attention (`attn_g3_prefill_tail_kernel`): the last CTAs of the grid run their first key tiles in a prefix launch and save their state, so that the last wave of the main launch has no idle SM. Used from about 13.9K positions at 1024 rows (28.4K at 512 rows), bias-from-table form, compute capability 8.9. 2.26 MiB of device memory for each CUDA stream that runs it, allocated at the first split launch (not in the scratch plan) | prefill | `INK4060_PREFILL_ATTN_TAIL` (on) | `0`: one launch of the interleaved kernel | `prefill_tail_attn` (one for each launch pair; also counted in `prefill_il_attn`) | yes (through `INK4060_PREFILL_ATTN_IL`) |
| Staged local (SWA) prefill attention | prefill | `INK4060_LOCAL_PF_STAGED` (on) | `0`: previous tensor-core kernel | `prefill_staged_local` | yes |
| Wide MoE prefill kernel: bit 0 NF3, bit 1 NVFP4, bit 2 two-pair fragment decode | prefill | `INK4060_MOE_PF_WIDE=<mask>` (7) | `0`: 128-thread table-decode kernels; `3`: wide kernel with the one-pair decode | `prefill_wide_moe`, `prefill_dec4_moe` (bit 2) | yes |
| Relative bias made in the prefill attention kernels (no rel table launch): bit 0 local visits (staged local kernel), bit 1 global visits (interleaved global kernel) | prefill | `INK4060_REL_INLINE=<mask>` (1: local only) | `0`: rel table launch (`INK4060_D10` bit 0 selects its kernel) | `prefill_rel_inline` | yes |
| Fused prefill loop controller (message, gate and RMSNorm of a role in one block per 16-row tile; `launch_loop_ctrl_prefill`, rows > 16) | prefill | `INK4060_CTRL_PF` (on) | `0`: the launcher returns false and the caller makes the reference launches (message, loop gate, RMSNorm) | `prefill_ctrl_fused` | yes |
| Rel table kernel without a stack frame (one stream, no verify meta: the prefill chunk; a part of bit 0 of `INK4060_D10`) | prefill | `INK4060_REL_NOSTACK` (on) | `0`: the 8-distance kernel with the argument structure | `rel_nostack` (also counted in `d10_rel`) | yes (through `INK4060_D10`) |
| Transposed remainder tile in MoE prefill: bit 0 NF3, bit 1 NVFP4 | prefill | `INK4060_MOE_PF_TR=<mask>` (0) | `0`: no transposed tile (default) | `prefill_tr_moe` | yes |
| Wide-tile dense Q6 GEMM (single and grouped launch), rows > 16 | prefill, drafter, decode rounds with 17..32 rows | `INK4060_DENSE_PF` (on) | `0`: 64x64-tile kernel | `dense_pf_wide` | yes |
| FP32 row-tile GEMV of the dense Q6 linears for launches of 1..8 rows (`gemv_q6_g32_rt_kernel`, `kernels/ink4060_kdense_kernels.cu`): a thread makes the FMA chains of 1, 2 or 4 consecutive outputs with one load of `x`, and two threads can share a lane. Bit 0: single launches (`launch_gemv_q6_g32` for 1 row, `launch_gemv_batch_q6_g32` for 2..8 rows: `Wo`, the unembed, the drafter linears). Bit 1: the linears of a visit (q / k / v / rel / gate) in one launch (`launch_gemv_q6_rt_group`, from `ModelRunner::launch_linears`; not used in a decode scope with `INK4060_ROWCLASS16=1`, where the row-class kernels take these launches). A launch whose `x` is not 16 B aligned keeps the old kernel. No VRAM | decode steps and rounds with 1..8 rows, prefill tails with 1..8 rows, drafter with 1..8 rows | `INK4060_KDENSE=<mask>` (3) | `0`: `gemv_q6_g32_kernel` (1 row) and `gemv_batch_q6_g32_kernel` (2..8 rows), one launch for each linear | `kdense` | yes |
| Dense m16 tiles / shared-memory staging, rows 2..16 | decode | `INK4060_DENSE_M16`, `INK4060_DENSE_SMEM` (on) | `0`: 64x64-tile kernel / direct loads | none | no (older paths, not changed) |
| Fused verify rounds of 17..32 rows (inside `VerifyRows32Scope`; no effect on launches of 16 rows or fewer, or outside the scope): bit 0 row class (`launch_rowdot_bf16` and `launch_loop_gate` keep the kernels of a 16-row launch), bit 1 fused small-kernel launches take 17..32 rows, bit 2 dense Q6 kernel shapes (group: 32-column tiles; `Wo`: 64-column tiles; unembed: 64x64-tile kernel) | decode rounds with 17..32 rows | `INK4060_SPECK=<mask>` (7) | `0` or bits 1, 2 off: reference launches / the wide-tile route, same bits. Bit 0 is always on from the environment; only `set_speck_override` (tests) turns it off: the launch rules for more than 16 rows without the scope (tensor-core kernels, **other output bits**) | `speck_class`, `speck_fuse`, `speck_dense` | bits 1 and 2: yes. Bit 0: no (it selects the reference kernels of the 16-row class; the loop gate split into two launches also runs in reference mode) |
| Drafter fast block attention | drafter | `INK4060_DSPARK_ATTN_FAST` (on) | `0`: reference kernel | `dspark_attn_fast` | yes |
| Drafter Markov top-1 fast kernel; persistent kernel with one reduce launch | drafter | `INK4060_DSPARK_MARKOV_FAST` (on), `INK4060_DSPARK_MARKOV_PERSIST` (on) | `0`: reference kernel / per-group kernel | `dspark_markov_fast` (one counter for the two) | yes |
| Drafter 32-row Q6 kernel (N <= 4096, K >= 8192: the `down` projection) | drafter | `INK4060_DSPARK_LINEAR_M32` (on) | `0`: dense prefill launcher | `dspark_linear_m32` | yes |
| Batched MoE prefill of two streams (one plan + W13 + W2 + combine for the chunks of two prefilling streams; scheduler pairs the jobs, `src/server/prefill_pairing.hpp`). Extra scratch VRAM 63.0 MiB at chunk 1024 with DSpark, taken from the KV pool (9,936 tokens measured at equal free VRAM) | prefill, 2 or more streams | `INK4060_MOE_PF_BATCH` (**off**) | not `1`: one call for each stream (default). A non-zero `INK4060_MOE_PF_TR` also turns it off | `moe_pf_batch` (unit `pairs`); `/api/status` `sched.prefill_pair_steps`, `prefill_pair_fallbacks` | yes |
| Self pair: a job in prefill that has no partner job in the scheduler pass runs its next TWO chunks in lockstep with the batched MoE launches of the pair prefill (`ModelRunner::prefill_pair_with_taps` with `PrefillPairSlice::follows_a`; scheduler `peek_prefill_self`, `step_prefill_self_pair`). In each visit the second chunk reads the KV, the local ring and the ShortConv state that the first chunk wrote in that visit, so each chunk has the launches and the inputs of two calls one after the other; chunk boundaries do not change. Not for a first chunk that ends at a checkpoint, and not for the final chunk (logits). It always runs on one CUDA stream. No extra VRAM (scratch of `INK4060_MOE_PF_BATCH`). `1`: only while no stream decodes; `2`: also while streams decode (the job then gets two chunks for each decode round: a scheduling trade, not measured as a default). The CLI paths (`prefill_with_taps` with more than one chunk) pair their chunks with `1` or `2`. Policy key `self=<m>` in the file of `INK4060_SCHED_CTL`. HTTP A/B in one server process, 2026-12-12, A B B A A B, 1 stream cold: `+12.0 %` (3.3K), `+7.8 %` (15K), `+6.7 %` (54K), `+5.9 %` (100K) prefill tok/s, ranges do not overlap | prefill, a job with no partner job (1 or 3 streams in prefill) | `INK4060_PF_SELF` (**off**; needs `INK4060_MOE_PF_BATCH=1`) | not `1` or `2`: one chunk for each pass (default); off under `INK4060_REFERENCE_KERNELS` | `pf_self` (unit `pairs`); `/api/status` `sched.prefill_self_pair_steps` | yes (`tests/test_e2e_mini.cu` GATE 3f) |
| Pair prefill on two CUDA streams: the launches of stream B go to a second CUDA stream and are enqueued so that they follow the attention launch of stream A in the queue (and A's part after the attention follows B's attention); they run on the SMs that the last wave of the attention kernel leaves idle. The batched MoE stays one call (join of the two streams). Stream B has a second phase union; the rel table is shared and ordered with events (`ModelRunner` comment in `model_runner.hpp`). Extra scratch VRAM 54.2 MiB at chunk 1024 (56,860,928 bytes = 8,543 pool tokens, computed), added to the reserve of the pool sizing. Isolated gain (`tools/pair2/pair2_bench.cu`, visit chain without the MoE): 5.2 ms for each 1024-row chunk at 36K, 6.2 ms at 72K | prefill, pairs | `INK4060_PF_PAIR2` (**off**; needs `INK4060_MOE_PF_BATCH=1`) | not `1`: the pair runs on one CUDA stream | `pf_pair2` (unit `pairs`) | yes |
| Embed double buffer: a spare host-pinned embed stage for each prefill slot. A prefill call with more than one chunk looks the rows of the next chunk up before the synchronisation of the present chunk; across calls only after `ModelRunner::hint_next_prefill` (no caller in the server yet). The rows are used only when the token ids are equal. No VRAM; 4.5 MiB of pinned host memory for each slot (2 slots with pair prefill) | prefill | `INK4060_PF_EMBED_PRE` (on) | `0`: lookup at the start of each chunk | `pf_embed_pre` (unit `chunks`) | yes |
| Drafter batched ingest of the fused rounds (host code in `dspark.cpp`) | drafter | `INK4060_DSPARK_INGEST_BATCH` (on) | `0`: per-stream ingest loop | `dspark_ingest_batch` (rounds) | yes |

Routing rule without a switch: a single dense Q6 launch with rows <= 32 and N in 8192..16384 (drafter `gate` / `up`)
stays on the 64x64-tile kernel, because the wide tile is slower for that shape.

The wide MoE prefill kernel is not used by a launcher whose transposed-tile bit is set.

A prefill chunk launch of the rel table that starts before position `rel_extent - 1` (short rows) keeps the reference
rel kernel also when bit 0 of `INK4060_D10` is on. With `INK4060_REL_INLINE` bit 0 on, the local visits launch no rel
table; their bias time is in the local attention kernel.

## Host-side paths of the prefix cache (scheduler thread, no kernel)

These switches change only the host time of the scheduler thread. Each one gives the same cache decisions, the same
SSD index (ids, access ticks, byte counters, eviction victims) and the same block bytes as its off value
(`tests/test_prefix_evict.cpp` compares the operation traces of all variants; `tests/test_host_path.cpp`). They are
read one time, when the prefix cache is made. The master switch `INK4060_REFERENCE_KERNELS` does not touch them (they
change no kernel and no output bit). Counters: `/api/status` `sched.host` (`src/core/host_times.hpp`).

| Path | Switch (default) | Off value gives | Counters in `sched.host` |
|---|---|---|---|
| Ordered eviction indexes: the order of the VRAM -> RAM and RAM -> SSD evictions comes from two ordered sets that are kept up to date, not from a scan and a sort of all cached nodes at each call; the protected SSD pack set is made only when a call writes to SSD | `INK4060_EVICT_INDEX` (on) | `0`: scan + sort at each call. `2`: index + scan, the call throws when they differ (tests) | `evict_calls`, `evict_ms_sum`, `ram_evict_calls`, `ram_evict_ms_sum`, `lru_scans` (0 with the index) |
| Kept RAM buffers: the pinned buffer of a block copy that leaves the RAM tier is kept (at most N buffers of 106,496 B) and used for the next parked block, in place of one free and one allocation of pinned memory for each block | `INK4060_EVICT_RECYCLE=<N>` (256 = at most 26 MiB of pinned RAM outside the RAM budget) | `0`: one allocation and one free for each block | `block_allocs`, `block_frees`, `block_recycles` |
| Queued VRAM -> RAM copies: the copies of one eviction call are queued and completed with one synchronisation (before a step that reads or frees a RAM copy, and before the return) | `INK4060_EVICT_BATCH_COPY` (on) | `0`: one synchronisation for each block | `copy_syncs` |
| Deferred SSD write-through of a checkpoint insert: the insert makes all index decisions of the direct write at once (it reserves the packs and the checkpoint in the SSD store and binds the nodes); the scheduler thread copies the blocks from VRAM into N stage buffers of 16 MiB between its steps (`PrefixCache::persist_pump`), and a writer thread makes the checksums and the files. A cache call that needs the files or a held block completes the pending writes first | `INK4060_CKPT_ASYNC=<N>` (4 = 64 MiB of pinned RAM while a write is pending) | `0`: the insert writes the files itself (direct write) | `persist_jobs`, `persist_done`, `persist_failed`, `persist_sync` (direct writes), `persist_drains`, `persist_blocks`, `persist_pump_ms_sum`, `persist_wait_ms_sum`, `persist_orphan_ckpts`, `persist_stage_allocs`, `persist_pending`; `insert_calls`, `insert_ms_sum`, `insert_ssd_ms_sum`, `insert_d2h_ms_sum` |

With the deferred write the files of a new prefix are complete some seconds after the insert. Until then the prefix
is served from VRAM and RAM as before. If the process is stopped in that time without its normal shutdown, the
prefix is not on SSD after the restart (the direct write had it on SSD at the insert); the store has no part-written
file (each file is renamed into place when it is complete).
`INK4060_CKPT_PUMP_BUFS=<N>` (default 1; 0 = no limit) limits the stage buffers that one pump call of the scheduler
fills between decode rounds (N x 16 MiB of VRAM -> RAM copy, about 3 ms for each buffer). The pump calls between
prefill steps and a call that completes the pending writes have no limit.
A hard stop during a pending write leaves at most temporary files (`*.tmp`), which the next start removes; the
prefix in work is then not in the cache and is stored again at its next use (`test_deferred_write_hard_stop`).
An insert that comes while an asynchronous cache restore reads the store uses the direct write (`persist_sync`
counts it). A file of a deferred write gets the time of its reservation as its modification time, so the order of
the entries after a restart is the order of the direct write. A deferred write that fails (I/O error) takes its
reservation back; a checkpoint whose RAM copy left the RAM tier during the pending write is then lost (the direct
write found the error at the insert and kept the RAM copy).

### Host work at the start of a turn (`INK4060_TURN_FAST`, mask, default 7)

A turn with a cached prefix has host work while the GPU is idle: the restore of the drafter checkpoint at the
admission, and two checkpoint saves before the tail chunk. The paths below change only that host time. Each one
stores and restores the same bytes as its off value (`tests/test_turn_fast.cu`, `tests/test_host_path.cpp`
`test_stage_keep`), so the output tokens do not change. The checkpoint code that the drafter calls (RAM entry list, layer-1
window of a restore, the copies of a save and of a restore) is `src/engine/dspark_ckpt_glue.hpp`; it needs no model, and
`tests/test_turn_fast.cu` compares mask 0 with mask 6 on it. The mask is read one time. `0` gives the paths of before.
A text that is not a number of 0 or more gives the default; a number above 15 also gives the default (so a bad value never turns bit 8 on).
Unlike the switches above, the master switch `INK4060_REFERENCE_KERNELS=1` sets the mask to 0. A mask other than the
default is printed at the start (`[SCHED] INK4060_TURN_FAST mask in force`). The mask in force is
`sched.host.turn_fast.mask`.

| Path | Bit (default) | Off value gives | Counters in `sched.host` |
|---|---|---|---|
| Kept stage buffers: the stage buffers of the deferred SSD write-through (`INK4060_CKPT_ASYNC` x 16 MiB of pinned RAM) stay allocated when no write is pending. A new tuning or a new SSD store frees them. Fail safe: at the end of the last write they stay only when the free list holds each buffer one time; if not, they are freed (no keep is counted) and the next insert takes new ones | 1 (on) | one allocation and one free of each buffer for each checkpoint insert (the free is in the pump call after the write) | `persist_stage_keeps`, `persist_stage_allocs` |
| Drafter checkpoint save through one pinned stage buffer: the local rings and the layer-1 KV blocks of the sequence are copied to the buffer with queued copies and one synchronisation; the vectors of the RAM entry are made from the buffer. The buffer stays allocated. Its size is the largest checkpoint so far (8 MiB of rings + 18 KiB for each 16 context tokens that the drafter keeps: 26 MiB with `--dspark-kv-window 16384`); when it must grow it takes two times its size or more; a checkpoint above 72 MiB (no drafter window and a long context) uses the copies of before | 2 (on) | one blocking copy to pageable memory for the rings and for each block | `turn_fast.dspark_save_stage`, `dspark_save_plain`, `dspark_stage_allocs`, `dspark_stage_bytes` |
| Drafter checkpoint restore through the same buffer: host copy of the entry into the buffer, queued copies to the device, the synchronisation of before | 4 (on) | one blocking copy from pageable memory for each block and for the rings | `turn_fast.dspark_upload_stage`, `dspark_upload_plain`; `admit_dspark_ms_sum`, `admit_dspark_restores` (time and count of the restore calls of both paths, also calls that find no checkpoint) |
| Drafter checkpoint file on a writer thread: an entry that stays in RAM gets its file (checksum, write, rename, SSD index entry, budget eviction) from one writer thread with at most one file in work. A call that saves a checkpoint, reads a checkpoint from SSD, attaches a store or ends the drafter waits for that file first; the scheduler waits for it when it stops | 8 (**off**) | the save call writes the file itself | `turn_fast.dspark_ssd_async`, `dspark_ssd_sync`, `dspark_ssd_async_failed`, `dspark_ssd_waits` |

Bit 8 is off by default because it changes when the SSD store makes its index decisions for the drafter file. The
budget eviction, the access tick and the index entry of that file are then made by the writer thread some
milliseconds after the save call, and not by the scheduler thread inside the call; the `reconcile_ssd_evictions`
call that follows the save then finds nothing for this file, and the prefix cache sees such an eviction at its next
call. With an SSD store at its budget this has two effects that the off value does not have: the eviction victims,
the access ticks and the entry order after a restart depend on thread timing; and a block that is parked in RAM can
be dropped together with its evicted pack, so that the next request on that prefix makes a cold prefill (review
finding S1 of wave 4). The output tokens do not change. Before bit 8 becomes a default, the drafter file needs a
reserve step on the scheduler thread and a write step on the writer thread, as the block packs have
(`reserve_block_pack` / `write_reserved_block_pack`). If the process is stopped without its normal shutdown while a
file is in work, the drafter checkpoint of the last turn is not on SSD (a temporary file at most); the next turn on
that prefix then starts the drafter without its context, which changes the draft acceptance and not the output. A
file write that fails, or that ends with an exception, is counted (`dspark_ssd_async_failed`); the RAM entry stays
and the writer thread continues. The CLI test lines that print
the bytes of a drafter checkpoint write read the counters before the file is complete when bit 8 is on.

Other fields of `sched.host` (no switch): `prepare_ms_sum`, `run_ms_sum`, `tap_ms_sum`, `commit_ms_sum`, `ckpt_ms_sum`,
`dspark_ckpt_ms_sum`, `pump_ms_sum` (scheduler thread, around the prefill steps); `embed_*`, `pair_enqueue_ms_sum`,
`pair_sync_ms_sum`, `single_enqueue_ms_sum`, `single_sync_ms_sum` (runner calls: host time to the last launch, then the
wait for the GPU).

## Paths that change output bits against the reference kernels

Since 2026-12-09 the two paths of this section are **on by default** (`INK4060_ATTN_TC_DECODE=7` and
`INK4060_ROWCLASS16=1` in force when the variables are not set). Reason: together they make the bits of a decode row
independent of the launch that holds it (row count, row index, stream count), so speculative decode gives the
tokens of plain greedy decode (level L2 of the quality gate: 4 of 4 cases exact; each switch alone: 0 of 4). The
output is not bit-identical to the reference kernels (`INK4060_REFERENCE_KERNELS=1`); the measured difference is in
the scorecard and in the README (teacher-forced NLL of the corpus). `INK4060_ATTN_TC_DECODE=0` and
`INK4060_ROWCLASS16=0` give the paths of before; the master switch turns both off.

| Path | Phase | Switch (default) | Values | Counter | Off under master switch |
|---|---|---|---|---|---|
| Tensor-core global verify attention (`attn_k3v3_global_verify_tc_kernel`): Q K^T and P V on BF16 tensor cores | decode: all global verify launches (1..8 rows: fused rounds, single-stream verify blocks) and the single-token decode step; prefill launches of 1..8 rows that end at position 256 or later (`pos0 + rows >= 256`) | `INK4060_ATTN_TC_DECODE` (**on, `7`**; off before 2026-12-09) | bit 0 = on, bit 1 = Q as a BF16 pair, bit 2 = P as a BF16 pair: `1` fastest, `7` smallest deviation; an even value, `0`, a negative value or text that is not a number = off | `attn_tc_decode` | yes |

With the switch off (`0`) the output bits are those of the tables above. With the switch on, the result of a
position has the same bits for each row count of the launch (1..8), each row index, each stream count and for the
single-token decode step (a 1-row launch): launches of 1..5 rows use the kernel with one mma row tile, launches of
6..8 rows the kernel with two (a fused launch of several streams takes the kernel for its largest row count), and
each row runs the same float operations in both
(`tests/test_attn_global_fast.cu` compares the bits). Global attention then still runs on other kernels in these
cases: prefill chunks of 9 rows or more (the BF16 tensor-core prefill kernels, on in both arms), prefill launches of
1..8 rows that end before position 256 (FP32 `attn_k8v4_prefill_kernel`), and every launch when a condition of the
fast global attention path is not met (`attn_fast_ok` in `kernels/ink4060_phase4_kernels.cu`; among them
`INK4060_ATTN_FAST` not 0, k3v3 global KV, 3 query heads for each KV head, compute capability 8.9, VRAM-only slab):
then the FP32 kernels run and the counter stays 0.

Known non-uniformity with the switch on: eager (not graph) verify rounds with host positions and prefill launches of
1..8 rows that end before position 256 use the FP32 prefill kernel. So graph mode and eager mode can give different
output bits below position 256 with the switch on. In graph mode (production) the fused rounds and
the single-stream verify blocks of 2 rows or more use the tensor-core kernel at all positions; a single-stream verify
block of 1 row runs eagerly also in production and uses the FP32 prefill kernel below position 256.

**Production setting (since 2026-12-08 01:21 UTC): `INK4060_ATTN_TC_DECODE=7`.** Owner decision: the capability A/B
against the FP32 path is paused and has no verdict. The code default was off until 2026-12-09 and is `7` since then.
Level `7` against level `1`, from the repository: largest deviation against the double-precision reference in the
tensor-core suite on sm_89 (`tests/test_attn_global_fast.cu`, comment above `kTcTolY`) `1.4e-5` against `6.7e-3`
(attention output) and `1.6e-5` against `1.0e-2` (max logit and log-sum); the FP32 reference kernel gives `4.6e-6`.
Level `1` is described as the fastest; no speed of `1` against `7` is recorded in the repository. HTTP perf gate,
level `7` against off (one run each, tunnel client): `4 x 72K` fused-4 round `93.82 -> 63.10 ms`, decode (sum of
all streams, client) `137.9 -> 203.3 tok/s`, prefill not changed. Details: `docs/PROD_CANDIDATE_CONFIG.md`,
"Tensor-core decode attention in production".

Counters with the switch on: every global verify and decode-step launch that the tensor-core kernel takes is not
counted in `attn_global_fast`, so `attn_global_fast` can stay 0 while `attn_tc_decode` rises. The two counters are
alternatives of one path: `scripts/perf_gate.py` checks their sum ("counters_any_gt0" in
`scripts/perf_gate_baseline.json`) and prints which counter moved.

### Row class of small launches (`INK4060_ROWCLASS16`, on by default since 2026-12-09)

| Path | Phase | Switch (default) | Values | Counter | Off under master switch |
|---|---|---|---|---|---|
| One arithmetic class for decode launches of 1..16 rows: Q6 dense linears and the unembed on the tensor-core GEMM kernels for 1..8 rows (not the FP32 GEMV kernels), NVFP4 / NF3 experts on the m16 kernels for 1..15 rows (not the FP32 decode / verify kernels), the loop gate on the batch kernels for 1 row, and the single-token decode step as a 1-row verify launch | decode only: fused rounds of 2..15 rows, single-stream verify blocks, the decode step. Prefill chunks are not changed | `INK4060_ROWCLASS16` (**on**; off before 2026-12-09) | not set, or text that does not start with `0`: on; `0`: off | `rowclass16` (one count for each launch or MoE visit that the switch moves to another kernel) | yes |

With the switch off (`0`) the kernels of a decode launch depend on its row count: 1 row uses the FP32 decode kernels,
2..8 rows the FP32 GEMV / verify kernels, 9..15 rows the tensor-core dense kernels with the FP32 MoE verify kernels,
16 rows the tensor-core dense and m16 MoE kernels. So the bits of a token depend on how many streams share its
round. With the switch on, each of these launches uses the kernels of the 16-row round, and a row has the same bits
for each row count (1..16) and each row index of its launch (`tests/test_rowclass.cu` compares the bits for each
kernel; GATE 3d of `tests/test_e2e_mini.cu` compares decode steps, single-stream verify blocks and fused rounds).
The switch changes the output bits of every launch of 1..15 rows against the path of `0` (FP32 arithmetic with
exact dequantized weights against BF16 tensor-core arithmetic, the class of the 16-row round and of prefill).

Not changed by the switch: every prefill chunk (so the prompt logits and the prefix KV in the caches have the same
bits with the switch off and on), the diagnostic `--profile-at` forward, `INK4060_MOE16` other than `m16` (then the experts keep the FP32 kernels below 16 rows),
Q8_G32 dense tensors and MXFP8 experts (not in the production model), the drafter (its linears use the FP32 GEMV
for 2..8 rows of one stream and tensor-core kernels for the rows of 2..4 streams; it selects draft tokens only),
global attention (`INK4060_ATTN_TC_DECODE` selects one kernel for all launches of 1..8 rows), and prefill launches
of 9 rows or more (tensor-core attention kernels, as before). With sampling (temperature above 0) the tokens of a
request depend on the round structure through the draft acceptance test, with or without the switch.

The draft rules `INK4060_SPEC_SMALL` and `INK4060_DRAFT_CONF_RULE` rest on this property together with
`INK4060_ATTN_TC_DECODE`: their guard is in the section "Row class guard of the draft rules".

The switch acts only in a decode scope of the calling thread (`set_rowclass16_decode_scope`; `ModelRunner` opens
it around the launches of a decode step, a verify block and a fused verify round). A caller outside the scope
(prefill chunk, drafter, `--profile-at`) keeps its kernels. One exception to "the same bits for each row count":
a verify block of 1 row is queued without step meta, so with `INK4060_ATTN_TC_DECODE` on its global attention
uses the FP32 prefill kernel below position 256 (the launch rule of the tensor-core kernels above).

## Scheduler paths (not kernel paths; the master switch does not change them)

| Path | Switch (default) | Off value gives | Counter |
|---|---|---|---|
| Asynchronous SSD restore of a cache hit | `INK4060_RESTORE_ASYNC` (on) | `0`: synchronous cache acquire on the scheduler thread | `/api/status` `sched.async_restores`, `sched.restore_sync_fallbacks`, `sched.restore_preempts` |
| Per-stream output queue (stream bytes are sent by the connection thread) | none | - | `ink4060_stream_slow_client_cancels_total` |
| Fused rounds free prefix-cache blocks | `INK4060_FUSE_EVICT` (on) | `0`: no eviction by fused rounds (A/B only) | `sched.fused_evict_blocks` |
| Fused-path rules | `INK4060_SCHED_LEGACY` (off) | `1`: old rules (A/B only) | - |
| Interleave of prefill chunks and decode rounds (`src/server/sched_policy.hpp`). Default loop: one decode round and one chunk for each job in prefill in each iteration. `INK4060_SCHED_DECODE_ROUNDS=k`: k decode rounds for each prefill pass while a stream decodes. `INK4060_SCHED_DECODE_PCT=p`: the decode rounds between two prefill passes take at least p % of the time. `INK4060_SCHED_SHORT_FIRST=n`: a job with at most n prompt tokens left runs all its chunks first, and the decode gate does not hold it. `INK4060_SCHED_PF_BURST=n`: n prefill passes for each decode round. They change only the order of chunks and rounds (a round can have another number of streams, as with other arrival times); no chunk boundary and no launch of a given shape changes | `INK4060_SCHED_DECODE_ROUNDS` (1), `INK4060_SCHED_DECODE_PCT` (0), `INK4060_SCHED_SHORT_FIRST` (0), `INK4060_SCHED_PF_BURST` (1) | the defaults: the loop of before. All are at their defaults under `INK4060_REFERENCE_KERNELS` with a value that is not 0 (the rule of the kernels, `atoi(text) != 0`; before 2026-12-10 only the text `1`) | `/api/status` `sched.gate_holds`, `sched.short_first_steps`, `sched.pf_burst_steps`, `sched.policy` (text of the policy in force); `/metrics` `ink4060_sched_gate_holds_total`, `ink4060_sched_short_first_steps_total`, `ink4060_sched_pf_burst_steps_total` |
| Prefill width and queue rounds (`src/server/sched_policy.hpp`). `INK4060_SCHED_PF_WIDTH=n`: in each prefill pass only the n jobs with the least prompt tokens left get a chunk (2 = one pair for each pass); a job that was held for 8 passes gets a chunk too, and a job that is admitted inside a pass gets its first chunk in that pass (so a pass can have more than n chunks). Limit: the scheduler knows the held jobs of a pass by their addresses; if a job ends inside the pass and a new job gets the same address, the new job is held for that one pass (no memory fault: the address is compared, not read). Long prompts that start together then end their prefill two at a time in place of all at the end. `INK4060_SCHED_QUEUE_ROUNDS=k`: k decode rounds for each prefill pass while a request is in the queue with no free place and a stream decodes, so that the stream ends its turn and frees its place sooner. They change only the order of chunks and rounds, as the switches of the row above | `INK4060_SCHED_PF_WIDTH` (0), `INK4060_SCHED_QUEUE_ROUNDS` (1) | the defaults: the loop of before. At their defaults under `INK4060_REFERENCE_KERNELS` with a value that is not 0 (`sched_reference_forced`) | `/api/status` `sched.pf_width_holds` (chunks held back for one pass), `sched.queue_gate_holds` (iterations in which only the queue rule held the prefill back), `sched.policy`; `/metrics` `ink4060_sched_pf_width_holds_total`, `ink4060_sched_queue_gate_holds_total` |
| Policy file for measurements: `INK4060_SCHED_CTL=<file>` with one line `rounds=<k> pct=<p> short=<n> burst=<n> width=<n> qrounds=<k>`; the loop reads the file again each time no request is active. `INK4060_SCHED_TRACE=<file>` has one `J` line for each request event (`enq`, `pop`, `adm`, `act`, `pf` / `pfP` / `pfF` / `pfR` with rows, first position and time, `ck`, `d1`, `fin`, `rel`, `http`) | `INK4060_SCHED_CTL` (not set) | not set: the policy of the environment for the life of the server | `[SCHED] INK4060_SCHED_CTL: ...` on stdout at each change |
| GPU clock warm-up at admission (`src/engine/gpu_warmup.hpp`): when a generation request comes in or a cache restore runs, and no model work runs, and the GPU has been idle for 250 ms or more, a thread launches a one-block spin kernel (0.4 ms, clock registers only, no memory access) again and again until the first model step, at most 1 s after the last trigger | `INK4060_ADMIT_WARMUP` (on) | `0`: no warm-up | `/metrics` `ink4060_admit_warmup_starts_total`, `ink4060_admit_warmup_kernels_total`; `/api/status` `admit_warmup`, `admit_warmup_starts` |
| TCP keepalive on client connections (first probe after 60 s without traffic, then each 15 s, 10 probes: a dead path is seen after 150..210 s, a drop of up to 150 s is survived) and one `[CONN]` line on stdout for each request whose connection died before the request ended | none | - | `/metrics` `ink4060_stream_client_disconnects_total` (all causes: closed by the client, failed send, send timeout, full outbox); `/api/status` `stream_client_disconnects` |

The warm-up changes no output bit: its kernel reads the GPU timer and the cycle counter only. Production sets
`INK4060_ADMIT_WARMUP=0` (end-to-end A/B of 2026-12-07: a 72K SSD hit is 0.21..0.39 s faster with the warm-up, a 72K hit
from the RAM tier 0.05 s slower; see `docs/PROD_CANDIDATE_CONFIG.md`). It is not in the
launch counter list and the master switch does not turn it off.

## Memory report of the server (no switch)

At start the server prints two `[VRAM-CFG]` lines, and `/api/status` has the same values:

| Field of `/api/status` | Meaning |
|---|---|
| `vram_config.physical_free_at_sizing_mib`, `physical_total_mib` | Adapter-wide free and total VRAM (NVML, the value of nvidia-smi) after the weight load, before the pool. `-1`: not readable |
| `vram_config.budget_free_at_sizing_mib` | `cudaMemGetInfo` free at the same time. Under WDDM this is the OS budget of the process minus its own usage; the pool is sized from this value |
| `vram_config.pool_tokens`, `pool_kv_mib` | KV pool as sized |
| `vram_config.scratch_mib` | ModelRunner scratch as allocated |
| `vram_config.moe_pf_batch`, `moe_pf_batch_scratch_mib` | `INK4060_MOE_PF_BATCH` in force for the sizing, and the scratch that it adds |
| `vram_config.headroom_mib`, `headroom_flag_mib`, `reserved_mib` | Headroom in force (the flag default 512 means 215), `--vram-headroom-mib` as given, and the full reserve (local slots + scratch estimate + DSpark estimate + headroom) |
| `vram_physical_free_mib`, `vram_physical_used_mib`, `vram_physical_total_mib` | Adapter-wide values of this moment (NVML) |
| `gpu_process_dedicated_mib`, `gpu_process_dedicated_budget_mib`, `gpu_process_shared_mib` | Memory of the server process on the adapter (DXGI): VRAM, its OS budget, and shared system memory (pinned host buffers by design; a higher value can be VRAM that WDDM demoted) |
| `gpu_load_samples`, `gpu_load_clock_mem_mhz`, `gpu_load_clock_sm_mhz`, `gpu_load_power_w` | Clocks and power read right after the last request with generated tokens, kept only when the SM clock was 2000 MHz or more (work state) and the memory clock was readable. `scripts/fused_watch.py` uses them: the clocks of an idle GPU do not show whether the memory clock offset is active |

`/metrics` has `ink4060_vram_physical_free_mib`, `ink4060_gpu_process_dedicated_mib`, `ink4060_gpu_process_shared_mib`,
`ink4060_gpu_load_samples_total`, `ink4060_gpu_load_clock_sm_mhz`, `ink4060_gpu_load_clock_mem_mhz`.

The production configuration (MoE pair prefill with a lower headroom, `INK4060_ADMIT_WARMUP=0`,
`INK4060_ATTN_TC_DECODE=7`) is in `docs/PROD_CANDIDATE_CONFIG.md`.

## n-tile tensor-core verify kernel (`INK4060_ATTN_TC_NTILE`, mask, default 3)

| Path | Phase | Switch (default) | Off value gives | Counter | Off under master switch |
|---|---|---|---|---|---|
| n-tile tensor-core verify kernel (`attn_k3v3_global_verify_tcn_kernel`, mma operand roles swapped: fewer HMMA), same output bits as the row-tile kernels of `INK4060_ATTN_TC_DECODE` | decode, only with `INK4060_ATTN_TC_DECODE` on | `INK4060_ATTN_TC_NTILE=<mask>` (3): bit 0 = launches of 6..8 rows, bit 1 = 1..2 rows and the decode step, bit 2 = 3..5 rows (no gain at long contexts, off) | `0`: the row-tile kernels for all row counts | `attn_tc_ntile` (also counted in `attn_tc_decode`), `attn_tc_ntile_fallback` | yes (the tensor-core path is off) |

The bit equality of the n-tile kernel rests on a device property (an mma result does not depend on the operand
that holds each factor). The engine runs a self-check at model load (`attn_tc_ntile_startup_check`, about 2 ms;
log line `[ATTN-TC] n-tile kernel self-check at model load: ...`): fixed inputs through the row-tile kernel and
the n-tile kernel with 8, 5 and 2 rows. On any difference the row-tile kernels stay in use for the life of the
process and each launch that the mask gave to the n-tile kernel raises `attn_tc_ntile_fallback`. `/metrics`:
`ink4060_attn_tc_ntile_mask`, `ink4060_attn_tc_ntile_selfcheck` (1 passed, 0 not necessary, -1 failed). The perf
gate fails when `ink4060_attn_tc_ntile_fallback_launches_total` is not 0. In situ (4 x 72K, 32-row rounds):
global attention 18.1 -> 12.8 ms for each round; no effect on rounds of 4 rows for each stream.

## Deeper speculation in fused rounds (`INK4060_SPEC_DEPTH`, off in the code, not in the production start command)

**`INK4060_SPEC_DEPTH` is not set on the production server** (first measurement with the free row allocator, then the measurement of the bounded rule below). HTTP A/B of 2026-12-08 (test port, production
flags, cache on, loopback client, cold `4 x 72K` code prompts, 1024 new tokens for each stream, 3 runs for each side with
the same prompts; A = depth 3, B = depth 7 with the row allocator): decode, sum of all streams, client:
`150.2..154.4 tok/s` -> `138.9..139.8 tok/s` (loss); fused-4 round `67.1..67.4 ms` -> `72.6..80.4 ms`; tokens for each
fused round `10.75` -> `10.96`; drafted tokens `+9 %`, accepted drafts `+3 %`. Two causes were seen. (1) Each new
combination of row counts is a new CUDA graph: 105 graph captures in 3 runs against 24, about 5.3 MiB of VRAM for each
graph outside the reserve of the pool; the lowest physical free VRAM sample was `61.8 MiB` (depth 3: `409.9 MiB`).
(2) With the draft acceptance of these prompts (about 0.6 for each drafted token) the deep rounds cost more time than
their tokens give. The CLI gain of the switch (fixed schedule, text with a higher acceptance) did not show over HTTP.
The first 1,000 or more tokens of each stream were the same with depth 3 and depth 7 (CLI); over HTTP the text of a
stream can differ after the first stream ends, because the row counts of the later rounds differ.

Branch `perf/node-spech` (not measured over HTTP yet): the measured loss came from the free row allocator. Split of
the `152.0 -> 139.4 tok/s`, computed from the client event times of the 6 runs (handoff file `node-spech-result.md`,
section 1): rows above 16: `-8.2 tok/s`; uneven 16-row rounds: `-3.4`; one fast stream that ends early and leaves
3-stream rounds: `-8.3`; graph capture time: `-0.6`; more tokens for each round: `+7.9`. In the offline replay of 7
HTTP runs the bounded rule below gives the speed of depth 3 (`-0.4 .. +0.1 %`): on prompts of this kind it removes
the loss and gives no gain, and depth 7 still takes 13.16 MiB from the pool. The allocator now uses the **bounded depth rule** by
default: a round of 4 streams has 3 drafts for every stream or `depth` drafts for every stream (2 shapes), and the deep
shape needs the fairness rule of `INK4060_SPEC_FAIR`. The decode CUDA graphs (fused rounds and
single-stream steps) have a byte budget (`INK4060_GRAPH_CACHE_MIB`); the budget is not a part of the VRAM reserve
and is not taken out of the KV pool unless `INK4060_GRAPH_CACHE_CHARGE=1`. The HTTP A/B of this branch is done (2026-12-08, batch integ6; test port, production flags, cache on, loopback
client; A = production, B = production + `INK4060_SPEC_LOOKUP=1` + `INK4060_SPEC_DEPTH=7` +
`INK4060_GRAPH_CACHE_MIB=120`, drafter window 16384 on both sides):

- New code, decode, sum of the streams: cold `4 x 72K` `153.0` (150.4..156.3) -> `150.7` (149.4..152.2) tok/s, 3 runs
  for each side; `4 x 20K` `169.4` -> `166.4`; `4 x 8K` `200.1` -> `198.7`; 1, 2 and 3 streams and short prompts: equal
  inside 1 %. No gain and no loss above the spread of equal runs.
- 4 streams that all print a long part of the prompt again (2,048 new tokens for each stream): `162..244` ->
  `259..322 tok/s` (`+13 .. +71 %`), 22..27 tokens for each fused round, fused-4 round `62..68` -> `82..92 ms`.
- 1 stream: no effect. A server step of 1 stream has no lookup drafts and no deep rounds (one `1 x 24K` print-again
  request: `75.7` -> `75.5 tok/s`, equal text). Rounds of 2 and 3 streams have the lookup with 3 drafts only.
- Recorded coding-agent sessions (one main conversation that starts 2, 3 and 4 subagents: 67 requests; 4 sessions at
  the same time: 55 requests): lookup drafts gave `0.9 .. 1.1 %` of the output tokens, 23..25 deep rounds; the wall time
  is inside the spread of equal runs (`-2.8 %` and `+10.9 %`). The turns are short (median below 200 output tokens),
  most text is new, and 4 streams decode at the same time for 2..4 % of the time.
- Fixed schedule (CLI, full model, `4 x 72K` code and `4 x 20K` far copy): all tokens equal to production over the
  common length, with 84 and 93 deep rounds (17..32 verify rows).

Result: the lookup and the depth are **not** in the production start command. They help a batch of 4 greedy streams
that copy long spans; they do not help agent sessions. The graph budget alone is in the production start command
(see `INK4060_GRAPH_CACHE_MIB` below). The text of a stream can still differ from depth 3 after the first change of the stream count, because deep
rounds change the time at which a stream ends and rounds of 2, 3 and 4 streams have different row classes.


| Switch (default) | Effect |
|---|---|
| `INK4060_SPEC_DEPTH=4..7` (off = 3) | Largest draft count of a stream in a fused round: up to 7 drafts = 8 verify rows for each stream, 32 rows for each round. The master switch `INK4060_REFERENCE_KERNELS` (a number other than 0) forces 3, and so does a prefill chunk below 64 rows. The row buffers are sized at start for the depth: `7` takes 13.16 MiB from the KV pool at `--chunk 1024` (2,080 tokens with `k4v4-g3`); the default takes nothing. Since the bounded depth rule and the graph byte budget were added, `INK4060_SPEC_DEPTH=4..7` alone gives the bounded rule (`INK4060_SPEC_SHAPES`) and a graph byte budget of 120 MiB (`INK4060_GRAPH_CACHE_MIB`); the behaviour of before (free row allocator, no graph budget) needs `INK4060_SPEC_SHAPES=free` and `INK4060_GRAPH_CACHE_MIB=0`. With no variable set nothing changes. `/metrics`: `ink4060_spec_depth`, `ink4060_spec_deep_rounds_total` (rounds above 16 rows), `ink4060_spec_split_launches_total` |
| `INK4060_MULTI_NS=1..depth` | Fixed draft count for all streams (no allocator). `1..3`: as before. `4..7`: cut to the row class of the round when the class is kept (3 streams: 4 drafts, 2 streams: 3 drafts) |
| `INK4060_SPEC_ALLOC` (on) | `0`: every stream has `depth` drafts, cut to the row class as above. On: the row allocator sets the draft count of each stream for each round (expected tokens for each ms of the model round time, `src/engine/draft_policy.hpp`), greedy streams only (rounds with a sampling stream keep 3 drafts). With the allocator on and the class kept, the depth applies to 4-stream rounds only: rounds of 2 and 3 streams keep the 3 drafts of today (inside their row class more rows gave no gain) |
| `INK4060_SPEC_SHAPES` (bounded) | Allocator on: `bounded` = the bounded depth rule (`spec_plan_bounded`): 2 shapes for 4 streams, the round of today for 2 and 3 streams; `INK4060_SPEC_CLASS=free` has no effect on the draft counts in this mode. `free`: the free row allocator of `perf/integ5` (a draft count for each stream; one CUDA graph for each combination). The behaviour of `perf/integ5` needs `INK4060_SPEC_SHAPES=free` and `INK4060_GRAPH_CACHE_MIB=0`: with the graph budget on, the many shapes of the free allocator are captured again and again |
| `INK4060_SPEC_FAIR="fair,gain_in,gain_out,min_rounds,dwell"` (`0.05,0.10,0.03,12,4`) | Bounded depth rule. Deep rounds start when, for `dwell` consecutive rounds, every stream has `min_rounds` rounds of evidence, the expected rate (tokens for each ms of the model round time) of every stream is at least `1 - fair` times its rate with 3 drafts, and the rate of all streams is higher by `gain_in`. They go on while the rate of every stream is at least `1 - fair - 0.03` and the gain is at least `gain_out`. The acceptance of each stream is its live estimate for each draft position. `/metrics`: `ink4060_spec_mode_switches_total`, `ink4060_spec_round_shapes` (distinct round shapes of the process) |
| `INK4060_GRAPH_CACHE_MIB` (unset: 120 with a depth in force above 3 or with a draft rule in force, which is the code default since 2026-12-10; else none; production sets `120` by name since 2026-12-08) | Byte budget of all decode CUDA graphs of the runner and of the drafter (fused rounds and single-stream steps, verify and draft). Estimated bytes of a graph: a flat 7.5 MiB (HTTP measurement: the dedicated memory grew 7.3 MiB for each live graph); `INK4060_GRAPH_NODE_BYTES=<n>` changes the estimate to `256 KiB + nodes x n`. After a capture the least recently used graphs are dropped until the sum is inside the budget; a dropped graph is captured again at its next use (3.8 ms). 120 MiB = 16 graphs: the 2 shapes of a 4-stream round (4 graphs), the shapes of fewer streams, and the single-stream graphs of one slot (about 11). The budget is not taken out of the KV pool: the graphs use the VRAM headroom, as all graphs do without a budget, and the budget limits how much they take. `INK4060_GRAPH_CACHE_CHARGE=1` also takes the budget out of the pool (120 MiB = 18,900 tokens with `k4v4-g3`; cold `4 x 72K` + 1,024 new tokens does not fit then). With `INK4060_GRAPH_CACHE_CHARGE=1` and no `INK4060_GRAPH_CACHE_MIB` variable, the pool now also pays the 120 MiB when a draft rule is in force (the budget of the default). `0`: no budget. Unset: 120 MiB when `INK4060_SPEC_DEPTH` is above 3 or when `INK4060_SPEC_SMALL` or `INK4060_DRAFT_CONF_RULE` is in force by the process switches (the code default; `graph_cache_mib_in_force`, `ModelRunner::draft_rules_env()`), because the rules give rounds of 2 and 3 streams many row count tuples and each tuple is a graph ("The two rules as defaults"); unset at depth 3 with both rules off: no budget. The unset value follows the process switches, as the row buffers do: it is also 120 MiB for a runner whose row class guard is false. A value of `1..29` is raised to 30 MiB (4 graphs: a round uses a draft graph and a verify graph, and a budget below these makes every round capture its graphs again); the engine prints one `[GRAPH-CACHE]` line on stderr at start when it raised the value. `/metrics`: `ink4060_graph_cache_limit_mib`, `_used_mib`, `_peak_mib`, `ink4060_graph_cache_graphs`, `ink4060_graph_cache_evictions_total`, and for all graphs of the process `ink4060_graphs_alive`, `ink4060_graph_nodes_alive` |
| `INK4060_SPEC_LOOKUP` (off) | Experiment. `1`: prompt-lookup drafts for greedy streams of the server in fused rounds: the tokens after the place of the token history whose preceding tokens equal the longest suffix of the history (at least `INK4060_SPEC_LOOKUP_MIN` tokens, default 16, compared up to 32). A stream uses them in a round when its lookup estimate has 4 scored rounds and gives more expected tokens than its DSpark estimate; the source that the round did not use is scored against the tokens of the round. The lookup scans the token history of each stream in each round (host time that grows with the context). With the switch on, the `ink4060_dspark_pos*` counters also count lookup drafts. The verify checks every drafted token, so the tokens do not change. Works with and without `INK4060_SPEC_DEPTH`; replaces `INK4060_NGRAM` when both are set. `/metrics`: `ink4060_dspark_lookup_rounds_total`, `_drafted_total`, `_accepted_total`. CLI: with the switch on, the fixed schedule (`ink4060_cli --test-dspark --multi-ctx`) passes the token history of each stream (prompt window and generated tokens) and prints one `[SPEC-LOOKUP]` line at the end (stream-rounds with lookup drafts, lookup drafts proposed and accepted); the history also starts `INK4060_ADAPT_ROWS` and `INK4060_NGRAM` there when they are set |
| `INK4060_SPEC_CLASS` (keep) | `free`: the total row count of a round can leave the row class of the `n x 4` row round of today. Keep: 4 streams use 16..32 rows, 3 streams 9..15 rows, 2 streams 2..8 rows (with the default `INK4060_MOE_M16_MIN_ROWS`) |
| `INK4060_SPEC_ROWS32` (on) | Fused rounds of 17..32 rows (`INK4060_SPEC_DEPTH`) run inside `VerifyRows32Scope` (node SPEC-K kernels: 16-row class in one launch, fused small kernels, dense shapes for 17..32 rows; needs a prefill chunk of 96 rows or more). `0`: row-dot and loop gate in two halves and the reference small-kernel launches. Same output bits in both |
| `INK4060_SPEC_COST="base,ctx,moe,row,markov,tile2,gemv,slow,deep"` | Time model of the allocator in ms (`SpecCostModel`); an empty item keeps its default. The defaults are measured values of the integration build of 2026-12-08 (source text, `INK4060_ATTN_TC_DECODE=7`, n-tile kernel, moe2 kernels): `61.2,0.0271,38.8,0.225,0.21,0.0105,4.6,1.53,6.5` |

### Rounds of 2 and 3 streams inside the 16-row budget (`INK4060_SPEC_SMALL`; not set = `16` with the row class guard, since 2026-12-10)

Default: when the variable is not set, the mode in force is `16` if one row class for decode launches of 1..16 rows
is in force (section "Row class guard of the draft rules" below) and the master switch is off; else the mode is off.
`INK4060_SPEC_SMALL=0` = off (the rounds of before: 3 drafts for each stream). Before 2026-12-10 the switch was off
when it was not set. Cost of the default at `--chunk 1024`: 4,048,896 B (3.86 MiB) of row buffers from the KV pool,
about 624 pool tokens (the server test `tests/test_server_http.cpp` holds the loss at 656 tokens or less with the
MoE pair prefill of production). The numbers behind the default are after the section of
`INK4060_DRAFT_CONF_RULE` ("The two rules as defaults").

Measured in the pi-wave window c1 of 2026-12-09 (CLI fixed schedule, full model, source text, 8K context for each
stream, production flags; one run for each cell, 40..135 rounds for each setting).

| Switch (default) | Effect |
|---|---|
| `INK4060_SPEC_SMALL` (not set: `16` with the row class guard, else off) | `0`: off. `1`: the row class of each round is kept, so the output tokens do not change: a 3-stream round uses 4 + 4 + 4 drafts (15 rows) when the rule below finds a gain; 2-stream rounds do not change (8 rows is the limit of their class). `16`: budget of 16 rows: 2 streams use 7 + 7 drafts and 3 streams 5 + 4 + 4 drafts. With one row class for decode launches of 1..16 rows in force (the guard), `16` changes the speed only, the default (not set) is `16`, and `1` has the shapes of `16`. Without the guard, the default is off, `1` keeps its class rule (4 + 4 + 4, the meaning of `1` before 2026-12-10), and `16` set by name is used as given: 16 rows are then the kernel class of the 4-stream round, so **the output tokens of 2- and 3-stream rounds change** to those of that class. The budget of 16 rows that came from the default or from the promotion of `1` is checked again for each round against the runner (model, KV layout, device, CUDA graphs): without the guard there, the default gives the round of before and `1` gives its class rule (mode 1). The mode 1 itself has no guard: it keeps the row class of each round by its own rule. Without the row class, mode `1` keeps the class by the total row count of the round only. With CUDA graphs off (or the MoE trace), a launch below position 256 selects its global attention kernel by position and rows, so there mode `1` can change the output tokens (mode `1` without the row class is not a default and not the production configuration). Greedy rounds only; `INK4060_SPEC_DEPTH`, `INK4060_MULTI_NS`, `INK4060_ADAPT_ROWS` and `INK4060_NGRAM` rounds keep their rules. 1-stream steps keep the rule of today. Off under `INK4060_REFERENCE_KERNELS` and with a prefill chunk below 64. VRAM from the KV pool at `--chunk 1024`: `1` = 199,680 B (32 tokens: SWA backups of 5 rows for each stream); `16` = 4,048,896 B (3.86 MiB, about 624 tokens: SWA backups of 8 rows and 4 more Markov head rows). Counters: `ink4060_spec_small_mode`, `ink4060_spec_small_deep2_rounds_total`, `ink4060_spec_small_deep3_rounds_total`, `ink4060_spec_small_switches_total` |
| `INK4060_SPEC_SMALL_FAIR="fair,gain_in,gain_out,min_rounds,dwell"` (`0.05,0.04,0.01,4,2`) | Rule of the deep shape (`spec_small_plan`): used at once when its model time is not above the time of the round of today (the case of `16` with the kernels of today); else when, for `dwell` consecutive rounds, every stream has `min_rounds` rounds of evidence, keeps `1 - fair` of its expected rate and all streams together gain `gain_in` |
| `INK4060_SPEC_SMALL_COST="k8b,k8r,k15b,k15r,k16,c16b,c16r,c16hi,stream,ctx,deep"` | Time model in ms (`SmallCostModel`): base and row cost of 2..8 rows and of 9..15 rows, the 16-row round, base and row cost with `INK4060_ROWCLASS16=1` (to 8 rows and above), each more stream, 1000 context tokens of a stream, each stream with more than 4 rows. The defaults with `INK4060_ROWCLASS16` (`c16b`, `c16r`, `c16hi`, `stream`, `deep` = 21.48, 2.385, 1.65, 2.78, 0.65) are a fit to the rounds of the deployed build of 2026-12-09 (wave 4 `w4-drule` window w1; largest error 1.8 ms); the other defaults = the measured points below. Measure again when the kernels of a class change |
| `INK4060_SPEC_SMALL_FIX=<digits>`, `INK4060_SPEC_TRACE=<file>`, `INK4060_DRAFT_CONF=1` | Measurement only. Fixed draft counts, one digit for each stream, for rounds of that stream count (`7`: 1-stream steps with 7 drafts). Trace: one line for each greedy stream-round (`R streams index state position drafts accepted round_ms time_ms`). With the trace, `INK4060_DRAFT_CONF=1` adds the top-1 probability of the drafter at each draft position of a 1-stream step (lines `C`; about 9 ms of host time for each step) |

Round times of window c1 (ms for each round; tokens for each round depend on the text):

| Shape | Rows | Kernels of today | `INK4060_ROWCLASS16=1` |
|---|---|---|---|
| 1 stream, 1 / 2 / 3 / 4 / 5 / 6 / 7 drafts | 2..8 | 30.0 / 35.7 / 40.7 / 46.2 / 51.4 / 56.1 / 61.9 | - / - / 31.9 / - / 38.1 / - / 42.7 |
| 2 streams, 3 + 3 (today) | 8 | 64.6 | 44.9 |
| 2 streams, 4 + 4 / 5 + 5 | 10 / 12 | not run (9..15 row class) | 49.0 / 52.3 |
| 2 streams, 7 + 7 | 16 | 58.2 (16-row class) | 58.6 |
| 3 streams, 3 + 3 + 3 (today) | 12 | 74.7 | 55.2 |
| 3 streams, 4 + 3 + 3 / 4 + 4 + 3 / 4 + 4 + 4 | 13 / 14 / 15 | 77.7 / 84.3 / 87.5 | - / - / 62.7 |
| 3 streams, 5 + 4 + 4 | 16 | 64.2 (16-row class) | 64.7 |

- Class kept, kernels of today: a row of the 9..15 row class costs 4.3 ms (FP32 expert kernels). 4 + 4 + 4 drafts
  gave 131.6 tok/s against 142.0 with 3 + 3 + 3 on this text; with the acceptance of the pi session (0.89 for each
  position) the computed gain is +1 %. So `1` alone is not a gain; the rule keeps the round of today on such text.
- `16` with the kernels of today: 2 streams 102.1 -> 141.0 tok/s (+38 %), 3 streams 136.5 -> 159.9 tok/s (+17 %) on
  this text (4.3 accepted drafts of 7). The 16-row round is shorter than the 8-row and the 12-row round of today.
- Token identity (fixed schedule, full model): `1` against the production CLI: 3 streams with 12..15 rows 712 / 913 /
  900 tokens equal; 1-stream steps with 1..7 drafts 1,792 tokens equal. `INK4060_ROWCLASS16=1` with and without the
  switch: 2 streams 1,281 / 1,332 tokens equal, 3 streams 639 / 713 / 700 tokens equal. Mini model:
  `tests/test_e2e_mini.cu` GATE 3d (3 x 5 rows against the 3 x 4 row round; 2 x 8 and 6 + 5 + 5 rows against the
  4 x 4 row round: tokens and taps).

Row classes: the total row count of a fused round selects kernel families with other arithmetic (2..8 rows: batched
GEMV for the dense linears; 9 rows or more: tensor-core GEMM; MoE on the tensor-core kernels from
`INK4060_MOE_M16_MIN_ROWS` rows). A token is always the token that the verify model gives for the row class of its
round. With the switch on and the class kept, each row has the bits that it has in the `n x 4` row round of today:
rounds above 16 rows run the row-dot and the loop-gate launches in two halves of at most 16 rows, because these
launchers select other kernels above 16 rows (`tests/test_e2e_mini.cu` GATE 3d compares tokens and taps of rounds
with 5..8 rows for each stream with the 4-row rounds, on the mini model). The drafter with 4..7 drafts in fused
rounds has no test without the full model. The draft position counters of `/metrics`
(`ink4060_dspark_pos<k>_proposed_total`, `_tested_total`, `_accepted_total`, `ink4060_dspark_rounds_drafts<d>_total`)
are always on.

### Verify rows from the confidence of the drafter (`INK4060_DRAFT_CONF_RULE`; not set = `3` with the row class guard, since 2026-12-10)

Default: when the variable is not set, the bits in force are `3` if one row class for decode launches of 1..16 rows
is in force (section "Row class guard of the draft rules" below) and the master switch is off; else the rule is off.
`INK4060_DRAFT_CONF_RULE=0` = off (the draft counts of before). Before 2026-12-10 the rule was off when the variable
was not set. The rule takes no VRAM for buffers. It makes more decode graph shapes, and each live graph holds about
7.3 MiB of VRAM outside the KV pool; the byte budget of the graphs limits them (see "The two rules as defaults").

Measured in the wave 4 windows w1 and w2 of agent `w4-drule` (2026-12-09 / 10, full model, CLI fixed schedule,
production flags, 20K context for each stream).

| Switch (default) | Effect |
|---|---|
| `INK4060_DRAFT_CONF_RULE` (not set: `3` with the row class guard, else off) | Bits (`1`..`7`; bit 2 is in the next row). `0`: off. `1`: a greedy 1-stream step drafts the 7 tokens of the block and the verify launch gets the first k drafts with the most expected tokens for each ms (`conf_draft_count`). `2`: a greedy round of 2 or 3 streams gets, for each stream, the first drafts that pay for their rows (`conf_trim_round`; odd draft counts or all drafts of the stream), from the drafts of the shape that the rule of the round chose (with `INK4060_SPEC_SMALL=1`: 7 + 7 and 5 + 4 + 4). `3`: both. The confidence of a draft position is 1 / sum of exp(v - max) over the block maxima that the Markov head top-1 kernel writes (one value for each 32 vocabulary rows): no kernel change and no VRAM; each draft position has its own part of the top-1 scratch, and the host reads the parts through a pinned buffer of 0.7 MB. Off under `INK4060_REFERENCE_KERNELS` and without the row class guard (the row counts that the rule makes must be one row class): each value of the switch, also one set by name, is 0 when the guard does not hold, at start by the process switches and for each step or round by the runner. The shape counter `ink4060_spec_round_shapes` counts a round with the rule one time, with the rows after the trim. Rounds of 4 streams, sampling streams, `INK4060_SPEC_DEPTH`, `INK4060_MULTI_NS`, `INK4060_ADAPT_ROWS`, `INK4060_NGRAM` and lookup rounds keep their rules. Counters: `ink4060_draft_conf_rule`, `ink4060_draft_conf_steps_total`, `ink4060_draft_conf_drafts_cut_total`, `ink4060_draft_conf_fused_stream_rounds_total`, `ink4060_draft_conf_fused_drafts_cut_total` |
| `INK4060_DRAFT_CONF_RULE` bit 2 (`4`..`7`; not in the default `3`) | A greedy round of 4 streams gets, for each stream, 1 or 3 of its 3 drafts (`conf_trim_round4`): a stream goes from 1 to 3 drafts while that raises the expected tokens for each ms of the round. The round stays inside 16 rows and has 8, 10, 12, 14 or 16 rows (16 row count tuples at most). The drafter makes its 12 drafts as before; only the verify rows change. Needs the row class guard, as the other bits; the same output tokens. No VRAM for buffers; the round has more verify graph shapes (see the graph byte budget). Counters: the two `ink4060_draft_conf_fused_*` counters also count the streams of 4-stream rounds |
| `INK4060_DRAFT_CONF4_COST="base,row"` (`28.0,1.81`) | 4-stream round time in ms for bit 2: base + row x verify rows + the `ctx` item of `INK4060_DRAFT_CONF_COST` x 1000 context tokens of all streams. Values: deployed build of 2026-12-10, full model, CLI fixed schedule at 4 x 20K: rounds of 8 / 10 / 12 / 16 rows 49.0 / 54.3 / 58.2 / 64.1 ms |
| `INK4060_DRAFT_CONF_CAL="a0,...,a8"` | Acceptance of a draft position at the confidence values 0, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999, 1 (a line between them). Defaults = the fit of window w2 (3,065 tested positions, code and pi text): `0.080,0.254,0.351,0.591,0.640,0.779,0.876,0.938,0.993` |
| `INK4060_DRAFT_CONF_COST="base,row,ctx"` (`22.0,2.36,0.0271`) | 1-stream step time in ms with 7 drafts made: base + row x verify rows + ctx x 1000 context tokens (window w1). Rounds of 2 and 3 streams use `SmallCostModel` |

- Same output: tokens of the mixed schedule 4 -> 3 -> 2 -> 1 at 4 x 20K (2 code texts, 2 pi texts; 820 / 1,640 /
  2,460 / 3,280 tokens) are equal for plain greedy decode steps, the rules of main (production CLI) and
  `INK4060_SPEC_SMALL=1` + `INK4060_DRAFT_CONF_RULE=3` (8,200 tokens, window w2). `--test-dspark` L2: 4 of 4 exact.
- Time for each token in the same runs, new rules against the rules of main: 1 stream -4.9 %, 2 streams -23.4 %,
  3 streams -6.9 %, 4 streams -0.1 % (not changed by the switches). One run for each side.
- The kernel dependency: the confidence needs the block maxima of all vocabulary blocks from the top-1 kernels.

### The two rules as defaults (2026-12-10)

Final exe (build `nl-integ9-h2` of `c9485b7`, server `737E4EB3`) against the production exe of before (build
`nl-integ8`, server `48CF926F`), measured by agent integ9 on 2026-12-10 with the HTTP measure (README section 2.0:
HTTP replay on the test port, loopback client, cold, new server and new SSD cache directory for each run; A = exe
`48CF926F` with its start command, B = exe `737E4EB3` with the new start command = A + `INK4060_SPEC_SMALL=1`
`INK4060_DRAFT_CONF_RULE=3`; order A B B):

| Session | Value | A | B run 1 | B run 2 | B against A |
|---|---|---|---|---|---|
| pi `sub` (67 requests, contexts 12K..50K; window w1) | Wall s | 281.73 | 266.33 | 266.45 | -5.4 % |
| | Decode s (server sum) | 165.98 | 152.41 | 152.59 | -8.1 % |
| | Prefill s (server sum) | 51.18 | 49.47 | 49.45 | -3.4 % |
| | Turns with another text than A | - | 0 of 67 | 0 of 67 | |
| pi `sub-long` (contexts up to 176K active; window w2) | Wall s | 448.39 | 432.76 | 433.16 | -3.4 % |
| | Decode s (server sum) | 197.86 | 186.18 | 186.63 | -5.8 % |
| | Turns with another text than A | - | 0 of 67 | 0 of 67 | |

Parts of the gain (other exes, exploration; HTTP replay, same measure). Agent `w4-integ` on the candidate exe of
`c754201` (pi session `sub`, 67 turns, production configuration, 2 runs for each side):

| Side | Wall time of the session (2 runs) | Turns that differ |
|---|---|---|
| Production exe (build `nl-integ8`) | 281.8 / 281.7 s | - |
| Candidate, the two rules off | 274.5 / 274.1 s | - |
| Candidate, `INK4060_SPEC_SMALL=1` + `INK4060_DRAFT_CONF_RULE=3` (= the defaults of today) | 267.1 / 267.3 s | 0 of 67 |

pi `sub-long`, exe of `6c9774e` (integ9 window e1, 1 run each, A from an earlier batch): 449.5 / 448.9 s; rules off
438.5 s; rules on 432.9 s.

- Same output: 0 of 67 turns differ with the rules on; the CLI fixed schedule gives 20,486 equal tokens; level L2 of
  the quality gate is exact with the rules.
- VRAM from the KV pool: 3.86 MiB (about 624 pool tokens) for the row buffers of the deep rounds
  (`INK4060_SPEC_SMALL`). The confidence rule takes no buffer. The buffers and the pool sizing follow the process
  switches only (`ModelRunner::spec_small_env()`), which assume the start configuration of production. A server
  whose runner has no row class by its start configuration (`--kv-quant` without `-g3`, `--host-kv-mib`,
  `--no-graph`, another model or device) has the rules off for each round and still pays the 3.86 MiB (about 624
  pool tokens) and has the row buffers. `INK4060_SPEC_SMALL=0` gives them back.
- Graph shapes: the rules make more decode graph shapes. The key of a fused verify graph has the slot tuple and the
  row count of each stream. The confidence trim keeps 1, 3, 5 or 7 drafts (or all drafts) for each stream, so a
  2-stream round has up to 16 row count pairs with the shape 7 + 7 and a 3-stream round up to 27 tuples with
  5 + 4 + 4, for each slot tuple. Before, a stream count had one shape for each slot tuple. One live graph holds
  about 7.3 MiB of VRAM outside the KV pool, in the headroom, and the count limit alone lets 40 fused verify graphs
  live (about 290 MiB).
- Byte budget of the graphs: so, when a rule is in force and `INK4060_GRAPH_CACHE_MIB` is not set, the byte budget
  in force is 120 MiB (16 graphs), the value that production sets by name. `INK4060_GRAPH_CACHE_MIB=0` removes the
  budget (not measured with the rules on; do not use it on a 16 GB card with 4 streams). The budget is not taken out
  of the KV pool (only with `INK4060_GRAPH_CACHE_CHARGE=1`).
- Cost of the graph captures with the budget of 120 MiB (measured on the HTTP replay by agents `w4-integ` and
  integ9: pi sessions with rounds of 2, 3 and 4 streams, production start command, 2 runs of `sub` for each side):

| Session | Side | Graph captures (capture time) | Lowest free VRAM | Wall time | Failed requests |
|---|---|---|---|---|---|
| pi `sub` (67 requests; about 1,880 / 850 / 590 / 160 rounds of 1 / 2 / 3 / 4 streams) | rules on | 479 / 448 (1,742 / 1,617 ms) | 475 / 479 MiB | 267.1 / 267.3 s | 0 |
| pi `sub` | rules off | 166 / 144 (489 / 363 ms) | 521 / 463 MiB | 274.5 / 274.1 s | 0 |
| pi `sub-long` (contexts 37K..69K) | rules on | 446 (1,631 ms) | 501 MiB | 432.9 s | 0 |
| pi `sub-long` | rules off | 150 (392 ms) | 553 MiB | 438.5 s | 0 |
| pi `sub`, final exe `737E4EB3` (window w1) | rules on (B, 2 runs) | 462 / 474 (1,654 / 1,758 ms) | 447 / 469 MiB | 266.33 / 266.45 s | 0 |
| pi `sub`, exe `48CF926F` (window w1) | rules of before (A, 1 run) | 182 (631 ms) | 475 MiB | 281.73 s | 0 |
| pi `sub-long`, final exe `737E4EB3` (window w2) | rules on (B, 2 runs) | 445 / 444 (1,653 / 1,615 ms) | 437 / 465 MiB | 432.76 / 433.16 s | 0 |
| pi `sub-long`, exe `48CF926F` (window w2) | rules of before (A, 1 run) | 164 (581 ms) | 477 MiB | 448.39 s | 0 |

  So the rules make about 3 times the captures (about 1.2 s more for each session). This cost is inside the gain
  (the wall time is 5.6..7.4 s shorter with the rules on), and no capture failed. Not measured: a session that
  stays in rounds of 2 and 3 streams with many slot tuples for a long time (the miss rate of the 16 graphs can then
  be higher than in these sessions), and a run with no byte budget.
- Off values: `INK4060_SPEC_SMALL=0` and `INK4060_DRAFT_CONF_RULE=0`. Each one alone is valid. The master switch
  turns both off.
- The rows of the candidates of `c754201` and `6c9774e` are parts of the gain; the A / B of the final exe is the
  first table of this section. Measure again when the kernels of a row count change.

### Row class guard of the draft rules

The two rules change the row count of decode launches. The output tokens stay those of plain greedy decode only if
a row has the same bits for each row count (1..16), each row index and each stream count of its launch. One
function answers "one row class for decode launches of 1..16 rows is in force": `row_class_split` /
`one_row_class` in `src/engine/row_class.hpp` (inputs: `RowClassInputs`; host test `tests/test_draft_policy.cpp`).
`ModelRunner` fills the inputs at two times:

- At start, from the process switches only (`ModelRunner::one_row_class_env()`): this sets the default of
  `INK4060_SPEC_SMALL`, the promotion of `1` to the budget of 16 rows, `INK4060_DRAFT_CONF_RULE`, and so the row
  buffers that come out of the KV pool. **The value is read one time.** A run-time override of a test hook
  (`set_rowclass16_override`, `set_attn_tc_decode_override`, `set_reference_kernels_override`) that changes later
  is not seen.
- For each runner, at its `init()` (`ModelRunner::one_row_class()`): the same switches and the start configuration
  (model tensors, KV layout, device). CUDA graphs and the MoE trace are read at each call. The drafter asks this
  value for each step and round: without the guard, `INK4060_DRAFT_CONF_RULE` from the environment and the default
  of `INK4060_SPEC_SMALL` are off for that round, and `INK4060_SPEC_SMALL=1` that was promoted to the budget of 16
  rows has its class rule (mode 1: 4 + 4 + 4). `INK4060_SPEC_SMALL=16` set by name has no guard. The start line of
  the server names the first input that splits the class.

Inputs that split the class (the guard is then false):

| Input | Why it splits |
|---|---|
| `INK4060_REFERENCE_KERNELS` (not 0) | All fast paths are off, the row class with them |
| `INK4060_ROWCLASS16=0`, `set_rowclass16_override(0)` | Dense linears, experts and the loop gate select FP32 kernels by row count (1 row, 2..8, 9..15, 16) |
| `INK4060_MOE16=verify` or `prefill` | The experts keep the FP32 kernels below 16 rows (the row class moves them only inside the `m16` family) |
| `INK4060_ATTN_TC_DECODE` even, `0`, negative or not a number | Global attention on the FP32 kernels, which are selected by row count (1 row, 2..8 rows) |
| `INK4060_ATTN_FAST=0` | Turns the tensor-core global attention off (a condition of its launch rule) |
| `INK4060_SINGLE_GRAPH=0`; `INK4060_MULTI_VERIFY_GRAPH` other than `0` and `1`; CUDA graphs off (`--no-graph`, `set_cuda_graph(false)`); the MoE trace | Verify launches then have host positions, and such a launch uses the FP32 global attention kernel when it ends before position 256. The kernel of a position then follows the row count of its launch |
| Global KV layout other than k3v3 (`--kv-quant` without `-g3`); a host KV slab; heads other than 3 for each KV head; a device other than compute capability 8.9 | Each one is a condition of the tensor-core global attention (`attn_fast_ok`): without it the FP32 kernels run |
| Dense tensors (attention projections, output projection, unembed) that are not `Q6_G32` | `Q8_G32` uses the FP32 GEMV for 1..8 rows and a tensor-core kernel above (the row class does not change it) |
| MXFP8 experts | 1-row decode kernels of their own |
| Hidden size or gate rank not a multiple of 8, gate rank above 128 | The loop gate then selects kernels by row count (above 8 rows) |

Switches that do not split the class (not inputs of the guard):

| Switch | Why the bits of a row stay the same for each row count |
|---|---|
| `INK4060_DENSE_M16=0` | Each decode launch of 1..16 rows then uses the 64x64-tile kernel (with the row class on, the m16 group launch and the FP32 GEMV are not used): one kernel for each row count, the kernel that the unembed has in each configuration, with the bits of the m16 tiles (table "Kernel paths") |
| `INK4060_MOE_M16_MIN_ROWS` | With the row class on, `moe_use_m16` and `moe_tc_min_rows` do not read it: the m16 family serves each row count |
| `INK4060_ATTN_TC_DECODE` = `1`, `3`, `5` | Tensor-core path on with other operand forms: each mode gives a row the same bits for each row count (`tests/test_attn_global_fast.cu` runs 7, 1, 3, 5). The bits differ between modes, not between row counts |
| `INK4060_ATTN_TC_NTILE` | Same output bits as the row-tile kernels (same test) |
| `INK4060_ROW1` | The 1-row unembed route has the bits of the 64x64-tile kernel (`tests/test_rowclass.cu`) |
| `INK4060_LOCAL_NARROW`, `INK4060_LOCAL_SPLIT`, `INK4060_LOCAL_RPB`, `INK4060_SOLO_LOCAL_FAST` | Layouts of the local verify attention with the bits of the reference kernel (`tests/test_decfix_round.cu`) |
| `INK4060_SOLO_FUSED` | Body of the fused round for one stream: same bits as the single-stream body (GATE 3d of `tests/test_e2e_mini.cu`) |
| `INK4060_DECFIX`, `INK4060_D10`, `INK4060_MOE2`, `INK4060_MOE_M16_TAB`, `INK4060_MOE_M16_LUT` / `_GY` / `_UF` / `_NT`, `INK4060_DENSE_SMEM`, `INK4060_MULTI_FUSE` | Fast paths and launch merges with the bits of the path that they replace (first tables of this file) |
| `INK4060_KDENSE`, `INK4060_KMOE` | FP32 kernels of the classes of `INK4060_ROWCLASS16=0`: a decode launch does not reach them with the row class on (they serve prefill tails and the drafter) |
| `INK4060_SPEC_ROWS32`, `INK4060_SPECK`, `INK4060_DENSE_PF`, the prefill switches | Launches of 17 rows or more, or prefill chunks: not decode launches of 1..16 rows |
| `INK4060_MULTI_VERIFY_GRAPH=0` | Eager fused rounds with device step meta: the kernel paths of the graph |
| The drafter switches (`INK4060_DSPARK_*`, `INK4060_DRAFT_BATCH`, `INK4060_DRAFT_MULTI_GRAPH`) | The drafter selects draft tokens only; the verify model gives each output token |

Limits of the guard: (1) it does not see a failed shared-memory request of the tensor-core attention kernel (the
kernel then prints one line on stderr and the FP32 kernels run); (2) one exception exists with and without the
rules: a verify block of 1 row runs eagerly and uses the FP32 global attention kernel below position 256 (the rules
make no such block: each step has at least 1 draft); (3) a test that changes an override after the start must give
the drafter its rule values itself (`set_spec_small`, `set_conf_rule`: no guard); (4) the guard reads the text of
`INK4060_ATTN_FAST` only: it does not see the test hook `set_attn_global_fast_override(0)`, which turns the
tensor-core global attention off; (5) the fixed shapes of the measurement tools (`INK4060_SPEC_SMALL_FIX`,
`set_small_override(2, ...)`) have no guard: a shape such as 7 + 7 on a runner without the row class changes the
output tokens (measurement only); (6) the row buffers and the pool cost follow the process switches at start, also
for a runner whose guard is false ("The two rules as defaults"); the byte budget of the graphs does the same.

Test of the drafter glue: `tests/test_drafter_mini.cu` (ctest `drafter_mini`) builds a `DSparkDrafter` on the
miniature model of `tests/mini_model.hpp` and compares the tokens of the rules 0..3, of the deep rounds and of the
defaults with plain greedy decode for 1..4 streams (one drafter there knows the first greedy tokens, so drafts are
accepted and rejected). It also compares the bytes and the drafts of the prefix checkpoints of the drafter for the
`INK4060_TURN_FAST` masks 0, 7 and 15.

## Older switches (not changed by the integrations)

These are tuning, diagnostic and fallback switches of the code before the node work. The master switch does not
change them, and they have no launch counter of their own.

| Switch (default) | Effect |
|---|---|
| `INK4060_MULTI_FUSE=<mask>` (31; production sets 31) | Fused launches of a multi-stream round: 1 K/V ShortConv, 2 rel table, 4 local attention, 8 attention-out ShortConv, 16 MLP ShortConv; `0`: no fused launch |
| `INK4060_MULTI_VERIFY_GRAPH` (1) | `0` / `2`: multi-stream verify runs eagerly (see `multi_verify_graph_mode` in `src/engine/model_runner.cpp`) |
| `INK4060_SINGLE_GRAPH` (on) | `0`: single-stream decode and verify run eagerly |
| `INK4060_DRAFT_BATCH` (on), `INK4060_DRAFT_MULTI_GRAPH` (on) | `0`: per-stream drafter layers / eager multi-stream draft |
| `INK4060_MULTI_NS` (3) | Drafts for each stream in a fused round (1..3; up to the depth of `INK4060_SPEC_DEPTH`) |
| `INK4060_ADAPT_ROWS` (off), `INK4060_NGRAM` (off) | `1`: per-stream draft lengths 1..3 / prompt-lookup drafts |
| `INK4060_MOE16` (m16), `INK4060_MOE_M16_MIN_ROWS` (16) | MoE kernel family of multi-row verify (`verify`, `prefill`) and the smallest row count for the m16 kernels (`INK4060_ROWCLASS16=1` selects the m16 kernels for each row count). `INK4060_MOE16` other than `m16` turns the two draft rules off (row class guard) |
| `INK4060_MOE_M16_LUT` (on), `INK4060_MOE_M16_GY` (0), `INK4060_MOE_M16_UF`, `INK4060_MOE_M16_NT` | Tuning of the m16 MoE kernels (table decode, grid rows, load-ahead groups, threads) |
| `INK4060_LOCAL_RPB` (4) | Rows for each block of the fast local attention |
| `INK4060_DISABLE_SM120_FP4` (off) | `1`: no native FP4 path on compute capability 12.0 |
| `INK4060_ROUND_PROFILE`, `INK4060_MULTI_PROF`, `INK4060_SCHED_TRACE`, `INK4060_HASH_SITES`, `INK4060_HASH_TRACE`, `INK4060_POISON`, `INK4060_GRAPH_AUDIT`, `INK4060_GRAPH_DOT`, `INK4060_MULTI_REPEAT` (all off) | Diagnostics (profiles, traces, hashes, graph dumps) |
| `INK4060_NO_OPEN` (off) | `1`: the server does not open the browser |

## Drafter KV window (`--dspark-kv-window`, production `16384` since the batch of 2026-12-08)

A start option, not an environment switch. The drafter keeps the layer-1 KV of the last N tokens of each sequence. A
passage that the model copies from more than N tokens back gets a low draft acceptance (measured: 1.463 -> 2.869 of 3
accepted drafts for each round on a text with the copy source about 9,930 tokens back). Cost: 22.5 MiB of the pool
reserve for each 4,096 tokens of window (about 3,545 pool tokens with `k4v4-g3`), and about 0.3 ms of drafter time for
each round. Values and measurements: `docs/PROD_CANDIDATE_CONFIG.md`.
