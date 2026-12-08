# Fast-path switches and launch counters

All fast paths of the first two tables give the same output bits as the path that they replace. The one path
that changes output bits has its own table ("Paths that change output bits") and is off by default. Each path has
an environment switch (read one time, at the first use) and a launch counter. The master switch `INK4060_REFERENCE_KERNELS=1` (a value that is not
0) forces the reference path of every kernel fast path and wins over each switch and each run-time override.

The counters are printed by the CLI in the `[LAUNCH-COUNT]` line (`name=value`) and by the server in `/metrics`
(`ink4060_<name>_launches_total`; `_rounds_total` for `dspark_ingest_batch`, `_pairs_total` for `moe_pf_batch`). The list is in
`src/engine/launch_counters.hpp`. A CUDA graph capture counts one time; a graph replay does not count. A counter
that stays 0 while its path is selected shows a fallback (shape, alignment or device not supported).

## Kernel paths

| Path | Phase | Switch (default) | Off value gives | Counter | Off under master switch |
|---|---|---|---|---|---|
| Fast global k3v3 decode / verify attention | decode | `INK4060_ATTN_FAST` (on) | `0`: reference kernels | `attn_global_fast` | yes |
| Decode-round fast paths: bit 0 local attention, bit 1 KV write multi, bit 2 MoE scale table | decode | `INK4060_DECFIX=<mask>` (7) | `0`: reference launches | `decfix_local_attn`, `decfix_kv_multi`, `decfix_moe_tab` | yes |
| Local verify attention layout (wide V2) | decode | `INK4060_LOCAL_SPLIT` (3) | `2`: previous wide kernel; `1` / `0`: split / unsplit | `decfix_local_wide2` | yes (through `INK4060_DECFIX`) |
| MoE m16 scale table selection | decode | `INK4060_MOE_M16_TAB=<mask>` (9) | `0`: no table | `decfix_moe_tab` | yes |
| Small-kernel chain: bit 0 rel table, bit 1 router top-k / MoE plan / combine, bit 2 AttnRes, bit 3 fused verify launches, bit 4 prefill loop gate | decode and prefill | `INK4060_D10=<mask>` (31) | `0`: reference launches | `d10_rel`, `d10_moe`, `d10_ar`, `d10_fuse`, `d10_pf_gate` | yes |
| Prefill reference selection (staged global attention, table decode in MoE prefill, and the newer attention and MoE prefill paths below; not the dense GEMM) | prefill | `INK4060_PREFILL_REFERENCE` (off) | `1`: reference prefill kernels | `prefill_staged_attn`, `prefill_lut_moe` | yes (forced on) |
| Interleaved global prefill attention | prefill | `INK4060_PREFILL_ATTN_IL` (on) | `0`: cp.async-staged kernel | `prefill_il_attn` (also counted in `prefill_staged_attn`) | yes |
| Staged local (SWA) prefill attention | prefill | `INK4060_LOCAL_PF_STAGED` (on) | `0`: previous tensor-core kernel | `prefill_staged_local` | yes |
| Wide MoE prefill kernel: bit 0 NF3, bit 1 NVFP4, bit 2 two-pair fragment decode | prefill | `INK4060_MOE_PF_WIDE=<mask>` (7) | `0`: 128-thread table-decode kernels; `3`: wide kernel with the one-pair decode | `prefill_wide_moe`, `prefill_dec4_moe` (bit 2) | yes |
| Relative bias made in the prefill attention kernels (no rel table launch): bit 0 local visits (staged local kernel), bit 1 global visits (interleaved global kernel) | prefill | `INK4060_REL_INLINE=<mask>` (1: local only) | `0`: rel table launch (`INK4060_D10` bit 0 selects its kernel) | `prefill_rel_inline` | yes |
| Transposed remainder tile in MoE prefill: bit 0 NF3, bit 1 NVFP4 | prefill | `INK4060_MOE_PF_TR=<mask>` (0) | `0`: no transposed tile (default) | `prefill_tr_moe` | yes |
| Wide-tile dense Q6 GEMM (single and grouped launch), rows > 16 | prefill, drafter, decode rounds with 17..32 rows | `INK4060_DENSE_PF` (on) | `0`: 64x64-tile kernel | `dense_pf_wide` | yes |
| Dense m16 tiles / shared-memory staging, rows 2..16 | decode | `INK4060_DENSE_M16`, `INK4060_DENSE_SMEM` (on) | `0`: 64x64-tile kernel / direct loads | none | no (older paths, not changed) |
| Drafter fast block attention | drafter | `INK4060_DSPARK_ATTN_FAST` (on) | `0`: reference kernel | `dspark_attn_fast` | yes |
| Drafter Markov top-1 fast kernel; persistent kernel with one reduce launch | drafter | `INK4060_DSPARK_MARKOV_FAST` (on), `INK4060_DSPARK_MARKOV_PERSIST` (on) | `0`: reference kernel / per-group kernel | `dspark_markov_fast` (one counter for the two) | yes |
| Drafter 32-row Q6 kernel (N <= 4096, K >= 8192: the `down` projection) | drafter | `INK4060_DSPARK_LINEAR_M32` (on) | `0`: dense prefill launcher | `dspark_linear_m32` | yes |
| Batched MoE prefill of two streams (one plan + W13 + W2 + combine for the chunks of two prefilling streams; scheduler pairs the jobs, `src/server/prefill_pairing.hpp`). Extra scratch VRAM 63.0 MiB at chunk 1024 with DSpark, taken from the KV pool (9,936 tokens measured at equal free VRAM) | prefill, 2 or more streams | `INK4060_MOE_PF_BATCH` (**off**) | not `1`: one call for each stream (default). A non-zero `INK4060_MOE_PF_TR` also turns it off | `moe_pf_batch` (unit `pairs`); `/api/status` `sched.prefill_pair_steps`, `prefill_pair_fallbacks` | yes |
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

Other fields of `sched.host` (no switch): `prepare_ms_sum`, `run_ms_sum`, `tap_ms_sum`, `commit_ms_sum`, `ckpt_ms_sum`,
`dspark_ckpt_ms_sum`, `pump_ms_sum` (scheduler thread, around the prefill steps); `embed_*`, `pair_enqueue_ms_sum`,
`pair_sync_ms_sum`, `single_enqueue_ms_sum`, `single_sync_ms_sum` (runner calls: host time to the last launch, then the
wait for the GPU).

## Paths that change output bits (off by default)

| Path | Phase | Switch (default) | Values | Counter | Off under master switch |
|---|---|---|---|---|---|
| Tensor-core global verify attention (`attn_k3v3_global_verify_tc_kernel`): Q K^T and P V on BF16 tensor cores | decode: all global verify launches (1..8 rows: fused rounds, single-stream verify blocks) and the single-token decode step; prefill launches of 1..8 rows that end at position 256 or later (`pos0 + rows >= 256`) | `INK4060_ATTN_TC_DECODE` (**off**) | bit 0 = on, bit 1 = Q as a BF16 pair, bit 2 = P as a BF16 pair: `1` fastest, `7` smallest deviation; an even value, `0` or a negative value = off | `attn_tc_decode` | yes |

With the switch off (default) the output bits are those of the tables above. With the switch on, the result of a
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

## Scheduler paths (not kernel paths; the master switch does not change them)

| Path | Switch (default) | Off value gives | Counter |
|---|---|---|---|
| Asynchronous SSD restore of a cache hit | `INK4060_RESTORE_ASYNC` (on) | `0`: synchronous cache acquire on the scheduler thread | `/api/status` `sched.async_restores`, `sched.restore_sync_fallbacks`, `sched.restore_preempts` |
| Per-stream output queue (stream bytes are sent by the connection thread) | none | - | `ink4060_stream_slow_client_cancels_total` |
| Fused rounds free prefix-cache blocks | `INK4060_FUSE_EVICT` (on) | `0`: no eviction by fused rounds (A/B only) | `sched.fused_evict_blocks` |
| Fused-path rules | `INK4060_SCHED_LEGACY` (off) | `1`: old rules (A/B only) | - |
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

The production candidate configuration (MoE pair prefill with a lower headroom) is in `docs/PROD_CANDIDATE_CONFIG.md`.

## Older switches (not changed by the integrations)

These are tuning, diagnostic and fallback switches of the code before the node work. The master switch does not
change them, and they have no launch counter of their own.

| Switch (default) | Effect |
|---|---|
| `INK4060_MULTI_FUSE=<mask>` (31; production sets 31) | Fused launches of a multi-stream round: 1 K/V ShortConv, 2 rel table, 4 local attention, 8 attention-out ShortConv, 16 MLP ShortConv; `0`: no fused launch |
| `INK4060_MULTI_VERIFY_GRAPH` (1) | `0` / `2`: multi-stream verify runs eagerly (see `multi_verify_graph_mode` in `src/engine/model_runner.cpp`) |
| `INK4060_SINGLE_GRAPH` (on) | `0`: single-stream decode and verify run eagerly |
| `INK4060_DRAFT_BATCH` (on), `INK4060_DRAFT_MULTI_GRAPH` (on) | `0`: per-stream drafter layers / eager multi-stream draft |
| `INK4060_MULTI_NS` (3) | Drafts for each stream in a fused round (1..3) |
| `INK4060_ADAPT_ROWS` (off), `INK4060_NGRAM` (off) | `1`: per-stream draft lengths 1..3 / prompt-lookup drafts |
| `INK4060_MOE16` (m16), `INK4060_MOE_M16_MIN_ROWS` (16) | MoE kernel family of multi-row verify (`verify`, `prefill`) and the smallest row count for the m16 kernels |
| `INK4060_MOE_M16_LUT` (on), `INK4060_MOE_M16_GY` (0), `INK4060_MOE_M16_UF`, `INK4060_MOE_M16_NT` | Tuning of the m16 MoE kernels (table decode, grid rows, load-ahead groups, threads) |
| `INK4060_LOCAL_RPB` (4) | Rows for each block of the fast local attention |
| `INK4060_DISABLE_SM120_FP4` (off) | `1`: no native FP4 path on compute capability 12.0 |
| `INK4060_ROUND_PROFILE`, `INK4060_MULTI_PROF`, `INK4060_SCHED_TRACE`, `INK4060_HASH_SITES`, `INK4060_HASH_TRACE`, `INK4060_POISON`, `INK4060_GRAPH_AUDIT`, `INK4060_GRAPH_DOT`, `INK4060_MULTI_REPEAT` (all off) | Diagnostics (profiles, traces, hashes, graph dumps) |
| `INK4060_NO_OPEN` (off) | `1`: the server does not open the browser |
