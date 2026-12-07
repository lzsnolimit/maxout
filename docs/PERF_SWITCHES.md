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
| MoE m16 scale table selection | decode | `INK4060_MOE_M16_TAB=<mask>` | `0`: no table | `decfix_moe_tab` | yes |
| Small-kernel chain: bit 0 rel table, bit 1 router top-k / MoE plan / combine, bit 2 AttnRes, bit 3 fused verify launches, bit 4 prefill loop gate | decode and prefill | `INK4060_D10=<mask>` (31) | `0`: reference launches | `d10_rel`, `d10_moe`, `d10_ar`, `d10_fuse`, `d10_pf_gate` | yes |
| Prefill reference selection (staged global attention, table decode in MoE prefill, and the newer attention and MoE prefill paths below; not the dense GEMM) | prefill | `INK4060_PREFILL_REFERENCE` (off) | `1`: reference prefill kernels | `prefill_staged_attn`, `prefill_lut_moe` | yes (forced on) |
| Interleaved global prefill attention | prefill | `INK4060_PREFILL_ATTN_IL` (on) | `0`: cp.async-staged kernel | `prefill_il_attn` (also counted in `prefill_staged_attn`) | yes |
| Staged local (SWA) prefill attention | prefill | `INK4060_LOCAL_PF_STAGED` (on) | `0`: previous tensor-core kernel | `prefill_staged_local` | yes |
| Wide MoE prefill kernel: bit 0 NF3, bit 1 NVFP4 | prefill | `INK4060_MOE_PF_WIDE=<mask>` (3) | `0`: 128-thread table-decode kernels | `prefill_wide_moe` | yes |
| Transposed remainder tile in MoE prefill: bit 0 NF3, bit 1 NVFP4 | prefill | `INK4060_MOE_PF_TR=<mask>` (0) | `0`: no transposed tile (default) | `prefill_tr_moe` | yes |
| Wide-tile dense Q6 GEMM (single and grouped launch), rows > 16 | prefill, drafter, decode rounds with 17..32 rows | `INK4060_DENSE_PF` (on) | `0`: 64x64-tile kernel | `dense_pf_wide` | yes |
| Dense m16 tiles / shared-memory staging, rows 2..16 | decode | `INK4060_DENSE_M16`, `INK4060_DENSE_SMEM` (on) | `0`: 64x64-tile kernel / direct loads | none | no (older paths, not changed) |
| Drafter fast block attention | drafter | `INK4060_DSPARK_ATTN_FAST` (on) | `0`: reference kernel | `dspark_attn_fast` | yes |
| Drafter Markov top-1 fast kernel; persistent kernel with one reduce launch | drafter | `INK4060_DSPARK_MARKOV_FAST` (on), `INK4060_DSPARK_MARKOV_PERSIST` (on) | `0`: reference kernel / per-group kernel | `dspark_markov_fast` (one counter for the two) | yes |
| Drafter 32-row Q6 kernel (N <= 4096, K >= 8192: the `down` projection) | drafter | `INK4060_DSPARK_LINEAR_M32` (on) | `0`: dense prefill launcher | `dspark_linear_m32` | yes |
| Batched MoE prefill of two streams (one plan + W13 + W2 + combine for the chunks of two prefilling streams; scheduler pairs the jobs, `src/server/prefill_pairing.hpp`). Extra scratch VRAM 63.0 MiB at chunk 1024 with DSpark, taken from the KV pool (9,928 tokens) | prefill, 2 or more streams | `INK4060_MOE_PF_BATCH` (**off**) | not `1`: one call for each stream (default) | `moe_pf_batch` (unit `pairs`); `/api/status` `sched.prefill_pair_steps`, `prefill_pair_fallbacks` | yes |
| Drafter batched ingest of the fused rounds (host code in `dspark.cpp`) | drafter | `INK4060_DSPARK_INGEST_BATCH` (on) | `0`: per-stream ingest loop | `dspark_ingest_batch` (rounds) | yes |

Routing rule without a switch: a single dense Q6 launch with rows <= 32 and N in 8192..16384 (drafter `gate` / `up`)
stays on the 64x64-tile kernel, because the wide tile is slower for that shape.

The wide MoE prefill kernel is not used by a launcher whose transposed-tile bit is set.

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

## Scheduler paths (not kernel paths; the master switch does not change them)

| Path | Switch (default) | Off value gives | Counter |
|---|---|---|---|
| Asynchronous SSD restore of a cache hit | `INK4060_RESTORE_ASYNC` (on) | `0`: synchronous cache acquire on the scheduler thread | `/api/status` `sched.async_restores`, `sched.restore_sync_fallbacks`, `sched.restore_preempts` |
| Per-stream output queue (stream bytes are sent by the connection thread) | none | - | `ink4060_stream_slow_client_cancels_total` |
| Fused rounds free prefix-cache blocks | `INK4060_FUSE_EVICT` (on) | `0`: no eviction by fused rounds (A/B only) | `sched.fused_evict_blocks` |
| Fused-path rules | `INK4060_SCHED_LEGACY` (off) | `1`: old rules (A/B only) | - |
