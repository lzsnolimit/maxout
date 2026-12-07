# Production candidate configuration (not deployed)

This file is the one place for the start configuration that the end-to-end A/B measures against the configuration
of today. Code defaults are not changed: the candidate is two start settings. It goes to production only after
the complete end-to-end A/B.

## Today (`D:\ink4060\run-18080.cmd`)

```
set INK4060_MULTI_FUSE=31
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 8192 --port 18080 --no-open --log-dir off --log-max-mb 0
```

No `--vram-headroom-mib`: the flag default 512 means a headroom of 215 MiB in the pool sizing.

## Candidate

```
set INK4060_MULTI_FUSE=31
set INK4060_MOE_PF_BATCH=1
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 8192 --vram-headroom-mib 152 --port 18080 --no-open --log-dir off --log-max-mb 0
```

| Setting | Today | Candidate | Why |
|---|---|---|---|
| `INK4060_MOE_PF_BATCH` | not set (off) | `1` | One MoE call for the chunks of two prefilling streams. Measured in situ (CLI): cold prefill of 4 x 72K 138.09 s -> 130.75 s (-5.3 %), token output identical |
| `--vram-headroom-mib` | not given (215 in force) | `152` | The pair prefill needs PAIR_MIB of scratch VRAM, and the sizing takes it out of the KV pool (-9,936 tokens at equal free VRAM). A headroom that is lower by the same amount keeps the pool at the size of today |

## The number 152

Sizing rule (`compute_auto_context_budget_for`, `src/server/http_server.cpp`):

```
reserve = local slots + scratch estimate + DSpark estimate + headroom  (+ pair scratch when INK4060_MOE_PF_BATCH=1)
pool    = floor((free VRAM after the weights - reserve - DSpark window) / block bytes) blocks of 16 tokens
```

- Pair scratch at chunk 1024 with DSpark: PAIR_BYTES bytes = PAIR_MIB MiB (`ModelRunner::moe_prefill_batch_extra_bytes`; the
  runner refuses to start when its allocation plan differs from this value).
- Equal pool needs headroom = 215 - PAIR_MIB = HEADROOM_EXACT MiB. The flag takes whole MiB.
- `152`: the reserve is PAIR_REST MiB (PAIR_REST_BYTES bytes) larger than today. One block is 104 KiB of KV, so the pool is that of
  today or one block (16 tokens) smaller. This is the candidate.
- `151`: the reserve is smaller than today by less than 1 MiB; the pool is that of today or up to 10 blocks (160 tokens)
  larger.
- Unit test: `test_context_budget_rule` in `tests/test_server_http.cpp` (free VRAM 2,600..2,760 MiB).

## What the candidate does with real VRAM

The pool does not change, and the scratch grows by PAIR_MIB MiB. So the server holds about 63 MiB more VRAM than today.
Measured before (WDDM analysis, 2026-12-07): about 679 MiB of VRAM are physically free beside the server of today;
with a reserve of 356..456 MiB for the system, 223..323 MiB are unused. The candidate uses about 63 MiB of them and
leaves about 160..260 MiB. The room for test programs beside the live server becomes smaller by the same 63 MiB.

## Side effects of the flag

- `--vram-headroom-mib` is also in the limit of the weight load: weights go to the GPU up to
  `free VRAM - (flag + 512) MiB`. With the default this is `free - 1024 MiB`, with `152` it is `free - 664 MiB`. All
  weights (12,490 MiB) are below the two limits, so the load does not change. Check: the `[LOAD]` line shows
  `HostMappedWeights=0.0 MiB` as today.
- `INK4060_MOE_PF_BATCH=1` is ignored under `INK4060_REFERENCE_KERNELS` and with a non-zero `INK4060_MOE_PF_TR`. With
  `--vram-headroom-mib 152` and an ignored switch the pool is about 9,900 tokens larger than today (63 MiB less
  reserve). For a reference run of the candidate, give `--vram-headroom-mib 215`.

## Checks at start

The server prints (and `/api/status` has in `vram_config`):

```
[VRAM-CFG] Physical free VRAM at sizing (adapter-wide)=... / ... MiB | Budget free at sizing (cudaMemGetInfo)=... MiB | Pool=... tokens (... MiB) | Scratch=... MiB | MoE pair prefill=on (+PAIR_MIB2 MiB scratch) | Headroom in force=152 MiB (--vram-headroom-mib 152) | Reserved=... MiB
[VRAM-CFG] After pool and scratch: physical free=... MiB | process dedicated=... MiB (budget ...) | process shared=... MiB
```

- `MoE pair prefill=on`, `Headroom in force=152 MiB`, `Scratch` = 240.30 MiB (177.29 MiB with the switch off).
- `Pool`: equal to (or 16 tokens below) the pool of a start of today's configuration with the same
  `Budget free at sizing` value. The budget moves between starts by up to about 35 MiB (5,500 tokens), so compare the
  two starts by the budget value, not only by the pool.
- `physical free` after the start: about 63 MiB below the value of today's configuration.
- Under load: `/api/status` `sched.prefill_pair_steps` grows when two or more streams prefill;
  `sched.prefill_pair_fallbacks` stays 0; `/metrics` `ink4060_moe_pf_batch_pairs_total` grows.

## Back to today

Remove `set INK4060_MOE_PF_BATCH=1` and `--vram-headroom-mib 152` together.

## Other defaults of this build (no start setting)

- `INK4060_ADMIT_WARMUP` (on): GPU clock warm-up at admission. `set INK4060_ADMIT_WARMUP=0` turns it off.
- TCP keepalive on client connections and the `[CONN]` log line: always on.

See `docs/PERF_SWITCHES.md` for all switches and counters.
