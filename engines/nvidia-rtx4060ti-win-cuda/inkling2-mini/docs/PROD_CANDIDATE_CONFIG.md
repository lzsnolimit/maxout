# Production configuration of the 2026-12-07 batch (was: candidate configuration)

This file is the one place for the start configuration that the end-to-end A/B of 2026-12-07 measured against the
configuration of before ("today" below = before that batch). Code defaults are not changed: the candidate is two start
settings, and production adds `INK4060_ADMIT_WARMUP=0` (see "Result of the end-to-end A/B"). Since 2026-12-08 01:21 UTC
production also sets `INK4060_ATTN_TC_DECODE=7` (owner decision, output bits change; see
"Tensor-core decode attention in production"). The current production state is the first section below (after the
integ9 deploy of 2026-12-10).

## Production state after the integ9 deploy of 2026-12-10

| Item | Value |
|---|---|
| Commit / build | `c9485b7380f1726da26ff8ed0b9f64500432c1ac` / `nl-integ9-h2` |
| Server exe SHA-256 | `737E4EB38CBDDECE77FA3CD79193602685E8EAE5F3018DAC5C271BDB7D74F0DB` |
| CLI exe SHA-256 | `F7C9E3B93B793D40C6CF9079A746855F61C3F875C4064D237452C14BC0DB0A09` |
| Start command SHA-256 (`<install dir>\run-18080.cmd`) | `1D3C3C1779F435BEDDCD7C9D885BA652C3737821A4C0F51DBC856A16419B43B8` |
| Rollback target | server exe `48CF926FBEF750B3B09E277B51E5A2D1F6B1DD9FAD8A93106B4D76AF2EA38D46`, CLI `A734ACFFF7E690D44382C80C15A4882BAB716EA68513ED9149E529D426D94638`, start command `1EE3E7FEA3491F1565366F67E8EC5202B06B05AC0AFF1127C0B763444CD3ADF4` (build `nl-integ8` of `0721365`) |

Start command: the command of 2026-12-09 (`1EE3E7FE...ADF4`) with two more `set` lines after `set INK4060_ROWCLASS16=1`
and their two `[ENV]` log lines. The lines that the generator adds:

```
rem INTEG9 2026-12-10: draft counts of 1-stream steps and of rounds of 2 and 3 streams from the drafter confidence, deep rounds inside the 16-row budget (also the code defaults of this exe with the row class; kept explicit). Same output tokens; costs about 3.9 MiB = 624 tokens of the KV pool. Back to the rules of before: set both to 0
set INK4060_SPEC_SMALL=1
set INK4060_DRAFT_CONF_RULE=3
...
(echo [ENV] INK4060_SPEC_SMALL=%INK4060_SPEC_SMALL%)>> <install dir>\logs\server-18080.log
(echo [ENV] INK4060_DRAFT_CONF_RULE=%INK4060_DRAFT_CONF_RULE%)>> <install dir>\logs\server-18080.log
```

Environment of the start command:

```
set INK4060_MULTI_FUSE=31
set INK4060_MOE_PF_BATCH=1
set INK4060_ADMIT_WARMUP=0
set INK4060_ATTN_TC_DECODE=7
set INK4060_GRAPH_CACHE_MIB=120
set INK4060_ROWCLASS16=1
set INK4060_SPEC_SMALL=1
set INK4060_DRAFT_CONF_RULE=3
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 16384 --vram-headroom-mib 152 --port 18080 --no-open --log-dir off --log-max-mb 0
```

- With the row class in force, the two new variables are also the code defaults of this exe (`INK4060_SPEC_SMALL` not
  set = `16`; `1` has the shapes of `16` there). The start command keeps them explicit. They do not change the output
  tokens (README section 2.0: 0 of 67 turns differ in pi `sub` and `sub-long`).
- Back to the draft rules of before on this exe: set both to `0` (with no line, the code defaults `16` and `3` are in
  force). Back to the exe of before: the rollback target above.
- Measured numbers (HTTP measure, A = exe `48CF926F` with the command of before, B = this exe with this command):
  README section 2.0. pi `sub` wall `281.73` -> `266.33` / `266.45 s` (`-5.4 %`), pi `sub-long` `448.39` ->
  `432.76` / `433.16 s` (`-3.4 %`); capacity cell `4 x 72K` cold + `4 x 1,024` output tokens on B: 4 of 4 complete,
  KV pool `303,616` tokens, lowest free VRAM `491 MiB`.

## Today (`<install dir>\run-18080.cmd`)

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
| `--vram-headroom-mib` | not given (215 in force) | `152` | The pair prefill needs 63.02 MiB of scratch VRAM, and the sizing takes it out of the KV pool (-9,936 tokens at equal free VRAM). A headroom that is lower by the same amount keeps the pool at the size of today |

## The number 152

Sizing rule (`compute_auto_context_budget_for`, `src/server/http_server.cpp`):

```
reserve = local slots + scratch estimate + DSpark estimate + headroom  (+ pair scratch when INK4060_MOE_PF_BATCH=1)
pool    = floor((free VRAM after the weights - reserve - DSpark window) / block bytes) blocks of 16 tokens
```

- Pair scratch at chunk 1024 with DSpark: 66,084,608 bytes = 63.02 MiB (`ModelRunner::moe_prefill_batch_extra_bytes`; the
  runner refuses to start when its allocation plan differs from this value).
- Equal pool needs headroom = 215 - 63.02 = 151.98 MiB. The flag takes whole MiB.
- `152`: the reserve is 0.02 MiB (24,320 bytes) larger than today. One block is 104 KiB of KV, so the pool is that of
  today or one block (16 tokens) smaller. This is the candidate.
- `151`: the reserve is smaller than today by less than 1 MiB; the pool is that of today or up to 10 blocks (160 tokens)
  larger.
- Unit test: `test_context_budget_rule` in `tests/test_server_http.cpp` (free VRAM 2,600..2,760 MiB).

## What the candidate does with real VRAM

The pool does not change, and the scratch grows by 63.02 MiB. So the server holds about 63 MiB more VRAM than today.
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
[VRAM-CFG] Physical free VRAM at sizing (adapter-wide)=... / ... MiB | Budget free at sizing (cudaMemGetInfo)=... MiB | Pool=... tokens (... MiB) | Scratch=... MiB | MoE pair prefill=on (+63.02 MiB scratch) | Headroom in force=152 MiB (--vram-headroom-mib 152) | Reserved=... MiB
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

## Result of the end-to-end A/B (2026-12-07, HTTP, loopback client, README section 2.4)

- Cold `4 x 72K`, RAM tier full, 5 runs per side: prefill 181.34 s -> 130.76 s, fused-4 round 102.63 -> 96.32 ms;
  `prefill_pair_steps` 140 and `prefill_pair_fallbacks` 0 in each run of the candidate.
- Pool: 315,296 tokens for the configuration of before and for the candidate at the same budget (2,738.6 MiB) in one
  session. Physical free VRAM of the candidate: 541..575 MiB when the server is ready, 113 MiB in the worst state of a 30-minute
  stress run (54 CUDA graph captures).
- `INK4060_ADMIT_WARMUP`: production sets `0`. With the warm-up a single 72K hit from the RAM tier after 5 s of idle was
  0.05 s slower (1.412 s against 1.363 s, 8 hits each, ranges do not overlap); a single 72K SSD hit was 0.21..0.39 s
  faster and a short prompt was equal. The rule of the A/B was: on only if it helps or is neutral in every state.

Production start command of this batch (2026-12-07 .. 2026-12-08 01:21 UTC):

```
set INK4060_MULTI_FUSE=31
set INK4060_MOE_PF_BATCH=1
set INK4060_ADMIT_WARMUP=0
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 8192 --vram-headroom-mib 152 --port 18080 --no-open --log-dir off --log-max-mb 0
```

## Tensor-core decode attention in production (since 2026-12-08 01:21 UTC)

Production start command (same exe, weights and cache as before; one added line):

```
set INK4060_MULTI_FUSE=31
set INK4060_MOE_PF_BATCH=1
set INK4060_ADMIT_WARMUP=0
set INK4060_ATTN_TC_DECODE=7
ink4060_server.exe --model <model> --kv-quant k4v4-g3 --chunk 1024 --dspark-kv-window 8192 --vram-headroom-mib 152 --port 18080 --no-open --log-dir off --log-max-mb 0
```

Decision basis: **owner decision.** The capability A/B that compares the switch with the default path is paused and
has no verdict, so there is no quality claim for this configuration. The switch stays off by default in the code. It is
not bit-identical to the single-precision (FP32) path: Q K^T and P V run on BF16 tensor cores
(`docs/PERF_SWITCHES.md`, "Paths that change output bits"), so production output texts can change for the same prompts.

Level `7` against level `1` (repository evidence only):

- Bits: `1` = bit 0 only (Q and P rounded to one BF16 value each, relative step `2^-8`); `7` = bits 0, 1 and 2 (Q
  and P each as a BF16 pair, 16 bits). The switch description gives `1` as the fastest and `7` as the smallest
  deviation.
- Deviation against a double-precision CPU reference, largest values of the tensor-core suite on sm_89
  (`tests/test_attn_global_fast.cu`, comment above `kTcTolY`): attention output `6.7e-3` (level `1`) against
  `1.4e-5` (level `7`); max logit and log-sum `1.0e-2` against `1.6e-5`. The FP32 reference kernel gives `4.6e-6`.
  These are kernel-level numbers, not model quality.
- Speed of `7` against `1`: the repository has no recorded measurement (`ink4060_test_attn_fast --tc-bench` measures
  it). The HTTP numbers below are for level `7` only.

Perf gate (`scripts/perf_gate.py`, HTTP, tunnel client, 4 streams (short1: 1 stream), new server process for each
side, **one run each**; A = start command of this batch, B = A + `INK4060_ATTN_TC_DECODE=7`; GPU power limit of the
host 175 W, a host setting outside the repository):

| Scenario | Metric | A | B | Change |
|---|---|---|---|---|
| long72 (cold `4 x 72K`) | prefill s (first request start .. first token of the last stream) | `128.70` | `128.46` | `-0.2 %` |
| long72 | fused-4 round ms (server loop iteration) | `93.82` | `63.10` | `-32.7 %` |
| long72 | decode tok/s, sum of all streams (client) | `137.9` | `203.3` | `+47.4 %` |
| short4 | fused-4 round ms | `57.01` | `55.95` | `-1.9 %` |
| short4 | decode tok/s, sum of all streams | `198.3` | `215.2` | `+8.5 %` |
| short1 | decode tok/s | `48.1` | `49.1` | `+2.0 %` |

- A second B run (same process, RAM tier partly used): long72 prefill `131.95 s`, round `63.47 ms`, decode
  `203.0 tok/s`.
- No failed request, `rr_reason_blocks` 0 in all runs. Draft acceptance `0.758` (A) and `0.734` (B), one run each with
  other output texts: not a quality measure.
- Pool: `303,280` (A) and `302,160` tokens (B). Starts of A alone gave `302,160..303,280`, so this is start-to-start
  variation of the sizing. The tensor-core path allocates no VRAM of its own (computed, not measured; commit
  `b8e5045`: "No VRAM change").
- Physical free VRAM of B: `606.6 MiB` when ready, `448.6 MiB` after the cold gate, `436.6 MiB` lowest under load in
  the second run. The worst state (RAM tier full, about 60 graph captures) was not measured with the switch on.
- Not measured with the switch on: `long74_full`, `long74_hit`, `long72` with the RAM tier full, eager prefill rows
  below position 256 (FP32 prefill kernel).
- Gate counter: with the switch on, all global verify and decode-step launches use the tensor-core kernel, so
  `ink4060_attn_global_fast_launches_total` can stay 0 and `ink4060_attn_tc_decode_launches_total` rises (`192` after
  the gate of B). The gate checks the sum of the two counters and prints the counter that moved. The long72 decode
  and round limits of `scripts/perf_gate_baseline.json` are for the switch on (see its comment).

Back to the configuration of this batch: remove `set INK4060_ATTN_TC_DECODE=7` and restart the server. Then use the
long72 gate limits of commit `fe713ae` (decode `92 tok/s`, round `107 ms`).

## Other defaults of this build (no start setting)

- `INK4060_ADMIT_WARMUP` (code default on): GPU clock warm-up at admission. Production sets `INK4060_ADMIT_WARMUP=0`.
- `INK4060_ATTN_TC_DECODE` (code default `7` since 2026-12-09; off before): production sets `7` since 2026-12-08 01:21 UTC.
- `INK4060_ROWCLASS16` (code default on since 2026-12-09; off before): production sets `1` since the deploy of 2026-12-09
  (start command sha256 `1EE3E7FEA3491F1565366F67E8EC5202B06B05AC0AFF1127C0B763444CD3ADF4`). With both switches a decode
  row has the same bits in each launch shape, so speculative decode gives the tokens of plain greedy decode
  (`docs/PERF_SWITCHES.md`, "Paths that change output bits against the reference kernels").
- `INK4060_SPEC_SMALL` (code default `16` since 2026-12-10, with the row class guard; off before) and
  `INK4060_DRAFT_CONF_RULE` (code default `3` since 2026-12-10, with the row class guard; off before): the draft
  counts of rounds of 2 and 3 streams and of 1-stream steps. Same output tokens as plain greedy decode while one row
  class for decode launches of 1..16 rows is in force (the guard; the start line `[SCHED] draft rules in force: ...`
  shows the values). Cost: 3.86 MiB of row buffers from the KV pool (about 624 pool tokens at `--chunk 1024`) and
  about 3 times the graph captures of a pi session. Off values: `INK4060_SPEC_SMALL=0`, `INK4060_DRAFT_CONF_RULE=0`.
  Since the integ9 deploy of 2026-12-10 the production start command sets `INK4060_SPEC_SMALL=1` and
  `INK4060_DRAFT_CONF_RULE=3` (first section of this file; `docs/PERF_SWITCHES.md`, "The two rules as defaults").
- `INK4060_GRAPH_CACHE_MIB` (code default since 2026-12-10: `120` while one of the two draft rules is in force;
  none before at depth 3): production sets `120` by name since the second batch of 2026-12-08 (section below). So the code default is the production value. `0` = no budget.
- TCP keepalive on client connections and the `[CONN]` log line: always on.

See `docs/PERF_SWITCHES.md` for all switches and counters.

## Byte budget of the decode CUDA graphs (second batch of 2026-12-08)

Start command: the production command with one more line, `set INK4060_GRAPH_CACHE_MIB=120`. The lookup drafts and
the deeper speculation of the same code are not set (see `docs/PERF_SWITCHES.md` for their A/B).

- What it does: all decode CUDA graphs (fused rounds and single-stream steps, verify and draft) share 120 MiB (16
  graphs); the graph that was used least recently is released when a new shape is captured. The budget is not taken
  out of the KV pool, so the pool does not change.
- Why: without the budget each new shape of a round keeps its graph, outside the reserve of the pool. In the
  measured sequences the lowest physical free VRAM was `105 .. 183 MiB` and the dedicated memory of the process went
  above its budget (`15,588 .. 15,652` against `15,341 MiB`). With the budget: `405 .. 427 MiB` free and at most
  `15,366 MiB` dedicated in 31 minutes of recorded coding-agent sessions (408 requests, 0 failed).
- Output: the tokens do not change. Fixed schedule (CLI, full model): `4 x 72K` code and `4 x 20K` far copy give the
  same tokens and the same lengths as production. HTTP: cold `4 x 72K` twice, all 8 texts equal; 3 single sessions
  (30 requests), all texts equal.
- Speed: cold `4 x 72K` `156.3` and `152.2 tok/s` on both sides (round `67.5` and `67.9..68.1 ms`); single sessions
  inside 0.6 % in wall time. Cost: a shape that left the budget is captured again (about 4 ms each; `0.2 %` of the
  time of a session with subagents).
- Back: remove the line and restart the server.

## Drafter KV window 16384 (batch of 2026-12-08)

Start command of the batch of 2026-12-08: the production command with `--dspark-kv-window 16384` (was `8192`). No other
start setting changes; `INK4060_SPEC_DEPTH` is not set.

| Value | 8192 | 12288 | 16384 | 24576 |
|---|---|---|---|---|
| Drafter KV in the reserve | 50.9 MiB | 73.4 MiB | 95.9 MiB | 140.9 MiB |
| Pool cost at equal free VRAM | 0 | about 3,545 tokens | about 7,090 tokens | about 14,180 tokens |
| Far-copy text (4 equal prompts of 20,005 tokens, CLI): accepted drafts of 3 / tok/s | 1.463 / 245.1 | 2.874 / 381.6 | 2.869 / 377.0 | 2.869 / 374.8 |
| `4 x 72K` code (CLI): accepted drafts of stream 3 / tok/s of all streams | 1.270 / 186.6 | 2.714 / 206.7 | 2.714 / 205.4 | 2.732 / 204.2 |
| Drafter time for each round (`4 x 72K`) | 5.08 ms | 5.44 ms | 5.74 ms | 6.51 ms |

- Why 16384 and not 12288: on the two measured texts 12288 gives the same gain for half the pool cost (the copy source
  of these texts lies about 9,930 tokens back). 16384 also covers text that repeats up to about 16,000 tokens back,
  which these two texts do not show. If the pool margin is more important, `12288` gives back about 3,545 tokens; it is
  a start setting only.
- Pool: production has 302,160..303,280 tokens with 8192, so about 295,100..296,200 with 16384 (calculated). The
  capacity floor `4 x 72K` + 1,024 new tokens for each stream needs about 291,640 tokens, and a fused round keeps a
  reserve of 64 blocks (1,024 tokens): margin about 2,150..3,280 tokens in total, about 540..820 more new tokens for
  each stream. Beyond the margin the server pauses one stream (`victim_pauses`) until blocks are free; the requests
  complete (measured with 4,096 new tokens for each stream on a pool of 299,072 tokens). `4 x 74.1K` + 1,024 new tokens
  for each stream (300,583 tokens) fitted the pool of the window 8192 and does not fit this pool.
- Cache: the drafter checkpoints of the prefix cache hold the KV of their window. A checkpoint made with 8192 loads with
  16384 (the context of the drafter then starts 8,192 tokens back and grows); a checkpoint made with 16384 loads with
  8192 (the newest blocks only). Measured: `4 x 72K` hits from an SSD cache that was written with 8192 give the same
  cached token count (287,312) and the same output with 16384. No entry must be deleted.
- Follow-up option: `12288` (same measured gain on the two texts, pool cost about 3,545 tokens; not measured over HTTP).
- Known item: HTTP text can differ after a stream-count change; fixed-schedule tokens are equal. The tokens do not
  depend on the window in a fixed schedule. Over HTTP a stream can end in another round, and
  the text of the other streams can differ from that point (see README 2.5).
