# Idea log of node D3: attention of a decode round for the global layers at long context

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. Date: 2026-12-10.
Code: `kernels/decode_attn_long.cuh`, `src/engine/round_attn_long.hpp`, `src/engine/round_attn_long.cuh`, `tests/cpp/test_round_attn_long_emu.cpp`, `tests/cpp/test_round_attn_long_card.cpp`, `cmake/d3.cmake`.
Isolated numbers: `test_round_attn_long_card` (synthetic K and V in one fixed allocation, 24 heads, 8 key groups, 3 timed launches after 1 warm-up), exclusive card lock, no other process on the card. "Launch" = the attention of one global layer application; a round has 8.
Byte floor of a launch: rows x keys x 8 key groups x 256 B x 2 sides at 1,536 GB/s: 3.54 ms at 16 rows x 83,000 keys.

## 1. Limiting factor of the present kernel (`mxd::k_dec_attn_blk<3>`)

1. Serial value sums, at any row count. A thread adds all keys in order for 3 heads. Machine code of the loop (unrolled 32 times): per key 1 LDS.U16, 1 SHF, 1.3 LDS.64, 3 FADD, 3 FFMA = about 9.5 instructions [M]. A warp whose instructions follow each other runs about 0.27 G instructions/s, so the phase is about 2.9 ms per launch at 83,000 keys with 1 row or with 16 [C from M]. Evidence [M]: the launch takes 3.80 to 3.89 ms with 1 row (floor 0.22 ms), 3.96 to 4.05 with 4 rows, 4.21 to 4.29 with 8 rows.
2. Thread-to-address map of the loads, at 16 rows. A thread loads the 256 B of one key (16 loads of 16 B); the 32 threads of a warp read 32 rows that are 2,048 B apart. Read probes on the same bytes (key cache of 16 rows x 83,000 keys, no arithmetic, 128 CTAs) [M]:

| Map | Threads per CTA | GB/s | % of the floor |
|---|---|---|---|
| contiguous, one 16-byte load per thread (reference) | 128 to 1,024, 2,048 to 96,256 CTAs | 1,534 to 1,540 | 100 |
| the present map: one key (256 B) per thread | 128 | 1,270 | 121 |
| the present map | 256 | 773 | 199 |
| the present map | 512 | 529 | 291 |
| 16 threads per key, one 16-byte piece each | 128 | 975 | 158 |
| 16 threads per key | 256 | 1,456 | 106 |
| 16 threads per key | 512 | 1,525 | 100.8 |
| 16 threads per key | 1,024 | 1,531 | 100.3 |
| contiguous, 256 B per thread | 128 or 256, 128 to 4,096 CTAs | 1,150 to 1,442 | 107 to 134 |

   The present map does not get the device rate, and it gets less when more loads are in flight. The piece map gets it on the same bytes with 512 threads per CTA.
3. Present kernel at 16 rows x 83,000 keys: 4.91 to 5.00 ms per launch = 139 to 141 % of the floor [M, 5 runs].

## 2. Ideas

| # | Idea | Isolated before -> after (same batch, 16 rows x 83,000 keys unless said) | Output identical | Cost | Verdict |
|---|---|---|---|---|---|
| 1 | Two launches. Logits: one CTA per (row, key group, segment of 8,192 keys), a thread per key as before. Values: loader threads stage the next block while one thread per (head, dimension) adds the present block (4 instructions per key) | 4.99 -> 5.40 to 5.55 ms (16 rows); 3.96 -> 1.48 (4 rows, 4 parts of the dimensions); 3.80 -> 0.92 (1 row) | yes (card, 125 comparisons) | 0 | replaced by 6: no gain at 16 rows |
| 2 | More CTAs for the logits with the map of one key per thread (contiguous segments of 2,048 to 32,768 keys: 384 to 5,632 CTAs) | key phase 2.13 ms with 128 CTAs -> 2.60 to 2.95 ms | yes | 0 | rejected: slower. "60 SMs have no CTA" is not the limit |
| 3 | The same with stripes (the CTAs of one row and key group read the same pages) | 2.28 -> 2.5 to 3.6 ms with 2 to 32 stripes per (row, key group) | yes | 0 | rejected: slower. Not a page effect |
| 4 | Logits of one key adjacent in the scratch (24 values per key and row) in place of one array per head | 1.950 -> 1.946 ms (logits), 1.889 -> 1.876 ms (values) | yes | 0 | kept as the default (inside the noise; fewer pages written at the same time) |
| 5 | Larger staged blocks in the value launch (256 or 512 keys, thread per key loaders) | 2.73 -> 2.74 to 3.59 ms | yes | shared memory | rejected: no gain; a block of 256 keys x 256 B x 2 buffers is above the 101,376 B of static shared memory |
| 6 | Piece loaders in both launches: 512 loader threads per CTA, one 16-byte piece of a key each (the map of the probe), stage blocks of 128 keys; workers compute from shared memory (logits: one dot product per (head, key); values: one sum per (head, dimension)). Staged key rows at a stride of 260 B (no bank conflict for the 32 workers of a warp) | present 4.91 -> 3.81 ms (logits 1.95 + values 1.88) = 107.7 % of the floor. 8 rows: 4.21 -> 1.91 (107.9 %). 4 rows: 3.96 -> 1.19. 1 row: 3.81 -> 0.79. 16 rows x 19,000 keys: 1.13 -> 0.89. 16 x 4,096: 0.263 -> 0.207. 16 x 650: 0.033 -> 0.031 | yes (card: 130 comparisons, 5 position sets, 1 to 32 stripes, 1, 2, 4 parts, both layouts; host emulation: 73 checks) | 2 launches in place of 1; 0.5 MiB for the stripe maxima | adopted |
| 7 | Geometry by row count: the logit launch and the value launch have 128 CTAs or more each: stripes = ceil(128 / (8 x rows)), parts of the dimensions = 1, 2 or 4 | 16 rows: 1 stripe 1.95 ms, 2: 2.04, 3: 2.28, 4: 1.93, 8: 1.93; 1 part 1.88, 2: 2.16, 4: 2.31. 8 rows: 1 stripe 1.23, 2: 0.97, 4: 1.02; 1 part 1.45, 2: 0.94, 4: 1.02. 4 rows: 2 stripes 0.63, 4: 0.49, 8: 0.52; parts 1.42 / 0.80 / 0.70. 1 row: 8 stripes 0.165, 16: 0.130, 32: 0.133; parts 1.43 / 0.80 / 0.66 | yes | 0 | adopted (rule in `attn_long_plan`) |

Ablations of idea 6 at 16 rows x 83,000 keys [M]: logit launch 1.946 ms; staging only 1.937 ms; dot products only (no load after the first block) 0.703 ms. Value launch 1.876 ms; sums only 1.138 ms. So both launches are bound by the loads; the arithmetic hides behind them.
Rate with the logit scratch counted (12 B written per key and key group in the logit launch, 12 B read in the value launch) [C from M]: logit launch 1,463 GB/s, value launch 1,518 GB/s = 95 and 99 % of the device rate.

Stop reason: the node is at 107.7 % of the byte floor in the isolated test; the bar was 115 %.

## 3. In situ

See the result file of the task (`res-d3.md`) for the round at 16 streams x 83,000 tokens before and after and for the gate.

## 4. Layout: fewer bytes per token (numbers only, nothing built)

Present layout: 32,768 B per token and round (8 applications x 2 sides x 8 key groups x 128 BF16), each byte read one time per application. Floor at 16 x 83,000: 28.3 ms per round.

| Option | Bytes per token and round | Floor at 16 x 83K | Exact? | Note |
|---|---|---|---|---|
| Present | 32,768 | 28.3 ms | yes | - |
| No round trip of the logits (24 B per key and key group are written and read again: 4.7 % of the traffic) | 32,768 (traffic 34,304 -> 32,768) | saves 1.3 ms of traffic per round [C] | yes | Not possible with exact weights: the weight of a key needs the maximum of all logits, so the keys must be complete before the first value is used. "Keys and values in one pass" removes no key or value byte (each is read one time now) |
| 12-bit exact form: per row of 128 values one exponent base, per value sign + 4 exponent bits + 7 mantissa bits; rows whose exponents span more than 16 binades stay in BF16 (one flag per row) | 24,576 + flags when all rows conform | 21.3 ms (-7.1 ms) [C] | yes when the escape form is used for the other rows | [H] Not measured: the exponent spread of real key rows (clipped by the norm) and value rows (RMS norm); a zero or a very small value in a row forces the escape form unless a zero code is added. Needs an encoder in the cache write (kernels of other nodes), a decoder in the loaders, and a pool with two row sizes. Pool: up to +33 % tokens |
| FP8 KV cache | 16,384 | 14.2 ms (-14.2 ms) [C] | no (owner decision) | NODE_TABLE.md conclusion 5 |

## 5. Not done, ranked

1. In-situ difference to the isolated number (the caches of the engine are mapped 2 MiB blocks; streams of different length): see the result file.
2. Logit launch at 109.9 % of its floor (values at 105.9 %): 1,024 loader threads gave 1,531 against 1,525 GB/s in the probe; a logit CTA has 384 workers, so 640 loaders are possible. Bound: 0.1 ms per launch [E].
3. Few rows (1 to 4): the value launch is bound by the serial sum (0.66 ms at 1 row: 4 instructions per key; floor 0.11 ms). Fewer instructions per key (values staged as FP32: 3 instructions) or 8 parts of the dimensions. Bound: 0.2 ms per launch at 1 row [E].
4. Verify rounds (`k_spec_attn_blk`, `k_spec_attn_run`) and the local layers still use the present maps. The local layers read at most 1,024 keys per row.
5. Kernels on at contexts below 4,096 keys (switch `MX_ATTN_LONG_MIN`): equal at 650 keys in the isolated test (0.031 against 0.033 ms), 21 % less at 4,096; not measured between.
