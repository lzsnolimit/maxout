# Idea log of node G2: launch graphs for verify rounds with short runs and for the draft step

Date: 2026-12-12. Files: src/spec/g2_graphs.hpp (new), tests/cpp/test_g2_graphs.cpp (new), cmake/g2.cmake (new),
hooks in src/spec/draft_batch.cuh (draft step) and src/engine/batch_engine.cuh (verify round),
src/engine/batch_engine.hpp (2 functions), tools/mx_decode.cpp (2 options, 2 row indices).

Labels: [M] measured, [M*] measured earlier (source given), [C] computed, [E] estimate, [H] hypothesis, [F] read
in the code. STATE: NOT VERIFIED ON THE CARD. No number of this node is measured. Each gain below is a
prediction. The card script of the node gives the numbers (section 6).

## 1. The two gaps [F]

(a) A verify round in which one run has fewer than 8 rows gets no launch graph (src/engine/batch_engine.cuh,
the rule `full_runs`). A recorded graph holds the grids of the run kernels of the attention, and the grids
change with the runs. The scheduler makes a short run when a stream has fewer than 8 tokens left
(src/sched/real_engine_spec.hpp: `min(run, max_new) - 1` drafts), so the last rounds of each request are such
rounds: 20 to 35 % of the rounds of a cell with max_tokens 256 [C, a simulation; res-r2.md of the task].

(b) The draft step launches direct: 86 launches for a greedy step with the two-launch attention [C from F:
2 + 3 x 14 + 1 (copy of the residual) + 1 + 5 + 7 x 5], 4 host copies before them and one copy of the tokens after.

## 2. (a) Padding rows in place of new graphs

Mechanism: each short run gets copies of its first row up to 8 rows. The round is then a round of full runs
and uses the launch graph of its run count (the one that full rounds record). The commit and the accept rules
get the true run lengths; the caller gets the greedy tokens of its own rows.

Why the bits of the rows of the caller do not change:
- The kernels and their arguments are those of a round of full runs. Nothing new runs on the device.
- A row of a run reads the state of its stream and the earlier rows of its run [F: kernels/decode_round.cuh,
  kernels/decode_attn_v2.cuh; the host tests tests/cpp/test_decode_spec_emu.cpp and
  tests/cpp/test_round_attn_v2_emu.cpp compare runs of 1 to 8 rows with plain rounds, bit for bit]. A padding row
  is a later row of its run.
- The output of a row does not depend on the row count of the round: this is the rule of the speculative gate
  (verify rounds of streams x 8 rows = plain rounds of streams rows, each trace line with a logit hash) [M*,
  docs/DECODE_PATH.md sections 4 and 6]. NOT measured for this node: a padded round against the same round
  without padding on the card (bit step of the card script).
- A verify round writes no stream state; the commit writes the kept rows only, and it gets the true lengths.

Number of graphs and recordings: 0 new graphs, 0 new recordings. A padded round uses the graph of R = 8 x
runs. That graph is recorded in the second round of that row count that can use a graph, as before; this
round can now be a padded round (the same event, one time for each row count).

Options that were not taken:
- One graph for each pattern of run lengths (or each (rows, parts of 8, parts of 4)): about 200 keys for one
  short stream at 16 streams, more for two [C]. A recording of a round is 49 segments (cost not measured;
  tens of ms [E]) for a gain of about 5 ms in each later round of the same key. A request passes each key
  about one time, so in a cell most recordings cost more than they save.
- Run kernels with a fixed grid of the most parts, empty parts return: the launch geometry of the graph path
  would differ from the direct path, and the row count still changes each grid of the other kernels.

Cost of the padding rows and the limit MX_G2_SHORT_PAD:
- Gain of the graph for a round [M*, result.md of the task, 16 streams x 19,000, 128 rows]: 59.8 ms without
  launch graphs, 54.8 ms with them: 5.0 ms.
- Cost of one more row [C from M*, the profiler parts of the same round]: lower bound 0.11 ms (attention
  14.4 ms / 128 rows, if only the attention grows with the rows); upper bound 0.43 ms (54.8 ms / 128 rows, if
  all of the round does). The experts (23.8 ms) are bound by the weight bytes, not by the rows, so the
  estimate is 0.11 to 0.25 ms [E].
- Break-even: 5.0 / 0.25 = 20 padding rows (estimate), 5.0 / 0.43 = 11 rows (upper bound of the cost).
  Default limit: 16 rows. A round with more padding rows launches direct as before (counter short_pad_limit).
- A short run has 1 to 7 rows, so 1 to 7 padding rows; mean 4 if the lengths are even [E]. A round with one
  or two short runs: 4 to 8 padding rows.

Predicted gain [C from M*]: 5.0 - (0.11 to 0.25) x (4 to 8) = 3.0 to 4.6 ms for each round with a short run;
times the share of such rounds (20 to 35 % [C]): 0.6 to 1.6 ms of the mean verify round of a cell (42.99 ms in
the server cell agent16k x 16 [M*]): 1.4 to 3.7 %. Confidence: 65 % for 0.5 ms or more of the cell mean; 85 % that the bit step passes.
What can make it smaller: the gain of the graph is measured for a round of 128 rows at 19K only; the share of
rounds with a short run is a simulation; with attention definition 2 nothing is measured.

Other rounds that stay direct (counters): host logits or the profiler (short_no_graph), a short run within 8
positions of the context limit of its stream (short_room: the padding rows need positions), full runs above
the row limit of a round (short_max_rows).

Interface: after a padded round the device rows of run i start at row 8 i, not at the row of the caller.
`BatchEngine::run_row0(i)` gives it (used by `mx_decode` for the taps of `--draft-ref` and for
`--sample-check`). `sample_rows` after a padded verify round refuses the call (row count check); no caller
does this [F].

## 3. (b) The draft step as a recorded graph

Mechanism: for a fixed key (stream count, context class, the two attention form flags, greedy or sampled) each
launch of a draft step has fixed arguments [F: src/spec/draft_batch.cuh; the grids depend on the stream count,
the kernels on the flags]. The host terms (anchors, slots, rotary table, key ranges, sample jobs) are data in
device buffers; the host writes them with the present copies before the graph starts. The graph holds the same
kernels with the same arguments in the same order (a chain), so the bits do not change.

Recordings: one graph for each key. Keys of a cell: the stream counts that occur (a stream with one token left
gets no drafts, so the count changes at the end of requests) x context class: at most 16 x 2 for greedy
requests at 16 streams. Cache limit: 16 x streams keys; no key is removed. A recording is in a timed draft
step: the step after MX_G2_DRAFT_AFTER direct steps of its key (default 15).
- Cost of a recording: not measured; about 2 ms [E] (86 nodes; counter draft_capture_ms gives the time of the
  end of the recording and the graph build).
- Gain of a replayed step [C from M*, docs/idea-log-D1.md item 4]: a direct launch costs 2.38 us of host time,
  a launch in a recorded graph 0.57 to 0.90 us: 86 x 1.5 to 1.8 us = 0.13 to 0.15 ms. The same ratio in situ:
  the launch graphs of a verify round gave 2.3 ms for about 1,500 launches [M*, docs/DECODE_PATH.md 6.4].
- So a key pays its recording back after about 15 replayed steps; the wait of 15 direct steps keeps the loss
  of a key that comes only a few times at 0 and the loss of each other key below one recording.

Predicted gain: 0.13 to 0.15 ms of the draft step (4.58 ms mean in the server cell [M*]): about 3 %.
Confidence: 55 % that the A/B of the card script shows it outside the noise; 80 % that the bit step passes.
[H] not measured: that `cudaMemcpyAsync` (device to device) and `cudaMemsetAsync` of the draft step are
recorded as graph nodes on the per-thread stream; an error here shows as an exception of the first recorded
step (the bit step fails, the switch goes off).

Not built (next ideas, with their basis):
- Groups without edges in the draft graph (idea L2 for the draft step): the 3 projections of a layer, the 2
  head norms, gate and up, the 2 GEMMs of the head: about 13 launches leave the chain; at 19 us for a small
  kernel in a chain [M*, docs/DECODE_PATH.md 6.4] about 0.25 ms [C/E]. Needs the proof that the dense kernels
  of these launches share no scratch.
- The 4 host copies as one copy from page-locked memory: 0.04 to 0.08 ms [E].

## 4. Switches and counters

| Variable | Default | Meaning |
|---|---|---|
| `MX_G2_SHORT` | 1 | padding rows for verify rounds with short runs; 0: the present path |
| `MX_G2_SHORT_PAD` | 16 | most padding rows of a round (0 to 120) |
| `MX_G2_DRAFT` | 1 | the draft step as a recorded graph; 0: the present path |
| `MX_G2_DRAFT_AFTER` | 15 | direct draft steps of a key before its recording (1 to 1,000,000) |

`MX_REF=1` turns both off. `MX_FAST_STATS=1`: one line `mx_g2_stats` when the engine is destroyed:
verify_rounds; short_padded, short_full, short_off, short_no_graph, short_bad_rows, short_room,
short_max_rows, short_pad_limit (each verify round has one of them); pad_rows; padded_replayed; draft_steps,
draft_direct (by reason: first, off, build, prof, cache_full), draft_recorded, draft_replayed, draft_graphs,
draft_capture_ms. Note: a replayed draft step does not count in the call counters of the dense kernels
(`mx_fast_stats`), as a replayed round does not.

## 5. Checks on the host

- tests/cpp/test_g2_graphs.cpp (ctest g2_graphs): the switches, the padding plan (each result, the row maps,
  a model of a round in which a row reads the earlier rows of its run: the padded round gives the rows of
  the caller the tokens of the round without padding), the graph cache of the draft step (direct, recorded,
  replayed, each reason), the counter line. Line coverage of src/spec/g2_graphs.hpp by this test: 100 %;
  mutation check: 31 of 31 mutants found.
- The hooks in the two device files have no host test (they call the device); the compile check with the
  CUDA 13.0 compiler covers their syntax and types only.

## 6. Card checks (not run)

EVIDENCE/G2_card.sh BUILD_DIR MODEL_DIR IDS_JSON OUT_DIR, at most 90 card seconds: bit step (8 sequences in 4
slots against the single-stream reference path with MX_REF=1, node G2 on and off; counters), a sampled bit
step (on against off, host check of 3 rounds), one timing step (16 streams x 19,000, 2 short runs in each
round, off / on / off in one process: `mx_decode_pt --bench --spec --short-runs 2 --g2-ab`).

## 7. Idea table

| # | Idea | Prediction | Result | State |
|---|---|---|---|---|
| 1 | Padding rows for rounds with short runs (graph of the full round) | 3.0 to 4.6 ms for each such round; 0.6 to 1.6 ms of the cell mean [C] | not measured | built, default on, NOT verified on the card |
| 2 | One graph for each pattern of run lengths, bounded cache | most recordings cost more than they save in a cell [C/E] | - | not built |
| 3 | Run kernels with a fixed grid and empty parts | no gain over idea 1; another launch geometry | - | not built |
| 4 | Draft step as one recorded graph for each key | 0.13 to 0.15 ms of 4.58 ms [C] | not measured | built, default on, NOT verified on the card |
| 5 | Groups without edges in the draft graph | about 0.25 ms [C/E] | - | not built (needs the scratch proof) |
| 6 | One page-locked copy for the host terms of the draft step | 0.04 to 0.08 ms [E] | - | not built |
