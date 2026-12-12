# Idea log G1: row plan of the experts on the device, one launch graph for a round

Date: 2026-12-12. Device: RTX PRO 6000 Blackwell, 188 SMs, sm_120, CUDA 13.0. Base: commit 4cba226.

Scope: `kernels/g1_route.cuh` (new), `src/engine/g1_plan.hpp` (new), `src/engine/g1_path.cuh` (new),
`src/engine/g1_hooks.cuh` (new), `cmake/g1.cmake` (new), `tests/cpp/test_g1_plan.cpp` and `tests/cpp/test_g1_emu.cpp`
(new), hook blocks with the mark "G1 hook" in `src/engine/ref_engine.cu`, `src/engine/batch_engine.cuh`,
`src/engine/batch_engine.hpp`, `src/engine/fast_path.cuh` (1 line), `kernels/fast_gemm_rowsl.cuh`,
`kernels/fast_gemm_rows16.cuh`, `kernels/fast_gemm_v2.cuh` (1 line each), `tools/mx_decode.cpp` and `CMakeLists.txt`
(1 line).
Switch: `MX_G1=0` gives the present path (the host plan); default on. `MX_REF=1` is the reference path (node G1 is
then off: the fast expert kernels are off). Counters: one JSON line `mx_g1_stats` with `MX_FAST_STATS=1`.

Labels: [M] measured (source named), [C] computed from measured values or counted from source, [E] estimate,
[H] hypothesis, [F] fact read from source.

STATE: BUILT, NOT MEASURED. No card job ran in this node. Each time below is a prediction. The card script of the
node (kept with the node result, outside the repository) gives the bits and the times.

## 1. The present path [F]

One decode round or verify round has 48 layer applications. In each one the host does these steps
(`RefEngine::Impl::moe_route_host`, `n1_route_plan`, `FastPath::expert`):

1. a synchronous copy of the expert ids of the rows to the host (this copy waits for the device);
2. the sort of the rows by expert (`sort_rows_by_expert`);
3. one synchronous copy of the three row maps to the device;
4. for each of the two expert GEMMs: the choice of the kernel from the routed rows, the tile list
   (`make_row_tiles`) and one synchronous copy of the list to the device;
5. three direct launches (gate/up GEMM, SwiGLU, down GEMM).

A launch graph can not hold a host step, so a round is recorded as 49 graph segments, and the launches of step 5
are not in a graph: their grids change with the routing.

Numbers of a verify round of 128 rows at 16 streams x 19,000:

| Value | ms | Label |
|---|---|---|
| Full round, p50 | 54.8 | [M] result file of the task, batch 3 |
| The same without launch graphs | 59.8 | [M] same |
| Profiler node `router` (router GEMM, top-8, steps 1 to 3) | 2.2 | [M] same (direct launches, a synchronisation for each node group) |
| Router GEMM + top-8 alone: 48 x (14.3 + 4.1) us | 0.88 | [C] from the launch times of node R2 |
| Steps 1 to 3 | 1.2 to 1.3 | [C] 2.2 - 0.88 |
| Host time between the node groups | 1.07 | [M] same |

## 2. What the rival does [F]

It routes the experts on the device and replays ONE graph for each step. Its full step with its draft model in the
same cell: 33.4 ms [M, result file of the task].

## 3. The change

- `k_g1_plan` (one CTA, 128 threads, one thread for each expert) reads the expert ids of the rows on the device
  and writes the three row maps, the expert offsets and the tile list (two lists when the two GEMMs have different
  tile scales: weight definition `exact`). It writes the bytes of `sort_rows_by_expert` and `make_row_tiles`:
  ascending expert, and inside an expert the ascending flat row. Method: one byte for each flat row in shared
  memory; each thread counts the bytes that are equal to its expert (4 bytes for each compare, population count),
  a prefix sum over the experts gives the offsets and the first tile of each expert, and a second pass writes
  the places of the rows. Integer code only.
- The tile list has a fixed size: `min(rows, experts) + rows / tile_rows` tiles (the largest number that the routing
  can give). The tiles after the last real one have no rows. The three expert kernels of a round (`k_nvl`,
  `k_nv16`, `k_gemm2`) return at once for such a tile (1 line each). So the grid of an expert launch depends only on
  the row count of the round.
- The kernel of an expert call does not depend on the routing (`g1_choice`). See section 4.
- A round then has no host step between the token copy at its start and the copy of the greedy tokens at its end:
  it is recorded as ONE graph and replayed with one call. The graphs of the two states of the switch are kept in
  separate sets, so `BatchEngine::set_g1` changes the state with no new recording.
- Rounds only (plain and verify). A round keeps the present path, with a counter for the reason, when: the switch
  is off; a fast expert kernel is off; a kernel variant is set by hand or `MX_FAST_ROUTE_DUMP` is set; no kernel
  with a fixed grid exists for a call; the round has more than 4,096 flat rows (512 rows); an address condition is
  not met; an expert kernel could not start (then node G1 stays off).

## 4. The kernel choice: the one difference to the present path

The present rule reads the routed rows of each call (`FastPath::expert`). Node G1 can not do this: the kernel of a
graph node is fixed. `g1_choice` gives:

| Call | Node G1 | Present rule |
|---|---|---|
| NVFP4 gate/up | `k_nvl` x2w8c1, tiles of 16 rows | the same when the 16-row tiles are at most 150 % of the experts with rows; else `k_nvr` with tiles of 32 or 64 rows |
| NVFP4 down | `k_nv16` n16w8c2nb, tiles of 16 rows | the same, with the same limit |
| MXFP8 (4 of the 48 layer applications) | up to 512 flat rows (64 rows): `k_gemm2` w4yk128 (16 x 64); above: mid2yk128 (64 x 64) | w4yk128 when the 16-row tiles are at most 9 / 8 of the experts with rows; else mid2yk128 |

Bits: each of these kernels gives the bits of the reference kernels (the standing gates of the tree; in the host
emulation `tests/cpp/test_g1_emu.cpp` compares the kernel of node G1 with the kernel that the present rule chooses
and with the reference kernels, also for routings in which the two paths use different kernels). So the choice
changes no output bit.

Time: a round whose routing is far from the usual one can run a slower kernel than the present rule gives. Size of
this effect [M*, `src/engine/fast_plan.hpp`]: the limit of 150 % against 250 % changed a verify round of 128 rows by
0.13 ms (46.98 -> 46.85); the two MXFP8 forms differ by 3 to 9 % of the MXFP8 expert time (about 2 ms of a round
[C]: 4 of 48 applications of 23.8 ms), which is below 0.2 ms.

## 5. Prediction (before the card run)

Removed for each round: steps 1 to 3 (1.2 to 1.3 ms [C], section 1); 96 synchronous copies of a tile list (8 to
12 us each [E]: 0.8 to 1.1 ms; part of it is hidden behind device work [H]); 48 of the 49 graph starts and 144
direct launches, which become graph nodes (0.3 to 0.6 ms [E]; basis: the graphs gave 5.0 ms for about 1,250
launches [M], 4 us for each launch).
Added for each round: 48 launches of `k_g1_plan` in the chain of the graph (4 to 19 us each: 0.2 to 0.9 ms [E];
basis: a small kernel costs about 19 us of device time in sequence [M*, docs/DECODE_PATH.md]; the kernel has about
600 loop steps for each thread at 1,024 flat rows [C]); CTAs that return at once (about 30 % of the tile grid of an
expert launch: 0.1 to 0.3 ms [E]); the kernel choice (up to 0.2 ms, section 4).

Predicted gain of the verify round at 16 x 19,000: 1.0 to 2.0 ms of 54.8 ms (1.8 to 3.6 %), most probable 1.5 ms
[E]. Confidence: 60 % for a gain of 0.8 ms or more; 15 % for no provable change or a loss (the plan kernel or the
CTAs with no rows cost more than the estimate). A plain round of 16 rows (p50 22.5 ms [M*]) has the same host steps,
so about the same gain in ms [H].

This node does not close the gap to the rival (54.8 against 33.4 ms): it removes the host steps between the layer
applications, which the next steps need (graphs for rounds with short runs, a longer chain with no host step).

## 6. What is checked, and how

On the host (no card):

- `tests/cpp/test_g1_plan.cpp`: the kernel choice, the size of the tile list, each reason to keep the present path
  and their order, the host model of the plan, the counter line.
- `tests/cpp/test_g1_emu.cpp` (CUDA emulation): `k_g1_plan` against the host functions for 17 routings (the shapes
  of the engine with 128 experts: 8, 128, 800, 1,024 and 4,096 flat rows, random and skewed; one expert; experts
  with no row; row counts that are not a multiple of 4) x 4 tile sizes x 3 scale forms: each byte of the maps, the
  offsets and the lists, guard values after each array, the device counters, a bad expert id, a list that is too
  short. Then 18 expert GEMMs (NVFP4 with both weight definitions, MXFP8; gate/up and down form): node G1 against
  the present path and the reference kernels, byte for byte, with guard values after each output row; when both
  paths run the same kernel the number of tensor-core instructions must be equal (a tile with no rows runs none).
- A mutation run (14 mutants of the kernel, the three early returns and the rules): see the node result.
- Compile check with CUDA 13.0.88 (all targets) with no new warning; all host tests of the tree.

On the card (the card script, at most 90 card seconds, one process, tool `mx_decode_pt --bench --spec --g1-aba`):

- Bits: the logits of each row, byte for byte, node G1 on against node G1 off: a verify round of 128 rows with
  direct launches and as a replayed graph, a verify round with short runs, a verify round of 16 runs of 1 row, and
  6 plain rounds as graphs (the reference of a plain round is the verify round of the same rows with node G1 off).
- Counters: the device counts each run of the plan kernel; the number must be equal to the host count (48 for each
  round), which shows that a replayed graph holds the plan kernels; no bad id; no fallback.
- Time: the full speculative round and its verify part with node G1 off / on / off, 12 rounds each after 4 warm
  rounds, in one process.

## 7. What is NOT checked

- Nothing ran on the card: the bits of the real instructions, the recording of a round as one graph (about 1,400
  nodes [C]; the CUDA runtime must accept it), the time.
- Node G1 against `MX_REF=1` on the card is not in the 90 seconds of the card script (it needs more processes).
  The default steps compare node G1 with the present path; the present path against `MX_REF=1` is the standing gate
  (`tools/card_decode.sh`), which runs with node G1 on when it uses the defaults. The card script has the extra step
  `c_ref` for it.
- The lines of the launch code and of the hooks run only on the card: no host test can run them.
- Rounds of more than 512 rows keep the present path (the counter `skip_shape`).

## 8. Ideas of this node

| Idea | State | Reason |
|---|---|---|
| Device plan + fixed tile list + one graph for a round | built | sections 3 to 5 |
| The present kernel rule inside the graph: one launch for each possible kernel, the lists of the others with no rows | not built | each extra launch has the full tile grid of CTAs that return at once and one place in the chain: about 25 us for each of 96 to 192 launches (2.4 to 4.8 ms [E]), more than the predicted gain |
| The present kernel rule with conditional graph nodes (the plan kernel sets the branch) | not built | no use of conditional nodes in this tree; the recording by stream capture does not make them; too much risk for a change that can not run on a card before delivery. Next step when the fixed choice is shown to cost time |
| The device plan for a prefill chunk (`MX_G1_PREFILL`) | not built: the prefill stays on the host plan | the expert kernel of a chunk is chosen from the routed rows between kernels with different tile sizes (`nv16_rule_id`, `nvr_rule_id`, node E2), where the choice is worth 5 to 26 ms for a chunk [M*, src/engine/fast_plan.hpp]; a fixed choice is a risk for the chunk time, and a chunk of 2,048 rows has 16,384 flat rows (the plan kernel holds 4,096). The host plan of a chunk is about 5 ms of 167 ms [C/E, docs/idea-log-E2.md] |
| A smaller fixed tile list (fewer CTAs with no rows) | not possible without the routing | the routing can give `min(rows, experts) + rows / 16` tiles |
| More threads for each expert in the plan kernel | not built | measure the kernel first (the card run gives the round time; an isolated time is a next step) |

## 9. Kill tests of the card run

- Bits: any case that is not equal, a device plan count that is not the host count, a bad id or a fallback: node G1
  is turned off (`MX_G1=0` as the default) and not taken.
- Time: the verify part with node G1 on is above both off states by more than the distance between the two off
  states: turned off. Inside that distance: no provable change; the node can stay on (it removes the host steps
  that later nodes need) or go off, by the decision of the task owner.
