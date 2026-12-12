# Idea log of node H1b: the expert kernel form k_nvq as a default

Labels: [M] measured on the card (document named), [C] computed from [M] and source, [E] estimate, [H] hypothesis.
State of this file: the node is built and checked on the host. NO number of this node is measured on the card.

## 1. What the node is

Node E2 runs the NVFP4 expert GEMM of a prefill chunk with `k_nvp<4, 8, 2, 64>` (row tiles of 64 rows, 2 CTAs for
each SM). An expert with 65 to 128 rows then reads and decodes its stored weights two times.

Node H1b adds the kernel `k_nvq` (`kernels/fast_gemm_rowsq.cuh`): the form of `k_nvp` with fewer live registers.
With 8 instruction tiles of 16 rows for each warp it stays at 128 registers, so 2 CTAs for each SM stay. One read
and one decode of the stored weights of a column block then serve 128 rows of an expert.

| Form | Kernel | Tile | Registers, spill [M, assembler of CUDA 13.0.88] |
|---|---|---|---|
| 0 | `k_nvp<4,8,2,64>` (node E2) | 64 x 128, 8 warps, 2 CTAs for each SM | 122, 0 |
| 1 | `k_nvq<8,8,2,64,2>` | 128 x 128, 8 warps, 2 CTAs for each SM | 128, 8 bytes |
| 2 | `k_nvq<8,4,4,64,2>` | 128 x 128, 4 warps with 4 column tiles, 2 CTAs for each SM | 255, 0 |
| 3 | `k_nvq<4,8,2,64,3>` | 64 x 128, 8 warps, 3 CTAs for each SM | 80, 16 bytes |

Bits: each form gives each output value the same operands, the same tensor-core instruction and the same order of
the K steps as `k_nvp` and `k_nvr`. Only the place of the decode in the K step and the row tile change. The table
and the table check are those of node E2.

## 2. The rule (which call gets a form)

`e2_q_form` in `src/engine/e2_plan.hpp`, asked by `FastPath::expert` BEFORE the row tiles are made:

1. The call must be a call that node E2 runs today with `k_nvp<4,8,2,64>`: `MX_E2` on, a prefill chunk, the k_nvr
   variant 36 from the engine rule, the outer scale inside the weight. If not: nothing changes (the tiles, the
   kernel and the counters of the call are those without this node).
2. The form of the matrix must not be 0. gate/up (K = N) has the constant `kE2QFormGateUp`, down (K < N) has the
   constant `kE2QFormDown`.
3. The call must have a mean of `kE2QMinMean` = 128 rows or more for each expert with rows. A chunk of 2,048 rows
   always has it (16,384 rows, 128 experts). A smaller last chunk keeps `k_nvp`: the card script does not measure it.
4. The table of the matrix set must pass its check. If not: the tiles of the variant, and `k_nvr` runs the call (as
   in node E2).

The form is chosen before the tiles are made. So each call that does not get a form has the row tiles and the
kernel that it has without this node, with no second tile list and no second copy. This closes the finding of the
review of node H1: the first design put the 128-row variant of `k_nvr` into the map of `MX_FAST_NVR`, and each call
that node E2 did not take then ran a slow kernel. The map is not changed now.

Switch: `MX_E2_Q`. Not set or `1`: on, with the two constants. `0`: off. Two digits `GD` (each 0..3): the form G
for gate/up and D for down, for measurements (the card script uses this).
Counters (`MX_FAST_STATS=1`, line `mx_e2_stats`): `e2q8w8c2k64`, `e2q8w4c4k64`, `e2q4w8c2k64m3` (launches of the
forms), `q_skip_switch`, `q_skip_mean` (calls of `k_nvp<4,8,2,64>` that did not get a form, by reason), and the
counters of node E2.

## 3. Predicted gain and its basis

Basis [M, docs/idea-log-P1.md section 17 and the card session of node E2]: one gate/up application at 2,048 chunk
rows takes about 870 us with `k_nvp`; the same kernel form with no weight work takes 639 us. So the read and the
decode of the weights are 231 us or more of 870 us (up to 370 us with the transport of the stored bytes).
With row tiles of 128 rows, an expert with 65 to 128 rows does this work one time in place of two times, and an
expert with 129 to 192 rows two times in place of three: about 40 % less at a uniform route of 2,048 rows [C].
0.4 x (231 to 370) = 92 to 148 us: 870 -> 722 to 778 us (form / base 0.83 to 0.89). The NVFP4 GEMMs of a chunk:
57.7 -> about 48 to 51.5 ms.

Prediction for form 1 on both matrices: 5 to 10 ms for each chunk of 2,048 rows (3 to 6 % of the chunk of 167 ms
[M]). Confidence: 50 % for 5 ms or more [E].

Why the confidence is low: (a) the only device evidence for row tiles of 128 rows is against them: the 128-row
forms of `k_nvr` had 164 to 255 registers, one CTA for each SM, and were 16 to 80 % slower [M, docs/idea-log-P1.md
idea 29]; form 1 removes the register cause, but it is not measured; (b) the decode is directly before its
instructions (less overlap with the loads); (c) 8 bytes of spill at an unknown place; (d) a CTA stages 128 rows
between its two barriers.
Forms 2 and 3 have no measured basis [H]. They are in the card script because one timing of each costs about one
card second.

The two constants in this diff are the best estimate: form 1 for gate/up and form 1 for down.

## 4. How the card script sets the two constants

`H1b_card.sh` (not in the repository) runs, in 90 card seconds at most: the device bit check of each form, the
isolated timing base / form / base of each form at 2,048 chunk rows, and prints the line `b_best`:
`SET kE2QFormGateUp=G kE2QFormDown=D`. For each matrix, G or D is the form with the lowest form / base of the forms
that are 5 % or more faster than `k_nvp` on both routes, or 0. Then it runs the end-to-end dump compare against
`MX_REF=1` and the in-situ chunk time off / on / off with `MX_E2_Q=GD`.

If the line is not `1 1`: set the two constants in `src/engine/e2_plan.hpp` (one host test has the expected value
of the default switch from the constants, so no test changes), or run with `MX_E2_Q=GD`.
If no form is 5 % faster, or a bit check fails: `MX_E2_Q=0`, or the two constants 0.

## 5. What is checked, and what is not

Checked on the host: the three forms against `k_nvr` and against the reference kernels in the CUDA emulation (12
cases, part tiles, part column blocks); the rule, the switch and the counters by unit tests; mutants; the device
compile of all targets with the register counts.

NOT checked: each device bit (the byte permute, the tensor core, the launch bound); each time; the hook lines in
`src/engine/fast_path.cuh` and `src/engine/e2_path.cuh` and the tool `tests/cpp/test_e2_card.cpp` (they run only on
a device); the rule at a chunk size other than 2,048 and 4,096 rows.

## 6. Ideas

| # | Idea | State |
|---|---|---|
| 1 | Form 1: 128 rows for one decode at 128 registers | built, not measured |
| 2 | Form 2: 4 warps with 4 column tiles (one activation stage for 4 column tiles of a warp) | built, not measured, no basis |
| 3 | Form 3: the 64-row tile at 80 registers, 3 CTAs for each SM | built, not measured, no basis |
| 4 | The 128-row variant of `k_nvr` in the default map of `MX_FAST_NVR` | DROPPED: each call that node E2 does not take would run a kernel that is 16 to 80 % slower [M] |
| 5 | A rule for each expert (128-row tiles only for experts with 96 rows or more, as the rival's library) | not built: a part tile of `k_nvq` skips the row tiles with no rows, so the possible gain is small [E]; needs two kernels for one call |
| 6 | A lower mean limit than 128 for the last chunk of a prompt | not built: not measured by the card script; one line (`kE2QMinMean`) when a measurement exists |
