# Idea log of node X1: native FP4 / FP8 expert activations (2026-12-10)

Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis. The native path changes the output against the
BF16 path; its switch `MX_NATIVE` is off by default; nothing here claims quality. Numeric definition:
`docs/NATIVE_PATH.md`. Card: one RTX PRO 6000 Blackwell (shared VM). Tree: copy of the live tree of
2026-12-10 07:10 UTC plus the files of this node. "clean" = under the exclusive card lock and the repeats agree.

## 1. Bound (arithmetic, before any code) [C]

Floor of one layer application = max(weight bytes / 1,536 GB/s, FLOP / tensor-core peak).

| Shape | Format | Bytes us | BF16 compute us | Native compute us | BF16 floor | Native floor |
|---|---|---|---|---|---|---|
| 16 rows, 55 experts | NVFP4 | 160.4 | 4.4 | 1.1 | 160.4 | 160.4 |
| 128 rows, 95 experts | NVFP4 | 277.0 | 34.9 | 8.7 | 277.0 | 277.0 |
| 2,048 rows, 128 experts | NVFP4 | 373.2 | 558.0 | 139.5 | 558.0 | 373.2 |
| 16 / 128 / 2,048 rows | MXFP8 | 294.0 / 507.9 / 684.3 | 4.4 / 34.9 / 558.0 | 2.2 / 17.4 / 279.0 | bytes | bytes |

- Decode rounds: the floor is the weight bytes on both paths. The native path can only win what the BF16
  kernels lose to the decode. At 1.3 x the floor: 11 % of a plain round of 16 rows and 10 % of a verify round of
  128 rows.
- Prefill chunk of 2,048 rows: the BF16 path is compute-bound, the native path is byte-bound: 32 % of the chunk
  at 1.3 x the native floor.
- MXFP8: byte-bound at each shape also with the FP8 instruction. Closed by arithmetic: no native FP8 kernel.
  Reopen if: a chunk above about 5,000 rows becomes the product shape (FP8 compute 279 us at 2,048 rows grows
  with the rows; the bytes do not).

## 2. Facts found (for other nodes)

1. The block-scaled FP4 instruction on this card, measured with random registers [M]: result = FP32 rounding of
   (accumulator + exact sum of the 64 scaled products): 512 of 512 values equal to this host model. Operand map:
   value i of a register in bits 4 i .. 4 i + 3; a0 / a1 / a2 / a3 = (row g, k 8 tid ..), (row g + 8, same),
   (row g, k 32 + 8 tid ..), (row g + 8, same); b0 / b1 = column g, k 8 tid .. and k 32 + 8 tid ..; with the
   selectors {0, 0}: the scale register of lane 4 g gives the 4 block scales of row g, lane 4 g + 1 those of
   row g + 8 (matrix A), lane 4 g those of column g (matrix B); byte q = values 16 q .. 16 q + 15. The scale
   registers of the other lanes are not used.
2. The stored NVFP4 layout of the checkpoint (value 2 j in the low nibble of byte j, rows along the input axis,
   one E4M3 code for each 16 values) IS the operand layout of the instruction: the registers b0, b1 are stored
   words and the scale register is 4 stored codes. No shuffle, no table, no shared memory is needed.
3. Removing the decode does not remove the limit of the decode-round kernels. The first native form (4-byte
   loads, 16 bytes of each of 8 weight rows in one load instruction of a warp) runs at 147..167 % of the byte
   floor at 16 rows, the same place as the BF16 16-row kernel (140..157 %). This supports the finding of node N6:
   the limit is the form of the load instructions, not the decode.

## 3. Idea table

Unit: us of one GEMM of a layer application with its quantisation launch (isolated, synthetic weights with the
scale codes of the checkpoint, routing of mx_bench_kernels, cold read before each round, 20 rounds, exclusive
lock). "before" = BF16 `hf` rule kernel in the same batch. dec16 = 16 rows, 55 experts; spec16 = 128 rows, 95
experts; chunk2048 = 2,048 rows, 128 experts. Batch b5 unless another batch is named (2 repeats, card empty).

| # | Idea | Isolated before -> after | Output identical to BF16 | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 1 | Direct form `k_nvn`, one row tile for each warp (x8c2m1u2 and 3 more; batch b1) | dec16 gate/up 168.4 -> 262..325; chunk2048 gate/up 1,038.9 -> 1,162..1,730 | no (by design) | scratch for the packed rows (0.56 byte for each activation value) | rejected: slower at each shape |
| 2 | Direct form with 4 row tiles for each warp (x4c2m4u1; 168 registers, 3 CTAs on one SM) | down: dec16 77.4 -> 81.6, spec16 131.7 -> 125.4, chunk2048 542.5 -> 434.9 (1.25 x); gate/up: dec16 170.3 -> 186.8, chunk2048 1,047.8 -> 750.4 | no | same | kept for the down GEMM (classes 0 and 2). The GEMM alone is at 120..128 % of the byte floor at decode shapes |
| 3 | Loads of 2 or 3 K steps before their instructions (batch b1) | no consistent effect (x4c2m1u3 against x4c4m1u2: 277 against 315 at dec16, 1,730 against 1,360 at chunk2048) | - | - | rejected: the load form is the limit, not the depth |
| 4 | MXFP8 layers with the FP8 instruction | bound 0: byte-bound at each shape | - | - | not built: closed by arithmetic (section 1) |
| 5 | Staged full-line loads `k_nvs` (128 bytes of each of 4 rows in one load instruction; shared memory of the warp; s8c2m2) | gate/up: dec16 170.3 -> 150.8 (1.13 x), spec16 290.3 -> 237.3 (1.22 x), chunk2048 1,047.8 -> 967.6; down: dec16 77.4 -> 93.6, spec16 131.7 -> 140.5 | no | 2.2 KiB of shared memory for each warp | kept for gate/up of decode rounds (class 1); rejected for down and for prefill |
| 6 | Row-pair full lines for the down GEMM `k_nvsp` (two rows of 576 bytes = 9 whole lines) | dec16 down 77.4 -> 92.9; spec16 131.7 -> 141.1 | no | 47 KiB of shared memory for each CTA | rejected: no gain over idea 5 on the down GEMM, so the half lines are NOT the reason why the staged form loses there. The reason is not found (see "open") |
| 7 | Prefill form `k_nvp`: packed activations of a chunk in the shared memory of the CTA, all warps read them there (p8c4m2) | chunk2048 gate/up 1,047.8 -> 642.4 (1.63 x); down 542.5 -> 446.9 (direct form: 434.9) | no | 4.9 KiB of shared memory for each CTA | kept for gate/up of prefill (class 3) |
| 8 | Quantisation kernel with 16-byte loads and a two-step row maximum (b5 against b3) | 16,384 rows x 1,152 values: 91.1 -> 82.9; 2,048 x 2,304: 28.1 -> 26.8 | bit-equal to the host rule | 0 | kept; small. The quantisation is 19 % of the native down GEMM at the prefill shape |
| 9 | MXFP8 layers: quantise the activations, write them back as BF16, run the present BF16 kernel | cost only: +25 us for each GEMM at decode shapes, +92 / +308 us at chunk2048 (gate/up / down) before idea 10 | no | one BF16 scratch of the activations | kept: it gives the numbers of the generic engine for these layers; it is a pure cost in time |
| 10 | MXFP8 quantisation kernel with 16-byte loads and stores (b7 against b5) | 16 rows x 2,304: 26.4 -> 17.0; 2,048 x 2,304: 92.3 -> 31.7; 16,384 x 1,152: 317.0 -> 106.9 | bit-equal to the host rule; native logit dump unchanged | 0 | kept |

Rule of the engine (`kNvnRule`, switch `MX_NATIVE_RULE` for tuning): class 0 (few rows for each expert, down)
x4c2m4u1; class 1 (few rows, gate/up) s8c2m2; class 2 (many rows, down) x4c2m4u1; class 3 (many rows, gate/up)
p8c4m2. One NVFP4 layer application (gate/up + down), BF16 -> native, mean of the 2 repeats: 247.6 -> 232.3 us
at 16 rows (-6 %), 422.0 -> 362.6 at 128 rows (-14 %), 1,590.5 -> 1,077.3 at 2,048 rows (-32 %). Percent of the
native byte floor: 145 %, 131 %, 289 %.

Stop reason: deadline of the node. The prefill shape is far from its floor (289 %): ideas remain (section 7).

## 4. In situ (hook of this node in a copy of the tree; `mx_ref --profile`, final tree, batch b7, card empty) [M]

| Shape | Switch off ms | Switch on ms | Gain | experts gate/up ms | experts down ms |
|---|---|---|---|---|---|
| Prefill chunk, 2,048 rows, position 0 | 179.7, 179.6 | 158.2, 158.0 | 21.6 ms = 12.0 % | 54.0, 54.4 -> 37.0, 36.9 | 28.3, 28.5 -> 24.2, 24.1 |
| Prefill chunk, 256 rows | 57.6, 58.1 | 51.3, 51.3 | 6.6 ms = 11.3 % | 20.3, 20.5 -> 15.8, 15.8 | 10.0, 10.1 -> 8.1, 8.1 |
| Decode round of 1 row (after the chunk of 2,048) | 55.0, 55.2 | 55.5, 55.6 | slower by 0.4 ms = 0.8 % | 2.28 -> 2.63 | 1.67 -> 2.03 |

Batch b5 (same rule by `MX_NATIVE_RULE`, MXFP8 quantisation before idea 10): 179.4, 179.6 -> 158.6, 159.3 ms.

The native logit dump is byte-equal for each rule (the variants give the same bits). A round of 1 row is slower:
8 experts with one row each, and 2 more launches for each layer application.

## 5. Deviation and logit distance [M]

- Unit, real activations, 192 layer applications (1,024 tokens, chunk 256): relative L2 error of the layer
  output 10.7 % (NVFP4 layers, median) and 3.6 % (MXFP8 layers); 95 to 98 % of the BF16 output values change.
- Quantisation rule against the functions of vLLM on the card: bit-equal (0 of 55,296 NVFP4 blocks, 0 of
  884,736 MXFP8 values differ; 512 rows).
- In situ, 3 sequences of 1,024 tokens: KL(BF16 `hf` || native) mean 4.0e-3 .. 1.02e-2 (mean 7.9e-3), top-1
  agreement 95.6 .. 99.3 %. BF16 rounding noise of this engine (`hf` against `exact`): 1.5e-3 .. 3.8e-3 (mean
  3.0e-3), top-1 97.9 .. 99.2 %. vLLM (known): 7.3e-3 .. 7.8e-3 native, 3.3e-3 .. 3.6e-3 noise.

## 6. Status of the idea outside the quality rule

Explored behind the default-off switch `MX_NATIVE`; unit-level A/B of speed and of output deviation done; the
conclusion goes to the coordinator. Not enabled.

## 7. Open, ranked by the bound

1. Prefill, NVFP4 experts at 289 % of the native floor (1,077 us against 373 us for each application at 2,048
   rows; 44 applications: 31 ms above the floor in a chunk of 159 ms). Parts [M]: quantisation of the down
   input 82 us (floor about 30 us [C]; fuse it into the SwiGLU kernel: one launch less and no BF16 copy of
   the activations); the GEMMs run at 13 to 15 % of the FP4 tensor-core peak: with the activations in shared
   memory the next limit is not measured (ablations: no weight load, no activation read; not run).
2. Decode rounds, down GEMM: direct form at 120..128 % (GEMM alone), staged forms slower. Not understood why
   full lines help gate/up and not down (the row-pair test excludes the half lines). Test: the read-only
   kernel of node N6 on the down shape with the patterns of k_nvs and k_nvsp.
3. One tile list for gate/up and down of a layer application (now each native call copies its tiles with a
   blocking copy; the BF16 call does the same), and the quantisation launches inside a recorded graph: needed
   before the path can run in the decode rounds of node N1.
4. Closed doors with their "reopen if": native FP8 kernel (reopen above about 5,000 chunk rows); loads of more K
   steps before the instructions (reopen if a later form is latency-bound).
