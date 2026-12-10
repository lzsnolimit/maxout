# Native path of the expert GEMMs: numeric definition (node X1, 2026-12-10)

Status: built behind the switch `MX_NATIVE` (default 0 = off). The path CHANGES the output against the BF16 path.
This file defines the numbers. It makes no statement about quality. Measured distances: `docs/idea-log-X1.md`.

Sources: the installed generic engine vLLM 0.35.0rc1.dev663 on the card VM, files `models/inkling2/nvidia/moe.py`,
`ops/moe.py`, `ops/moe_sm120.py`, `ops/activation.py`, `ops/nvfp4.py`, `ops/mxfp8.py`, `ops/block_scales.py`
(read 2026-12-10), and `hf_quant_config.json` of the checkpoint. Code of this engine: `src/engine/native_path.hpp`
(the rule, host and device), `kernels/native_nvfp4.cuh` (kernels), `src/engine/native_path.cuh` (launch),
`src/engine/native_path_hooks.cuh` (engine hook).

## 1. What changes against the BF16 path

BF16 path: the stored expert weights are decoded to BF16 and multiplied with the BF16 activations on the BF16
tensor-core instruction. Native path: the activations of each expert GEMM are first quantised to the format of
the weights of the layer. Nothing else of the layer changes (routing, SwiGLU, sum of the 8 experts).

| Layers | Activation format | GEMM |
|---|---|---|
| 0 to 19 (NVFP4 weights) | NVFP4: E2M1 values, one E4M3 scale for each 16 values of a row, one FP32 scale for each row | instruction `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 ... e2m1.e2m1.f32.ue4m3`: the stored weight bytes and scale codes are the operand registers, no decode |
| 20 to 23 (MXFP8 weights) | MXFP8: E4M3 values, one power-of-two scale for each 32 values of a row | the BF16 kernel of the product path on the quantised activations written back as BF16 (each value is exact in BF16) |

The two GEMMs of a layer application get this: gate/up (activation = the input row of the token, 2,304 values,
one quantisation for each token) and down (activation = the SwiGLU output of each (token, expert) row, 1,152
values, the routing weight is inside, as in the BF16 path).

## 2. NVFP4 activation quantisation (rule "four over six")

Input: one row x of BF16 values (taken as FP32). No fused multiply-add in any step.

1. `amax` = largest |x| of the row. `encoder = min(1536 / amax, FP32_MAX)`, `decoder = 1 / encoder`,
   `outer = amax * (1 / 1536)` (FP32 operations; `1 / 1536` is the FP32 constant).
2. For each block of 16 values, `bmax` = largest |x| of the block. Two candidates c in {6, 4}:
   `scale_c = E4M3(min(bmax * (encoder * (1 / c)), 448))` (round to nearest, ties to even);
   `inverse_c = min(1 / (scale_c * decoder), FP32_MAX)`; value j: `q = E2M1(x[j] * inverse_c)` (round to nearest,
   ties to the even code, saturation at 6; the sign bit is the sign bit of x);
   `error_c` = sum over the block of `|(q * scale_c) * outer - x[j]|`, added in pairs (neighbours first).
3. The block keeps candidate 4 when `error_4 < error_6`, else candidate 6.
4. Stored: value 2 j in the low nibble of byte j (8 bytes for each block), the E4M3 code of the block scale, and
   `amax` of the row.

The value that the GEMM uses for x[j] is `q * scale` (exact), and the row factor `amax / 1536` goes to the output.

## 3. NVFP4 GEMM

For output row r (activation row a(r), expert e) and column n:

`C[r][n] = BF16(acc * ((amax[a(r)] * s[e]) * (1 / 1536)))`, with `s[e] = weight amax[e] / denominator` (FP32,
the outer scale of the weight definition `exact`), and `acc` = the FP32 accumulator after one instruction for
each 64 values of k, in ascending k. Inside one instruction the products `(q_a * scale_a) * (q_w * scale_w)` of
64 values are added to the accumulator. Measured on the card: for random registers the instruction gives the
FP32 rounding of (accumulator + exact sum of the 64 products) (512 of 512 values equal to this model;
`tools/mx_bench_native --probe`).

The weight value is `E2M1 value * E4M3 block scale` (exact, the stored bits). The option `--expert-weights`
(`hf`, `bf16`, `exact`: how the outer scale is rounded into a BF16 weight) has no effect on the native path.

## 4. MXFP8 activation quantisation

For each block of 32 values of a row: `amax` = largest |x|; `raw = amax * (1 / 448)`; scale = the least power of
two that is not below `raw` (exponent byte = ((bits(raw) + 0x007FFFFF) & 0x7F800000) >> 23, at most 254; 0 when
raw <= 2^-127; 255 when a value is NaN); value = `E4M3(clamp(x * (1 / scale), -448, 448))` (round to nearest,
ties to even). The GEMM uses `E4M3 value * scale` as a BF16 value (exact) and the BF16 kernel with the decoded
BF16 weights: FP32 accumulator, one BF16 instruction for each 16 values of k.

## 5. Differences from vLLM (each one named; all are below the quantisation step but for item 1; item 3 is no
difference in the measured cases)

1. SwiGLU. vLLM computes the SwiGLU with the approximate instructions `ex2.approx`, `rcp.approx` and
   `tanh.approx`; this engine keeps its own SwiGLU kernel (the same one as in its BF16 path). The input of the
   down quantisation is therefore not bit-equal to vLLM. Reason: the SwiGLU is not part of the native path; one
   definition for both paths of this engine keeps the comparison native against BF16 clean.
2. Row scale of the output. vLLM: `(amax_x * w_amax) * rcp(1536 * denominator)`. This engine:
   `(amax_x * (w_amax / denominator)) * (1 / 1536)`. The same value up to FP32 rounding (a few units in the last
   place before the BF16 rounding). Reason: the engine holds `w_amax / denominator` for each expert.
3. E2M1 and E4M3 conversion. vLLM uses the hardware conversions (`cvt.rn.satfinite.e2m1x2.f32`, the E4M3 cast of
   its compiler); this engine uses integer and compare code with the same rule (round to nearest, ties to even,
   saturation), so that host tests and the device give the same bits. Measured on the card (2026-12-10,
   `tools/card_native.sh`, step `parity`): the quantisation kernels of this engine against the functions
   `nvfp4_quantize` and `mxfp8_quantize` of the installed vLLM, 256 rows of 2,304 values and 256 rows of 1,152
   values (bell-shaped rows of different size, a zero row, zero blocks, outliers of 3,000, a row of values near
   1e-20): NVFP4 0 of 55,296 blocks differ (packed values, scale codes) and 0 of 512 row maxima; MXFP8 0 of
   884,736 values differ (bits, with the sign of zero). So the quantised activations are BIT-EQUAL to vLLM for
   the same BF16 input. NaN and infinity inputs were not compared.
4. Accumulation order of the MXFP8 GEMM and of the NVFP4 GEMM tiles. vLLM: K steps of 128 (MXFP8, BF16 instruction
   on both operands converted to BF16) and of 512 values (NVFP4, its compiler splits them into instructions).
   This engine: ascending instructions of 16 values (MXFP8) and of 64 values (NVFP4). FP32 rounding only.
5. Output of the gate/up GEMM. Both engines round it to BF16 before the SwiGLU. No difference.
6. vLLM applies the routing weight inside the SwiGLU before the down quantisation; this engine does the same.
7. vLLM on this card does NOT use the native FP8 instruction for the MXFP8 layers; it quantises the activations
   to MXFP8 and multiplies BF16 values. This engine does the same. A native FP8 kernel would have the same
   numbers up to accumulation order; it was not built, because the floor of these layers is the weight bytes
   at each measured shape (`docs/idea-log-X1.md`, bound).
8. Padding rows and tile layout of vLLM (R8c4 / R128c4 scale layout, tile-padded rows) are storage only; they
   do not change values.

## 6. Switch

`MX_NATIVE=0` (default): BF16 path. `MX_NATIVE=1`: native path for all expert GEMMs of the single-stream forward
code. `MX_NATIVE=2`: compare mode (both paths on the same input for each layer application, the BF16 result is
kept, one JSON line for each application on stderr). The hook is `hook-request-x1.diff` (not in the live
`ref_engine.cu` when this file was written). Enabling the path where it counts is the owner's decision.
