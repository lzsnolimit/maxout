# Architecture: reference path (stage 1)

Engine for one NVIDIA RTX PRO 6000 Blackwell 96 GB on Linux and `thinkingmachines/Inkling-2-Mini` (commit `fcd43a42`) at the official precision. This file describes stage 1: the reference path (the later `REF=1` path), its profiler and the output comparison tool. Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis, [F] read in a source file.

State: one stream, text only (the vision tower is not loaded), prefill in chunks and greedy decode, token ids from a file. Not in stage 1: the draft model, more than one stream, the HTTP service, the C++ tokenizer, the fast kernels.

## 1. Files

| Path | Content |
|---|---|
| `CMakeLists.txt` | Build. One command: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build --output-on-failure`. Device code is compiled with `-gencode arch=compute_120a,code=sm_120a -fmad=false`. `-DMX_BUILD_CUDA=OFF` builds the host library and the host tests only. |
| `src/core/numeric.hpp` | BF16, E2M1, E4M3, UE8M0, NVFP4 and MXFP8 decode rules (host and device). |
| `src/core/config.hpp` | Model dimensions and the plan of the 48 layer applications. |
| `src/format/safetensors.*` | Read-only safetensors reader (mapped file) and the loader checksum. |
| `src/cache/kv_ring.hpp` | Index rules of the KV cache (host and device). |
| `src/io/*.hpp` | Token id files, top-k, `.npz` writer. |
| `kernels/ref_kernels.cuh` | All reference kernels. |
| `src/engine/expert_plan.hpp` | Host plan of the expert GEMMs: rows sorted by expert, row tiles. |
| `src/engine/ref_engine.*` | Loader, buffers, the forward path, the profiler, the card self tests. |
| `tools/mx_ref.cpp` | CLI: `--checksum`, `--gemm-selftest`, `--dump-logits`, `--generate`, `--profile`; `--expert-weights hf\|bf16\|exact` selects the expert weight definition (section 5). |
| `tools/compare_logits.py` | Comparison of two logit dumps (`docs/REF_FORMAT.md`). |
| `tools/ref_vllm_dump.py`, `tools/ref_hf_dump.py`, `tools/make_token_ids.py` | Measurement tools: reference dumps from the installed vLLM and from the Hugging Face transformers implementation, token id files from the tokenizer of the checkpoint. |
| `tools/card_test.sh` | Tests that need the card and the checkpoint. |
| `tests/cpp/*`, `tests/test_compare_logits.py` | Host tests (ctest) and the tests of the comparison tool (pytest). |

## 2. Model structure (as the reference engines define it)

Sources [F]: vLLM 0.35.0rc1.dev599 `vllm/models/inkling2/nvidia/{model,loop,attention,moe,sconv}.py` and `ops/*.py`; transformers 5.26.0 `models/inkling2_loop/modeling_inkling2_loop.py`. The two sources agree on the structure; they differ in rounding points (section 5).

- 24 layers; layers 6..17 run 3 times: 48 layer applications in the order 0..5, (6..17) x 3, 18..23. Layers 5, 11, 17, 23 have global attention, the others a window of 1,024 positions. Each application has its own KV cache and its own 4 convolution states (`loop.py` docstring; `loop_share_cache` is false and cannot be set for this checkpoint).
- The residual stream is a stack of blocks of 6 layers. The input of each sublayer is a softmax mix ("block attention residual") of the RMS-normalised finished blocks and the running block, with one learned query per sublayer (3 queries for the q, k, v inputs of a global layer). The first layer of a block (0, 6, 12, 18) closes the running block and starts a new one.
- Attention of one application: q, relative states r, output gate and sink from the q input; k and v from the k and v inputs (the same input in a local layer of pass 0). k and v pass a causal short convolution over 4 positions (static taps in local layers; static plus projected per-token taps in global layers), then k gets a per-head L2 clip and v a per-head RMS norm; these are the cached values. q and r get a learned scale and an L2 clip; in global layers they are then scaled by `tau = 1 + 0.1 * log(max((pos + 1) / 8192, 1))`. Logit = `q.k * 128^-0.5 + rel[distance]`, where `rel = r @ rel_proj` for distances 0..1023 and 0 beyond. A per-token sink logit takes probability mass and has a zero value. Output = attention output x sigmoid(gate), then the output projection, then a short convolution (state per application).
- Experts: router logits in FP32; selection by sigmoid(logit) + bias, top 8; weights = sigmoid of the 8 logits, normalised, times 8. `w13` rows are interleaved: row 2j is gate j, row 2j + 1 is up j (`ops/activation.py:63-79`; transformers `conversion_mapping.py:2853-2861` with `Interleave(dim=1)`, `core_model_loading.py:232-251`). Activation: `4 tanh(g / 4) * sigmoid(g) * 25 tanh(u / 25)`. Then the down projection, the weighted sum of the 8 experts and a short convolution that also adds the attention output and the running block.
- Loop: passes 2 and 3 start again from the state before layer 6. Each looped sublayer input (q, k, v, experts) is blended with a message: a mix of the last two blocks of the pass before (4 queries per loop layer), merged by a low-rank controller `(1 - tanh(forget(h))) * dest + tanh(gain(h)) * message`, `h = down(bf16([rms(dest), rms(message)]))`.
- Output: mix with the output query, final RMS norm, unembedding of the first 200,058 rows in FP32, soft cap `30 tanh(x / 30)`.

## 3. Stored formats and loading

The loader maps `model-00001-of-00001.safetensors` and copies each tensor that is not under `model.visual.` to the device with no conversion (BF16, F32, U8, F8_E4M3 as stored). `mx_ref --checksum` computes a position-dependent 64-bit checksum of each tensor on the device (kernel `k_checksum`) and of the same bytes in the file (host, 48 threads) and compares them. The pseudo-queries are FP32 tensors; the engine also keeps device copies scaled by `2304^-0.5` (the reference does this at load: `model.py:158-161`, `loop.py:181-190`).

Dequantisation rules, with the evidence [F]:

| Rule | Evidence |
|---|---|
| NVFP4 byte: the low nibble is the value with the even index, the high nibble the next one. | transformers `core_model_loading.py:777,803` (`e2m1_values[byte & 0xF], e2m1_values[byte >> 4]`); vLLM `ops/nvfp4.py:66-72,133-139` (`low_code \| (high_code << 4)`); 4060 engine `tools/quantize_ik4060.cpp:412`. |
| E2M1 nibble: bit 3 sign; magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. | transformers `core_model_loading.py:782`; vLLM `ops/nvfp4.py:28-63`; 4060 engine `tools/quantize_ik4060.cpp:142-150,365`. |
| NVFP4 block scale: one E4M3 value per 16 values along the input axis (`w13_weight_scale` `[128, 2304, 144]`, `w2_weight_scale` `[128, 2304, 72]`). | checkpoint header (`docs/MODEL_FACTS.md`); `hf_quant_config.json` `weight_block_shape [1, 16]`; transformers `core_model_loading.py:813`; vLLM `moe.py:109-123`. |
| NVFP4 outer scale: one factor per expert, `amax[e] / outer_scale_denominator` (FP32 division). | transformers `core_model_loading.py:804,814`; vLLM `moe.py:209-214` (`amax.data / denominator.data`). |
| MXFP8: E4M3 value times `2^(scale - 127)`, one scale byte per 32 values along the input axis. | transformers `core_model_loading.py:779,809-810`; vLLM `ops/mxfp8.py:14-30`; 4060 engine `tools/quantize_ik4060.cpp:184-185,857`. |

Numeric check of these rules on the official file [M, CPU script, 2026-12-09, layers 0, 7, 19 (NVFP4) and 20, 23 (MXFP8), experts 0, 5, 127]: the largest decoded inner value of each sampled NVFP4 expert is 2,688 (= 6 x 448 = the stored denominator), and the largest decoded weight is equal to the stored `amax` of the expert (ratio 1.0000); the root mean square of the decoded weights is 0.02083 for `w13` and 0.0294..0.0295 for `w2` in the NVFP4 layers and in the MXFP8 layers (2304^-0.5 = 0.02083, 1152^-0.5 = 0.02946). The block scales have no sign bit. The MXFP8 scale bytes are 113..117 (2^-14..2^-10), one per row and 32 values (they are not shared between rows). This check does not test the nibble order (the statistics do not depend on it); the nibble order comes from the three sources above and from the logit comparison.

The 966 padding rows of `unembed.weight` and `embed.weight` (ids 200,058..201,023) are not zero [M, same script]. The engine computes logits for the first 200,058 rows only, as the two reference engines do (transformers `core_model_loading.py:856-878`; vLLM `configs.py:70-72`, `model.py:583-587`).

How the reference path uses the experts: for each layer application, the experts that have rows are dequantised into a BF16 scratch. The MXFP8 value is exact in BF16 (the kernel counts values that are not; the count is printed, expected 0; the transformers loader stores the same bits [M, section 9]). The NVFP4 inner value (E2M1 x E4M3) has at most 6 significant bits and is exact in BF16; the product with the outer scale is not (about 7 % of the products are exact in BF16 [M]). The NVFP4 weight has three definitions (`EngineOptions::expert_weights`, `mx_ref --expert-weights`):

| Name | NVFP4 weight in the product | Who computes this value |
|---|---|---|
| `hf` (default) | `bf16(inner x (bf16(amax) / bf16(denominator)))`: FP32 product, one rounding (kernel `k_dequant_nvfp4_scaled`) | The Hugging Face transformers loader. It casts `amax` and the denominator to BF16 before it computes the factor (`core_model_loading.py:786-815`; the stored denominator 2,688 is exact in BF16). The loaded parameters have these bits [M, section 9]. |
| `bf16` | `bf16(inner x (amax / denominator))` | No reference engine. Check mode: the same rounding with the FP32 factor of the checkpoint. |
| `exact` | `inner` in BF16; `amax / denominator` is one FP32 multiplication of the FP32 accumulator before the rounding of the output | The definition of stage 1 until 2026-12-09 (commit 715dc28). vLLM gives the FP32 factor to its expert kernels as a separate value [F]. The fast expert kernel of the product path computes this definition. |

The activations are BF16 in the three definitions (contract, open question 4).

## 4. Numeric rules of the reference path

- Stored activations and weights are BF16. Sums are FP32. Each stored result is rounded one time, to nearest, ties to even.
- No automatic fused multiply-add (`-fmad=false`); `fmaf` is written where one is used.
- GEMM (`k_gemm_mma`, `k_gemm_group`): the accumulator of one output value starts at 0 and passes through one `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` instruction per group of 16 values of k, in ascending k. This is the reference order of all linear layers and of the experts. A later fast kernel that keeps this order per output value gives the same bits [H1: the result of one output value does not depend on its place in the 16 x 8 tile or on the other rows; `mx_ref --gemm-selftest` tests it on the card]. `k_gemm_scalar` (one fused multiply-add per k, ascending) is a check kernel and not the reference order. Each warp computes one 16 x 8 output tile (`MXK_GEMM_NT 1`); a build with 8 column tiles per warp gave the same bits for a full dump with hidden states [M, section 9].
- Attention (`k_attn`): logits in FP32 from BF16 q and k (fused multiply-add in ascending dimension); the relative logits are rounded to BF16 before they are added (as the two reference engines do); the softmax and the value sum are FP32 in ascending key position; one rounding after the gate and the sink factor.
- Reductions inside one row (norms, mixes) use 256 threads with a fixed tree order.
- The operation order of one row does not depend on the chunk size, so prefill in chunks of any size and decode (chunk of 1 row) give the same bits if H1 is true. `tools/card_test.sh` test 3 checks this.

### 4.1 Attention numerics, version 2 (`--attn-def 2`, `EngineOptions::attn_def = 2`; default of the engine options and of the tools: version 1; default of `mx_server --real-engine` since 2026-12-10: version 2, `docs/SERVER.md`)

Why: version 1 (`k_attn`) is a chain of 128 fused multiply-adds per logit and an FP32 value sum, so no tensor-core kernel can give its bits. Version 2 is a definition that the tensor cores compute exactly, with the rounding points of the Hugging Face code (`modeling_inkling2_loop.py:113-144, 585-590`). It was fixed on 2026-12-10 00:49 UTC, before its comparison with the Hugging Face reference, and was not changed after it. Reference kernel: `k_attn_v2` (`kernels/ref_kernels.cuh`). For the query at position `pos` (keys `lo .. pos`, `lo` as in version 1):

1. `dot_j` = sum over the 128 dimensions of q x k_j. The FP32 accumulator starts at 0 and passes through one `m16n8k16` instruction (BF16 operands) per group of 16 dimensions, in ascending dimension. This is the order of the reference GEMM (section 4, H1).
2. `l_j = bf16(bf16(bf16(dot_j) * scaling) + rel[pos - j])`; no add at distances >= extent. These are the 3 rounding points of the Hugging Face code. `scaling` is FP32 [M: torch multiplies a BF16 tensor by a Python scalar as bf16(f32(x) * f32(scalar)): 0 of 400,000 values differ].
3. `m = max(max_j l_j, sink)`; `e_j = expf(l_j - m)` in FP32. The sink is one more logit of the softmax, with a zero value.
4. `S` = (the block sums, added in ascending block) + `expf(sink - m)`. A block is the 16 ABSOLUTE key positions `16 c .. 16 c + 15`; a key outside the key range gives +0; the sum of one block has the fixed tree order of `mxk::attn2_sum16`.
5. `p_j = bf16(e_j / S)`.
6. `o_d` = sum over the keys of p_j x v_j[d]: the FP32 accumulator starts at 0 and passes through one `m16n8k16` instruction per block of 16 absolute key positions, in ascending block, from the block of the first key to the block of the query position. A key of a block outside the key range has p = +0 [H2: the result does not depend on a finite value operand of such a key; the device compare mode tests it].
7. `out_d = bf16(bf16(o_d) * sigmoid(gate_d))`.

Chunk split: the block grid is on absolute positions and each step is per (query, key) or per (query, block). So no value depends on the chunk size, on the row of the chunk or on the batch: a decode round of one row and a chunk row give the same bits [M: reference kernel, chunks of 256, 64, 37 and 1 rows, byte-equal dumps]. The result of a query DOES depend on its absolute position through the block grid (a query at another position has other blocks); this is part of the definition, as the window start is.

Comparison with the Hugging Face reference (gate A) [M, 24 sequences, 76,032 positions]: section 9, note of 2026-12-10.

Fast kernels (bit-identical to `k_attn_v2`, device compare mode): `k_fast_attn3r` (`kernels/fast_nodes_attn3r.cuh`, default) and `k_fast_attn3` (`kernels/fast_nodes_attn3.cuh`, `MX_FAST_ATTN3_REG=0`). Design and numbers: `docs/idea-log-P2.md` part 3. A chunk below 32 rows (a decode round) runs on `k_attn_v2`.

### 4.2 Attention numerics, definition 3 (`--attn-def 3`, `EngineOptions::attn_def = 3`; NOT a default)

Why: version 2 needs four products per key (three sweeps for the maximum, the sum and the probabilities, then the value product). The rival engine on this card (vLLM, one Triton kernel, `ops/attention_sm90.py:82-257`, read 2026-12-10) needs two: it keeps a running maximum and scales the sum and the value accumulator when the maximum goes up. Definition 3 is that attention, written as a definition that the tensor cores compute exactly and that does not depend on the chunk, on the row of the chunk or on the batch. Reference kernels: `k_attn_v3` (chunk) and `k_attn_v3_round` (rows of a decode round or a verify round), `kernels/attn_v3.cuh`. State: built and tested on the host only (2026-12-11, node A3, `docs/idea-log-A3.md`); no card run, no quality review; the defaults did not change.

For the query at position `pos` (keys `lo .. pos`, `lo` as in version 1):

1. `dot_j` = sum over the 128 dimensions of q x k_j: the FP32 accumulator starts at 0 and passes through one `m16n8k16` instruction (BF16 operands) per group of 16 dimensions, in ascending dimension (step 1 of version 2).
2. `s_j = dot_j * scaling + rel[pos - j]`: one FP32 multiply, then one FP32 add; no add at distances >= extent. The logit is NOT rounded. `rel` is the stored BF16 value.
3. A block is the 16 ABSOLUTE key positions `16 c .. 16 c + 15`. The state of the query is `m = -infinity`, `l = +0`, `acc_d = +0` (128 values). For each block from the block of `lo` to the block of `pos`, in ascending block:
   1. `mb` = the maximum of `s_j` over the keys of the block that are in the key range.
   2. If `mb > m`: `alpha = expf(m - mb)`; `l = l * alpha`; `acc_d = acc_d * alpha` for each d; `m = mb`. (In the first block `alpha` is 0 and the state is 0.)
   3. `e_j = expf(s_j - m)` for a key in the key range; +0 for another place of the block.
   4. `l = l + sum16(e)`, with the fixed order of `mxk::attn3_sum16`: `u_i = (e[2i] + e[2i+1]) + (e[8+2i] + e[9+2i])` for i = 0..3, then `(u_0 + u_1) + (u_2 + u_3)`.
   5. `p_j = bf16(e_j)`. This is the only rounding before the value product. `p` is not normalised. `l` uses the FP32 values `e`.
   6. `acc_d` = one `m16n8k16` instruction: the sum over the 16 places of `p_j x v_j[d]`, with `acc_d` as the accumulator input [H2 of section 4.1: a place with p = +0 can have any finite value operand].
4. `o_d = acc_d / l`; `lse = m + logf(l)`.
5. `out_d = bf16(o_d * sigmoid(gate_d) * sigmoid(lse - sink))`: two FP32 multiplies in this order, ONE rounding. The sink is a factor on the normalised output, as in version 1 and in the rival (in version 2 it is a logit of the sum).

Chunk split: the block grid is on absolute positions and each step is per (query, key) or per (query, block), so no value depends on the chunk size, on the row of the chunk or on the batch. A row of a decode round, a row of a verify round and a chunk row at the same position with the same inputs give the same bits [M on the host emulation: chunks of 13 rows and of 5, 7 and 1 rows; rounds against the scalar model. NOT measured on the card].

What is copied from the rival [F, `ops/attention_sm90.py` unless a row gives another file; `res-c4` of the task]:

| Point | Rival | Definition 3 |
|---|---|---|
| q.k product | BF16 operands, FP32 result (line 192) | the same |
| Rounding of the logit | none (lines 170, 192, 200) | none |
| Relative term | stored one time as BF16, added in FP32 (198-200; `ops/norm.py:180-184`) | the same |
| Softmax | one pass: running maximum per key block; the sum and the accumulator are multiplied by the ratio of the old and the new maximum (202-206, 215) | the same |
| Probability before the value product | not normalised, rounded to BF16 (215); the sum uses the FP32 value (206) | the same |
| Value product | BF16 x BF16, FP32 accumulator over the blocks (215) | the same |
| Normalisation | FP32 division after the last block (218-223) | the same |
| Sink, gate, output | factor `sigmoid(lse - sink)`; FP32 products; one rounding (247-253; `ops/attention.py:303-305`) | the same |

What this definition fixes itself, and why (each is a difference from the rival in the ORDER of FP32 sums or in an elementary function, not in a format or a rounding point):

| Point | Rival | Definition 3 | Reason |
|---|---|---|---|
| Order of the dot product over the 128 dimensions | the lowering of `tl.dot` (not in the source copy) [H] | one chain of 8 instructions, ascending dimension | must be a stated order; it is the order of the reference GEMM |
| Block of the running maximum | 64 or 128 keys, from the row count of its tile (`BLOCK_M`), counted from the first key of the call (260-262, 376) | 16 absolute key positions | the rival's block depends on the tile shape and so on the batch; 16 is the key count of one value instruction |
| Sum of a block | `tl.sum` (order not in the copy) [H] | `mxk::attn3_sum16` | a stated order that one warp makes with two lane exchanges |
| Value product of a block | `acc * alpha + tl.dot(p, v)`: the product of 64 or 128 keys from 0, then one add | one instruction per 16 keys with `acc * alpha` as its accumulator input | the same reason as the block; no extra add |
| Scale by `alpha` | each block (alpha is 1 when the maximum stays) | only when the maximum went up | the same bits for finite values (a multiply by 1 is exact); fewer operations |
| Units | base 2: `s * log2(e)`, `tl.exp2`, `tl.log2` (approximate instructions [H]) | natural units, `expf` and `logf` of the CUDA math library | the functions of the other kernels of this path (section 5 item 6); an approximate instruction has no host model |
| Sigmoid | `ex2.approx` and `rcp.approx` in the prefill gate (`ops/attention.py:256-273`); `1 / (1 + exp2)` in the decode kernel (line 35) | `1 / (1 + expf(-x))` in each path | one form for chunk and round |
| Decode with key splits | several splits, merged with approximate weights; the split count comes from the batch size (`ops/attention.py:381-430, 447-503`) | not copied: one pass over all keys in each path | the split count would make a value depend on the batch |

So definition 3 is not bit-equal to the rival (the rival is not bit-equal to itself across batch shapes: its block size and its split count change). Its formats and rounding points are those of the rival's kernel; the differences are sum orders and the exact elementary functions. Reading of the node [not a review verdict]: this is the class of rule 1 of `CONTRACT.md` ("differs only in sum order or operation fusion", reference set member R3). The two guards of that rule (distance to the rival not above the rival's own run-to-run distance; a paired test at the goal contexts) were NOT run.

Kernels: the reference kernels need no key scratch (one CTA per (row, head); the 16 dots of a block, the block step in one thread, the value instruction). Fast kernels for a prefill chunk, bit-identical to `k_attn_v3` on the host emulation [M] (`kernels/fast_attn_v3.cuh`, switch `MX_A3`, default 1): `k_fast_attn_v3f` (the far keys of a global layer in one pass) and `k_fast_attn_v3t` (the other keys, or all keys of a local layer). A decode round and a verify round run `k_attn_v3_round` (the reference kernel): there is no fast round kernel yet, so definition 3 is NOT READY as a default. The draft model keeps its own attention.

## 5. Known deviations from the reference engines

The reference path follows the structure above with the least number of roundings. The reference engines differ from it and from each other in these points (all are rounding or order differences, not structure):

1. Expert weight value. transformers rounds the dequantised expert weights (inner value x outer scale) to BF16 at load, and its outer scale comes from `amax` rounded to BF16 (`core_model_loading.py:786-815`; relative change of the scale of one expert up to 2^-9 [C]). The default of this path (`hf`, section 3) uses the same weight bits, so this point is not a deviation from transformers. It is a deviation from vLLM, which gives the FP32 outer scale to its expert kernels as a separate factor (`ops/moe_sm90.py:197-199`); `--expert-weights exact` is that definition. Decision of 2026-12-09: the reference of this engine is the Hugging Face implementation, so the default is `hf`. The product path must compute the same weight bits to stay bit-identical to the reference path; its fast expert kernel computes `exact` and does not run with another definition (`RefEngine::Impl::fast_expert`).
2. vLLM on this card (sm_120) quantises the activations of the experts to NVFP4 or MXFP8 (`moe.py:277-291`, `ops/nvfp4.py`, `ops/activation.py`). This path uses BF16 activations (contract). vLLM uses BF16 activations on cards without the native instructions (`ops/moe_sm90.py`), and transformers uses BF16 activations.
3. transformers rounds the attention logits and probabilities to BF16 and rounds the unembedding output to BF16 (`modeling_inkling2_loop.py:128-141,1861`). Version 1 of this path keeps FP32 there. vLLM on this card (one Triton kernel, `ops/attention_sm90.py:82-257`, read 2026-12-10) keeps the logit in FP32 (BF16 operands, FP32 result, no rounding of the logit), but rounds the probability to BF16 before the value product (`attention_sm90.py:215`: the not normalised value exp2(s - running maximum), FP32 sum, new scale per block of 64 or 128 keys). So vLLM has the FP32 logit of version 1 and a BF16 probability as version 2 has, and it is equal to neither. The unembedding output stays FP32 in this path and in vLLM (`hf_quant_config.json`: the unembedding has `fwd_output_dtype float32`). With `--attn-def 2` (section 4.1) this path rounds the attention logits and the probabilities to BF16 at the same points as transformers; what stays different there is the order of the sums (tensor-core groups of 16 dimensions and of 16 key positions against the library order of transformers) and the unembedding output.
4. The routing weight: this path and vLLM multiply inside the activation, before the down projection (`moe.py:273`, `ops/activation.py:79`); transformers multiplies the BF16 output of the down projection (`modeling_inkling2_loop.py:850`).
5. The short convolution after the experts: this path and vLLM add the attention output and the running block in FP32 and round one time (`ops/sconv.py:410-415`); transformers rounds the convolution output first.
6. Elementary functions: vLLM uses approximate device instructions in some kernels (`rsqrt.approx`, `tanh.approx`, `ex2.approx`: `ops/norm.py:15-25`, `ops/activation.py:15-55`). This path uses `rsqrtf` and the CUDA math library (`tanhf`, `expf`, `logf`, `log1pf`).
7. Sum orders: the GEMM order (section 4), the order of the 8 expert rows of a token (slot order of the top-8 selection, descending selection value), reductions in norms. The reference engines use their own orders, which also change with the batch size.
8. The key of the L2 clip of k uses `sqrtf`; q and r use `x * rsqrtf(x)` as vLLM `ops/norm.py:73-83` does.

Measured size of these deviations [M, 2026-12-09, section 9]:

- Against the vLLM BF16-activation path, layer application 0 (two sequences, 10 and 32 positions, vLLM 0.35.0rc1.dev663): the q input of the attention is bit-equal; the attention output after the output projection differs in 32 % of the values by about one BF16 step (relative L2 difference 1.8e-3), while two vLLM evaluations with different step sizes are bit-equal there. So the first difference is in the attention sublayer of application 0 (deviations 6 to 8 and the order of the linear layers), before the experts. After application 0 the running block differs in about 60 % of the values (3.1e-3..3.4e-3; two vLLM evaluations: 1.1e-4..1.3e-4); from application 2 on, the difference to vLLM and the difference of two vLLM evaluations have the same order (4.5e-3 and 3.4e-3).
- The expert weight definition does not explain this difference: with the weights rounded to BF16 (`bf16`) the expert output of application 0 is not nearer to vLLM than with `exact` (4.3e-3 against 3.7e-3..4.0e-3). The input of the experts is already different there, so the test does not show which value the vLLM expert kernels use.
- The three weight definitions against each other and against transformers at the logits: section 9. They cannot be told apart at the logits: each pair differs by the size of the order noise of the model.

## 6. KV cache and convolution state

- BF16, lossless. Per layer application: K and V `[capacity, 8, 128]`. Global applications: capacity = `--max-ctx`. Local applications: a ring of 1,024 slots (slot = position mod 1,024). 32,768 B per token for the 8 global applications; 160 MiB per stream for the 40 rings [C].
- During a chunk, keys of the chunk itself are read from the chunk buffer and earlier keys from the cache. The cache is written after the attention of the chunk, so a ring of 1,024 slots is enough for any chunk size (`src/cache/kv_ring.hpp`, tested on the host with a simulation).
- Convolution state: per application 4 streams (K 1,024, V 1,024, attention output 2,304, expert output 2,304 values), the inputs of the last 3 positions in BF16.

## 7. Profiler and launch counters

`mx_ref --profile IDS` runs one prefill chunk at position 0 and N decode rounds, first without the profiler (wall time), then again from the same state with the profiler. With the profiler on, the engine synchronises the device before and after each node group and adds the time to the node. Nodes: `embed`; per layer application `norms_mixes`, `attn_proj`, `kv_write`, `attention`, `short_conv`, `controllers`, `router`, `experts_gate_up`, `experts_down`; then `final_norm`, `unembed`, `sampling`; `host_between_nodes` is the profiled wall time minus the sum of the nodes. The sum check is profiled wall / unprofiled wall. Kernel launches are counted per node (always on). `--profile-json` also writes the time of each of the 48 applications. The reference path needs one device-to-host copy per layer application (the routed expert ids are sorted on the host); the count is printed.

These times describe the reference path only. They are not a statement about the speed of the engine.

## 8. Tests

| Test | Where | What |
|---|---|---|
| `numeric` | ctest, host | BF16 rounding, all E2M1, E4M3 and UE8M0 codes, NVFP4 nibble order, exactness of the NVFP4 inner value and of MXFP8 values in BF16. |
| `safetensors` | ctest, host | Header parser (good and malformed headers), mapped bytes, checksum definition and sensitivity. |
| `kv_ring` | ctest, host | Key range, slots, and a simulation of chunked reads and writes for ring and global caches. |
| `io`, `npz_numpy_load` | ctest, host | Token id files, top-k order, log-sum-exp, CRC-32, `.npy` header, `.npz` structure; numpy loads the written file. |
| `config` | ctest, host | The 48 applications, layer classes, block stack size, the log scale `tau`. |
| `expert_plan` | ctest, host | Sort of the (token, slot) rows by expert, inverse map, tiles of 16 rows, weight slots. |
| `tests/test_compare_logits.py` | pytest, host | The comparison tool (100 % line coverage). |
| `tests/test_tools_ref_hf_dump.py` | pytest, host | The transformers dump tool with test doubles for torch and transformers: order of the top-k lists with equal values, log-sum-exp, chunked calls with the cache, the expert hooks, the dump format. |
| `tools/card_test.sh` | card | Loader checksum of all tensors; tensor-core GEMM against the scalar GEMM and H1; chunk sizes 256, 64, 1; generation against the teacher-forced top-1. |

Only testable on the card (no host test): all kernels of `kernels/ref_kernels.cuh`, the forward path of `src/engine/ref_engine.cu`, the CLI modes of `tools/mx_ref.cpp`, and the two measurement tools. Their check is `tools/card_test.sh` and the comparison with the reference engine.

## 9. Measured state of stage 1

All values [M] on 2026-12-09, one run each, on the card that another measurement job also used at times. They show that the path works; they are not speed claims.

- Build from a clean tree with the one command of section 1 (CUDA 13.0, GCC 13.3, Ninja): no warning; ctest 7 of 7 passed; pytest 12 passed. The sources of this tree are the sources of that build.
- Loader checksum (`mx_ref --checksum`): 822 tensors (572 BF16, 154 F32, 48 F8_E4M3, 48 U8), 18,889,358,496 B, 0 differences. The count of MXFP8 values that are not exact in BF16 is 0.
- `mx_ref --gemm-selftest`: tensor-core GEMM against the scalar GEMM, largest relative difference 2.7e-6; 0 bit changes with the row or column position (7,400 values).
- `tools/card_test.sh`: PASS. The dumps with chunks of 256, 64 and 1 rows are bit-equal (top-64 logits); greedy generation (24 tokens after 200) is equal to the teacher-forced top-1.
- Device memory: 19.40 GiB allocated by the engine at `--max-ctx 2048 --chunk 256` (20.17 GiB used on the card). Each 1,024 tokens of `--max-ctx` add 32 MiB [C]; runs with `--max-ctx 16384` passed the 30 GiB check of the engine.
- Profile (`mx_ref --profile`, chunk 256 at position 0; decode: mean of 8 rounds at context 256..263):

| Node | prefill chunk, ms | decode round, ms | launches (prefill / decode) |
|---|---|---|---|
| norms_mixes | 2.04 | 1.85 | 71 / 71 |
| controllers | 11.51 | 10.34 | 528 / 528 |
| attn_proj | 30.53 | 16.84 | 496 / 496 |
| kv_write | 3.09 | 1.82 | 288 / 288 |
| attention | 15.58 | 7.64 | 48 / 48 |
| short_conv | 1.41 | 1.17 | 192 / 192 |
| router | 5.96 | 5.49 | 96 / 96 |
| experts_gate_up | 179.20 | 7.73 | 144 / 144 |
| experts_down | 87.49 | 4.29 | 144 / 144 |
| embed, final_norm, unembed, sampling | 0.06 | 1.45 | 2 / 4 |
| host_between_nodes | 0.18 | 0.16 | - |
| profiled wall | 337.05 | 58.77 | 2,009 / 2,011 |
| unprofiled wall | 333.45 | 55.16 | |
| sum check (profiled / unprofiled) | 1.011 | 1.065 | |

  This is 768 prefill tokens/s and 18 decode tokens/s for the reference path. A dump with all logits runs at 310..420 tokens/s.

- Comparison with the installed vLLM (0.35.0rc1.dev599), with the weight definition `exact` (the build of commit 715dc28), on the 24 fixed sequences of the measurement job (512..2,048 tokens and three of 16,384 tokens; 76,032 positions), top-64 log-probabilities, `tools/compare_logits.py`. The target is the vLLM BF16-activation path (`tools/ref_vllm_dump.py --bf16-experts`); four evaluations of it with 64, 128, 256 and 512 tokens per engine step give the order noise of the reference (6 pairs):

| Pair | top-1 agreement | KL mean |
|---|---|---|
| vLLM BF16 path, two evaluations (6 pairs) | 0.9842..0.9854 | 3.27e-3..3.57e-3 |
| this path against each of the 4 evaluations | 0.9844..0.9856 | 3.49e-3..3.66e-3 |
| vLLM native path (FP4 and FP8 activations) against one BF16 evaluation | 0.9766 | 7.63e-3 |

  With the model `KL(X, Y) = s_X + s_Y`, the term of this path is 1.80e-3 and the terms of the four vLLM evaluations are 1.65e-3..1.76e-3 (ratio to their mean 1.05, bootstrap interval 1.00..1.10); the term of the native path is 5.99e-3. So the top-1 agreement is inside the noise of the reference, and the KL distance is about 5 % above it. Position ranges of the three long sequences (0..1,023, 1,024..8,191, 8,192..16,383) show the same relation, so the window of 1,024, the ring cache and the `tau` scale agree with the reference.
- Comparison with the Hugging Face transformers implementation (5.27.0, `Inkling2LoopForConditionalGeneration`, `dtype=bfloat16`, PyTorch code only: `use_kernels=False`), the return condition of the reference path. All values [M] on 2026-12-09, same 24 sequences (76,032 positions), top-64 raw logits and the log-sum-exp, `tools/ref_hf_dump.py` and `tools/compare_logits.py`. The order noise of transformers itself: four evaluations of the same sequences in calls of 2,048, 1,024, 512 and 256 tokens with the cache (6 pairs). This path: build of commit 715dc28 plus the weight definition switch, chunk 256.

| Pair | top-1 agreement (different tokens) | KL mean | KL 99th percentile | largest logit difference |
|---|---|---|---|---|
| transformers, two evaluations (6 pairs) | 0.9842..0.9860 (1,062..1,205) | 3.73e-3..4.00e-3 | 5.60e-2..5.81e-2 | 11.2..14.9 |
| this path `hf` (default) against each of the 4 evaluations | 0.9838..0.9847 (1,165..1,234) | 3.86e-3..4.02e-3 | 5.67e-2..5.86e-2 | 11.9..15.4 |
| this path `bf16` against each of the 4 evaluations | 0.9834..0.9840 (1,214..1,259) | 3.83e-3..4.02e-3 | 5.77e-2..6.06e-2 | 12.3..14.8 |
| this path `exact` against each of the 4 evaluations | 0.9837..0.9845 (1,181..1,243) | 3.93e-3..4.08e-3 | 5.80e-2..5.91e-2 | 14.2..15.4 |
| this path, two definitions (3 pairs) | 0.9849..0.9856 (1,094..1,149) | 3.46e-3..3.74e-3 | 5.22e-2..5.68e-2 | 13.8..15.1 |

  With the model `KL(X, Y) = s_X + s_Y` (largest residual 3.0e-4), the terms of the four transformers evaluations are 1.89e-3..2.02e-3 and the terms of this path are 1.89e-3 (`hf`), 1.84e-3 (`bf16`) and 1.93e-3 (`exact`): ratio to the mean transformers term 0.95 (bootstrap interval 0.90..1.02), 0.93 (0.88..0.98) and 0.97 (0.91..1.04). So this path is as near to a transformers evaluation as a second transformers evaluation is. It is not bit-exact with transformers, and it cannot be: transformers is not bit-exact with itself (two valid evaluations differ in 1.4 to 1.6 % of the greedy tokens and by up to 14.9 in one logit), and a difference of one BF16 step grows through 48 layer applications (cause of the first step [H]: the sum order of its library GEMMs changes with the row count of a call). With the strictest rule (largest value of the 4 pairs against the largest value of the 6 noise pairs) the `hf` path is above the noise by 29 tokens (1,234 against 1,205) and by 0.6 % in the KL mean (4.02e-3 against 4.00e-3).
- Expert weight bits of transformers [M]: for layers 0, 7, 19 (NVFP4) and 20, 23 (MXFP8), experts 0, 5 and 127, gate/up and down projection (30 tensors, 119.4e6 values), the loaded parameters are bit-equal to `bf16(inner x (bf16(amax) / 2688))` and to the MXFP8 value (0 different values). With the FP32 factor `amax / 2688` (`bf16` definition), 13 of the 18 NVFP4 tensors differ, in 7 to 54 % of their values. transformers calls `Inkling2LoopExperts` with BF16 weights and BF16 inputs (hook in `tools/ref_hf_dump.py`; 27,648 calls in the run).
- Limits of this comparison: the correct statement is "not distinguishable from the order noise of transformers on these 24 sequences", not "equal". The 6 noise pairs come from 4 evaluations and are not independent; three long sequences hold about 65 % of the positions; this path was run at one chunk size (256). Per sequence with the strict rule (the largest value of this path over the 4 pairs not above the largest noise value of the 6 pairs, for the KL mean and for the top-1 count): `hf` 13 of 24 sequences inside (largest ratio of the KL mean to the noise maximum 1.19), `bf16` 9 of 24 (1.36), `exact` 9 of 24 (1.45) [M]. The evaluated tree was commit 715dc28 plus the weight-definition change, with the reference kernels; it was not repeated on later trees. A published number must name its fixed configuration: the state of the `MX_REF` and `MX_FAST_*` switches and the expert weight definition.
- Not measured: which step of the attention sublayer of application 0 makes the first difference to vLLM (section 5); the full path with `--scalar-gemm`; transformers with its default `use_kernels=True` (a compiled kernel from the Hub for the short convolution; needs network access).

Note of 2026-12-10 (attention numerics version 2, section 4.1; node N4) [M]:

- Gate A: the reference path with `--attn-def 2` (chunk 256, expert weights `hf`) against the 4 transformers evaluations, same 24 sequences (76,032 positions), same tools, version 1 from the accepted dumps in the same fit. Top-1 agreement 0.9837..0.9843 (version 1: 0.9838..0.9847; transformers against itself: 0.9842..0.9860); KL mean 3.852e-3..4.070e-3 (version 1: 3.860e-3..4.021e-3; noise 3.726e-3..3.996e-3); deviation term 2.015e-3 with bootstrap interval 1.838e-3..2.191e-3 (version 1: 2.005e-3, 1.829e-3..2.196e-3; the four transformers terms 1.841e-3..1.965e-3). Strict rule per sequence: 10 of 24 inside (version 1: 13; `bf16` and `exact` weights of version 1: 9 each). One long sequence (`agent_long_16384`) has 194..203 different top-1 tokens against a noise of 172..184 (version 1: 168..200). By the rule "not farther from transformers than version 1 inside the intervals" version 2 passes; the default stays version 1 until the task owner accepts it.
- Version 1 on the tree with the switch gives the bits of the accepted version 1 dumps (2 sequences). The version 2 reference kernel gives byte-equal dumps for chunks of 256, 64, 37 and 1 rows (512 tokens).
- The fast kernel `k_fast_attn3r` gives the bits of `k_attn_v2` in the device compare mode (4 shapes, 0 different values) and in end-to-end dumps against `MX_REF=1` (768, 2,304 and 16,384 tokens, byte-equal). Attention of a chunk of 2,048 rows at position 16,384: 104.9 ms against 136.0 ms for version 1 with its fast kernel (in situ, clean); at position 0: 31.1 against 33.1 ms; at position 32,768: 175.3 against 232.1 ms. Details and what remains: `docs/idea-log-P2.md` part 3.
