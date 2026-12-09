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
| `tools/mx_ref.cpp` | CLI: `--checksum`, `--gemm-selftest`, `--dump-logits`, `--generate`, `--profile`. |
| `tools/compare_logits.py` | Comparison of two logit dumps (`docs/REF_FORMAT.md`). |
| `tools/ref_vllm_dump.py`, `tools/make_token_ids.py` | Measurement tools: reference dump from the installed vLLM, token id files from the tokenizer of the checkpoint. |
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

How the reference path uses the experts: for each layer application, the experts that have rows are dequantised into a BF16 scratch. The NVFP4 inner value (E2M1 x E4M3) has at most 6 significant bits and is exact in BF16; the MXFP8 value is exact in BF16 (the kernel counts values that are not; the count is printed, expected 0). The NVFP4 outer scale is one FP32 multiplication of the FP32 accumulator before the rounding to BF16. So the weights in the product are exact; the activations are BF16 (contract, open question 4).

## 4. Numeric rules of the reference path

- Stored activations and weights are BF16. Sums are FP32. Each stored result is rounded one time, to nearest, ties to even.
- No automatic fused multiply-add (`-fmad=false`); `fmaf` is written where one is used.
- GEMM (`k_gemm_mma`, `k_gemm_group`): the accumulator of one output value starts at 0 and passes through one `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` instruction per group of 16 values of k, in ascending k. This is the reference order of all linear layers and of the experts. A later fast kernel that keeps this order per output value gives the same bits [H1: the result of one output value does not depend on its place in the 16 x 8 tile or on the other rows; `mx_ref --gemm-selftest` tests it on the card]. `k_gemm_scalar` (one fused multiply-add per k, ascending) is a check kernel and not the reference order. Each warp computes one 16 x 8 output tile (`MXK_GEMM_NT 1`); a build with 8 column tiles per warp gave the same bits for a full dump with hidden states [M, section 9].
- Attention (`k_attn`): logits in FP32 from BF16 q and k (fused multiply-add in ascending dimension); the relative logits are rounded to BF16 before they are added (as the two reference engines do); the softmax and the value sum are FP32 in ascending key position; one rounding after the gate and the sink factor.
- Reductions inside one row (norms, mixes) use 256 threads with a fixed tree order.
- The operation order of one row does not depend on the chunk size, so prefill in chunks of any size and decode (chunk of 1 row) give the same bits if H1 is true. `tools/card_test.sh` test 3 checks this.

## 5. Known deviations from the reference engines

The reference path follows the structure above with the least number of roundings. The reference engines differ from it and from each other in these points (all are rounding or order differences, not structure):

1. transformers rounds the dequantised expert weights (inner value x outer scale) to BF16 at load (`core_model_loading.py:815`). This path keeps the exact value (section 3). vLLM gives the outer scale to its expert kernels as a separate factor (`ops/moe_sm90.py:197-199`).
2. vLLM on this card (sm_120) quantises the activations of the experts to NVFP4 or MXFP8 (`moe.py:277-291`, `ops/nvfp4.py`, `ops/activation.py`). This path uses BF16 activations (contract). vLLM uses BF16 activations on cards without the native instructions (`ops/moe_sm90.py`), and transformers uses BF16 activations.
3. transformers rounds the attention logits and probabilities to BF16 and rounds the unembedding output to BF16 (`modeling_inkling2_loop.py:128-141,1861`). This path and vLLM keep FP32 there (`hf_quant_config.json`: the unembedding has `fwd_output_dtype float32`).
4. The routing weight: this path and vLLM multiply inside the activation, before the down projection (`moe.py:273`, `ops/activation.py:79`); transformers multiplies the BF16 output of the down projection (`modeling_inkling2_loop.py:850`).
5. The short convolution after the experts: this path and vLLM add the attention output and the running block in FP32 and round one time (`ops/sconv.py:410-415`); transformers rounds the convolution output first.
6. Elementary functions: vLLM uses approximate device instructions in some kernels (`rsqrt.approx`, `tanh.approx`, `ex2.approx`: `ops/norm.py:15-25`, `ops/activation.py:15-55`). This path uses `rsqrtf` and the CUDA math library (`tanhf`, `expf`, `logf`, `log1pf`).
7. Sum orders: the GEMM order (section 4), the order of the 8 expert rows of a token (slot order of the top-8 selection, descending selection value), reductions in norms. The reference engines use their own orders, which also change with the batch size.
8. The key of the L2 clip of k uses `sqrtf`; q and r use `x * rsqrtf(x)` as vLLM `ops/norm.py:73-83` does.

Measured size of these deviations [M, 2026-12-09, section 9]: after layer application 0 the running block of this path and of the vLLM BF16-activation path differ in about 60 % of the values by one BF16 step (relative L2 difference 3.4e-3), while two vLLM evaluations with different step sizes differ in 4 % of the values (1.1e-4). From application 2 on, the two differences have the same order (4.5e-3 and 3.4e-3; 5.2e-3 and 4.5e-3 after application 6), and the logits are at the edge of the noise of the vLLM path (section 9). The sublayer of application 0 that makes this difference is not yet found. Hypothesis [H]: the expert weights of the vLLM BF16 path are rounded in its expert kernel library, as in deviation 1; a relative weight error of one half BF16 step gives a difference of this size. The test of this hypothesis is a check mode with weight = bf16(inner value x outer scale) and a dump of the sublayer states of application 0; these are not in this tree (the code was written but not compiled for the device, so it was taken out again).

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

- Comparison with the installed vLLM (0.35.0rc1.dev599), on the 24 fixed sequences of the measurement job (512..2,048 tokens and three of 16,384 tokens; 76,032 positions), top-64 log-probabilities, `tools/compare_logits.py`. The target is the vLLM BF16-activation path (`tools/ref_vllm_dump.py --bf16-experts`); four evaluations of it with 64, 128, 256 and 512 tokens per engine step give the order noise of the reference (6 pairs):

| Pair | top-1 agreement | KL mean |
|---|---|---|
| vLLM BF16 path, two evaluations (6 pairs) | 0.9842..0.9854 | 3.27e-3..3.57e-3 |
| this path against each of the 4 evaluations | 0.9844..0.9856 | 3.49e-3..3.66e-3 |
| vLLM native path (FP4 and FP8 activations) against one BF16 evaluation | 0.9766 | 7.63e-3 |

  With the model `KL(X, Y) = s_X + s_Y`, the term of this path is 1.80e-3 and the terms of the four vLLM evaluations are 1.65e-3..1.76e-3 (ratio to their mean 1.05, bootstrap interval 1.00..1.10); the term of the native path is 5.99e-3. So the top-1 agreement is inside the noise of the reference, and the KL distance is about 5 % above it. Position ranges of the three long sequences (0..1,023, 1,024..8,191, 8,192..16,383) show the same relation, so the window of 1,024, the ring cache and the `tau` scale agree with the reference.
- Not measured: the comparison with the transformers implementation; the sublayer that makes the difference after application 0 (section 5); the full path with `--scalar-gemm`.
