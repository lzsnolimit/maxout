# Draft model and lossless speculation (reference implementation)

Engine for one NVIDIA RTX PRO 6000 Blackwell 96 GB on Linux and `thinkingmachines/Inkling-2-Mini` (commit `fcd43a42`). This file gives the exact computation of the bundled draft model (`mtp.safetensors`), the verify round, the acceptance rules and the exact rollback, with the source of each rule. It also describes the reference code for them. Labels: [F] read in a source file or in a checkpoint header, [M] measured in this work, [C] computed, [E] estimate, [H] hypothesis.

State on 2026-12-09: written with no card. The host logic is tested on the host. The device code was compiled and linked with the CUDA 13.0.88 compiler; its new kernels were run on the host in a CUDA emulation against independent host computations; nothing was run on a device. Section 10 lists what needs the card.

## 0. Conclusions (read first)

1. The draft model is a block drafter. One block forward of 3 dense layers reads 8 rows (1 anchor and 7 masks) and gives 7 hidden states. A small recurrent head then makes the 7 draft tokens one after the other; each step reads the token of the step before [F].
2. State of the draft model per stream: context K/V of its 3 layers, made from the target hidden states of the committed positions. Size: 4,096 B per token (layer 1, all positions) plus 8,388,608 B per stream (layers 0 and 2, rings of 1,024 positions) plus 4,608 B (recurrent context) [C]. With the target this is 36,864 B per token in the global pool [C]; this confirms the value that `docs/NODE_TABLE.md` section 5 gave as a hypothesis.
3. A draft step writes nothing to this state in this implementation. So the draft model needs no rollback: after the accept rule, only the kept rows are committed.
4. The acceptance rules are exact. Greedy: a draft is kept if it is equal to the target argmax. Sampling: a draft is kept if `u * q < p`; the replacement of a rejected draft comes from `max(p - q, 0)`, normalised. A Monte Carlo test with a fixed seed shows the target distribution within 0.004 [M].
5. Exact rollback of the target needs one of two designs (section 6): the deferred commit of `src/cache/kv_pool.hpp` (nothing is written before the accept rule), or an undo log of the window rings. A ring of 1,024 slots loses live entries when a rejected row is written; section 6 gives the proof and the bytes.
6. The stage 1 reference engine has no rollback and no per-row feature output. The tool `mx_spec` therefore does the rollback by replay (reset and read again). This is exact and slow, and it is enough for the equality test. Section 11 lists the 3 small interface additions that remove the replay.
7. Finding for `docs/NODE_TABLE.md` (not edited here): node S3 counts 0.64 GB for the draft model per round. A draft step also reads the unembedding for the base logits (0.92 GB) and the folded head 7 times (7 x 0.10 GB): about 2.2 GB, floor 1.4 ms at 1,536 GB/s, not 0.41 ms [C from F]. Section 3.7.

## 1. Sources

| Short name | File (copies on the development machine, read only) |
|---|---|
| vLLM draft | `vllm/models/inkling2/nvidia/dspark.py`, `ops/dspark.py`, `ops/attention.py` (version 0.35.0rc1.dev599) |
| vLLM speculator | `vllm/models/inkling2/speculator.py`, `speculator_config.py`, `configs.py`; `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`, `dflash/speculator.py` |
| vLLM verify | `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`, `rejection_sampler_utils.py`; `sample/greedy_argmax.py` |
| vLLM target taps | `vllm/models/inkling2/nvidia/loop.py` |
| SGLang worker | `sglang/srt/speculative/inkling2_mtp_worker.py` (PR 51926) |
| 4060 engine | `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/docs/ARCHITECTURE.md:19-22`, `src/engine/dspark.{hpp,cpp}` |
| Checkpoint | `config.json` (`mtp_config`), header of `mtp.safetensors` |

Not a source: `transformers` has no draft model for this checkpoint (the file `models/inkling/nvidia/mtp.py` of the copies is the draft model of the older Inkling model with another structure). The draft model file of SGLang was not read (only its worker). The Triton and FlashInfer kernels that vLLM calls for the block attention and for two of the RMS norms were read only where the copies contain them.

## 2. Parts and weights [F: header of `mtp.safetensors`; all BF16; 635,795,744 B]

`mtp_config` [F]: 3 layers, hidden 2304, 24 query heads, 8 key/value heads, head dimension 128, dense MLP 9216, `local_layer_ids [0, 2]` with `sliding_window_size 1024` (layer 1 is global), `block_size 8`, `markov_rank 256`, `markov_head_type rnn_hidden`, `target_layer_ids [5, 23, 41, 48]`, `rope_theta 1e6`, `rms_norm_eps 1e-6`, no bias in q and o.

| Tensor | Shape | Use |
|---|---|---|
| `fuse_weight` | [4, 4] | rows 0..2: tap weights of the context of layers 0..2; row 3: tap weights of the recurrent context. `fuse_alpha = softmax(row)` in FP32 (vLLM draft `dspark.py:506-508`) |
| `layers.i.dflare_norm.weight` | [2304] | RMSNorm of the fused target features of layer i |
| `layers.i.self_attn.{k,v}_proj_ctx.weight` | [1024, 2304] | context K/V from the fused features |
| `layers.i.self_attn.k_norm_ctx.weight` | [128] | per-head RMSNorm of the context keys |
| `layers.i.input_layernorm.weight`, `post_attention_layernorm.weight` | [2304] | the two RMSNorms of a layer |
| `layers.i.self_attn.q_proj.weight` | [3072, 2304] | block queries |
| `layers.i.self_attn.{k,v}_proj.weight` | [1024, 2304] | block keys and values |
| `layers.i.self_attn.{q,k}_norm.weight` | [128] | per-head RMSNorm of block queries and keys |
| `layers.i.self_attn.o_proj.weight` | [2304, 3072] | attention output |
| `layers.i.mlp.{gate,up}_proj.weight`, `down_proj.weight` | [9216, 2304], [2304, 9216] | dense MLP |
| `mask_embed` | [2304] | input of the 7 mask rows |
| `norm.weight` | [2304] | final RMSNorm |
| `markov_head.dflare_norm.weight` | [2304] | RMSNorm of the recurrent context `f_rnn` |
| `markov_head.markov_w1.weight` | [201024, 256] | embedding of the previous token |
| `markov_head.rnn_proj.{weight,bias}` | [768, 5120], [768] | recurrent step; input = [state 256, previous 256, hidden 2304, f_rnn 2304]; output = [gate 256, candidate 256, output 256] |
| `markov_head.hidden_out.{weight,bias}` | [2304, 256], [2304] | latent to hidden; folded with the unembedding at load |

One layer is 174,602,496 B; the 3 layers are 523,807,488 B; the recurrent head is 111,979,008 B [C from the header offsets]. The draft model has no embedding table and no output head of its own: it uses `embed.weight`, `embed_norm.weight` and `unembed.weight` of the target (vLLM draft `dspark.py:416-418, 486-494`).

## 3. One draft step

Notation: the stream has `L` committed positions (0..L - 1): the target has read their tokens and gave their hidden states. The anchor `a` is the last accepted token; its position is `L`; the target has not read it yet. The block has 8 rows at the positions `L .. L + 7`: row 0 is the anchor, rows 1..7 are masks. Row j (1..7) predicts the token at its own position `L + j` (vLLM `configs.py:250-256`: `sample_from_anchor = False`, 7 speculative tokens, 8 query tokens; `dflash/speculator.py:910-913, 952-959`: query position = last valid position + 1 + offset, the sampled position is the position of the mask).

### 3.1 Inputs from the target (the 4 taps)

For each committed position the draft model reads 4 hidden states of the target, BF16, 2304 values each (vLLM `loop.py:386-387, 410-411`; `configs.py:257-262`):

- taps 5, 23, 41: the running (partial) block of the residual stack at the entry of layer application 5, 23 and 41 (zero-based index in the 48 applications; that is, after 5, 23 and 41 applications). These are layer 5 in the part before the loop, layer 11 in loop pass 2 and layer 17 in loop pass 3.
- tap 48: the output of the final RMSNorm (the input of the unembedding).

In the reference engine of this directory these are the entries 5, 23, 41 and 49 of the hidden dump (`src/engine/ref_engine.cu:667, 767, 799`: entry 0 is the embedding, entry 1 + v the running block after application v, entry 49 the final hidden state) [F; not run].

### 3.2 Context K/V (written at commit time, one time per committed position)

For each draft layer i (0..2) and each committed position p (vLLM draft `dspark.py:517-530, 249-265`; `ops/dspark.py:11-37`):

1. `mixed = sum_t alpha[i][t] * tap_t` in FP32, taps in ascending order; `c = bf16(mixed * rsqrt(mean(mixed^2) + 1e-6) * dflare_norm_i)`.
2. `k = k_proj_ctx_i(c)`, `v = v_proj_ctx_i(c)` (BF16 GEMM outputs, 8 heads x 128).
3. `k = bf16(rmsnorm_per_head(k) * k_norm_ctx_i)`, then the rotary code of position p (section 3.4). `v` is stored as projected.
4. K and V go to the cache of layer i at position p.

The recurrent context: `f_rnn = bf16(rmsnorm(sum_t alpha[3][t] * tap_t) * markov_head.dflare_norm)` of the last committed position `L - 1` (vLLM `speculator.py:49-58`: the last row that was not rejected; `dspark.py:532-534`; SGLang worker `inkling2_mtp_worker.py:85-97` stores it from the last row of the prefill).

### 3.3 Block input and layers

Block input (vLLM draft `dspark.py:424-431`): row 0 = `embed_norm(embed[a])` with the embedding norm of the target; rows 1..7 = `mask_embed`.

Layer i on the 8 rows (vLLM draft `dspark.py:303-318, 194-247, 284-286`; the residual is BF16):

1. Layer 0: `residual = x`; `h = rmsnorm(x) * input_layernorm`. Layers 1 and 2: `s = residual + m` (m = MLP output of the layer before) in FP32; `residual = bf16(s)`; `h = bf16(s * rsqrt(mean(s^2) + eps) * input_layernorm)`: the norm reads the sum before its rounding (`dspark.py:59-68`).
2. `q = q_proj(h)` (24 heads), `k = k_proj(h)`, `v = v_proj(h)` (8 heads).
3. Per head: `q = bf16(q * (1 / sqrt(mean(q^2) + eps)) * q_norm)`, the same for k with `k_norm`; then the rotary code of the row position for q and k (`ops/dspark.py:68-113`). v is used as projected.
4. Attention (section 3.5), output 24 x 128.
5. `o = o_proj(attention)`; `s = residual + o`; `residual = bf16(s)`; `h2 = bf16(norm(s) * post_attention_layernorm)`.
6. `m = down_proj(bf16(silu(gate_proj(h2)) * up_proj(h2)))`; `silu(g) = g / (1 + exp(-g))` in FP32, one rounding (`ops/dspark.py:166-173`).

After layer 2: `s = residual + m`; `out = bf16(norm(s) * norm.weight)` (`dspark.py:433-439`). The 7 mask rows of `out` are the hidden states `h_1 .. h_7`.

### 3.4 Rotary code [F: `ops/dspark.py:85-113`; table: `dspark.py:409-415`]

For a head with values x[0..127] at position p: `x1 = x[0..63]`, `x2 = x[64..127]`; `inv_freq[i] = 1 / theta^(2 i / 128)`, `angle = p * inv_freq[i]`; `o1 = x1 * cos - x2 * sin`, `o2 = x2 * cos + x1 * sin`, FP32, then BF16. The table is FP32.

### 3.5 Block attention [F: `dspark.py:118-121, 172-173`; `ops/attention.py:1182-1216`]

Each of the 8 rows reads the same keys, with no causal mask inside the block:

- the context keys of the committed positions: all positions 0..L - 1 in the global layer 1; the last 1,024 positions `max(0, L - 1024) .. L - 1` in the local layers 0 and 2 (the window of the reference is 1,024 + 8 keys that end at the last block row);
- the 8 keys of the block itself.

`logit = (q . k) * 128^-0.5`; softmax over these keys; output = sum of the values. No relative logits, no gate, no sink. Query head h uses key/value head h / 3.

### 3.6 Recurrent head: 7 tokens from one block forward [F: `dspark.py:321-385, 544-567`; `speculator.py:60-77`; `ops/dspark.py:189-239`]

At load: `fold_weight[v, r] = sum_h unembed[v, h] * hidden_out.weight[h, r]` and `fold_bias[v] = sum_h unembed[v, h] * hidden_out.bias[h]`, computed in FP64, stored as BF16.

Per draft step:

1. `base_j = bf16(unembed . h_j)` for j = 1..7: BF16 GEMM, rows of the real vocabulary (200,058).
2. `context_j = rnn_bias + W[:, 512:] . [h_j, f_rnn]` in FP32, for the 7 rows at one time.
3. `state = 0` (BF16, 256); `prev = a` (the anchor).
4. For j = 1..7: `raw = context_j + W[:, :512] . [state, markov_w1[prev]]` (FP32, 768 = gate, candidate, output). Then, with a rounding to BF16 after each operation: `g = sigmoid(bf16(raw_gate))`, `c = tanh(bf16(raw_cand))`, `state = bf16(bf16(g * state) + bf16(bf16(1 - g) * c))`, `latent = bf16(tanh(bf16(raw_out)))`. `bias = bf16(fold_bias + fold_weight . latent)`. `logits_j = bf16(30 * tanh(bf16(base_j + bias) / 30))`. Greedy: `x_j = argmax(logits_j)`, the first index at a tie (`sample/greedy_argmax.py:38-40`). Sampling: `x_j` is a sample from `softmax(logits_j / T)`, and this distribution is `q_j` of the accept rule. `prev = x_j`.

So one block forward gives 7 hidden states, and the 7 tokens come from 7 small sequential steps (2 GEMMs of 512 x 768 and 256 x 200,058 per step).

### 3.7 Bytes of one draft step [C from F]

Weights read: 3 layers 0.524 GB; unembedding for the base logits 0.922 GB (200,058 x 2304 x 2 B); folded head 7 x 0.102 GB = 0.717 GB; recurrent weights 0.008 GB. Sum 2.17 GB, 1.41 ms at 1,536 GB/s [C]. With N streams in one draft step these bytes are read one time. Arithmetic of the base logits: 7 x 200,058 x 2304 x 2 = 6.45 GFLOP per stream [C]. A top-k form of the head (the reference engines have one for other models, `dspark/speculator.py:437-486`; the Inkling 2 speculator forbids it, `speculator.py:21`) would change the draft tokens only, not the output; it is a later speed idea.

## 4. State of the draft model per stream and the verify round

State per stream [C from F]:

| Part | Size |
|---|---|
| Context K/V of layer 1 (global): K and V, 8 heads x 128, BF16 | 4,096 B per committed position |
| Context K/V of layers 0 and 2 (local): rings of 1,024 positions | 2 x 1,024 x 4,096 = 8,388,608 B per stream |
| `f_rnn` | 4,608 B per stream |
| State of the recurrent head, block K/V, block hidden states | none between steps (the state starts at zero in each step) |

The draft cache must stay BF16 (vLLM `speculator_config.py:19-24`).

Verify round of one stream: 8 rows of the target at the positions `L .. L + 7`: row 0 = the anchor (the last accepted token), rows 1..7 = the drafts `x_1 .. x_7`. Target row r gives the distribution of the token at position `L + r + 1`, so row r - 1 judges draft `x_r` and row 7 gives a bonus token. With N streams the round has 8 N rows in stream order (`src/spec/round.hpp`, `compose_round`); a stream near its token limit or context limit has fewer drafts (`draft_budget`), and a finished stream has no rows. The round must keep, until the accept rule is done: the logits of all rows (or their argmax in greedy mode), the 4 taps of all rows (8 x 4 x 4,608 = 147,456 B per stream [C]) and what section 6 needs.

After the accept rule with k kept drafts the stream has k + 1 new tokens (`x_1 .. x_k` and one more token), the rows 0..k are committed, `L` grows by k + 1, and the last new token is the new anchor. An end token or the token limit cuts the list; the number of committed rows is the number of emitted tokens (`apply_accept`).

Multi-stream core (node D2, 2026-12-10; design in `docs/DECODE_PATH.md` section 6) [M where a number has the label]:

- Draft step for S streams in one batched forward: `BatchEngine::draft_step` (`src/spec/draft_batch.cuh`, `kernels/draft_batch.cuh`): S x 8 block rows through the 3 layers, then the 7 steps of the recurrent head for S rows; the base logits are one GEMM of S x 7 rows; each step picks its token on the device (the lowest index at a tie). The dense GEMMs run on the fast dense kernel of the engine; the embedding and the unembedding are those of the target (no copies). Measured at 16 streams x 0.65K: 3.6 ms per draft step (the reference class, one stream per step: 159.5 ms) [M, in situ, clean]. The draft tokens are equal to those of the reference class on the gate set (same tokens per round and the same histogram of kept drafts) [M].
- State per slot at a fixed stride (not in the page pool): 8,388,608 B for the 2 local rings, 4,096 B per position of `stream_ctx` for layer 1, 4,608 B for `f_rnn`. The context length of a slot is the position of the slot in the target.
- Verify round: `BatchEngine::verify_round`, rows in stream order as `compose_round` gives them; the round keeps the greedy token of each row on the device and the 4 taps of all rows (`taps_device()`).
- Tokens per stream round with the greedy rule on the protocol texts [M]: 4.47 (10 prompts of 630 to 657 tokens, 300 new tokens each), 4.72 to 4.91 in the timing runs at 0.65K. A prompt that repeats its own text (the token file read as a ring above 16,384 tokens) gave 7.2: not a real value.

## 5. Acceptance rules

Source: vLLM verify `rejection_sampler_utils.py:604-772` (accept loop), `:946-1025` (replacement), `:632` (one uniform value per position, zero excluded).

Greedy (temperature 0): draft `x_r` is kept if and only if it is equal to the argmax of target row r - 1 and all drafts before it were kept (`:635-651, 767-772`). The token after the kept drafts is the target argmax of the first row whose draft was not kept, or the argmax of row 7 when all were kept. The argmax function must be the one of plain generation (`mx::argmax_lowest`). The output is then equal to plain greedy generation, if the logits of a row do not depend on the number of rows of the call (hypothesis H1 of `docs/ARCHITECTURE.md`; `mx_spec` checks it for each kept row).

Sampling (temperature above 0): with `p` = target distribution of the row, `q` = the distribution that the draft was sampled from, `x` = the draft, and `u` uniform in (0, 1): keep the draft if `u * q(x) < p(x)` (`:729-733`, in the logarithm form). At the first draft that is not kept, the replacement is a sample from `max(p - q, 0) / sum(max(p - q, 0))` (`:1001-1012`), and the round ends. If all drafts are kept, the bonus token is a sample from the last target row. A draft from a one-hot distribution is the same rule with `q(x) = 1` (`:1013-1025`).

Why this is exact: the first token of the round is y with probability `q(y) min(1, p(y) / q(y)) + (1 - sum_x min(p(x), q(x))) * max(p(y) - q(y), 0) / sum_x max(p(x) - q(x), 0) = min(p(y), q(y)) + max(p(y) - q(y), 0) = p(y)`, because `1 - sum min(p, q) = sum max(p - q, 0)`. Each later position has the same rule, given the tokens before it.

Conditions for exactness that the engine must hold:

- `q` in the test is the distribution that the draft token was sampled from, bit for bit (the same logits, the same temperature, the same softmax code).
- Each test and each replacement uses a new uniform value that is independent of the draft sample. Values used in a round are not given back after a rollback.
- Filters of the target distribution (top-k, top-p, penalties) are applied to `p` before the test. This implementation has temperature only.

Code: `src/spec/accept.hpp` (`accept_greedy`, `accept_sampling`, `softmax_row`, `sample_index`, `sample_residual`; random source injected as `RandomSource`). Difference from the reference engines: they draw with Gumbel noise from a counter-based generator keyed by seed and position; this code uses the inverse distribution function on an injected stream. The output distribution is the same; the tokens for a given seed are not the same as in vLLM.

Test evidence [M, host, fixed seeds, `tests/cpp/test_spec_accept.cpp`]: one position, 6 tokens, 400,000 trials: largest difference between the frequency and p is 0.00105 (bound 0.004; largest standard error 0.00079 [C]); the draft tokens alone differ from p by 0.250 (control); the acceptance rate is `sum min(p, q) = 0.5` within the bound. Sequences: Markov target and Markov draft on 4 tokens, rounds of 3 drafts, 400,000 sequences of 4 tokens: largest difference of the 256 sequence frequencies from the target joint probability is 0.00040 (bound 0.004). The same numbers came from the Linux x86-64 build (GCC 13) [M].

## 6. Exact rollback after a partial accept

Rule: after a round with `kept` committed rows (1..8), each piece of state must be equal to the state after a plain forward of the kept rows only. `src/spec/rollback.hpp` gives the bookkeeping; `tests/cpp/test_spec_rollback.cpp` checks it against a plain path in a simulation (200 random runs of 30 rounds on a ring of 16 slots, both designs) [M].

| State | After the accept rule | Why |
|---|---|---|
| Position counter | `L + kept` | |
| Target, global KV (8 applications) | The entries of the kept rows stay at `L .. L + kept - 1`. Entries of the other rows are above the new length: no query reads them (a query reads positions below its own from the cache), and the next round writes over them. Nothing to restore. | `src/cache/kv_ring.hpp` |
| Target, window rings (40 applications, 1,024 slots) | A row at position P writes slot `P mod 1024`, which held position `P - 1024`. For a row that is not kept, this old entry must come back. | Proof below |
| Target, convolution state (48 applications x 4 convolutions, inputs of the last 3 positions) | Entry i (oldest first) = input of round row `kept - 3 + i`, or entry `i + kept` of the state from before the round when that row index is below 0 (`conv_state_sources`). The engine keeps the state from before the round and the convolution inputs of all round rows. | Same rule as kernel `k_state_update` (`kernels/ref_kernels.cuh:419-427`) |
| Target, block stack, loop messages, controllers, router | No state between positions. | `docs/ARCHITECTURE.md` section 6 |
| Draft model, context K/V and `f_rnn` | Commit the kept rows from their taps; `f_rnn` from row `kept - 1`. Nothing to restore: a draft step keeps its block K/V in a block buffer. | The reference engines write the block K/V to the cache and write the context K/V over them later (`dspark.py:211-216`; rejected rows get no context write, `dflash/speculator.py:852-853, 882-907`); the keys that a block reads are the same |
| Draft model, recurrent state | None (zero at the start of each step). | `speculator.py:68` |
| Random source | Not rolled back. | Section 5 |
| Stream: anchor, token counters, output list | From `apply_accept`. | |

Proof that the ring needs the restore: let the round start at L and keep `kept` rows. The next query is at `L + kept` and reads the positions `L + kept - 1023 .. L + kept`. A row r that is not kept (r >= kept) wrote the slot of position `L + r - 1024`. That position is in the range of the next query when `L + r - 1024 >= L + kept - 1023`, that is, when `r >= kept + 1`. So with 8 rows and 1 kept row, 6 live entries per ring are lost without a restore (test `test_ring_plans`, and a control run without the restore gives 7 wrong slots [M]).

Two designs give the exact state:

- Deferred commit (the design of `src/cache/kv_pool.hpp` for the product path): the round reads its own keys from the round buffer and writes nothing; the kept rows are committed after the accept rule. No undo memory.
- Eager write with an undo log (what a small change of the stage 1 reference engine needs, because its forward writes the caches): save the ring entries that the round will overwrite (`ring_saves`), restore those of the rows that are not kept (`ring_restores`), and build the convolution state again. Undo bytes for 8 rows per stream: rings 1,310,720 B, convolution state 1,916,928 B, convolution inputs 5,111,808 B; total 8,339,456 B [C, `undo_bytes`].

A ring of 1,024 + 7 slots would also make the restore unnecessary; it changes the cache layout of the reference path and is not used.

Multi-stream core (node D2): the deferred commit is built (`BatchEngine::verify_round` writes no stream state; `commit_round` writes the kept rows with `k_spec_kv_commit` and `k_spec_conv_commit` of `kernels/decode_round.cuh`). The convolution state rule of the table above is the kernel `k_spec_conv_commit`. The global pool gets pages for the kept positions only. Host emulation test: `tests/cpp/test_decode_spec_emu.cpp` (a verify round and its commit against plain round kernels, with runs that pass the end of a ring and with 0 to 8 kept rows). Card gate: `docs/DECODE_PATH.md` section 6.2.

## 7. Differences of this reference path from the reference engines, and open points

All points of this section change the draft tokens only. They can change the acceptance length; they cannot change the output of the engine, because each draft passes the accept rule.

1. Sum orders and elementary functions. The linear layers use the reference GEMM of this engine (`k_gemm_mma`, FP32 accumulate in ascending groups of 16); the norms use a fixed tree order or ascending order; `rsqrtf`, `sqrtf`, `expf`, `tanhf` of the CUDA math library. vLLM uses cuBLAS, Triton reductions and FlashInfer norms, whose orders are not defined in the copies. Open: the exact formula of the FlashInfer `rmsnorm` and `fused_add_rmsnorm` (not in the copies).
2. Attention: softmax in FP32 over the keys in the order context then block, one rounding of the output. The reference block attention kernel (`_rel_verify_kernel` in draft mode) was not read in detail. Open: its rounding points and its exponential function.
3. Rotary table: computed on the host with `powf`, `cosf`, `sinf` in FP32. The reference table comes from PyTorch FP32 operations; a difference of one unit in the last place is possible.
4. Folded head: FP64 sum, then one rounding to BF16. Open: whether the PyTorch copy from FP64 to BF16 rounds one time or through FP32.
5. Bias of the recurrent head: `bf16(fold_bias + FP32 sum)`. The reference uses a BF16 `addmm`; its accumulator precision is not defined in the copies.
6. Tie of the draft argmax: the first index, as `greedy_argmax.py:38-40` says. BF16 logits near the cap of 30 have a step of 0.125, so ties are possible [C].
7. Draft temperature: the same temperature as the target. vLLM has a separate draft temperature value (`rejection_sampler.py:304`).
8. Block K/V stay in a block buffer (section 6). The reference writes them to its paged cache.
9. Only the first 200,058 rows of the unembedding are used for the base logits and the folded head (vLLM computes the padded rows and cuts them, `dspark.py:559-561`).
10. Not covered: images in the context, tensor parallel, adaptive verification, block verification, top-k drafts.
11. Host arithmetic of the derived weights (tap weights, rotary table, folded head) depends on the host compiler: a compiler that joins a multiplication and an addition into one fused operation changes last bits. The build of this engine sets no such option for x86-64 host code (`CMakeLists.txt`: no `-march` flag) [F].
12. Open: the mapping of the 4 taps to the hidden dump entries of the reference engine is from the source text only. The first card run checks it through the acceptance length (a wrong tap gives an acceptance near zero; the generic engine gives 2.7 to 3.1 tokens per round on real text, `docs/NODE_TABLE.md` section 3).

## 8. Code and tool

| Path | Content |
|---|---|
| `src/spec/accept.hpp` | Accept rules for greedy and for sampling, random source, softmax, samplers. |
| `src/spec/rollback.hpp` | Ring undo plan, convolution state sources, commit plan, undo bytes. |
| `src/spec/round.hpp` | Stream state, draft budget, round of N streams, state change after the accept rule, acceptance statistics. |
| `src/spec/draft_math.hpp` | Dimensions of the draft model; element formulas that host and device share (activation, recurrent gate, draft logit, rotation); host preparation of derived weights (tap weights, split of `rnn_proj`, folded head, FP64 to BF16). |
| `kernels/draft_ref_kernels.cuh` | Device kernels of the draft model that `kernels/ref_kernels.cuh` does not have. |
| `src/engine/draft_ref.{hpp,cu}` | Class `DraftRef`: loader and checksum of `mtp.safetensors`, context commit, one draft step. Uses `k_gemm_mma`, `k_rms_norm`, `k_embed_norm`, `k_kv_write`, `k_checksum` of `kernels/ref_kernels.cuh`. |
| `tools/mx_spec.cpp` | Tool `mx_spec` (the speculation modes of the reference tool, in their own file). |
| `tools/card_spec.sh` | Card test: build, loader checksum, speculation against plain greedy on 5 prompts, acceptance statistics. |
| `cmake/spec.cmake` | Build rules. The main `CMakeLists.txt` needs one line after `enable_testing()`: `include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec.cmake)`. |
| `tests/cpp/test_spec_{accept,rollback,round,draft_math}.cpp` | Host tests (ctest names `spec_*`). |
| `tests/cpp/test_spec_draft_emu.cpp` | The kernels of `kernels/draft_ref_kernels.cuh` on the host, with the CUDA emulation `tests/cpp/cuda_emu.hpp` of the product path work (built only when that file is present). |

Modes of `mx_spec` (options `--model DIR`, `--max-ctx N`, `--chunk N`, `--drafts K`, `--limit N`, `--out-json FILE`):

- `--draft-checksum`: loads the draft model and compares each tensor on the device with the file (the checksum of `mx_ref --checksum`). Exit code 0 when all are equal.
- `--spec-test IDS --n N`: (1) plain greedy generation of N tokens with the reference engine; (2) generation with speculation: draft step, verify call with 8 rows, greedy accept rule, rollback, commit of the kept rows; (3) comparison token by token. It prints both id lists, the acceptance histogram (stream rounds by kept drafts 0..7), tokens per round, and `verify_row_diffs`: the number of kept rows whose logits in the verify call are not bit-equal to the logits of the call of one row. `PASS` needs equal ids and `verify_row_diffs=0`.
- `--spec-sample IDS --n N --temperature T --seed S`: generation with the sampling rule. No comparison is possible; it prints the ids and the statistics.

Limits of the tool: one stream (the reference engine has one stream; the host logic is tested for 1 to 16 streams). Rollback by replay: after each verify call the engine is reset and reads the committed tokens again, and the prompt is read one row per call to get the taps of each position. A prompt of 200 tokens and 48 new tokens needs about 30 s on the reference path [E from the times of `docs/ARCHITECTURE.md` section 9: 55 ms per one-row call, 768 tokens/s for chunks]. The draft model keeps its own device copies of the embedding and the unembedding (1.85 GB [C]) because the reference engine does not give its pointers.

## 9. Tests and checks done without a card

- Host tests [M, 2026-12-09]: `spec_accept` 52 checks, `spec_rollback` 973,811 checks, `spec_round` 17,260 checks, `spec_draft_math` 775 checks; 0 failed, on macOS arm64 (Apple clang 21) and on Linux x86-64 (GCC 13.3, emulated container). `spec_round` contains a full generation loop for 1 to 16 streams on a toy target with state: the speculative output is equal to plain greedy output for each stream, with end token, token limit and context limit.
- Line coverage of `src/spec/*.hpp` by these tests [M, llvm-cov]: 318 of 318 lines.
- Kernels in the host emulation [M]: `spec_draft_emu`, 25 checks, 0 failed (macOS arm64 and Linux x86-64). Each of the 11 kernels of `kernels/draft_ref_kernels.cuh` is compared with a plain host computation: the fuse and its norm, the residual add with norm (also with the output in the input buffer), the per-head norm with the rotary code (with and without norm, a row layout with other columns), the block attention (no context, short context, a full ring whose slots wrap, more than 128 keys), the activation, the 3 copy kernels, the bias add, the recurrent gate and the draft logits. Control: 9 single-line changes of the kernels (head group, ring slot, block value index, rotation sign, half split, residual output, tap order, gate part, embedding column) each make the test fail [M]. Limit: the emulation does not give the bits of the device, and the whole draft step of `src/engine/draft_ref.cu` (the order of the launches and the buffers) is not in this test.
- Device code: syntax check with the local clang CUDA front end against a stub header, device side and host side: no message [M]. Compile and link of `mx_draft_ref`, `mx_ref_engine` and `mx_spec` with the CUDA toolkit 13.0.88 (`-gencode arch=compute_120a,code=sm_120a -fmad=false`, GCC 13) in a Linux container: 0 errors, 0 warnings [M]. Nothing of the device code was run. A change of one kernel line to a wrong name gave 3 errors in the syntax check (control) [M].
- `tools/card_spec.sh`: `bash -n`, and a dry run with stand-in programs for the build tools and for `mx_spec`: PASS with good results; FAIL with one different prompt, with 4 prompts, and with a checksum difference [M].

## 10. What needs the card, and the first commands

Needs the card and the checkpoint: the device bits of the kernels of `kernels/draft_ref_kernels.cuh` (their structure is tested in the host emulation); class `DraftRef`; the tool `mx_spec`; the mapping of the taps (section 7, item 12); the acceptance length on real text; the time of the head fold at load (118 G multiply-adds in FP64 on the host [C]; estimate 2 to 20 s with 48 threads [E]).

First commands (from the engine directory, after the include line of section 8 is in `CMakeLists.txt`; `$M` = model directory):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build --output-on-failure
build/mx_spec --model $M --draft-checksum
build/mx_spec --model $M --max-ctx 2048 --spec-test ids_1.json --limit 200 --n 48
tools/card_spec.sh build $M out/spec ids_1.json ids_2.json ids_3.json ids_4.json ids_5.json
```

The token id files are 5 different real texts of 200 tokens or more from `tools/make_token_ids.py`. Expected: checksum of 54 tensors, 635,795,744 B, 0 differences [F header]; `spec_test: PASS` on each prompt; tokens per round near the value of the generic engine (2.7 to 3.1 [M, `docs/NODE_TABLE.md`]). How to read a failure:

- `first_diff >= 0` with `verify_row_diffs = 0`: an error in the accept rule or in the tool (the draft model cannot cause it).
- `verify_row_diffs > 0`: the logits of a row depend on the number of rows of the call (H1 of `docs/ARCHITECTURE.md` is false for this case); speculation is then not bit-equal to plain decode on this path, and the row grouping must be fixed in the configuration.
- `PASS` with tokens per round near 1: the draft model is wrong (taps, weights or a kernel); the output is still correct.

Least sure lines of the device code (not run on a device; items 2 and 3 passed the host emulation):

1. `src/engine/draft_ref.cu:27-30`: `kernels/ref_kernels.cuh` is included inside an unnamed namespace to avoid a second external definition of its kernels. It compiles and links with the toolkit; the launch of kernels with internal linkage is common but was not run here.
2. `kernels/draft_ref_kernels.cuh:136-167` (`k_draft_attn`): key order, ring slot `(ctx_lo + jj) % cap` and the head group `h / 3`; a scratch row of `max_ctx + 8` values per row and head.
3. `kernels/draft_ref_kernels.cuh:89-116` (`k_head_norm_rope`): the half split of the rotation and the place of the rounding between norm and rotation.
4. `src/engine/draft_ref.cu:389-390`: the mask rows are rows 1..7 of the block (pointer `xn + 2304`); `:356-384`: the order of the residual updates in the 3 layers.
5. `src/engine/draft_ref.cu:307-338`: context commit; the ring write of `k_kv_write` with a commit of more than 1,024 rows.
6. `src/spec/draft_math.hpp` (`split_rnn_proj`, `fold_head_rows`): the column order of `rnn_proj` ([state, previous, hidden, f_rnn]) is from `dspark.py:369-383`; a wrong order gives a low acceptance, not a wrong output.
7. `tools/mx_spec.cpp` (`ReplayTarget::commit`): tap entries 5, 23, 41, 49 of the hidden dump.

## 11. Interface additions for the reference engine (proposal; not in the write scope of this work)

1. A feature output for all rows of a forward call: BF16 [rows, 4, 2304] with the taps of section 3.1 (now: last row only, through the hidden dump, as FP32).
2. A rollback after a forward call: `keep_rows(n)` with the undo log of section 6, or the deferred commit of `src/cache/kv_pool.hpp`.
3. The device pointers of `embed.weight`, `embed_norm.weight` and `unembed.weight`, so that the draft model does not hold copies.

With 1 and 2 the class `ReplayTarget` of `tools/mx_spec.cpp` becomes a thin adapter and the replay is removed. A further small change, `inline` or `static` on the kernels of `kernels/ref_kernels.cuh`, removes the unnamed-namespace include of item 1 in section 10.
