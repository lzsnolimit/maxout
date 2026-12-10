# Open work: what is not optimised yet (hand-over, state of 2026-12-10, tree 14a5994)

Labels: [M] measured, [C] computed from measured values, [E] estimate, [F] fact read from source.

## 1. Conclusion

- The engine is correct by its gates and serves the workload (16 streams, up to about 83K prompt tokens per stream).
- It is ahead of the generic engine (vLLM) in the decode cells at long context and in every warm TTFT cell.
- It is NOT ahead everywhere. Lost: cold prefill (about 0.47x at 83K) and decode at about 19K against the rival with
  its draft model (0.63x to 0.70x). Section 3 lists the work that these two items need, ranked.
- The merge gate of `docs/BENCHMARK_STANDARD.md` was NOT run for this engine (speed, quality and quantisation
  suites, no score card). The owner approved the merge with this gap on 2026-12-10 ("代码合并吧 之后我再优化
  可以写清楚哪一块还没优化玩"). Section 4 lists this and the other things that are not verified.

## 2. Goal cells

Own side, all lines: `mx_server --real-engine`, server defaults (section 5), expert weights `hf`, BF16
activations, BF16 KV, 16 slots, attention numerics version 2 (the rounding points of the publisher's transformers
code: BF16 logits and BF16 probabilities, sums on tensor cores). Rival side: vLLM 0.35.0rc1.dev663 with its
defaults on this card: native FP4 / FP8 expert activations, FP32 attention logits with a BF16 probability, BF16 KV,
approximate device instructions for some functions; "draft" = with the draft model of the checkpoint.

Kinds of evidence: "claim" = 5 interleaved runs per engine on one VM, range rule of `docs/PROTOCOL.md` section 3;
"survey" = 1 run. The claims were made with attention version 1 on tree 6324e5e; the values of the final default
(version 2) are survey values. The rival values come from an earlier VM of the same card type.
All values [M]. Full tables: `baselines/RESULTS.md`, the last two sections.

| Cell | State | Own, final default (survey, n = 1) | Own, version 1 (n) | Rival (n) |
|---|---|---|---|---|
| agent64k x 16, cold all-streams decode, tokens/s | won (claim with version 1) | 574.6 | 489.4..528.9 (5) | plain 357.7..362.3 (5) |
| agent64k x 16, warm decode, tokens/s | won (claim with version 1) | 525.3 | 457.7..488.3 (5) | plain 364.0..366.2 (5) |
| agent64k x 16, warm TTFT p50, s | won | 0.14 | 0.15..0.26 (3) | plain 4.18..5.65 (3) |
| agent64k x 16, cold TTFT p50, s | LOST | 90.8 | 139..141 (3) | plain 42..43 (3) |
| agent64k x 16, cold aggregate with TTFT, tokens/s | LOST | 21.4 | 13.9 (3) | plain 42.2..42.5 (3) |
| agent16k x 16, cold all-streams decode, tokens/s | LOST against draft (0.70x); won against plain | 1,034.6 | 919.4 (1) | draft 1,482.7 (1); plain 721.6 (1) |
| agent16k x 16, warm decode, tokens/s | LOST against draft (0.63x); won against plain | 888.4 | 816.7 (1) | draft 1,406.0 (1); plain 738.0 (1) |
| agent16k x 16, warm TTFT p50, s | won (survey) | 0.08 | 0.08 (1) | draft 3.70 (1); plain 4.95 (1) |
| session (cell S), warm-turn TTFT p50, s | won (range rule with version 1) | 0.70 | 0.98..1.08 (5) | plain 2.66..2.78 (5) |
| session, generated tokens / session time, tokens/s | tie: no provable difference (lost with version 1) | 101.1 | 69.3..70.0 (5) | plain 94.9..105.5 (5); draft 107.5 (1) |
| session, first-turn TTFT p95, s | LOST | 109.6 | 164.7..164.9 (5) | plain 50.4..51.0 (5) |
| KV pool, tokens held | ahead (survey, version 1, not measured again) | - | 2,107,939 (1) | plain 1,751,428 (1) |
| chat x 16 (short context), cold all-streams decode | LOST against draft; not measured on the final tree | - | 1,136.8 (1, older tree) | draft 1,871.0; plain 981.7 |
| 10 to 15 streams, single stream, image input | not measured | - | - | - |

## 3. What is not optimised yet, ranked by gain for the workload

Where the time goes now [M]:

- Prefill, one chunk of 2,048 rows at position 0: 177 to 181 ms = experts 83, attention projections 36, attention
  33, controllers 15, rest 12. Added cost of the attention per 1,000 key positions: 6.28 ms with version 1, 2.0 ms
  with version 2 (far keys on tensor cores, node N7). Mean chunk over an 83K prompt: about 441 ms (version 1),
  about 260 ms (version 2) [C]. The rival prefills at about 16K to 19.8K tokens/s; this engine at about 7.9K [C].
- Decode, one verify round of 128 rows at 16 x 19K: about 62 ms = expert GEMMs 22 (weight-byte floor 14.7 [C]),
  other dense nodes 19, attention 14, draft step 5.5. Rival round: about 37.5 ms [C from its rate]. With the
  attention at zero the round is still about 46 ms, so the gap is outside the attention.

Rival source locations are paths in the vLLM tree (`models/inkling2/nvidia/` and `ops/`), read 2026-12-10.

| Rank | Item | What the rival does [F] | Planned change | Gain ([C] where no other label) | Work, card hours [E] | Start in |
|---|---|---|---|---|---|---|
| 1 | Prefill attention: near keys and local layers on tensor cores | one FA4-type Triton kernel for all keys, BF16 operands, FP32 logit (`ops/attention_sm90.py:82-257`) | give the near-key part and the local layers the structure of the far-key kernels (N7), under version 2 | slope 2.0 -> about 0.5 ms per 1,000 keys [E]: mean chunk at 83K 260 -> about 200 ms | 1 to 2 sessions, 2 to 3 h | `docs/idea-log-N7.md`, `kernels/fast_nodes_attn4.cuh` and `fast_nodes_attn4n.cuh`, `kernels/ref_kernels.cuh` (`k_attn_v2`) |
| 2 | Expert GEMM: one launch per layer near the weight-byte floor | one call for ALL experts of a layer with rows sorted by expert (`ops/moe_sm90.py:246-316`; on this card `ops/moe_sm120.py:67`, `tl.dot_scaled`) | device-side expert plan; one gate/up launch and one down launch per layer | prefill experts 83 -> about 50 ms per chunk [E]; decode experts 22 -> about 16 ms per round (floor 14.7) | 2 sessions, 3 to 4 h | `kernels/fast_gemm_rowsl.cuh`, `kernels/fast_gemm_rows16.cuh`, `src/engine/batch_engine.cuh`, `docs/idea-log-P1.md`, `docs/NODE_TABLE.md` |
| 3 | Stacked projection for q, r, gate, sink, k, v | ONE stacked weight and ONE call (`model.py:538-548`, `attention.py:333-358`, `ops/ll_gemm_sm120.py:107-163`) | one GEMM launch for the six projections | prefill projections 36 -> about 20 ms per chunk [E]; part of the 19 ms of dense nodes per round | 1 session, 1 to 2 h | `src/engine/batch_engine.cuh` (projection nodes), `docs/DECODE_PATH.md` |
| 4 | Fused small nodes and controllers | 4 calls for the controllers of q, k, v together, blend and norm fused (`loop.py:242-296`); `conv_mix` = convolution + residual + mix + norm in one call (`loop.py:271-329`, `ops/conv_mix.py:15`) | fuse the same groups; fewer launches per layer | controllers 15 -> about 8 ms per chunk [E]; about -5 ms per decode round [E] | 1 to 2 sessions, 2 h | `src/engine/batch_engine.cuh`, `docs/PRODUCT_PATH.md` |
| 5 | Decode round as one replayed graph | one FULL CUDA graph replay per round (`v1/worker/gpu/model_runner.py:2180-2188`) | this engine replays launch graphs for parts of a round (`mx_decode_pt`); make the whole verify round one graph in the server path | launch overhead of about 1,700 launches per round; a few ms per round, not measured | 1 session, 1 h | `tools/mx_decode.cpp` (`--logits-every`, graphs), `src/engine/batch_engine.cuh` |
| 6 | Native FP4 / FP8 expert activations | quantises the expert activations to NVFP4 / MXFP8 (`moe.py:277-291`, `ops/nvfp4.py`, `ops/activation.py`) | integrate the built path (`MX_NATIVE`, single-stream prefill only) into the multi-stream rounds and the server | -12 % of a prefill chunk [M, in situ, node X1] | 1 to 2 sessions, about 2 h with the parity gate | `docs/NATIVE_PATH.md`, `docs/idea-log-X1.md`, `src/engine/native_path*.{hpp,cuh}` |
| 7 | Vendor GEMM for dense prefill nodes | `torch.mm` (vendor library) above 32 rows (`ops/linear.py:17-41`) | use the vendor GEMM where it is bit-equal [M] | about -5 ms per chunk (1.4x to 1.9x on about 6 % of a chunk) | under 1 session, under 1 h | `docs/idea-log-P2.md`, `docs/idea-log-P1.md`, `docs/NODE_TABLE.md` |
| 8 | Prefill steps of 8,192 rows at long context | chunked prefill with 8,192 tokens per step (server log, `max_num_batched_tokens=8192`) | larger chunk at long context | +3 % at short context [M]; not measured at long context | under 1 session, 0.5 h | `--chunk` of `mx_server`, `docs/idea-log-P2.md` |
| 9 | Exact 12-bit KV rows | not used by the rival | store K and V rows with 12 bits where the row fits, escape rows in BF16; lossless by construction | 24,800 B in place of 32,768 B per token (-24.3 %) [M on real rows]; pool up to 1.31x; about -11 ms per verify round at 83K | 2 to 3 sessions (6 writers and 17 attention kernels), 3 h | `docs/ARCHITECTURE.md` section 6, the KV write kernels |
| - | FP8 KV | not used by the rival (`kv_cache_dtype=auto` = BF16) | none: OFF | changes the output; nothing measured about quality; item 9 is the exact alternative | - | - |

Sum for the two lost items [C]: items 1, 6 and 7 bring the prefill to about 8.8K tokens/s (0.55x of the rival);
to pass the rival the base chunk must go from about 177 to about 100 ms (items 2, 3, 4) AND the slope to about 0.5
(item 1): 3 to 5 worker sessions, 6 to 10 card hours [E]. Decode at about 19K needs about -25 ms of the 41 ms
outside the attention (items 2, 3, 4, 5): 4 to 8 card hours [E].

What item 6 still needs: the native kernels in the multi-stream round kernels (plain and verify), a native reference
path for the bit gate, the same SwiGLU form as the rival (`ops/activation.py`), the parity gate of the quality
review (layer parity and logit comparison with the rival's native path, decode equal to prefill, speculative gate).
The owner allowed this path; it is not the source of the rival's prefill lead (its BF16 path prefills at 19.8K
tokens/s [M]).

## 4. Not verified, known gaps

- `docs/BENCHMARK_STANDARD.md`: `eval/bench_speed.py` (Protocols A to D), `eval/check_quality.py` (L0 to L3) and
  `eval/eval_quant.py` were not run; there is no score card under `scorecards/`. No evidence at all for: the ASan /
  UBSan build with all tests (L0), teacher-forced NLL parity through the harness (L1), the Monte Carlo distance of
  the sampled draft path (L2), Anthropic SSE and tool calls (L3), the quantisation audit. `engine.json` was not
  checked against the keys of the harness. Merge approved by the owner with this gap (2026-12-10).
- After the first full gate run of the last tree, 6 files changed. Only the steps that these changes touch ran
  again. The version 1 decode gates and the stage 3 byte compares did not run again on the last build (the changed
  kernel file is not part of the version 1 path).
- The rival numbers come from another VM of the same card type; the version 2 values have n = 1.
- Attention version 2 is the server default by a quality review with stated limits: confidence about 75 % up to
  32K and about 65 % at 83K; an effect below about 1e-2 nats per token is not excluded; no multi-text data above
  32,766 tokens; the pass rule was written after the test. A firmer answer needs about 9 card hours. Version 2 is
  not the rival's attention (`docs/ARCHITECTURE.md` section 5 item 3). `--attn-def 1` is the switch back.
- Open review items (not blocking): no `__launch_bounds__` on the long-context round kernels; the prefix cache has
  no per-user key (a stated property, `docs/SERVER.md`); `tools/protocol/verdict.py` does not read the files of
  the session tool (the range rule was applied by hand).
- Rival per-node timing was not run (a hook is ready outside the repository; about 5 card minutes plus the rival's
  installation). The rival designs of section 3 are source facts; their share of the rival's time is a hypothesis.
- Files outside the repository: the build and the tests need none. The card queue helpers `tools/queue/pack.sh` and
  `pull.sh` have default paths under `~/.ai-tmp/maxout-g4/` (each has an environment variable), and the idea logs
  name raw data there; these files are on the machine of the first work and are not needed to build or test.
- Host build: 2 compiler warnings (one unused variable in `kernels/fast_nodes_attn3r.cuh`).
- Image input: refused with HTTP 400 (no vision tower in the engine).
- Not measured on the final tree: chat x 16, 10 to 15 streams, the pool hold test.

## 5. Defaults of `mx_server --real-engine` and their off switches

| Default | Off switch | Changes the output |
|---|---|---|
| prefix cache on | `--no-prefix-cache` | no [M] |
| prefix extension on | `--no-prefix-extend` | no [M, against the reference server] |
| draft model on | `--no-draft` | no for greedy [M]; sampled rows use exact rejection sampling |
| `--chunks-per-step 16`, `--first-burst 4` | give another value | no |
| attention numerics version 2 | `--attn-def 1` | YES (section 4) |
| `--mem-limit-gib 80` | give another value | no |
| default seed random | `--default-seed N` | sampled output only |
| native FP4 / FP8 activations off | `MX_NATIVE=1` (single-stream prefill tool only) | yes |
| FP8 KV | not built | - |

Reference path: `MX_REF=1`.

## 6. Decisions taken without the owner's confirmation (2026-12-10)

1. Server defaults on (prefix cache, extension, draft model, scheduler settings): no output change.
2. Random default seed.
3. Native FP4 / FP8 activations: allowed, not integrated (section 3 item 6).
4. Attention version 2 as the server default: the one default that changes the output. Effect [M, n = 1]:
   agent64k cold decode 500.7 -> 574.6 tokens/s, cold TTFT 140 -> 90.8 s; session 69.8 -> 101.1 tokens/s;
   agent16k 919.4 -> 1,034.6 tokens/s.
5. FP8 KV off.
6. `--mem-limit-gib` default 30 -> 80: with 30 the server with no option did not start when the draft model was on.
7. Review fixes: `__syncwarp()` in the expert kernel (bits equal, time ratio 0.993); stripe buffers allocated at
   construction.
8. Host emulation of the version 2 kernels copies bytes for 16-byte moves (an aligned move faulted on x86 for a
   test shape with 6 heads); the device code is unchanged.
9. Rival per-node timing and the pool claim were not run in the last card session.
10. The card was released 79 minutes before the planned end: no prepared change could close a lost cell.
