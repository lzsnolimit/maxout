# Open work: what is not optimised yet (hand-over, state of 2026-12-11)

Labels: [M] measured, [C] computed from measured values, [E] estimate, [F] fact read from source.

## 1. Conclusion

- The engine is correct by its gates and serves the workload (16 streams, up to about 83K prompt tokens per stream).
- It is ahead of the generic engine (vLLM) in the decode cells at long context and in every warm TTFT cell.
- It is NOT ahead everywhere. Lost: cold prefill (about 0.47x at 83K) and decode at about 19K against the rival with
  its draft model (0.63x to 0.70x). Section 3 lists the work that these two items need, ranked.
- The merge gate of `docs/BENCHMARK_STANDARD.md` was NOT run for this engine (speed, quality and quantisation
  suites, no score card). The owner approved the merge with this gap on 2026-12-10 ("代码合并吧 之后我再优化
  可以写清楚哪一块还没优化玩"). Section 4 lists this and the other things that are not verified.

## 1a. Round of 2026-12-11 (prefill; branch `perf/rtxpro6000bw-inkling2-mini-prefill`)

Two changes went in, both ON by default, both bit-identical to the reference path on the card [M]:

- Node Q1 (`MX_Q1=0` turns it off): ONE launch for the attention projections of a prefill chunk
  (`kernels/fast_gemm_stack.cuh`; a table of parts, no stacked weight in memory). In situ: -7.4 to -7.7 ms per chunk.
- Node N8 (`MX_N8=0` turns it off): a new kernel for the LOCAL layers of a prefill chunk under attention version 2
  (`kernels/fast_nodes_attn5.cuh`). Isolated 37.3 -> 24.8 ms per chunk; in situ the prefill of one 67,584-token
  prompt 8,444 -> 7,997 ms (-5.3 %).

Cells with both (1 run each, survey) [M]: agent64k x 16 cold TTFT p50 90.8 -> 83.6 s, cold aggregate with TTFT
21.4 -> 23.0 tokens/s, cold and warm all-streams decode 555.7 and 557.1 (no decode change; 574.6 and 556.3 before);
session total rate 101.1 -> 108.2 tokens/s (rival range 94.9..105.5; rival with draft model 107.5, 1 run), session
time 162.1 -> 151.4 s, first-turn TTFT p95 109.6 -> 101.1 s. The cold prefill cells stay LOST (rival 42 to 43 s).

Tried and removed, node F1 (controllers, mixes and router with fewer launches): bit-identical, but SLOWER on the
card (controllers 15.4 -> 21.9 ms per chunk, mixes 1.55 -> 1.86; only the router was faster, 2.64 -> 0.60 ms). The
byte model behind it did not hold. Left as a follow-up: the router launch alone (-2.0 ms per chunk).

Corrections of section 3 from this round:

- Item 1, "slope 2.0 -> about 0.5 ms per 1,000 keys": NOT reachable under attention version 2. Version 2 needs four
  products per key (floor 0.86 ms per 1,000 keys at the tensor-core peak [C]); node N7 ended at 2.0 with the
  per-value arithmetic as the limit. 0.5 needs the rival's one-pass attention (FP32 logit, running maximum): a
  third numeric definition with its own reference, decode kernels and gates. The local-layer part of item 1 is done
  (N8); it reached 24.8 ms against a product floor of about 5: its kernel runs at 18 % of the peak, and the compiler
  gives 96 registers where 112 are allowed (first idea for the next step).
- Item 3 is done (Q1). The value "36 -> about 20 ms" was wrong: 5 ms of the 36 are not GEMM time, the GEMM floor is
  8.3 ms, and the present dense kernel leaves about 15 ms after the merge of the launches.
- Item 4 (fused controllers) failed as built (F1, above). The controllers sit at the byte floor of their present
  structure (24.2 GB per chunk); a gain needs fewer bytes with a structure that the device runs faster.
- Where a chunk goes now [C from M]: about 164 ms at position 0 (experts 83, projections about 28, local attention
  about 21 to 28 (the gain of N8 is 6.5 ms at position 0 and 13.7 ms with a full window), controllers 15, rest 12) plus 2.0 ms per 1,000 far keys. The experts are now
  half of the base; they and the far-key attention are the two items that decide the cold prefill.

## 1b. Batch of 2026-12-11 (evening; branch `perf/rtxpro6000bw-inkling2-mini-batch3`)

In the tree, ON by default, bit-identical to the reference path on the card [M]:

- Node E2 (`MX_E2=0` turns it off): the NVFP4 expert kernel of a prefill chunk decodes its operand registers with
  byte permutes in place of four table reads per block (`docs/idea-log-E2.md`). In situ: experts 83.4 -> 74.3 ms per
  chunk, chunk 174.9 -> 167.5 ms.

Cells with it (1 run each, survey) [M]: agent64k x 16 cold TTFT p50 83.6 -> 81.3 s, cold aggregate with TTFT
23.0 -> 23.8 tokens/s; session total rate 108.2 -> 109.6 tokens/s, first-turn TTFT p95 101.1 -> 97.6 s. The cold
prefill cells stay LOST (rival 42 to 43 s).

What the batch found (it replaces estimates of sections 1a and 3):

- With FIXED numerics (bit-identical to the present reference) no step above a few ms per chunk is left:
  - Experts: this engine already makes one launch per layer with rows sorted by expert, as the rival does; item 2
    of section 3 ("83 -> about 50 ms by one launch per layer") has no mechanism. The kernel runs at about 35 % of the
    tensor-core peak and about 44 % of its time is the read and decode of the stored weights. E2 took 9 ms of that.
  - Attention version 2: a CTA of 576 threads cannot have more than 96 registers on this card (launch rule of the
    vendor's occupancy header), so "96 given, 112 allowed" of section 1a was WRONG. The best form of the local
    kernel that can launch is predicted at 2 to 4 ms per chunk; two new far-key ideas at 1 to 3 ms
    (`docs/idea-log-N9.md`).
  - Verify round at 16 x 19K [M]: 54.8 ms (not 62): experts 23.8, attention 14.4, attention projections 9.1,
    controllers 3.7, the rest about 6. Launch graphs already save 5 ms and the parallel launches 3.4 ms. No design
    for the small nodes reaches 3 ms per round; "other dense nodes about 19 ms" of section 3 was a profiler sum
    with synchronisation. Found: a round in which one run has fewer than 8 rows gets no launch graph (about 1 to
    2 ms per round on average).
- The steps that are large enough are numeric options of the rival (the owner allows them under the rules of
  CONTRACT.md: a reference path, bit gates under it, an independent quality review):
  1. Attention definition 3 = the rival's one-pass form (FP32 logit, running maximum, BF16 probability before the
     value product). Built on a private tree and checked on the card at kernel level [M]: bits equal to its own
     reference kernel; far keys 2.76 to 2.95 -> 1.16 ms per 1,000 keys x 8 applications (isolated, 16,320 keys);
     near keys 5.96 -> 3.87. Computed effect: about -40 ms of the mean chunk at 83K (about 240 -> 200). Missing:
     round kernels (rounds run the reference kernel now), tuning of the near / local kernel, a code review, the
     quality run (about 56 to 75 card minutes for a resolution of about 1.2e-2 nats), parity against the rival.
     Estimate: 1 to 2 worker sessions and about 2.5 card hours.
  2. CORRECTED 2026-12-12 after the read of the rival's kernel bodies: with BF16 activations the rival does NOT
     apply scales to partial sums; its numeric form is this engine's weight definition `exact`. Its expert kernel
     is faster by its tile (128 rows x 256 columns, one decode for 128 rows), by one conversion instruction per
     two weight values (needs a build with CUDA 13.2; this engine builds with 13.0.88) and by a ring of
     shared-memory stages for all operands. A tall-tile kernel that keeps the bits is predicted at 12 to 18 ms per
     chunk; the conversion decode with `exact` at 8 to 14 ms. Neither is built.
  3. Native FP4 / FP8 activations: -12 % of a chunk [M, earlier node]; needs round kernels.
- Even with 1 to 3 the mean chunk at 83K is about 165 to 175 ms [C]; the rival's rate needs about 125. The rest
  must come from the base (experts at 74 ms against a floor of 27 to 46).

## 1c. Source read of the rival's kernel bodies (2026-12-12, no card)

The rival is open source; its kernel bodies were read in full for the experts and the attention. Its lead in cold
prefill has three sources of about equal size [C]: one-pass attention with 2 products per key on one dense kernel
for far keys, near keys and local layers; the expert kernel form of 1b item 2; a prefill step of 8,192 rows (the
GEMM rate rises with the rows) with the vendor GEMM for the projections. It has no structural lead in the K/V
finish, the convolutions, the mixes and the controllers, and its fused conv + mix kernel does not run on this card.
What stops a larger step here: the attention key scratch is sized by the chunk rows (16.9 GiB at 2,048 rows) and
the fast prefill kernels do not read it; sized by the round rows it frees 15.8 GiB.
Plan [C / E]: with all items at their full prediction the mean chunk at 83K goes from about 249 ms to about 141 to
147 (rival 126 to 134); with new kernels at 60 % of their prediction to about 165 to 170. To pass the rival its
default expert path (native FP4 activations) and a larger step are needed as well. No rival time is measured per
node yet; the timing chain for that is fixed and dry-run. The ranked plan with states and card units is in the task
record (`res-rival-analysis.md` of the task that built this engine) and its items are: definition 3 complete (far
keys built, staged near / local kernel and round kernels open); tall-tile expert kernel; conversion decode with the
`exact` weight definition and CUDA 13.2; device-side expert row plan; scratch by round rows and chunks of 4,096
rows; packed BF16 conversion in the attention kernels; vendor GEMM for the projections.

## 1d. State at the close of 2026-12-13 (this branch: host checks only for everything after node E2)

The card budget ended (8.84 units left, no G4 was given for more than a day). Nothing after node E2 ran on the
card. This branch holds batch 4 and attention definition 3 together.

State of each item:

| Item | Where | Checked |
|---|---|---|
| Nodes Q1, N8 (prefill), E2 (expert decode), server defaults, baseline start fix | main | card gates and cells (sections 1a, 1b) |
| G1: expert routing of a round on the device, one launch graph per round (`MX_G1`, default on) | this branch | host: emulation and unit tests, compile; independent static review. NOT on the card |
| G2 (a): padding of short runs so that the round uses the graph of the full round (`MX_G2_SHORT`, default on; `MX_G2_SHORT_MINROWS` 64) | this branch | host, review. NOT on the card |
| G2 (b): draft step as a recorded graph (`MX_G2_DRAFT`, default OFF: no fallback when a recording fails) | this branch | host only |
| S1: key scratch by the round rows; prefill chunks of 4,096 rows (`MX_S1_SCRATCH`, `MX_S1_CHUNK`, `MX_S1_BUSY`, all on); guard regions as a test aid (`MX_S1_GUARD=1`) | this branch | host, review. NOT on the card. The reviewer advised `MX_S1_BUSY=0` until a card check; it is ON here because the one planned session was to check it. Set it to 0 before any use without that check |
| H1b: expert kernel form k_nvq per call (`MX_E2_Q`, default on, forms 1 / 1) | this branch | host, review. NOT on the card; the only device evidence for 128-row tiles of older kernel forms was against them |
| Attention definition 3 (`--attn-def 3`, default stays 2) | this branch | kernel bits and far-key time on the card [M]; no round kernels, no quality run |
| Tall-tile expert kernel with a ring of stages; decode with the conversion instruction (CUDA 13.2, weight definition `exact`); packed BF16 conversion; vendor GEMM for the projections; native FP4 activations in rounds | not built | - |

Because the defaults of G1, G2 (a), S1 and H1b are ON without a card check, this branch must not be served before
the restart steps below pass. To get the last card-checked behaviour: `MX_G1=0 MX_G2_SHORT=0 MX_S1_SCRATCH=0
MX_E2_Q=0`.

Corrected cause table (why this engine is slower than the generic engine in the lost cells):

| Cell | Measured gap [M] | Causes, by size | Kind |
|---|---|---|---|
| Cold prefill at 83K (cold TTFT 81.3 s against 42 to 43 s; both engines prefill the 16 prompts one after the other, so this is a rate ratio of about 2) | mean chunk of 2,048 rows about 240 ms against about 126 to 134 [C for the rival: no per-node time of it is measured] | 1. attention: 4 products per key in three sweeps against 2 in one pass, on far, near and local keys (about 60 to 95 ms [C / E]); 2. experts: the rival's benchmarked path is its native FP4 kernel (not its BF16 library path); this engine's kernel is at about 43 % of the BF16 tensor-core peak, with the weight decode as costly as the products (about 25 to 60 ms); 3. step of 8,192 rows against 2,048 and the vendor GEMM for the projections (about 12 to 20 and 7 to 13 ms); 4. host routing of the experts per layer visit and the draft context commit per chunk (not measured; the test was in the cancelled batch) | 1: a numeric definition (definition 3). 2: native activations change the output; the tall tile and the conversion decode do not. 3, 4: bit-equal |
| Decode at 16 x 19K with the draft model (warm 888.4 against 1,406.0 tokens/s) | full step 54.8 ms with all runs at 8 rows; server mean 47.9 ms (draft 4.58, verify 42.99, commit 0.36; 100 rows per round) against 33.4 ms; accepted tokens per stream round about equal (3.21 against 2.93 to 3.10) | experts 23.8 ms (byte floor 14.7; the rival uses its native kernel with small tiles); attention 14.4 ms (129 % of one read of the keys; one pass would read them once); projections 9.1 ms as a sum of direct launches, less inside the graph (not measured there); host routing between the 48 layer visits and the missing graphs for short runs and for the draft step (bounds: 5.0 ms for all graphs, 1.07 ms host time between nodes) | experts and attention: as above; graphs and routing: bit-equal (G1, G2) |

Withdrawn statements: "the rival's round is about 37.5 ms" (a fit; measured 33.4); "this engine accepts more tokens
per round" (measured: about equal); "the rival applies scales to partial sums" (only with 4-bit and 8-bit
activations); the cold decode value 1,034.6 tokens/s of agent16k x 16 comes from a window of about 3 s with estimated
token counts and is above what the round time supports (about 850; the warm value 888.4 agrees).

What the cancelled measurement batch was to decide: the rival's time per node (which of 1 to 3 carries its prefill
lead, and its real rows per step); the cost of the draft commit in the prefill; the projections of a round in one
launch (`MX_SPEC_MGEMM=2`) against the default; the bits of the packed BF16 conversion and of the two weight
conversion instructions; and for G1, G2 (a), S1, H1b: device bits and the measured gain.

Restart steps when a card and units exist (about 39 card minutes = 8 units for all of it):
1. Build this branch on the VM (the build is also the first compile check of the guard code).
2. Rival timing chain: one server start, node table for a 19K and an 83K prompt (about 3 minutes).
3. Short measurements: prefill bench with and without the draft commit; `MX_SPEC_MGEMM=2` against the default; the
   instruction bit checks (about 3 minutes).
4. The card script of each node, 90 seconds each, with `MX_S1_GUARD=1`: H1b, G1, G2, S1. A node whose bit step or
   gain rule fails gets its default turned off before step 5.
5. Gates of the tree (unit tests, card test, decode gates, speculative gate, attention version 2 gate, stage 3 byte
   compares, prefix extension and defaults against the reference server), with `MX_S1_GUARD=1`; any guard line with
   changed bytes is a failure.
6. Cells, one run each: agent16k x 16 and agent64k x 16.
The scripts of steps 2 to 6 are not in the repository (they are in the working files of the task that built this
engine: the chain of the rival timing, the measurement kit, the four card scripts, the gate runner).

## 2. Goal cells

The column "Own, final default" holds the values of 2026-12-10 (tree 14a5994); the values of the round of
2026-12-11 are in section 1a.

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
- Decode, one verify round of 128 rows at 16 x 19K: CORRECTED in section 1d (measured 54.8 ms for a full step
  with all runs at 8 rows; the rival's measured full step is 33.4 ms; the earlier "about 62 ms" and "about 37.5 ms"
  were a profiler sum and a fit).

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
