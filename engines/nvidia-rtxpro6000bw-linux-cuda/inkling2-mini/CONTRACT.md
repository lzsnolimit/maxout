# Optimisation contract: maxout engine, RTX PRO 6000 Blackwell 96 GB + Inkling 2 Mini (official precision)

Last change: 2026-12-09. Labels: [M] measured in this work, [M*] measured earlier (source given), [C] computed, [E] estimate, [H] hypothesis.

## Target

- Hardware: one NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, compute capability 12.0 (`sm_120`), power limit 600 W (default = maximum), maximum SM clock 2,430 MHz, PCIe x16 [M, `nvidia-smi` on the Colab G4 VM, 2026-12-09]. Host of the measurements: Colab G4 VM, AMD EPYC 9B45, 48 logical CPUs, 176 GiB RAM, 236 GiB overlay disk, Ubuntu 24.04, kernel 6.6, driver 580.82.07, CUDA toolkit 13.0.88, gcc 13.3 [M, same run]. The VM is virtual and temporary: host facts are valid for this VM type only.
- Model: `thinkingmachines/Inkling-2-Mini`, Hugging Face commit `fcd43a42`. 24 layers, the middle 12 run three times (48 layer applications per token), 128 experts per layer with 8 active, 26.4 B parameters. Official numeric formats: NVFP4 experts in layers 0-19, MXFP8 experts in layers 20-23, BF16 for the other weights, and the bundled DSpark/MTP draft model in `mtp.safetensors`. Dimensions and byte counts: see `docs/MODEL_FACTS.md` (from the checkpoint headers).
- Engine: this directory. Baseline for comparison: the generic engines (vLLM nightly, SGLang PR 51926) with their official recipes on the same card.
- May be changed: kernel source, engine, CUDA graphs, memory layout, KV pool layout, scheduler, build flags. Not changed: the weights (no more quantisation, no pruning), driver, clocks, power limit, host set-up of the VM.

## Goal

Owner requirement (2026-12-09; translated from the owner's words, which are in the task request outside this repository):

- "Do not release this G4. When this is done, explore the extreme optimisation of the deployment of the lossless version of Inkling Mini."
- "Open a branch and optimise to the extreme for this hardware + Inkling 2 Mini combination."
- "Plan for at least 8 to 16 streams; the larger the total pool, the better."

- Added 2026-12-09 (translated): "The G4 engine optimisation must be extreme; make sure that in a test with one unified protocol you exceed every inference engine." This is the target of the goal metric.

Interpretation of the added requirement by the coordinating agent (not the owner's words):

- "Every engine": each engine that can serve the official checkpoint on this card: vLLM and SGLang, and also TokenSpeed, llama.cpp (official precision or the highest-fidelity GGUF, with the precision difference stated beside the number), Hugging Face transformers and Unsloth, and NVIDIA NIM and Dynamo if they run without a container runtime on the VM. An engine that cannot run here is listed as "not runnable on this card" with the evidence. Each rival runs in its best published configuration for this card, with its speculative mode and its native FP4/FP8 path.
- "Unified protocol": the file `docs/PROTOCOL.md` of this directory, run by the same client script against every engine in the same session batch.
- "Exceed": the range of this engine is above the range of the best rival, without overlap, on every goal cell of the protocol: aggregate decode rate at 8 and 16 streams at each context, prefill rate, and total KV pool. Every cell is reported, also the lost ones. Where a rival wins with a setting that changes the output (FP8 KV cache, FP4/FP8 activations) and this engine is held to the lossless rule, both comparisons are shown (like for like, and lossless), with the measured cost of each switch.
- The stop rules of the method hold: a cell that cannot be won under the quality rule is reported with the floor arithmetic.

Agent interpretation (not confirmed by the owner):

- Primary goal metric: total output tokens per second of all parallel streams (decode), at 8 and at 16 streams. Higher is better.
- Limits to hold and report: per-stream decode rate, prefill rate, time to first token, and the total KV pool in tokens (larger is better). Also reported: 1 and 4 streams, for comparison with the other engines of this repository.
- Target value: above every rival engine on every goal cell of `docs/PROTOCOL.md` (owner requirement added 2026-12-09), and beyond that toward the measured hardware limit.
- Budget: Colab compute units (458 at 2026-12-09 06:46 UTC; one G4 costs 12.35 per hour). The owner said not to release the G4.
- Phases optimised: one decode round (N streams, with and without speculation), one prefill chunk, and the request-level path (admission, cache, streaming).

## Workload (the production configuration)

### Owner definition of 2026-12-10 (it replaces the list below where they differ)

Source: the owner, 2026-12-10, relayed by the coordinator. English translation (the original is Chinese): "The task of this GPU is the coding-agent scenario with high concurrency and large context; prepare for 10 to 16 concurrent streams." Earlier words that stay: at least 8 to 16 streams; the total pool as large as possible; only the total pool counts.

Working rules from it (interpretation of the coordinator and the task owner, not the owner's words):
- Primary goal cells: the large-context agent cells at 10 to 16 streams (agent16k and agent64k at 16 streams, and one cell at 12 streams). Short chat cells and 1 to 8 streams are secondary: they stay correct and get no optimisation time of their own.
- A coding-agent session is many turns on a long shared prefix with a short new input and a short to medium output. The deciding measures, in this order: (1) the warm turn with the prefix cache (time to first token; prefill of the new tokens only); (2) the decode rate at long context with 16 streams active, with the bundled draft model; (3) the total KV pool with many long sessions held. Cold prefill of a full long prompt is lower in the ranking unless the warm turn depends on it.
- Test data: the pi coding-agent session pattern (several turns, tool calls, growing context: `baselines/data/pisub.json`) where the protocol allows it; stated beside each number.
- Sampling: the pi client sends no temperature (measured in the session file: `stream`, `max_tokens 2048`, `reasoning_effort medium` only), so the server default decides. The generation configuration of the checkpoint is sampling at temperature 1.0. The speculative path of this engine is exact for greedy decoding only until the sampled acceptance (exact rejection sampling) is built; this limit is stated beside each number.


No service is live. The configuration below takes the place of "production" until the owner changes it.

- Unit of work: one chat-completion request over HTTP SSE (`/v1/chat/completions`, `stream: true`).
- Units in parallel: 8 and 16 (primary); 1 and 4 (comparison).
- Input data: realistic text only (chat, code, agent sessions; prompt sizes about 0.5K, 4K, 16K, 64K tokens), a different text for each stream in a cold run. Random tokens are not used: the acceptance of the draft model is near zero on them.
- Request path: network service, client on the same host (loopback).
- System states: prefix cache empty (cold); prefix cache hit (warm repeat); KV pool near full; first request after idle (clock ramp); 1, 4, 8, 16 active streams; streams that join and leave while others decode.
- The final served model of the owner is Unbound v3.1 + pi adapter + android LoRA. This contract starts with the official weights; the conversion of the owner's variant is a later step.

## Quality rule

- Owner requirement: "lossless version" (translated).
- Agent interpretation (not confirmed): (1) the weights keep the official checkpoint precision; (2) operational rule A of the method: the output of each optimised path is bit-identical to the reference path of this engine (`REF=1` switch) for a fixed configuration (same build, same batch grouping, same schedule, same split of the prompt into chunks); (3) speculation is lossless: exact greedy match, or exact rejection sampling for sampled output, with exact state rollback (`docs/PHILOSOPHY.md` item 3).
- The reference path of this engine against the generic engines: not bit-identical by construction (other operation order). It is checked by logit distance and token agreement and reported with the measured order noise of the model.
- Fixed for comparison: build, stream count and row grouping of a round, chunk split of the prefill, schedule, seed.
- Output-changing ideas (examples: KV cache at FP8 or lower, activation quantisation for native FP4 tensor-core instructions, another operation order across stream counts): explored behind default-off switches, measured at unit level, reported with a recommendation; enabled only by the owner.

### Owner decisions of 2026-12-10 (they replace the agent interpretation above where they differ)

Source: the owner, 2026-12-10 after 07:00 UTC, relayed by the coordinator. English translation of the owner's words (the original is Chinese):
- On native FP4/FP8 expert activations: "Do FP4/FP8 lose quality? If not, they can be tried; if they do, no."
- On the FP8 KV cache: "The same as above."
- On the test for "lossless": "The standard for lossless is that the inference quality does not go down."
- On the capacity goal: "Only the total pool counts."

What this fixes:
1. The quality rule of this contract is: the inference quality does not go down. Bit-identity is not the definition of "lossless" any more.
2. Native FP4/FP8 expert activations and an FP8 KV cache are allowed if they do not reduce quality, and not allowed if they do.
3. The capacity goal is the total KV pool; there is no minimum per stream (open questions 1 to 4 are closed by these decisions).

Working rules of the coordinator and the task owner (interpretation, not the owner's words):
- Bit-identity to the reference path stays the test for every change that claims to be exact (kernels, scheduling, speculation). It is cheap and it keeps the exact paths honest.
- A path that changes the output stays behind a default-off switch until measured evidence shows no drop of quality: first the unit-level deviation and a small paired sample (it can kill the idea), then a task-level measure, paired against the BF16 reference on the same items, with an interval. The result that counts as "quality went down" is written down BEFORE the run. A result that cannot show equivalence inside the margin is reported as "not shown" and the path stays off.
- The coordinator brings the numbers to the owner before an output-changing path becomes the default in a claim.
- Each comparison cell names the activation path of each side. Like-for-like: the native path of this engine against the default path of the rival; the BF16 path against the rival's BF16 path is the second line.

### Owner rule of 2026-12-10 on defaults (it replaces "new options are off by default")

Owner's words (verbatim): "新选项默认关,由你决定 我不喜欢这个规则 我要的是 有用的选项就默认打开 只有影响质量了才需要确认". Later the same day: "其他的几个问题也是 不影响质量就可以 影响质量的你找个subagent讨论下".

Agent interpretation (not the owner's words):
- An option whose output is shown equal to the default path (bit-identical by gate, or no output change by construction) and that gives a measured gain for the workload above is ON by default, with a switch to turn it off. Applied on 2026-12-10 to the server: prefix cache, prefix extension, draft model, `--chunks-per-step 16`, `--first-burst 4` (`docs/SERVER.md`).
- An option that changes the output (attention numerics version 2, native FP4 / FP8 expert activations, FP8 KV) stays behind its switch until an independent review of the quality evidence gives the verdict "no quality drop"; the verdict comes from that discussion, with a pass rule fixed before the test.

### Owner rules of 2026-12-10 (evening) on rival techniques and on quality-affecting options

Owner's words (verbatim): "对手这么跑了 我们也这么干"; "什么时候有什么技术对手用了 加速了 我们也可以学"; "不用确认"; "事后告诉我一声就行"; "其他的几个问题也是 不影响质量就可以 影响质量的你找个subagent讨论下".

Agent interpretation (not the owner's words):
- A technique that a rival really uses in the configuration it is compared in may be adopted without a question to the owner. Conditions: the use is shown from the rival's source (file location) or a measurement; an output-changing technique keeps a defined reference path in this engine with gates against it; each number names the numeric path of both sides. The owner is told afterwards (list "decisions taken without confirmation" in the task result).
- Definition of "the quality does not go down", adopted by the coordinator under the owner's delegation from the independent review of 2026-12-10 (`review-quality-options.md` of the task). Reference set: (R1) the publisher's transformers code at the pinned version, (R2) the checkpoint metadata, (R3) the numeric path of a measured rival configuration.
  - Rule 1, for an option whose formats and rounding points are all in a member of the reference set and that differs from it only in sum order or operation fusion: it passes by analysis when two measured guards hold: (g1) where the reference can run, the distance to it is not above the distance between the reference's own runs; (g2) at the goal contexts a paired test with the text as the unit, at least 16 texts and at least 2 order-only controls of the present default finds no drop (the two-sided 95 % interval of candidate minus control mean is not above 0).
  - Rule 2, for an option in no member of the reference set (a new approximation): paired non-inferiority with the text as the unit and a margin fixed before the run: 2.9e-3 nats per token up to 2K tokens; at 16K and above half of the order-noise deviation of one text (about 9e-3 nats) with at least 24 texts and one task guard for the mechanism of the option. "Not shown" keeps the option off.
  - Both rules: rule and item list fixed before the run; the unit is never a position block inside one text; each test has an order-only control.
- State by these rules on 2026-12-10: attention numerics version 2 passes rule 1 (limits: an effect below about 1e-2 nats per token is not resolved; no multi-text data above 32,766 tokens; the review's confidence is about 75 %, about 65 % at 83K; the pass rule was written after the test). It is the server default when prefill and decode both run it and the bit gates pass under it; `--attn-def 1` is the switch back. It is NOT the rival's numeric path (the rival keeps FP32 logits and rounds an unnormalised probability to BF16). Native FP4 / FP8 expert activations: allowed (R2 and R3); not the default until this engine's implementation is shown to be that path (layer parity and logit comparison with the rival, decode equal to prefill, speculative gate). FP8 KV: off (rule 2, nothing measured); exact 12-bit KV rows are the alternative inside the rule.

## Capacity floor

- At least 8 to 16 parallel streams (owner). The total KV pool is as large as possible (owner); no minimum number was given. Open question 2.
- Resource trades (device memory spent for speed lowers the pool): owner's decision. No price is set yet.

## Working thresholds

Starting values of the method until the noise of this target is measured: stop distance from the floor 10 %; next idea 0.5 % of the phase; node entry 1 % of the goal metric; sum check 2 % of the phase; probe agreement 3 %; A/B 3 runs per side in the order A B B A A B.

## Authority

- Without asking: investigation, builds, isolated tests, the branch `engine/nvidia-rtxpro6000bw-linux-cuda-inkling2-mini`, commits and pushes of that branch, installs of the named frameworks on the disposable VM, exploration of any idea behind a default-off switch.
- Needs the owner each time: merge to `main` (also needs the complete end-to-end A/B), production deploy, any relaxation of the quality rule, enabling an output-changing idea, release of a G4 session.

## Open questions for the owner

1. Is KV-cache compression (FP8 or lower) inside "lossless"? Default: off; explored behind a switch.
2. Is there a minimum context per stream (for example 16 x 64K), or is only the total pool important?
3. Is "bit-identical to the reference path of this engine for a fixed configuration" the accepted test for "lossless"? The output of a stream can depend on how many streams run in the same round, if the operation order depends on the row count; this is measured and reported.
4. Which activation format do the expert layers use? The quantisation file of the checkpoint (`hf_quant_config.json`) defines a format for the activations too (NVFP4: one scale per 16 values per token; MXFP8: one scale per 32 values). Both generic engines use it on this card, because the native FP4 and FP8 tensor-core instructions need both operands in the narrow format. On cards without these instructions the same engines use BF16 activations with the same weights. The two paths give different logits; the size of the difference is not measured yet. Measured peaks: 1,870 TFLOPS (FP4) and 935 (FP8) against 467.6 (BF16). The effect is in prefill (expert arithmetic 3.5 against 13.1 us per token, computed) and is small in decode (decode is bound by weight bytes). Default until the owner decides: the reference path uses BF16 activations (no loss added to the stored weights); the native path is built behind a default-off switch and the logit distance of the two is reported.

