# Service periphery: tokenizer, chat template, HTTP service, scheduler

State on 2026-12-09: host code complete and tested with a fake engine. The compute core attaches through the
interface of section 3; no server work is needed for that. State on 2026-12-10: `--real-engine` runs the device
engine (`src/sched/real_engine.*`), `--draft` adds speculative rounds (`src/sched/real_engine_spec.*`), and the
prefix cache works on the card (section 2, rule 6; section 2a). Labels: [M] measured, [C] computed, [E] estimate,
[H] hypothesis, [F] read in a source file.

Origin: ported and adapted from `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/` (tokenizer, outbox, socket
rules) and `common/sampling.cpp`; the scheduler, the HTTP layer and the template are new, for N streams.

## 1. Files and build

| Path | Content |
|---|---|
| `src/tokenizer/bpe_tokenizer.*`, `unicode_tables.hpp` | Byte-level BPE for the official `tokenizer.json` (o200k split rule, `ignore_merges`, 60 special tokens). |
| `src/tokenizer/chat_template.*` | `chat_template.jinja` of commit `fcd43a42` as C++ rules (no Jinja engine). |
| `src/tokenizer/output_parser.hpp` | Generated tokens to `content`, `reasoning_content` and `tool_calls`; stop strings; UTF-8 hold-back. |
| `src/core/sampling.hpp` | Host sampling (temperature, top-k, min-p, top-p, penalties) and the exact speculative rejection step. |
| `src/server/json.hpp` | JSON value with ordered objects; writer equal to Python `json.dumps(..., ensure_ascii=False, separators=(",", ":"))`. |
| `src/server/protocol.*` | OpenAI request parsing; response, chunk and error JSON. |
| `src/server/http.*`, `stream_outbox.hpp` | HTTP/1.1 on POSIX sockets (Linux and macOS); per-request outbox. |
| `src/server/api.*` | Routes; glue between a request and the scheduler. |
| `src/sched/engine.hpp` | `Engine` and `KvPool` interfaces; `CountingKvPool`. |
| `src/sched/fake_engine.hpp` | Deterministic fake engine that checks the calls of the scheduler. |
| `src/sched/scheduler.*` | Scheduler for N streams. |
| `tools/mx_server.cpp` | Service program (`--fake-engine` now). |
| `cmake/server.cmake` | Build rules of all of the above and of the tests. |
| `tests/cpp/test_tok_*.cpp`, `test_srv_*.cpp`, `test_sched_*.cpp`, `tests/test_server_e2e.py`, `tests/data/` | Tests and their data (section 7). |

`CMakeLists.txt` must have this line after `enable_testing()`:

```
include(cmake/server.cmake)
```

The rules are host code only, so they build with `-DMX_BUILD_CUDA=OFF` too. Optional cache value
`-DMX_TOKENIZER_JSON=<path of the official tokenizer.json>`: without it, the two tests that compare token ids
with the reference skip (return code 77) and all other tests run. The official file is 26,178,678 B [M]; it is
not in the repository.

Run: `mx_server --fake-engine --tokenizer <tokenizer.json> [--port 0 --port-file F] [--streams 16] [--chunk 2048]
[--chunks-per-step 1] [--kv-tokens 2000000]`. The default host is 127.0.0.1. Port 0 lets the system choose a free
port; the program prints `listening on HOST:PORT` and writes the port to `--port-file`. All options are at the
head of `tools/mx_server.cpp`.

Device engine (a build with CUDA and `cmake/n1.cmake`): `mx_server --real-engine --model DIR --tokenizer
DIR/tokenizer.json [--expert-weights hf] [--streams 16] [--stream-ctx 92160] [--mem-limit-gib 93] [--chunk 2048]
[--chunks-per-step 16] [--first-burst 4] [--no-draft] [--no-prefix-cache] [--no-prefix-extend] [--default-temperature T] [--default-seed random|N] [--attn-def 1|2]`.
Defaults of the device engine since 2026-12-10 (owner rule, `CONTRACT.md`: a useful option that does not change the output is on): prefix cache ON, prefix extension ON, draft model ON, `--chunks-per-step 16`, `--first-burst 4`. The switches `--no-prefix-cache`, `--no-prefix-extend` and `--no-draft` turn each off; `--prefix-cache`, `--prefix-extend` and `--draft` are still accepted. The fake engine keeps its old defaults (off, 1, 0). The start line of the server prints the state of each.
`--attn-def 1|2` (default 2 with the device engine since 2026-12-10: attention with the rounding points of the publisher's transformers code; 1 = the first definition with FP32 logits and probabilities, the switch back; each definition has its own reference path and the two do NOT give equal bits; device engine only; another value is refused at the start): the definition of the attention numerics of the engine (`BatchOptions::attn_def`, `docs/ARCHITECTURE.md` section 4.1). This option CHANGES the output bits, so it is not one of the default-on options: version 2 is a second definition with its own reference path (`MX_REF=1 mx_decode --ref-single --attn-def 2`), and a server with `--attn-def 2` is bit-identical to that path, not to version 1. The value reaches the plain adapter and the adapter with speculative rounds (`--draft`); the draft model keeps its own attention. Under version 2 a decode round can hold at most 64 streams (an error with a text above that). The start line prints `attn def N`. The default is the constant `kServerAttnDefDefault` in `src/server/protocol.hpp`. `--attn-def 3` (node A3, 2026-12-11) is accepted too: the one-pass attention of the rival engine (`docs/ARCHITECTURE.md` section 4.2). It is not a default and has no card run and no quality review yet; its rounds run the reference kernel of definition 3 (slow), and its reference path is `MX_REF=1 mx_decode --ref-single --attn-def 3`.
`--mem-limit-gib` (default 80 since 2026-12-10; it was 30, and the server with no option and the draft model on found no KV pool for 16 streams below 30): the plan of weights, work buffers and KV pool; the draft model is outside it. The card has 96 GB and this engine has it alone.
The program prints one `memory:` line (weights, work buffers, slabs, pool in GiB and tokens, backend) before
`listening`. Context limit: a request whose prompt + max_tokens is above min(`--stream-ctx`, pool tokens) gets
HTTP 400 (the engine rounds its stream size up to a multiple of 1,024, so this limit is never above it). The options of section 2a are off by default. The protocol cells run with `tools/protocol/run_own_cells.sh` (one exclusive hold of the card
lock: start, smoke test, cells, stop). Measured memory and cells: `baselines/RESULTS.md`, own engine section.

## 2. Scheduler rules

N (`--streams`, `SchedConfig::max_streams`) is a value of the configuration, 1..64 (the target uses 1..16). No
array in the periphery has a fixed size of 4 or 16. One thread runs `Scheduler::step()` in a loop; the HTTP
threads only call `submit()` and set the cancel flag of their request. One step:

1. **Intake.** New requests join the tail of the queue (FIFO). `submit()` refuses a request at once when
   prompt + max_tokens is larger than the whole pool (HTTP 400) or when the queue holds `max_queue` requests
   (HTTP 503).
2. **Cancel.** A request whose cancel flag is set (client gone, send failure, outbox full) leaves at the start of
   the next step, queued or active. Its slot is released in the engine (`Engine::release`) and its KV promise in
   the pool in the same step. The cancel latency is at most one step plus the client check period of 50 ms.
3. **Admission.** While a slot is free, the head of the queue asks the pool for prompt + max_tokens tokens
   (`KvPool::reserve`). If the pool cannot promise them, the head waits, and the requests behind it wait too
   (no overtaking: a large request cannot starve). The lowest free slot is used. Because the whole output is
   promised at admission, an admitted stream never meets a full pool.
4. **Prefill.** At most P chunks (`--chunks-per-step`, default 1) of at most C tokens (`--chunk`, default 2048).
   Each chunk goes to the prefilling stream that was admitted first, so one prompt completes before the next
   starts (lowest time to first token for the oldest request). While streams decode, this is the interleave
   rule: P chunks of at most C tokens between two decode rounds. When no stream decodes, steps follow each
   other without a wait, so chunks run back to back. With `--first-burst B` (default 0 = off), a step runs one
   chunk only while a decoding stream has fewer than B tokens, and the chunk loop of a step ends at the last
   chunk of a prompt: the first text of a stream (it needs 3 tokens: 2 marker tokens come first) does not wait
   for P chunks of other streams.
5. **Decode round.** Every stream that has its first token gives one row (`DecodeRow`); rows are in ascending
   slot order. A stream whose last prefill chunk ran in this step joins this round. A stream ends (and leaves)
   at once when the token callback asks for it (eos, stop string), at max_tokens, on cancel or on an engine
   error; its slot is free for the admission of the next step. `max_new_per_row` > 1 lets the engine return
   more than one accepted token for a row (speculative decode); the scheduler caps it at the tokens left to
   max_tokens.

   A callback that throws in a step ends every active stream with an engine error (the slots and the pool
   promises are released): a stream can have lost tokens that the engine made, so its position and last token
   no longer match the engine state.
6. **Prefix cache** (on by default with the device engine, `--no-prefix-cache` turns it off; exact prompts and, with the prefix extension, prefixes). After
   the last prefill chunk of EVERY request (greedy, sampled, with penalties) the scheduler asks the engine for a
   checkpoint (`Engine::checkpoint`; a slab copy and two device syncs per request). When such a stream ends,
   its slot is parked: the engine state and the pool promise stay. A later request with the same prompt takes
   the slot (`KvPool::resize`, `Engine::rewind`), gets its first token at once (no prefill) and joins the next
   round; its usage has `prompt_tokens_details.cached_tokens`. A parked slot is released, oldest first, when a
   request needs a slot or pool tokens. Counters: `parked`, `cache_parks`, `cache_hits`, `cache_hit_tokens`,
   `cache_evictions`. The device engine has `BatchEngine::checkpoint` and `rewind` (`MX_BATCH_HAS_CHECKPOINT`),
   so the option works on the card. Details, `--prefix-extend` and the limits: section 2a.

### 2a. Options of the device server (on by default since 2026-12-10; see the off switches above)

Stated property of the prefix cache: it has NO per-user key. Every client of one server shares it. A client that sends the full prompt of another client sees a cache hit (`cached_tokens`, short TTFT) and so learns that this prompt was sent; a partial prefix of a parked prompt does not match, so a prompt cannot be read token by token; with the prefix extension a hit takes the parked slot of the other client (its next warm turn is slower). No output of a request depends on the cache. A deployment with clients that must not learn of each other needs `--no-prefix-cache` or one server per client group.

- `--prefix-cache`: rule 6. Cache key = the full prompt token ids only (worker A6, review R7-N2). The first
  token of a hit: the stored one when the sampling rule is equal (both greedy, or both sampled with equal
  temperature, top_p, top_k, min_p and seed, no penalties); else `Engine::first_token`: the device engine keeps
  the last logit row of each prompt on the host (200,058 FP32 = 0.8 MB per slot, one copy per prompt) and draws
  the token from it with the same call as the last prefill chunk (`sample_logits_host`, index 0). So a hit
  gives the tokens of a cold prefill for every sampling rule, seed and penalty (the engine applies no
  penalty counts, `real_engine.hpp`). An engine that keeps no row (the fake engine without the hook) hits only
  with an equal rule. A hit is visible to the client (cached_tokens, short TTFT); there is no per-user salt
  (review R6-N3; as vLLM without cache_salt).
- `--prefix-extend` (needs `--prefix-cache`): a request whose prompt STARTS with a parked prompt (the longest
  one wins) takes that slot; the engine rewinds to the end of the parked prompt and prefills only the new tokens
  (the next turn of a conversation). The chunk grid of the new tokens starts at the parked length, not at 0.
  Exactness against a cold prefill (worker A5, 2026-12-10): by analysis no stored value of the forward depends
  on the chunk bounds or the chunk row count (under H1 and the bit-identity claims of the fast kernel
  variants); card check: the bits of the last logit row and the 256 greedy tokens of an extended prompt were
  equal to a cold prefill for 3 conversations (2.8K, 22.0K, 17.3K tokens across 16,384), draft and plain
  server. Default off until the task owner decides. The sampling rule is not compared: the first token comes
  from the new prefill, so a request with a penalty or another seed also extends a parked slot (review R7-N7).
- Prefill node S1 (environment switches, `docs/idea-log-S1.md`): `MX_S1_CHUNK` (rows, default 4096, 0 = off): while no
  stream decodes, a prefill chunk has this number of rows; `--chunk` stays the size while streams decode. A larger
  chunk counts as `ceil(rows / --chunk)` chunks of `--chunks-per-step`. `MX_S1_SCRATCH` (default 1): the attention
  key scratch of the engine has the rows of a round, not of a chunk, when no prefill kernel reads it (attention
  definition 2 with its default kernels); with 0 the larger chunk is off too. The start line `s1_prefill: {...}`
  prints the plan; `GET /api/status` has `chunk_tokens_idle`, `prefill_idle_chunks`, `prefill_idle_tokens` and
  `prefill_busy_chunks`. `MX_S1_BUSY=1` (default 0): the larger chunk while streams decode too, inside the chunks that a
  step has left. State: built and checked on the host, not run on the card.
- If `Engine::rewind` throws during admission (a driver fault), the slot is taken out of use until the restart
  (counter `slots_lost` of the scheduler) and the request runs as a miss on another slot; the other streams go
  on (review R6-N1). When every slot is lost, queued and new requests end with an error (finish reason
  `error`, counter `errors`) instead of waiting (review R7-N5).
- `--draft`: speculative rounds with the draft model (`mtp.safetensors`): one draft step and one verify round
  per scheduler round; a row gets 1..8 tokens. Greedy rows and sampled rows without penalties run in the verify
  round (greedy accept rule, or exact rejection sampling on the device); rows with a penalty run in one plain
  round after it. Greedy output = the output of the server without `--draft`. Rows of a run: 8 per stream for up
  to 16 streams (A5 measurement; `SpecRounds::run_for`; environment `MX_SPEC_RUN=1..8` sets one length). A stream within 8 positions of
  `--stream-ctx` gets a run without drafts (the draft step needs 8 free positions; review R6-B1, fixed by A5),
  so a request that ends exactly at the context limit is served. Device memory of the draft model is outside
  the plan of `--mem-limit-gib` (`spec_extra_gib`; the `draft:` log line); give a limit that leaves it free.
  The counters of the rounds are in the `spec_stats:` line of the log when the server ends.
- `--default-temperature T` (a number in 0..2, default 0; a bad value is refused at the start, review R7-N6):
  the temperature of a request without a temperature field. vLLM applies `generation_config.json` of the
  checkpoint (temperature 1.0); give 1.0 for the same behaviour.
- `--default-seed random|N` (default `random`, worker A6, review R7-N2): the seed of a request without a seed
  field. `random`: a new seed per request (a counter mixed with a start value from the system random source;
  never the same seed twice in one process), as vLLM does, so two equal requests without a seed give
  different texts and the streams of a benchmark do not share one set of random values. `N` (for example 0,
  the rule before A6): that seed for every such request (tests that need repeatable sampled texts).
- Measurement aids (environment, default off): `MX_SPEC_RUN_FILE=PATH` (run length read again when the file
  changes), `MX_PREFILL_HASH=1` (one log line per prompt with a hash of the bits of the last logit row).

Values of C and P for the card are not chosen yet: they trade the time to first token against the decode rate
of the running streams, and depend on the chunk time of the real kernels (node table, section 4).

## 3. Engine and KV pool interface

```
struct PrefillChunk { int slot; const int32_t* ids; int n; int64_t pos0; bool last; const SamplingParams* sp; uint64_t sample_salt; };
struct DecodeRow    { int slot; int32_t token; int64_t pos; const SamplingParams* sp; uint64_t sample_salt; int max_new; };
class Engine {
    virtual int32_t prefill_chunk(const PrefillChunk&) = 0;     // writes KV of positions pos0..pos0+n-1; returns the first token when last
    virtual void decode_round(const std::vector<DecodeRow>&, std::vector<std::vector<int32_t>>& out) = 0;  // 1..max_new tokens per row
    virtual void release(int slot) = 0;                          // the stream of the slot has ended
    // optional (prefix cache): checkpoint(slot), rewind(slot, tokens), first_token(slot, sp) (A6: the first token of
    // a new request on the kept checkpoint, drawn as a cold prefill draws it; -1 = not kept)
};
class KvPool {
    virtual int64_t tokens_total() const = 0;
    virtual int64_t tokens_free() const = 0;                     // not held and not promised
    virtual bool reserve(int slot, int64_t tokens) = 0;          // false and no change when it does not fit
    virtual void release(int slot) = 0;
};
```

- Positions: the prompt has positions 0..L-1; the first generated token has position L and is the input of the
  first decode row of the stream (`pos = L + generated - 1`).
- Sampling: the engine samples each row with the `SamplingParams` of the request (temperature 0: greedy). The
  random value of a token depends only on (seed, `sample_salt`), and `sample_salt` is the index of the generated
  token. So a sampled stream gives the same tokens with any other streams in the round. The host rule is in
  `src/core/sampling.hpp` (SplitMix64; the same numbers on Linux and macOS, unlike `std::uniform_real_distribution`).
- The real pool (`src/cache/kv_pool.hpp`, another work item) has the same admission rule in pages
  ("pages_needed <= free pages - promised pages"); an adapter maps `reserve(slot, tokens)` to its
  reservation and `release(slot)` to its release.
- `mx_server` builds `FakeEngine` and `CountingKvPool` now. To attach the card: build the CUDA engine object
  and the page pool in `tools/mx_server.cpp` in place of the two fake objects; nothing else changes.
- The fake engine throws on a broken call rule (slot not in use, gap in positions, slots not distinct and
  ascending in a round, input token that is not the last output). Its output depends only on the prompt and the
  token index; the tests compare each stream with this expected output.

## 4. Counters (`GET /api/status`)

- `scheduler`: steps, rounds, rows, decode_tokens, prefill_chunks, prefill_tokens, submitted, admitted, refused,
  finished_length, finished_stop, cancelled, errors, admit_waits (steps in which the queue head waited for KV),
  queue_peak, active_peak, the gauges queued, prefilling, decoding, kv_free_tokens, kv_total_tokens, and
  `rounds_by_rows` (decode rounds by row count).
- `phase_ms`: time of the scheduler thread by phase: intake, cancel, admit, prefill (engine calls), decode
  (engine calls), emit (token callbacks: output parsing, JSON, outbox push, and the finish of streams), other
  (the rest of each step: bookkeeping and gauges), idle (waiting for work). The wall time of each step is split
  among the first seven (`other` = step time minus the six timed phases), so the sum of all eight is the wall
  time of the loop except one mutex lock per step between steps; time outside the timed phases is counted in
  `other` and `idle`, not lost.
- `http`: requests, chat, chat_stream, bad_request, refused, not_found, client_gone, completed. `config`: N, C,
  P, max_queue, max_new_per_row.

## 5. HTTP API

- `POST /v1/chat/completions`. Fields: `model`, `messages`, `stream`, `stream_options.include_usage`, `max_tokens`
  (or `max_completion_tokens`; default `--default-max-tokens`, 1024), `temperature`, `top_p`, `top_k`, `min_p`,
  `seed`, `stop` (string or list), `ignore_eos`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`,
  `n` (1 only), `tools`, `reasoning_effort` (also from `chat_template_kwargs`). Other fields are ignored.
  Tool-call `arguments` strings in the history are parsed to objects (the template needs objects).
- Stream: first chunk `delta {role, content ""}`; then chunks with `reasoning_content`, `content` or
  `tool_calls`; a chunk with `finish_reason` (`length`, `stop`, `tool_calls`); with include_usage a chunk with
  `choices: []` and `usage`; then `data: [DONE]`. Each frame is `data: <json>\n\n`. `completion_tokens` counts all
  generated tokens, also the marker tokens and the eos token.
- Stream false: one `chat.completion` object with `message.content`, `message.reasoning_content`,
  `message.tool_calls`, `usage`.
- `GET /v1/models` (one model, `max_model_len`), `GET /health`, `GET /api/status`.
- The SSE writer never blocks the round loop: the scheduler thread only appends bytes to the outbox of the
  request (4 MiB limit); the connection thread sends them. A client that reads too slowly fills its outbox and
  its stream is cancelled; a client that closes the connection is seen within 50 ms and cancelled.
- One request per connection (`Connection: close`); request bodies need `Content-Length`.

Output channels (`response_template` of `tokenizer_config.json` [F]): `<|content_thinking|>` text goes to
`reasoning_content`; `<|content_text|>`, `<|content_tool_error|>`, `<|content_invoke_tool_text|>` text goes to
`content`; `<|content_invoke_tool_json|>` text is parsed as `{"name":..,"args":{..}}` at `<|end_message|>` and
sent as one tool call (not valid JSON: sent as content); `<|content_model_end_sampling|>` (id 200006) is eos.
Stop strings are checked in the text of each channel; held-back text never contains a part of a stop string.

## 6. Tokenizer and template against the reference

- Token ids: 42 strings (English, code, numbers, contractions, white space runs, CJK, Korean, Cyrillic, Arabic,
  Devanagari, emoji with joiners, combining marks, special tokens in the text, control bytes, and 8 windows of
  the benchmark corpora), reference = HF `tokenizers` 0.22.2 on the official file: 42 of 42 equal, and decode
  gives the text back [M, macOS and Linux GCC 13].
- Template: 23 cases (system, user, assistant with reasoning, tools and tool calls, tool names from `name` and
  from `tool_call_id`, content as a list of parts, all effort forms, non-ASCII and float values in tool
  arguments, 7 error cases), reference = `transformers` 4.57.6 `render_jinja_template` on the official
  `chat_template.jinja`: 16 of 16 texts equal, 7 of 7 errors raised, and the token ids of the 16 prompts equal [M].
- The data files were made by a script outside this repository (`make_cases.py` with tokenizers, jinja2 and
  transformers in a venv); the files are ASCII (JSON escapes).
- The prompt is the rendered text encoded with special-token parsing on, as the reference does. So special-token
  text inside a user message becomes the special token, as in vLLM and transformers.

## 7. Tests

| ctest name | What |
|---|---|
| `tok_bpe` | Split rule, mini tokenizer, reference ids (skip without `MX_TOKENIZER_JSON`). |
| `tok_template` | Reference template texts, errors, effort number text, reference ids (skip without the tokenizer). |
| `tok_output` | Channels, eos, ignore_eos, stop strings across tokens, UTF-8 hold-back, tool calls. |
| `srv_protocol` | JSON, the request of `bench_http.py`, all other fields, refusals, chunk and response JSON, HTTP head. |
| `srv_sse` | Outbox rules; the service in-process on an ephemeral loopback port: SSE framing, usage, finish reasons, stream false, stop, cancel on disconnect, GET routes, 400/404/405. |
| `sched_rules` | Admission and FIFO without overtaking, slots, refusals, interleave (P = 1 and 2), join and leave of 40 streams at N = 16 with per-stream output checks, cancel (queued and active), stop, multi-token rows, engine error, timers and idle, threaded loop and stop. |
| `server_e2e` | `mx_server --fake-engine` on an ephemeral port; `baselines/bench_http.py` at 1, 4, 8, 16 streams (chat workload, 64 tokens, ignore_eos): 0 errors, usage = 64 x streams, reasoning and content chunks, a round with 16 rows; cancel on disconnect. |

Measured on 2026-12-09 [M]: macOS (Apple clang, libc++): 7 of 7 pass, no compiler warning; the same under
ThreadSanitizer and under AddressSanitizer with UndefinedBehaviorSanitizer: 7 of 7, no report. Linux (Debian 13,
GCC 13, libstdc++, x86-64 under emulation, no pytest): no compiler warning, the 6 C++ tests pass, and
`bench_http.py` against the Linux `mx_server` (chat and code workloads, 1, 4, 8, 16 streams, 128 tokens) had 0
errors; the server ended with code 0 on SIGTERM. Not yet run on the Ubuntu 24.04 VM of the card.

## 8. Not done

- Vision input: image parts are refused with HTTP 400 (the template rule exists; no vision tower in the engine).
- Anthropic `/v1/messages` protocol.
- Tool calls are parsed only as whole calls at `<|end_message|>` (no streamed argument deltas); `tool_choice` and
  forced tools are ignored. `<|content_invoke_tool_text|>` is sent as content.
- Request log, web UI, CLI test modes of the 4060 engine: not ported.
- Keep-alive connections, chunked request bodies, TLS, API keys.
- Logprobs, `n` > 1, response_format / grammar.
- The choice of C and P for the card, and admission with a page pool that shares prefix pages (needs the real
  pool and its adapter).
- Sampling on the device: the real engine decides where it samples; `src/core/sampling.hpp` is the host rule.
