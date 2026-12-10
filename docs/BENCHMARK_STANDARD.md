# Maxout Standardized Evaluation Contract (Speed + Quality + Quantization)

Every engine under `engines/<hardware>/<model>/` must ship an `engine.json` manifest and pass three standardized gates before any optimization merges to `main`.

## 1. Speed (Protocol H: the HTTP measure)
All speed numbers come from one HTTP measure, Protocol H. No report, README or scorecard gives a CLI speed number as a speed record.

- **Setup**: the server runs on a test port (never the production port) with the production-equivalent start configuration, prefix cache on. The client runs on the server host and connects by loopback, not through an ssh tunnel. Requests are streamed `POST /v1/chat/completions`.
- **Values of each cell**:
  - end to end tok/s (client): all tokens that the client got / client wall time, prefill included;
  - server decode-phase tok/s: from the server timings of the decode phase;
  - time to first token (client).
- **Decode cells**: 1 stream and 4 streams; short context; cold and hit; 128 and 256 output tokens for each stream. Also 1 stream with speculation off (plain decode).
- **Prefill cells**: 1 stream, cold prompt of about 2K, 8K, 32K and 64K tokens. Prefill tok/s = new prompt tokens / server prefill time; also give the client time to first token. Plus one hit cell (the same long prompt again).
- **Capacity cell**: 4 streams x 72K tokens cold, 1,024 output tokens for each stream.
- **Session cells**: the agent-session suites of the engine (CUDA `inkling2-mini`: pi `sub` and pi `sub-long`). Give the wall time and the server split of that time.
- **Record of each cell**: streams, context tokens, cold or hit, output tokens for each stream, end to end tok/s (client), server decode-phase tok/s, time to first token, the SHA-256 of the binary and the start configuration.
- **Scorecard**: `speed.http_measure` in `latest.json`. `cells` holds the records. `prefill_summary`, `plain_summary`, `spec_summary` and `multi_summary` are the strings of the leaderboard cells (`eval/render_scorecards.py`).
- **Protocol D (Interleaved `A B B A A B` + Roofline %)**: Every speed optimization is validated with strict interleaved `A B B A A B` against the previous baseline (non-overlapping ranges), on the Protocol H measure, and reported as `%` of the device's measured ceiling in `eval/hardware.json`.

Measures that are not speed records:
- **Protocols A and B (CLI, `eval/bench_speed.py --mode cli` / `--mode spec`)**: not speed records. `--test-dspark` (L2) and the NLL runs (L1) stay as correctness tools of the quality gate. Token-identity checks are correctness checks, not speed numbers.
- **Protocol C (`eval/bench_speed.py --mode http`) through an ssh tunnel**: not the standard. The tunnel adds about 0.5 s to each request.
- **Old numbers**: a CLI speed number that a scorecard or README still holds is history. Mark it "CLI measure (before 2026-12-10), not comparable with the HTTP measure".
- **Other engines**: only CUDA `inkling2-mini` is measured with Protocol H. The scorecard numbers of the other engines keep the old measure until they are measured again.

## 2. Quality Gate (`eval/check_quality.py`, Rule A)
- **L0**: Zero-warning Release + ASan/UBSan builds; `ctest` passes 100% under both `HLO=ON` and `REF=1`.
- **L1**: Teacher-forced NLL/PPL parity (`HLO` vs `REF=1`) on `eval/datasets/realistic_mixed_corpus.txt`.
- **L2**: Speculative lossless proof (exact greedy match + Monte Carlo rejection-sampling TVD `<= 0.002` + state rollback on sparse/SWA boundaries).
- **L3**: Server E2E (OpenAI + Anthropic SSE, tool calls, 4/4 warm CoW prefix-cache exact match vs cold, 0 memory leaks).

## 3. Quantization Audit (`eval/eval_quant.py` + `quant/`)
- Static artifact audit: exact size, SHA-256, per-tensor SQNR (dB) and cosine similarity, zero trailing-payload / zero Jinja2 supply-chain check.
- Dynamic quality vs. lossless reference: Logit KLD, `delta_ppl`, Top-1 / Top-5 agreement, and long-context Needle-in-a-Haystack retrieval on `eval/datasets/long_context_source.txt`.

## 4. Engine Manifest Keys Used by the Harness (`engines/<hardware>/<model>/engine.json`)
- `build_dir`, `cli_bin`, `server_bin`: relative to the repository root. `engine.local.json` (not tracked) overrides them for one host; absolute paths are accepted.
- `ref_env`: the environment of the `REF=1` run (reference kernels).
- `production_port`: the port of a live instance. An engine that has this key has **no default HTTP target**: pass `--server-url` or `--port` of a test server. The harness refuses a target on that port, a target whose `/api/status` reports that port, and a target whose `/api/status` cannot be read, unless `--allow-production` is given.
- `cli_family` + `cli_modes`: how the harness runs the CLI. `"cli_family": "ink4060"` uses `eval/ink4060_cli.py`: L2 = `--test-dspark`, L1 = `--kld-corpus`; the old CLI speed runs (not speed records, section 1) are Protocol A = `--ctx-only` (prefill of `L` tokens from position 0, then 128 plain decode steps at depth `L`) and Protocol B = `--test-dspark`. `--from-log FILE` (speed) and `--ctest-log`, `--nll-log`, `--spec-log` (quality) read saved output when the build host has no Python; `--print-cmd` prints the command lines.
- `http`: Protocol C runs each level cold (a new prefix for each stream) and then warm (the same requests again) and adds one long-prompt cold / warm TTFT cell.
- `unsupported`: contract levels that the engine cannot do, each with the engine feature that is missing. The harness prints `[NOT SUPPORTED] <level>` and writes the list to the scorecard (`unsupported`). Such a part is never recorded as passed: a level that passed but has an unsupported part is `pass (partial)`, and the gate is then `PASS (partial)` (`gate_pass` stays `null`, `gate_pass_partial` is `true`). The gate needs each of L0..L3 to run and pass; a level that did not run gives `INCOMPLETE`. Each record holds only what its run measured. L1 uses the launch counters of the CLI to prove that one run used the fast paths and the other the reference kernels. Parts of Protocol A that a run did not do are in `speed.not_run`.
- Run the quality gate of such an engine on the code defaults (no performance switch in the environment): `ref_env` is compared with the default paths. Speed numbers of another start configuration are stated with that configuration.
- Each recorded protocol and the quality gate write `provenance.<protocol>` / `provenance.quality`: time, SHA-256 and commit of the measured binary (`--binary-sha256`, `--binary-commit`), and the form of the measurement.

## 5. Scorecards (`scorecards/<hardware>/<model>/`)
- `latest.json`: authoritative latest snapshot (`schema_version: 1`).
- `history.jsonl`: append-only milestone log tracking speed, quality, quantization, and Roofline utilization over time.
- `scorecards/README.md`: auto-rendered by `python3 eval/render_scorecards.py`.
