#!/usr/bin/env python3
"""Tests of the evaluation harness (eval/*.py) against a fake server and saved CLI text. No GPU, standard library only.

  python3 eval/tests/test_eval_harness.py
"""
import contextlib
import http.server
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bench_speed  # noqa: E402
import check_quality  # noqa: E402
import eval_common  # noqa: E402
import eval_quant  # noqa: E402
import ink4060_cli  # noqa: E402
import render_scorecards  # noqa: E402

CUDA = "nvidia-rtx4060ti-win-cuda/inkling2-mini"
QWEN = "apple-m4pro-macos-metal/qwen4-35b-a3b"

CTX_LOG = """[LOAD] Tokenizer loaded (embedded): vocab=200000, eos=2 (10.0 ms)
[INIT] ModelRunner ready: scratch=300.00 MiB, KV_pool=350000 tok (2500.0 MiB), res_slots=4, graph=ON, L2_pin=ON (10.00 MiB), dspark=OFF

=== CONTEXT SCALING ONLY (KV=k4v4-g3, DSpark=OFF, L1 window=0, VRAM_blks=10, HostMapped_blks=0, Cap=350000 tok, src=synthetic, gen=256) ===
    [CTX-HASH] ctx=512 dspark=0 tokens=131 hash=0123456789abcdef
  [   512 tok] Prefill:  1500.5 tok/s (0.34s) | Decode: 50.25 tok/s (19.90 ms/tok) | VRAM: 15000 / 16380 MiB | Blks: 1 (Host: 0)
  [ 65536 tok] Prefill:  1400.0 tok/s (46.81s) | Decode: 45.00 tok/s (22.22 ms/tok) | VRAM: 15000 / 16380 MiB | Blks: 9 (Host: 0)
  [400000 tok] skipped (exceeds pool capacity 350000)
"""
CTX_LOG_SPEC = """  [   512 tok] Prefill:  1500.5 tok/s (0.34s) | DSpark Decode:  70.00 tok/s (14.29 ms/tok, acc=50.0%, 4.00 tok/rnd) | VRAM: 1 / 2 MiB | Blks: 1 (Host: 0)
"""
SPEC_LOG = """[INIT] ModelRunner ready: scratch=300.00 MiB, KV_pool=297264 tok (2400.0 MiB), res_slots=4, graph=ON, L2_pin=ON (10.00 MiB), dspark=ON
=== PHASE 5 DSPARK BLOCK-8 EXACT PARITY & SPEED GATE (REAL 26.4B MODEL) ===
  [SWA-1024 Wrap Rewind pos=1020..1052] Exact=YES (100%) (first_diff=-1) | Accept=40.0% (3.00 tok/rnd)
  [code | Fixed-8] Plain: 50.00 tok/s | DSpark:  60.00 tok/s (1.20x) | Accept: 40.0% (3.50 tok/rnd) | ExactParity: 100% EXACT
  [code | Adapt-K] Plain: 50.00 tok/s | DSpark:  75.00 tok/s (1.50x) | Accept: 50.0% (4.00 tok/rnd) | ExactParity: 100% EXACT
  [math | Adapt-K] Plain: 50.00 tok/s | DSpark:  70.00 tok/s (1.40x) | Accept: 45.0% (3.80 tok/rnd) | ExactParity: 100% EXACT
  [math | Fixed-8] Plain: 50.00 tok/s | DSpark:  65.00 tok/s (1.30x) | Accept: 42.0% (3.60 tok/rnd) | ExactParity: 100% EXACT

=== ADAPTIVE 2-WAY / 3-WAY / 4-WAY JOINT SPECULATIVE BATCHING (N x 4 <= 16 ROWS) ===
  [2-Way code (2-Way, 8 rows) | eff=none] Fused 2-Way:  90.00 tok/s (45.00/stream, 500 tok, 70 rnds, 70.00 ms/rnd, 7.14 tok/rnd) | E2E Total:  85.00 tok/s
  [4-Way code x4   (4-Way, 16 rows) | eff=none] Fused 4-Way: 200.00 tok/s (50.00/stream, 1000 tok, 80 rnds, 60.00 ms/rnd, 12.50 tok/rnd) | E2E Total: 190.00 tok/s
"""
SPEC_LOG_DIFF = SPEC_LOG.replace("(1.40x) | Accept: 45.0% (3.80 tok/rnd) | ExactParity: 100% EXACT",
                                 "(1.40x) | Accept: 45.0% (3.80 tok/rnd) | ExactParity: DIFF")
NLL_LINE = "\n[KLD-EVAL] Source=corpus.txt | Prefix=0 | Tokens=1024 | KV=k4v4-g3 | avg_NLL=0.73740 | PPL=2.0905\n"
NLL_LOG = NLL_LINE + "    [LAUNCH-COUNT] attn_global_fast=8 decfix_moe_tab=0 d10_moe=48 spec_split=0 ntile_mask=3 ntile_selfcheck=1 (a graph capture counts once)\n"
NLL_REF_LOG = NLL_LINE + "    [LAUNCH-COUNT] attn_global_fast=0 decfix_moe_tab=0 d10_moe=0 spec_split=0 ntile_mask=3 ntile_selfcheck=1 (a graph capture counts once)\n"
CTEST_OK = "100% tests passed, 0 tests failed out of 21\n\nTotal Test time (real) =  10.00 sec\n"
CTEST_BAD = """90% tests passed, 2 tests failed out of 21

Total Test time (real) =  10.00 sec

The following tests FAILED:
\t  3 - core_cache (Failed)
\t 12 - e2e_mini (Failed)
Errors while running CTest
"""


class Fake(http.server.BaseHTTPRequestHandler):
    """A small OpenAI / Anthropic server. The second request with the same messages is a cache hit."""

    state = None

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        st = self.state
        if self.path == "/health":
            return self._json(st.get("health_code", 200), {"status": st["health"]})
        if self.path == "/api/status":
            if st["status_code"] != 200:
                return self._json(st["status_code"], {"error": "forbidden"})
            return self._json(200, {"status": "ok", "port": st["port"], "max_active_requests": st["max_active"]})
        self._json(404, {})

    def _sse(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for ev in events:
            self.wfile.write(ev.encode())
        self.wfile.flush()

    def do_POST(self):
        st = self.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        st["auth"].append(self.headers.get("Authorization"))
        if self.path == "/v1/messages":
            evs = ["event: message_start\ndata: {\"type\":\"message_start\"}\n\n"]
            if st["anthropic_ok"]:
                evs += ["data: {\"type\":\"content_block_delta\"}\n\n", "data: {\"type\":\"message_stop\"}\n\n"]
            return self._sse(evs)
        if body.get("tools"):
            msg = {"tool_calls": [{"function": {"name": st["tool_name"], "arguments": "{}"}}]}
            return self._json(200, {"choices": [{"finish_reason": "tool_calls", "message": msg}]})
        key = json.dumps(body["messages"], sort_keys=True)
        hit = key in st["seen"]
        st["seen"].add(key)
        text = st["text"] if not (hit and st["warm_differs"]) else "other"
        usage = {"prompt_tokens": 20, "completion_tokens": st["out"], "prompt_tokens_details": {"cached_tokens": 16 if hit else 0}}
        evs = ["data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n", "data: \n\n", ": comment\n\n"]
        for piece in (text[:2], text[2:]):
            evs.append("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n")
        evs.append("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}) + "\n\n")
        if st["usage"]:
            evs.append("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n")
        evs.append("data: [DONE]\n\n")
        self._sse(evs)


class Base(unittest.TestCase):
    def setUp(self):
        self.state = {"health": "ok", "status_code": 200, "port": 18081, "max_active": 4, "auth": [], "seen": set(),
                      "text": "hello world", "out": 5, "usage": True, "anthropic_ok": True, "tool_name": "get_weather",
                      "warm_differs": False}
        handler = type("H", (Fake,), {"state": self.state})
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        # Scorecards of the tests go to a temporary directory, never to scorecards/.
        p = mock.patch.object(eval_common, "SCORECARDS_DIR", self.dir / "scorecards")
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def card(self, engine=CUDA):
        return json.loads((self.dir / "scorecards" / engine / "latest.json").read_text())

    def run_main(self, mod, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = mod.main(argv)
        return rc, out.getvalue(), err.getvalue()


class CommonTest(Base):
    def test_engine_path(self):
        self.assertEqual(eval_common.engine_path("build/x"), eval_common.REPO_ROOT / "build/x")
        self.assertEqual(eval_common.engine_path(str(self.dir)), self.dir)

    def test_git_info(self):
        if (eval_common.REPO_ROOT / ".git").exists():  # a tar extract of the repository has no git data
            self.assertNotEqual(eval_common.git_info()["git_sha"], "unknown")
        calls = []
        real = eval_common.subprocess.run
        with mock.patch.object(eval_common.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), real(cmd, **kw))[1]):
            eval_common.git_info()
        if (eval_common.REPO_ROOT / ".git").exists():  # harness output under scorecards/ does not make the tree dirty
            self.assertEqual(calls[1][-1], ":(exclude)scorecards")
        with mock.patch.object(eval_common, "REPO_ROOT", self.dir):  # not a git work tree
            with mock.patch.dict(os.environ, {"MAXOUT_GIT_SHA": "abc1234", "GIT_CEILING_DIRECTORIES": str(self.dir.parent)}):
                self.assertEqual(eval_common.git_info(), {"git_sha": "abc1234", "git_dirty": False})
            with mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": str(self.dir.parent)}):
                os.environ.pop("MAXOUT_GIT_SHA", None)
                self.assertEqual(eval_common.git_info()["git_sha"], "unknown")
        with mock.patch.object(eval_common.subprocess, "run", side_effect=OSError("no git")):
            self.assertEqual(eval_common.git_info()["git_sha"], os.environ.get("MAXOUT_GIT_SHA", "") or "unknown")

    def test_capability_and_mark(self):
        eng = {"unsupported": {"quality.l0.sanitizers": "an option"}}
        self.assertEqual(eval_common.capability(eng, "quality.l0.sanitizers"), (False, "an option"))
        self.assertEqual(eval_common.capability(eng, "quality.l1"), (True, ""))
        self.assertEqual(eval_common.capability({}, "x"), (True, ""))
        card = {}
        self.assertEqual(eval_common.mark_unsupported(card, eng), eng["unsupported"])
        self.assertEqual(card["unsupported"], {"quality.l0.sanitizers": "not supported by this engine: an option"})
        self.assertEqual(eval_common.mark_unsupported(card, {}), {})
        self.assertNotIn("unsupported", card)

    def test_resolve_without_production_port(self):
        eng = {"default_port": 18090}
        self.assertEqual(eval_common.resolve_server_url(eng), "http://127.0.0.1:18090")
        self.assertEqual(eval_common.resolve_server_url({}), "http://127.0.0.1:18090")
        self.assertEqual(eval_common.resolve_server_url(eng, "http://h:18080/"), "http://h:18080")
        self.assertEqual(eval_common.resolve_server_url(eng, port=5), "http://127.0.0.1:5")

    def test_resolve_with_production_port(self):
        eng = {"engine_id": "e", "default_port": 18088, "production_port": 18080}
        with self.assertRaisesRegex(eval_common.TargetError, "no server target"):
            eval_common.resolve_server_url(eng)
        with self.assertRaisesRegex(eval_common.TargetError, "is the production port 18080"):
            eval_common.resolve_server_url(eng, "http://127.0.0.1:18080")
        with self.assertRaisesRegex(eval_common.TargetError, "is the production port 18080"):
            eval_common.resolve_server_url(eng, port=18080)
        self.assertEqual(eval_common.resolve_server_url(eng, port=18080, allow_production=True), "http://127.0.0.1:18080")
        # a tunnel to the production instance: the URL has another port, the server reports its own
        self.state["port"] = 18080
        with self.assertRaisesRegex(eval_common.TargetError, "reports that it listens on the production port"):
            eval_common.resolve_server_url(eng, self.url)
        self.assertEqual(eval_common.resolve_server_url(eng, self.url, allow_production=True), self.url)
        self.state["port"] = 18081
        self.assertEqual(eval_common.resolve_server_url(eng, self.url), self.url)
        self.state["status_code"] = 403  # status not readable: the harness cannot tell, so it refuses
        with self.assertRaisesRegex(eval_common.TargetError, "gives no port .*cannot tell"):
            eval_common.resolve_server_url(eng, self.url)
        self.assertEqual(eval_common.resolve_server_url(eng, self.url, allow_production=True), self.url)
        with self.assertRaisesRegex(eval_common.TargetError, "gives no port"):
            eval_common.resolve_server_url(eng, self.url, fetch=lambda u: ["not", "an", "object"])
        with self.assertRaisesRegex(eval_common.TargetError, "gives no port"):
            eval_common.resolve_server_url(eng, self.url, fetch=lambda u: {"port": "x"})
        with self.assertRaisesRegex(eval_common.TargetError, "bad server URL"):
            eval_common.resolve_server_url(eng, "http://127.0.0.1:abc")

    def test_manifest_of_the_cuda_engine(self):
        eng = eval_common.load_engine(CUDA)
        self.assertEqual(eng["ref_env"], {"INK4060_REFERENCE_KERNELS": "1"})
        self.assertEqual(eng["production_port"], 18080)
        self.assertNotEqual(eng["default_port"], eng["production_port"])
        for key in ("cli_bin", "server_bin"):
            self.assertNotIn("Release", eng[key])
            self.assertTrue(eng[key].startswith(eng["build_dir"] + "/"))
        with self.assertRaises(eval_common.TargetError):
            eval_common.resolve_server_url(eng)
        # the Apple engines keep their own default target
        self.assertEqual(eval_common.resolve_server_url(eval_common.load_engine(QWEN)), "http://127.0.0.1:18090")


class CliParseTest(unittest.TestCase):
    def test_build_args(self):
        eng = {"cli_modes": {"m": "--model {model} --ctx-only {ctxs}"}}
        self.assertEqual(ink4060_cli.build_args(eng, "m", model="a b.ik4060", ctxs="1,2"),
                         ["--model", "a b.ik4060", "--ctx-only", "1,2"])
        with self.assertRaises(KeyError):
            ink4060_cli.build_args({}, "m")

    def test_ctx_only(self):
        r = ink4060_cli.parse_ctx_only(CTX_LOG)
        self.assertEqual(r["pp_tps"], {"512": 1500.5, "65536": 1400.0})
        self.assertEqual(r["tg_tps"], {"1way_d512": 50.25, "1way_d65536": 45.0})
        self.assertEqual(r["skipped"], {"400000": "exceeds pool capacity 350000"})
        self.assertFalse(r["speculative"])
        self.assertEqual(r["pool_tokens"], 350000)
        r = ink4060_cli.parse_ctx_only(CTX_LOG_SPEC)
        self.assertTrue(r["speculative"])
        self.assertIsNone(r["pool_tokens"])

    def test_test_dspark(self):
        r = ink4060_cli.parse_test_dspark(SPEC_LOG)
        self.assertEqual(sorted(r["cases"]), sorted(ink4060_cli.SPEC_CASES))
        self.assertTrue(r["cases_complete"])
        cut = ink4060_cli.parse_test_dspark("\n".join(l for l in SPEC_LOG.splitlines() if "[math |" not in l))
        self.assertEqual((cut["cases_complete"], cut["parity_exact"]), (False, False))  # a cut log is not an exact result
        rpt = ink4060_cli.parse_test_dspark(SPEC_LOG + "    [MULTI-REPEAT] run=1 stream=0 output=DIFF first_diff=3 drafts DIFF (acc 1 vs 2)\n")
        self.assertFalse(rpt["parity_exact"])
        same = ink4060_cli.parse_test_dspark(SPEC_LOG + "    [MULTI-REPEAT] run=1 stream=0 output=SAME first_diff=-1 drafts same (acc 1 vs 1)\n")
        self.assertTrue(same["parity_exact"])
        c = r["cases"]["code_adaptk"]
        self.assertEqual((c["plain_tps"], c["spec_tps"], c["speedup"], c["accept_pct"], c["tokens_per_round"], c["exact"]),
                         (50.0, 75.0, 1.5, 50.0, 4.0, True))
        self.assertEqual(c["tpot_ms"], 13.33)
        self.assertEqual([(m["label"], m["ways"], m["rows"], m["fused_tps"], m["e2e_total_tps"]) for m in r["multi"]],
                         [("2-Way code", 2, 8, 90.0, 85.0), ("4-Way code x4", 4, 16, 200.0, 190.0)])
        self.assertEqual(r["multi"][1]["ms_per_round"], 60.0)
        self.assertTrue(r["parity_exact"])
        self.assertTrue(r["wrap_rewind_exact"])
        self.assertEqual(r["pool_tokens"], 297264)
        self.assertEqual(ink4060_cli.spec_summary(r), "`60.0-75.0`")
        d = ink4060_cli.parse_test_dspark(SPEC_LOG_DIFF.replace("Exact=YES", "Exact=NO"))
        self.assertFalse(d["parity_exact"])
        self.assertFalse(d["wrap_rewind_exact"])
        e = ink4060_cli.parse_test_dspark("nothing")
        self.assertEqual((e["cases"], e["multi"], e["parity_exact"], e["wrap_rewind_exact"]), ({}, [], None, None))
        self.assertEqual(ink4060_cli.spec_summary(e), "")
        self.assertEqual(ink4060_cli.spec_summary({"cases": {"a": {"spec_tps": 61.0}}, "parity_exact": True}), "`61.0`")
        self.assertEqual(ink4060_cli.spec_summary({"cases": {"a": {"spec_tps": 61.0}}}), "`61.0` (not exact)")
        self.assertEqual(ink4060_cli.spec_summary(d), "`60.0-75.0` (not exact)")
        zero = ink4060_cli.parse_test_dspark(SPEC_LOG.replace("DSpark:  75.00 tok/s", "DSpark:  0.00 tok/s"))
        self.assertIsNone(zero["cases"]["code_adaptk"]["tpot_ms"])

    def test_fast_launches(self):
        self.assertEqual(ink4060_cli.parse_fast_launches(NLL_LOG), 56)
        self.assertEqual(ink4060_cli.parse_fast_launches(NLL_REF_LOG), 0)
        self.assertEqual(ink4060_cli.parse_fast_launches("[LAUNCH-COUNT] a=1\n[LAUNCH-COUNT] a=3 ntile_mask=3"), 3)
        self.assertIsNone(ink4060_cli.parse_fast_launches(NLL_LINE))

    def test_nll(self):
        self.assertEqual(ink4060_cli.parse_nll(NLL_LOG),
                         {"source": "corpus.txt", "prefix": 0, "tokens": 1024, "kv": "k4v4-g3", "nll": 0.7374, "ppl": 2.0905})
        self.assertIsNone(ink4060_cli.parse_nll("Model load failed"))


class SpeedTest(Base):
    def test_stream_chat(self):
        with mock.patch.dict(os.environ, {"MAXOUT_API_KEY": "k"}):
            r = bench_speed.stream_chat(self.url, "m", [{"role": "user", "content": "x"}], 8)
        self.assertEqual(self.state["auth"], ["Bearer k"])
        self.assertEqual((r["text"], r["finish_reason"], r["completion_tokens"], r["prompt_tokens"], r["cached_tokens"]),
                         ("hello world", "length", 5, 20, 0))
        os.environ.pop("MAXOUT_API_KEY", None)
        self.state["usage"] = False
        r = bench_speed.stream_chat(self.url, "m", [{"role": "user", "content": "y"}], 8)
        self.assertEqual(self.state["auth"][-1], None)
        self.assertEqual((r["completion_tokens"], r["prompt_tokens"]), (2, 0))  # no usage: the chunk count

    def test_http_protocol_legacy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            res = bench_speed.run_http_protocol(self.url, "m", [1, 2])
        self.assertEqual(sorted(res), ["c1", "c2"])
        self.assertEqual(sorted(res["c1"]), ["per_stream_tps", "total_tps", "tpot_p50_ms", "ttft_p50_ms", "ways"])

    def test_http_protocol_split(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = bench_speed.run_http_protocol(self.url, "m", [1, 6], {"prefix_chars": 200})
        self.assertEqual(res["max_active_requests"], 4)
        c6 = res["c6"]
        self.assertEqual((c6["cached_tokens_cold"], c6["cached_tokens_warm"], c6["queued_streams"]), (0, 96, 2))
        self.assertEqual((c6["completion_tokens_min"], c6["completion_tokens_max"], c6["prompt_tokens"]), (5, 5, 120))
        self.assertEqual(res["c1"]["queued_streams"], 0)
        self.assertEqual(c6["ttft_cold_p50_ms"], c6["ttft_p50_ms"])
        pc = res["prefix_cache"]
        self.assertEqual((pc["cold_cached_tokens"], pc["warm_cached_tokens"], pc["prompt_tokens"]), (0, 16, 20))
        self.assertIn("[HTTP prefix cache]", out.getvalue())
        self.assertIn("queued streams=2", out.getvalue())
        # status not readable: no limit known; no long prompt asked for
        self.state["status_code"] = 403
        with contextlib.redirect_stdout(io.StringIO()):
            res = bench_speed.run_http_protocol(self.url, "m", [1], {})
        self.assertIsNone(res["max_active_requests"])
        self.assertIsNone(res["c1"]["queued_streams"])
        self.assertNotIn("prefix_cache", res)

    def test_cli_output(self):
        log = self.write("a.log", "text")
        self.assertEqual(bench_speed.cli_output({}, [], log), "text")
        eng = {"cli_bin": sys.executable}
        out = bench_speed.cli_output(eng, ["-c", "import os; print(os.environ.get('X_REF'))"], env={"X_REF": "1"})
        self.assertIn("1", out)
        self.assertIn("ok", bench_speed.cli_output(eng, ["-c", "print('ok')"]))
        with self.assertRaisesRegex(RuntimeError, "CLI exit code 3"):
            bench_speed.cli_output(eng, ["-c", "raise SystemExit(3)"])

    def test_http_target_guard(self):
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA])
        self.assertEqual(rc, 2)
        self.assertIn("no server target", err)
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA, "--port", "18080"])
        self.assertEqual(rc, 2)
        self.assertIn("production port 18080", err)
        self.state["port"] = 18080
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA, "--server-url", self.url])
        self.assertEqual(rc, 2)
        self.assertIn("reports that it listens on the production port", err)
        self.assertEqual(self.state["auth"], [])  # no request was sent

    def test_http_record(self):
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--server-url", self.url, "--ways", "1,4", "--record",
                                                "--binary-sha256", "AB", "--binary-commit", "c0ffee", "--run-note", "note"])
        self.assertEqual(rc, 0)
        card = self.card()
        self.assertEqual(card["speed"]["http"]["c4"]["cached_tokens_warm"], 64)
        self.assertIn("prefix_cache", card["speed"]["http"])
        prov = card["provenance"]["protocol_c"]
        self.assertEqual((prov["binary_sha256"], prov["binary_commit"]), ("AB", "c0ffee"))
        self.assertTrue(prov["basis"].endswith("; note"))
        self.assertIn("speed.protocol_c.fixed_output_length", card["unsupported"])
        self.assertIn("[NOT SUPPORTED] speed.protocol_c.fixed_output_length", out)
        self.assertNotIn("[NOT SUPPORTED] quality", out)
        self.assertEqual(render_scorecards.http_cell(card["speed"]["http"]),
                         f"`{render_scorecards.fmt(card['speed']['http']['c1']['total_tps'])}` C=1 / "
                         f"`{render_scorecards.fmt(card['speed']['http']['c4']['total_tps'])}` C=4 HTTP")

    def test_http_other_engine_keeps_its_form(self):
        rc, out, _ = self.run_main(bench_speed, ["--engine", QWEN, "--server-url", self.url, "--ways", "1", "--record"])
        self.assertEqual(rc, 0)
        card = self.card(QWEN)
        self.assertEqual(sorted(card["speed"]["http"]), ["c1"])
        self.assertNotIn("provenance", card)
        self.assertNotIn("unsupported", card)
        self.assertNotIn("NOT SUPPORTED", out)

    def test_cli_from_log(self):
        log = self.write("ctx.log", CTX_LOG)
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--from-log", log, "--record",
                                                "--measured-utc", "2026-12-09T02:30:16Z"])
        self.assertEqual(rc, 0)
        card = self.card()
        self.assertEqual(card["provenance"]["protocol_a"]["measured_utc"], "2026-12-09T02:30:16Z")
        self.assertEqual(card["speed"]["pp_tps"], {"512": 1500.5, "65536": 1400.0})
        self.assertEqual(card["speed"]["tg_tps"]["1way_d512"], 50.25)
        hw = card["hardware"]
        self.assertEqual(card["speed"]["roofline_bw_pct"], round(hw["active_weight_gb"] * 50.25 / hw["peak_bw_gbs"] * 100.0, 1))
        self.assertEqual(card["artifact"]["kv_pool_tokens_cli"], 350000)
        self.assertIsNone(card["provenance"]["protocol_a"]["binary_sha256"])
        self.assertIn("[CLI ctx=400000] skipped", out)
        self.assertEqual(card["speed"]["not_run"], ["protocol_a.pp2048", "protocol_a.pp4096", "protocol_a.pp8192",
                                                    "protocol_a.pp16384", "protocol_a.pp32768", "protocol_a.max_context"])
        self.assertIn("[NOT RUN] speed.protocol_a.max_context (give the length with --ctxs)", out)
        self.assertIn("[NOT RUN] speed.protocol_a.pp2048\n", out)
        full = "".join(f"  [{c:6d} tok] Prefill:  1000.0 tok/s (1.00s) | Decode: 50.00 tok/s (20.00 ms/tok) | VRAM: 1 / 2 MiB | Blks: 1 (Host: 0)\n"
                       for c in ink4060_cli.PROTOCOL_A_CTXS + [290000])
        pool = "[INIT] ModelRunner ready: scratch=1.00 MiB, KV_pool=%d tok (1.0 MiB), res_slots=4\n"
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--from-log", self.write("f.log", pool % 300000 + full), "--record"])
        self.assertEqual((rc, self.card()["speed"]["not_run"]), (0, []))
        self.assertNotIn("[NOT RUN]", out)
        # a longer length that is far below the pool is not the max-context run; nor is a run with no pool line
        for text in (pool % 380000 + full, full):
            rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--from-log", self.write("g.log", text), "--record"])
            self.assertEqual(self.card()["speed"]["not_run"], ["protocol_a.max_context"])
        self.assertIn("[NOT SUPPORTED] speed.protocol_a.tg_d0", out)

    def test_cli_no_roofline_and_errors(self):
        log = self.write("ctx.log", CTX_LOG.replace("[   512 tok]", "[  1024 tok]").replace("KV_pool=350000 tok", "KV_pool=? tok"))
        rc, _, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--from-log", log, "--record"])
        self.assertEqual(rc, 0)
        self.assertIsNone(self.card()["speed"]["roofline_bw_pct"])
        self.assertNotIn("kv_pool_tokens_cli", self.card()["artifact"])
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--from-log", self.write("e.log", "x")])
        self.assertEqual(rc, 1)
        self.assertIn("no '[<L> tok] Prefill", err)
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--from-log", self.write("s.log", CTX_LOG_SPEC)])
        self.assertEqual(rc, 1)
        self.assertIn("Protocol A is plain decode", err)

    def test_print_cmd(self):
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--print-cmd", "--model", "M", "--ctxs", "512"])
        self.assertEqual(rc, 0)
        self.assertIn("ink4060_cli.exe --model M", out)
        self.assertIn("--ctx-only 512 --ctx-gen 256", out)
        self.assertNotIn("--dspark", out)
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "cli", "--print-cmd"])
        self.assertIn("--ctx-only 512,2048,4096,8192,16384,32768,65536", out)
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "spec", "--print-cmd"])
        self.assertEqual(rc, 0)
        self.assertIn("--test-dspark", out)

    def test_spec(self):
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "spec", "--from-log", self.write("s.log", SPEC_LOG), "--record"])
        self.assertEqual(rc, 0)
        spec = self.card()["speed"]["spec"]
        self.assertEqual((spec["summary"], spec["parity_exact"], len(spec["multi"])), ("`60.0-75.0`", True, 2))
        self.assertIn("[NOT SUPPORTED] speed.protocol_b.named_workloads", out)
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "spec", "--from-log", self.write("d.log", SPEC_LOG_DIFF), "--record"])
        self.assertEqual(rc, 1)
        self.assertIn("SPEC PARITY: FAIL", err)
        self.assertFalse(self.card()["speed"]["spec"]["parity_exact"])
        self.assertEqual(self.card()["speed"]["spec"]["summary"], "`60.0-75.0` (not exact)")
        rc, _, err = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "spec", "--from-log", self.write("e.log", "x")])
        self.assertEqual(rc, 1)
        self.assertIn("no '[<case> | Adapt-K]", err)
        rc, out, _ = self.run_main(bench_speed, ["--engine", QWEN, "--mode", "spec"])
        self.assertEqual(rc, 2)
        self.assertIn("no parser hook", out)

    def test_ab_is_stored(self):
        a = f"{sys.executable} -c \"print('10.0 tok/s')\""
        b = f"{sys.executable} -c \"print('12.0 tok/s')\""
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "ab", "--ab-a", a, "--ab-b", b, "--record"])
        self.assertEqual(rc, 0)
        ab = self.card()["speed"]["ab"]
        self.assertEqual((ab["non_overlap"], ab["delta_pct"], ab["a_vals"], ab["b_vals"]), (True, 20.0, [10.0] * 3, [12.0] * 3))
        self.assertEqual(self.card()["speed"]["ab_vs_prev_pct"], 20.0)
        self.assertNotIn("overlap:", out)
        rc, out, _ = self.run_main(bench_speed, ["--engine", CUDA, "--mode", "ab", "--ab-a", a, "--ab-b", a])
        self.assertEqual(rc, 0)
        self.assertIn("the ranges of A and B overlap", out)


class QualityTest(Base):
    def test_parse_ctest_log(self):
        self.assertEqual(check_quality.parse_ctest_log(CTEST_OK), {"total": 21, "failed": 0, "failed_tests": [], "pass": True})
        self.assertEqual(check_quality.parse_ctest_log(CTEST_BAD),
                         {"total": 21, "failed": 2, "failed_tests": ["core_cache", "e2e_mini"], "pass": False})
        self.assertIsNone(check_quality.parse_ctest_log("ctest: command not found"))
        self.assertFalse(check_quality.parse_ctest_log("100% tests passed, 0 tests failed out of 0")["pass"])

    def test_missing_log_is_a_failed_level(self):
        argv = self.logs()
        argv[argv.index("--ctest-log") + 1] = str(self.dir / "none.log")
        rc, _, err = self.run_main(check_quality, argv + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("L0 CTest (default): no CTest summary", err)

    def test_run_helper(self):
        self.assertIn("could not start", check_quality._run([str(self.dir / "no-such-binary")]))
        self.assertIn("7", check_quality._run([sys.executable, "-c", "import os; print(os.environ['Q_REF'])"], {"Q_REF": "7"}))
        bad = [sys.executable, "-c", "print('avg_NLL=1'); raise SystemExit(4)"]
        self.assertIn("avg_NLL=1", check_quality._run(bad))  # CTest returns non-zero when a test fails: output kept
        self.assertEqual(check_quality._run(bad, need_zero=True), f"exit code 4 of {sys.executable}")

    def logs(self, ctest=CTEST_OK, ctest_ref=CTEST_OK, nll=NLL_LOG, nll_ref=NLL_REF_LOG, spec=SPEC_LOG):
        return ["--engine", CUDA, "--ctest-log", self.write("c.log", ctest), "--ctest-ref-log", self.write("cr.log", ctest_ref),
                "--nll-log", self.write("n.log", nll), "--nll-ref-log", self.write("nr.log", nll_ref),
                "--spec-log", self.write("s.log", spec)]

    def test_gate_pass(self):
        rc, out, _ = self.run_main(check_quality, self.logs() + ["--server-url", self.url, "--record", "--binary-sha256", "AB",
                                                               "--binary-commit", "c0ffee", "--measured-utc", "T", "--run-note", "note"])
        self.assertEqual(rc, 0, out)
        q = self.card()["quality"]
        # each of L0, L2, L3 has a part that this engine cannot do: a pass of them is a partial pass, the gate is not True
        self.assertEqual(q["levels"], {"L0": "pass (partial)", "L1": "pass", "L2": "pass (partial)", "L3": "pass (partial)"})
        self.assertEqual((q["gate_pass"], q["gate_pass_partial"]), (None, True))
        self.assertEqual((q["ctest_pass"], q["spec_parity_exact"], q["server_e2e_pass"]), (True, True, True))
        prov = self.card()["provenance"]["quality"]
        self.assertEqual((prov["measured_utc"], prov["binary_sha256"], prov["binary_commit"]), ("T", "AB", "c0ffee"))
        self.assertEqual(prov["basis"], "L0 saved CTest output; L1 teacher-forced NLL of 1024 corpus tokens (--nll-tokens 0; 0 = all), "
                         "saved CLI output; L2 saved CLI output of --test-dspark; L3 live server; note")
        self.assertEqual((q["corpus_tokens"], q["nll"], q["ppl"], q["delta_nll_vs_ref"]), (1024, 0.7374, 2.0905, 0.0))
        self.assertIsNone(q["sanitizers_pass"])
        self.assertEqual(q["server_e2e"]["warm_exact_count"], "4/4")
        self.assertEqual(q["server_e2e"]["warm_exact_detail"][3]["first_diff_char"], -1)
        self.assertIn("quality.l2.monte_carlo_tvd", self.card()["unsupported"])
        self.assertIn("[NOT SUPPORTED] quality.l0.sanitizers", out)
        self.assertNotIn("[NOT SUPPORTED] speed", out)
        self.assertIn("QUALITY GATE: PASS (partial: 6 parts not supported by this engine", out)
        self.assertEqual(render_scorecards.quality_cell(self.card()), "**PASS (partial)** (`dNLL +0.0000`); 6 parts not supported")

    def test_gate_full_pass_needs_all_parts(self):
        eng = dict(eval_common.load_engine(CUDA), unsupported={})
        with mock.patch.object(check_quality, "load_engine", return_value=eng):
            rc, out, _ = self.run_main(check_quality, self.logs() + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 0, out)
        q = self.card()["quality"]
        self.assertEqual(q["levels"], {"L0": "pass", "L1": "pass", "L2": "pass", "L3": "pass"})
        self.assertEqual((q["gate_pass"], q["gate_pass_partial"]), (True, False))
        self.assertIn("QUALITY GATE: PASS\n", out)
        self.assertIn("[PASS] L0 CTest (reference)", out)
        self.assertNotIn("unsupported", self.card())
        self.assertEqual(render_scorecards.quality_cell(self.card()), "**PASS** (`dNLL +0.0000`)")

    def test_partial_run_keeps_no_field_of_an_earlier_record(self):
        rc, _, _ = self.run_main(check_quality, self.logs() + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 0)
        self.assertTrue(self.card()["quality"]["server_e2e_pass"])
        rc, out, _ = self.run_main(check_quality, ["--engine", CUDA, "--skip-ctest", "--record"])
        self.assertEqual(rc, 3)
        q = self.card()["quality"]
        for key in ("ctest_pass", "nll", "ppl", "delta_nll_vs_ref", "spec_parity_exact", "server_e2e_pass", "gate_pass"):
            self.assertIsNone(q[key], key)
        self.assertEqual(q["corpus_tokens"], 0)
        for key in ("ctest", "server_e2e", "wrap_rewind_exact"):
            self.assertNotIn(key, q)
        self.assertFalse(q["gate_pass_partial"])
        self.assertEqual(self.card()["provenance"]["quality"]["basis"], "L0 not run; L1 not run; L2 not run; L3 not run")
        self.assertEqual(render_scorecards.quality_cell(self.card()),
                         "INCOMPLETE (L0 not run, L1 not run, L2 not run, L3 not run); 6 parts not supported")
        # a level that fails with no result line leaves no value of the earlier record
        self.run_main(check_quality, self.logs() + ["--server-url", self.url, "--record"])
        rc, _, _ = self.run_main(check_quality, self.logs(nll="load failed", spec="x") + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 1)
        q = self.card()["quality"]
        self.assertEqual((q["nll"], q["delta_nll_vs_ref"], q["spec_parity_exact"], q["levels"]["L1"], q["levels"]["L2"]),
                         (None, None, None, "fail", "fail"))

    def test_gate_fail_l0(self):
        rc, out, _ = self.run_main(check_quality, self.logs(ctest=CTEST_BAD) + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 1)
        self.assertIn("QUALITY GATE: FAIL (L0)", out)
        self.assertIn("failed: core_cache, e2e_mini", out)
        q = self.card()["quality"]
        self.assertEqual((q["gate_pass"], q["ctest_pass"], q["ctest"]["default"]["failed"]), (False, False, 2))
        self.assertTrue(render_scorecards.quality_cell(self.card()).startswith("**FAIL** (L0 fail)"))

    def test_gate_l0_without_summary(self):
        rc, _, err = self.run_main(check_quality, self.logs(ctest="no summary") + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("L0 CTest (default): no CTest summary", err)

    def with_reference_ctest(self):
        """The manifest of an engine whose unit tests can run with the reference kernels."""
        eng = dict(eval_common.load_engine(CUDA))
        eng["unsupported"] = {k: v for k, v in eng["unsupported"].items() if k != "quality.l0.ctest_reference"}
        return mock.patch.object(check_quality, "load_engine", return_value=eng)

    def test_gate_l0_reference_run(self):
        # this engine: the reference run is a declared unsupported level, its log is not read
        rc, out, _ = self.run_main(check_quality, self.logs(ctest_ref=CTEST_BAD) + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.card()["quality"]["levels"]["L0"], "pass (partial)")
        self.assertNotIn("CTest (reference)", out)
        self.assertIn("[NOT SUPPORTED] quality.l0.ctest_reference", out)
        self.assertEqual(sorted(self.card()["quality"]["ctest"]), ["default"])
        with self.with_reference_ctest():
            rc, out, _ = self.run_main(check_quality, self.logs(ctest_ref=CTEST_BAD) + ["--server-url", self.url])
            self.assertEqual(rc, 1)
            self.assertIn("[FAIL] L0 CTest (reference): 19 of 21 passed", out)
            rc, out, _ = self.run_main(check_quality, ["--engine", CUDA, "--print-cmd"])
            self.assertIn("--output-on-failure | again with {'INK4060_REFERENCE_KERNELS': '1'}", out)
        rc, out, _ = self.run_main(check_quality, ["--engine", CUDA, "--print-cmd"])
        self.assertIn("--output-on-failure \n", out)

    def test_gate_incomplete(self):
        rc, out, _ = self.run_main(check_quality, ["--engine", CUDA, "--skip-ctest", "--record"])
        self.assertEqual(rc, 3)
        self.assertIn("QUALITY GATE: INCOMPLETE (not run: L0, L1, L2, L3)", out)
        self.assertIn("[NOT RUN] L3", out)
        self.assertIsNone(self.card()["quality"]["gate_pass"])
        self.assertTrue(render_scorecards.quality_cell(self.card()).startswith("INCOMPLETE (L0 not run, L1 not run"))
        self.assertFalse(self.card()["quality"]["gate_pass_partial"])

    def test_gate_l1(self):
        worse = NLL_REF_LOG.replace("avg_NLL=0.73740", "avg_NLL=0.70000")
        rc, out, _ = self.run_main(check_quality, self.logs(nll_ref=worse) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("[FAIL] L1 NLL parity", out)
        rc, _, err = self.run_main(check_quality, self.logs(nll="load failed") + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("(default run)", err)
        rc, _, err = self.run_main(check_quality, self.logs(nll_ref="load failed") + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("(reference run)", err)
        # the same default log given two times is not a default run and a reference run
        rc, _, err = self.run_main(check_quality, self.logs(nll_ref=NLL_LOG) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("launch counters do not show a default run and a reference run (fast-path launches: default 56, reference 56", err)
        rc, _, err = self.run_main(check_quality, self.logs(nll=NLL_REF_LOG) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        rc, _, err = self.run_main(check_quality, self.logs(nll=NLL_LINE, nll_ref=NLL_LINE) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("default None, reference None", err)
        other = NLL_REF_LOG.replace("Tokens=1024", "Tokens=512")
        rc, _, err = self.run_main(check_quality, self.logs(nll_ref=other) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("the two runs differ in form", err)

    def test_gate_l2(self):
        rc, out, _ = self.run_main(check_quality, self.logs(spec=SPEC_LOG_DIFF) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("[FAIL] L2 speculative parity: exact greedy match in 3 of 4 cases", out)
        rc, out, _ = self.run_main(check_quality, self.logs(spec=SPEC_LOG.replace("Exact=YES", "Exact=NO")) + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        no_wrap = "\n".join(l for l in SPEC_LOG.splitlines() if "Wrap Rewind" not in l)
        rc, out, _ = self.run_main(check_quality, self.logs(spec=no_wrap) + ["--server-url", self.url])
        self.assertEqual(rc, 1)  # the wrap test is a part of L2: a log without it does not pass
        self.assertIn("[FAIL] L2 speculative parity: exact greedy match in 4 of 4 cases; wrap rewind exact: None", out)
        one = "\n".join(l for l in SPEC_LOG.splitlines() if "Fixed-8" not in l and "[math |" not in l)
        rc, out, _ = self.run_main(check_quality, self.logs(spec=one) + ["--server-url", self.url])
        self.assertEqual(rc, 1)  # one exact case line is not the L2 result
        self.assertIn("exact greedy match in 1 of 1 cases (expected cases: code_adaptk, code_fixed8, math_adaptk, math_fixed8)", out)
        rc, _, err = self.run_main(check_quality, self.logs(spec="x") + ["--server-url", self.url])
        self.assertEqual(rc, 1)
        self.assertIn("no result line in the --test-dspark output", err)

    def test_gate_l3_failures(self):
        self.state.update({"health": "loading", "anthropic_ok": False, "tool_name": "other", "warm_differs": True})
        rc, out, _ = self.run_main(check_quality, self.logs() + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 1)
        e2e = self.card()["quality"]["server_e2e"]
        self.assertEqual((e2e["health"], e2e["openai_sse"], e2e["anthropic_sse"], e2e["tool_call"], e2e["warm_exact"]),
                         (False, True, False, False, False))
        self.assertEqual(e2e["warm_exact_count"], "0/4")
        self.assertEqual(e2e["warm_exact_detail"][0], {"cold_cached_tokens": 0, "warm_cached_tokens": 16, "output_chars": 11,
                                                       "first_diff_char": 0})
        self.assertIn("QUALITY GATE: FAIL (L3)", out)

    def test_gate_l3_error_and_guard(self):
        self.state["health_code"] = 500  # a check that raises is a failed check; the other checks still run
        rc, out, err = self.run_main(check_quality, self.logs() + ["--server-url", self.url, "--record"])
        self.assertEqual(rc, 1)
        self.assertIn("L3 health: HTTP Error 500", err)
        self.assertIn("[FAIL] L3 health", out)
        self.assertIn("[PASS] L3 tool_call", out)
        self.assertFalse(self.card()["quality"]["server_e2e"]["health"])
        rc, _, err = self.run_main(check_quality, self.logs() + ["--port", "18080"])
        self.assertEqual(rc, 2)
        self.assertIn("production port 18080", err)
        self.srv.shutdown()
        self.srv.server_close()
        rc, _, err = self.run_main(check_quality, self.logs() + ["--server-url", self.url])
        self.assertEqual(rc, 2)  # no status answer: the harness cannot tell what the target is
        self.assertIn("gives no port", err)

    def test_gate_runs_binaries(self):
        # No log: the gate runs ctest and the CLI of the manifest. Here both are a script that prints saved text.
        # The fake prints the reference form (20 tests; fast-path counters 0) only when ref_env is set, so the gate
        # passes only if the harness sets INK4060_REFERENCE_KERNELS=1 in the reference runs and not in the default runs.
        ref_ctest = CTEST_OK.replace("out of 21", "out of 20")
        fake = self.write("fake.py", "import os, sys\n"
                          "a = ' '.join(sys.argv)\n"
                          "ref = os.environ.get('INK4060_REFERENCE_KERNELS') == '1'\n"
                          f"if '--test-dir' in a: print({ref_ctest!r} if ref else {CTEST_OK!r})\n"
                          f"elif '--test-dspark' in a: print('x' if ref else {SPEC_LOG!r})\n"
                          f"else: print({NLL_REF_LOG!r} if ref else {NLL_LOG!r})\n")
        eng = dict(eval_common.load_engine(CUDA), cli_bin=sys.executable)
        eng["cli_modes"] = {k: f"{fake} {v}" for k, v in eng["cli_modes"].items()}
        eng["unsupported"] = {k: v for k, v in eng["unsupported"].items() if k != "quality.l0.ctest_reference"}
        real_run = check_quality.subprocess.run

        def run(cmd, **kw):
            return real_run([sys.executable, fake] + cmd[1:] if cmd[0] == "ctest" else cmd, **kw)

        with mock.patch.object(check_quality, "load_engine", return_value=eng), mock.patch.object(check_quality.subprocess, "run", run):
            rc, out, _ = self.run_main(check_quality, ["--engine", CUDA, "--model", "M", "--port", str(self.srv.server_address[1]),
                                                       "--nll-tokens", "1024", "--record"])
        self.assertEqual(rc, 0, out)
        self.assertIn("[PASS] L0 CTest (default): 21 of 21 passed", out)
        self.assertIn("[PASS] L0 CTest (reference): 20 of 20 passed", out)
        self.assertIn("[PASS] L1 NLL parity", out)
        self.assertEqual(self.card()["provenance"]["quality"]["basis"], "L0 ctest run; L1 teacher-forced NLL of 1024 corpus tokens "
                         "(--nll-tokens 1024; 0 = all), CLI run; L2 CLI run of --test-dspark; L3 live server")

    def test_print_cmd(self):
        rc, out, _ = self.run_main(check_quality, ["--engine", CUDA, "--print-cmd", "--nll-tokens", "2048"])
        self.assertEqual(rc, 0)
        self.assertIn("L0: ctest --test-dir", out)
        self.assertIn("--kld-tokens 2048", out)
        self.assertIn("realistic_mixed_corpus.txt", out)
        self.assertIn("INK4060_REFERENCE_KERNELS", out)
        self.assertIn("L2:", out)


class QuantAndRenderTest(Base):
    def test_find_inspect_bin(self):
        self.assertIsNone(eval_quant.find_inspect_bin(self.dir))
        (self.dir / "Release").mkdir()
        (self.dir / "Release" / "ink4060_test_inspect.exe").write_text("x")
        self.assertEqual(eval_quant.find_inspect_bin(self.dir), self.dir / "Release" / "ink4060_test_inspect.exe")
        (self.dir / "ink4060_test_inspect").write_text("x")
        self.assertEqual(eval_quant.find_inspect_bin(self.dir), self.dir / "ink4060_test_inspect")

    def quant(self, script):
        model = self.write("m.ik4060", "weights")
        build = self.dir / "b"
        build.mkdir()
        eng = dict(eval_common.load_engine(CUDA), build_dir=str(build))
        if script is not None:
            tool = build / "ink4060_test_inspect"
            tool.write_text(f"#!{sys.executable}\n{script}\n")
            tool.chmod(0o755)
        with mock.patch.object(eval_quant, "load_engine", return_value=eng):
            return self.run_main(eval_quant, ["--engine", CUDA, "--model", model, "--quant-profile", "p", "--record"])

    def test_quant_audit_skip_is_reported(self):
        rc, out, _ = self.quant(None)
        self.assertEqual(rc, 0)
        self.assertIn("[SKIP] ik4060 container audit", out)
        art = self.card()["artifact"]
        self.assertEqual((art["container_audit"], art["size_bytes"], len(art["sha256"]), art["quant_profile"]), ("not run", 7, 64, "p"))

    def test_quant_audit_pass_and_fail(self):
        rc, out, _ = self.quant("print('ok')")
        self.assertEqual(rc, 0)
        self.assertIn("[PASS] ik4060", out)
        self.assertEqual(self.card()["artifact"]["container_audit"], "pass")

    def test_quant_audit_fail(self):
        rc, _, err = self.quant("raise SystemExit(1)")
        self.assertEqual(rc, 1)
        self.assertIn("container audit failed", err)

    def test_quant_missing_model(self):
        rc, _, err = self.run_main(eval_quant, ["--engine", CUDA, "--model", str(self.dir / "none.ik4060")])
        self.assertEqual(rc, 2)

    def test_render_cells(self):
        self.assertEqual(render_scorecards.http_cell({"summary": "s", "c1": {"total_tps": 1.0}}), "s")
        self.assertEqual(render_scorecards.http_cell({"total_tps": 150.0}), "150.0 tok/s")
        self.assertEqual(render_scorecards.http_cell({}), "--")
        self.assertEqual(render_scorecards.http_cell({"c1": {"ways": 1}, "max_active_requests": 4, "prefix_cache": {}}), "--")
        self.assertEqual(render_scorecards.quality_cell({"quality": {"gate_pass": True}}), "**PASS**")
        self.assertEqual(render_scorecards.quality_cell({"quality": {"gate_pass": None}}), "PENDING")
        self.assertEqual(render_scorecards.quality_cell({"quality": {"gate_pass": True, "delta_nll_vs_ref": 0.0065}}),
                         "**PASS** (`dNLL +0.0065`)")

    def test_render_main(self):
        d = self.dir / "scorecards" / "h" / "m"
        d.mkdir(parents=True)
        card = eval_common.load_scorecard(CUDA)
        card["speed"]["http"] = {"c1": {"total_tps": 70.0}, "c4": {"total_tps": 170.0}}
        (d / "latest.json").write_text(json.dumps(card))
        with mock.patch.object(render_scorecards, "SCORECARDS_DIR", self.dir / "scorecards"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(render_scorecards.main(), 0)
        text = (self.dir / "scorecards" / "README.md").read_text()
        self.assertIn("`70.00` C=1 / `170.0` C=4 HTTP", text)
        self.assertIn("| Plain 1-Way decode |", text)
        self.assertIn("\n\nSpeed cells: all engines show the CLI measure of before 2026-12-10", text)

    HM = {"prefill_summary": "P", "plain_summary": "D", "spec_summary": "S", "multi_summary": "M", "cells": []}

    def test_render_speed_cells(self):
        # A card with the full block, a card with a partly filled block, a card without it (the old CLI fields).
        self.assertEqual(render_scorecards.speed_cells({"http_measure": self.HM, "pp_tps": {"2048": 1.0}}), ("P", "D", "S", "M"))
        self.assertEqual(render_scorecards.speed_cells({"http_measure": {"plain_summary": "D", "spec_summary": ""}}),
                         ("--", "D", "--", "--"))
        old = {"pp_tps": {"2048": 3012.2, "65536": 2389.7, "300000": 796.6}, "tg_tps": {"1way_d512": 59.93, "1way_d65536": 51.39},
               "spec": {"eff_tps": 80.0}, "http": {"total_tps": 150.0}}
        want = ("`3012.2 -> 2389.7` (`796.6` @ 300K)", "`59.93 -> 51.39`", "80.00 tok/s", "150.0 tok/s")
        self.assertEqual(render_scorecards.speed_cells(old), want)
        self.assertEqual(render_scorecards.speed_cells(dict(old, http_measure=None)), want)
        self.assertEqual(render_scorecards.speed_cells({"spec": {"summary": "s"}}), ("`-- -> --`", "`-- -> --`", "s", "--"))

    def test_render_measure_note(self):
        a, b = {"engine_id": "h/a", "speed": {"http_measure": {}}}, {"engine_id": "h/b", "speed": {}}
        self.assertEqual(render_scorecards.measure_note([b]),
                         "Speed cells: all engines show the CLI measure of before 2026-12-10, not comparable with the HTTP measure.")
        self.assertEqual(render_scorecards.measure_note([a]),
                         "Speed cells: `h/a` use the HTTP measure (Protocol H, `docs/BENCHMARK_STANDARD.md` section 1).")
        self.assertEqual(render_scorecards.measure_note([a, b]),
                         "Speed cells: `h/a` use the HTTP measure (Protocol H, `docs/BENCHMARK_STANDARD.md` section 1). "
                         "The other engines show the CLI measure of before 2026-12-10, not comparable with the HTTP measure.")

    def test_render_main_http_measure(self):
        card = eval_common.load_scorecard(CUDA)
        for name, extra in (("a", {"http_measure": self.HM}), ("b", {})):
            d = self.dir / "scorecards" / "h" / name
            d.mkdir(parents=True)
            c = dict(card, engine_id=f"h/{name}", speed=dict(card["speed"], **extra))
            (d / "latest.json").write_text(json.dumps(c))
        with mock.patch.object(render_scorecards, "SCORECARDS_DIR", self.dir / "scorecards"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(render_scorecards.main(), 0)
        text = (self.dir / "scorecards" / "README.md").read_text()
        self.assertIn(" | P | D | S | M | ", text)
        self.assertIn("Speed cells: `h/a` use the HTTP measure", text)
        self.assertIn("The other engines show the CLI measure", text)


if __name__ == "__main__":
    unittest.main()
