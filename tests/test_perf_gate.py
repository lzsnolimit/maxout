#!/usr/bin/env python3
"""Tests of scripts/perf_gate.py and scripts/fused_watch.py against a fake server (no GPU, standard library only).

  python3 tests/test_perf_gate.py
"""
import http.server, io, json, pathlib, os, shutil, subprocess, sys, tempfile, threading, unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import fused_watch  # noqa: E402
import perf_gate  # noqa: E402


class Fake:
    """Server state. Each chat request adds the 'step' values to the scheduler counters."""

    def __init__(self):
        self.sched = {"fused4_rounds": 0, "fused4_iter_ms_sum": 0.0, "multi_decode_tokens_fused": 0,
                      "multi_decode_tokens_single": 0, "rr_reason_blocks": 0, "rr_reason_width": 0,
                      "rr_reason_ineligible": 0, "rr_reason_prefill": 0, "single_decode_steps": 0,
                      "single_decode_steps_multi": 0, "victim_pauses": 0, "jobs_no_fused": 0, "iterations": 0}
        self.step = {"fused4_rounds": 10, "fused4_iter_ms_sum": 1000.0, "multi_decode_tokens_fused": 100, "iterations": 10}
        self.failed = 0
        self.host_blocks = 0
        self.fast_launches = 5
        self.tc_launches = None   # INK4060_ATTN_TC_DECODE launches; None = an exe without this counter
        self.staged_launches = 5
        self.fail_chat = False
        self.metrics_ok = True
        self.chunk = 1024
        self.drop = ()   # scheduler keys that this server does not report
        self.no_text = False
        self.status_extra = {}   # more /api/status fields (GPU clocks and memory)


def make_handler(fk):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/status":
                sc = {k: v for k, v in fk.sched.items() if k not in fk.drop}
                self._send(200, json.dumps(dict({"status": "ok", "sched": sc, "failed_requests": fk.failed,
                                                 "max_context_tokens": 300000, "prefill_chunk": fk.chunk,
                                                 "kv_quant": "k4v4-g3"}, **fk.status_extra)).encode())
            elif self.path == "/metrics" and fk.metrics_ok:
                tc = "" if fk.tc_launches is None else "ink4060_attn_tc_decode_launches_total %d\n" % fk.tc_launches
                self._send(200, ("# c\nink4060_kv_host_blocks_total %d\nink4060_attn_global_fast_launches_total %d\n"
                                 "ink4060_prefill_staged_attn_launches_total %d\n%sink4060_bad x\n"
                                 % (fk.host_blocks, fk.fast_launches, fk.staged_launches, tc)).encode(), "text/plain")
            else:
                self._send(404, b"{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0")); self.rfile.read(n)
            if fk.fail_chat:
                fk.failed += 1
                return self._send(500, b"{}")
            for k, v in fk.step.items():
                fk.sched[k] += v
            ev = [] if fk.no_text else [{"choices": [{"delta": {"reasoning_content": "a"}}]}, {"choices": [{"delta": {"content": "b"}}]},
                  {"choices": [{"delta": {"content": "c"}}]}]
            ev += [{"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 3,
                                            "prompt_tokens_details": {"cached_tokens": 16}}}]
            body = "".join("data: %s\n\n" % json.dumps(e) for e in ev) + ": note\n\ndata: [DONE]\n\n"
            self._send(200, body.encode(), "text/event-stream")
    return H


class GateTest(unittest.TestCase):
    def setUp(self):
        self.fk = Fake()
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.fk))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        self.tmp = tempfile.mkdtemp()
        self.saved = dict(perf_gate.SCENARIOS)
        perf_gate.SCENARIOS.update({k: (v[0], 40 * v[0], v[2], 8) for k, v in self.saved.items()})

    def tearDown(self):
        perf_gate.SCENARIOS.update(self.saved)
        self.srv.shutdown(); self.srv.server_close()

    def gate(self, base, *extra):
        bp = os.path.join(self.tmp, "base.json"); pathlib.Path(bp).write_text(json.dumps(base))
        out = io.StringIO()
        with redirect_stdout(out):
            rc = perf_gate.main(["--url", self.url, "--baseline", bp, "--out", os.path.join(self.tmp, "o.json"), *extra])
        return rc, out.getvalue()

    BASE = {"require_counters": True, "expect_status": {"prefill_chunk": 1024},
            "defaults": {"max_failed_requests": 0, "max_rr_reason_blocks": 0, "max_victim_pauses": 0,
                         "max_kv_host_blocks": 0, "min_max_context_tokens": 292000, "max_jobs_no_fused": 0,
                         "min_cached_tokens": 1, "max_cached_tokens": 64, "max_single_decode_steps_multi": 0,
                         "max_single_decode_steps": 0, "min_decode_tps": 0.0,
                         "max_prefill_s": 60.0},
            "scenarios": {"short4": {"min_fused_coverage": 0.95, "max_fused4_round_ms": 110, "min_fused4_rounds": 1}},
            "counters_gt0": ["ink4060_prefill_staged_attn_launches_total"],
            "counters_any_gt0": [["ink4060_attn_global_fast_launches_total", "ink4060_attn_tc_decode_launches_total"]]}
    ATTN = "ink4060_attn_global_fast_launches_total \\+ ink4060_attn_tc_decode_launches_total"

    def test_pass(self):
        rc, txt = self.gate(self.BASE)
        self.assertEqual(rc, 0, txt)
        self.assertIn("PERF GATE: PASS", txt)
        self.assertNotIn("FAIL", txt)
        res = json.loads(pathlib.Path(self.tmp, "o.json").read_text())
        self.assertEqual([r["name"] for r in res["results"]], perf_gate.DEFAULT_ORDER)
        # what fits the production pool; the long scenario is last because of its cache state
        self.assertEqual(perf_gate.DEFAULT_ORDER, ["short4", "short1", "rewrite24", "long72"])
        self.assertEqual(perf_gate.ORDER, ["short4", "short1", "rewrite24", "long72", "long74_full", "long74_hit"])

    def test_pass_all_scenarios_on_request(self):
        rc, txt = self.gate(self.BASE, "--scenarios", ",".join(perf_gate.ORDER))
        self.assertEqual(rc, 0, txt)
        res = json.loads(pathlib.Path(self.tmp, "o.json").read_text())
        self.assertEqual([r["name"] for r in res["results"]], perf_gate.ORDER)
        self.assertTrue(res["pass"])
        self.assertRegex(txt, "PASS counters +%s 5 \\+ missing \\(sum > 0; served by "
                              "ink4060_attn_global_fast_launches_total\\)" % self.ATTN)

    def test_attention_path_group(self):
        # INK4060_ATTN_TC_DECODE on: the tensor-core counter moves, the FP32 fast counter stays 0.
        self.fk.fast_launches, self.fk.tc_launches = 0, 192
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 0, txt)
        self.assertRegex(txt, "PASS counters +%s 0 \\+ 192 \\(sum > 0; served by ink4060_attn_tc_decode_launches_total\\)" % self.ATTN)
        self.fk.fast_launches = 3                                  # both paths ran (for example rows > 8 on FP32)
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 0, txt)
        self.assertIn("3 + 192 (sum > 0; served by ink4060_attn_global_fast_launches_total, "
                      "ink4060_attn_tc_decode_launches_total)", txt)
        self.fk.fast_launches, self.fk.tc_launches = 0, 0          # no path ran: reference kernels
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL counters +%s 0 \\+ 0 \\(sum > 0; served by none\\)" % self.ATTN)

    def test_repository_baseline(self):
        # The limits of the repository baseline against the perf gate of INK4060_ATTN_TC_DECODE (2026-12-08, tunnel
        # client, one run each): B = switch 7 passes all checks; A = switch off fails only the two long72 limits
        # that were recorded for the switch on.
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "perf_gate_baseline.json")) as f:
            base = json.load(f)
        common = {"ok": True, "failed_requests_delta": 0, "cached_tokens_total": 0, "max_context_tokens": 302160,
                  "kv_host_blocks_total": 0.0, "rr_reason_blocks": 0, "victim_pauses": 0, "jobs_no_fused": 0,
                  "status": {"prefill_chunk": 1024, "kv_quant": "k4v4-g3"}}

        def runs(gate, fast, tc, fuse16=97.0, fuse32=0.0):
            m = {n: 48.0 for n in base["counters_gt0"]}
            m.update({"ink4060_attn_global_fast_launches_total": fast, "ink4060_attn_tc_decode_launches_total": tc,
                      "ink4060_d10_fuse_launches_total": fuse16, "ink4060_speck_fuse_launches_total": fuse32})
            out = []
            for name, (dec, pf, rnd) in gate.items():
                r = dict(common, name=name, decode_tps=dec, prefill_s=pf, metrics=m)
                if rnd is not None:
                    r.update(fused4_round_ms=rnd, fused4_rounds=300, fused_coverage=0.99, single_decode_steps_multi=3,
                             single_decode_steps=5)
                out.append(r)
            return out
        b = {"short4": (215.20, 3.15, 55.95), "short1": (49.07, 1.37, None), "long72": (203.27, 128.46, 63.10)}
        a = {"short4": (198.34, 3.22, 57.01), "short1": (48.09, 1.36, None), "long72": (137.92, 128.70, 93.82)}
        lines, failed = perf_gate.check(runs(b, 0.0, 192.0), base)
        self.assertFalse(failed, "\n".join(lines))
        # Proof that the fused round ran its fast small-kernel path: d10_fuse (rounds of 16 rows or fewer) or
        # speck_fuse (17..32 rows). decfix_local_attn stays a fast-path counter, but it is not such a proof
        # (single-stream verify raises it too).
        lines, failed = perf_gate.check(runs(b, 0.0, 192.0, 0.0, 432.0), base)
        self.assertFalse(failed, "\n".join(lines))
        self.assertTrue(any("ink4060_attn_tc_ntile_fallback_launches_total" in l and "missing (eq 0)" in l and l.startswith("PASS")
                            for l in lines), "\n".join(lines))
        # a fallback counter that moved fails the gate; 0 passes
        for val, want in ((0.0, []), (5.0, ["ink4060_attn_tc_ntile_fallback_launches_total"])):
            rr = runs(b, 0.0, 192.0)
            rr[-1]["metrics"]["ink4060_attn_tc_ntile_fallback_launches_total"] = val
            lines, failed = perf_gate.check(rr, base)
            self.assertEqual([l.split()[2] for l in lines if l.startswith("FAIL")], want, "\n".join(lines))
        lines, failed = perf_gate.check(runs(b, 0.0, 192.0, 0.0, 0.0), base)
        self.assertEqual([l.split()[2] for l in lines if l.startswith("FAIL")], ["ink4060_d10_fuse_launches_total"],
                         "\n".join(lines))
        lines, failed = perf_gate.check(runs(a, 120.0, 0.0), base)
        self.assertEqual(sorted(l.split()[2] + " " + l.split()[3] for l in lines if l.startswith("FAIL")),
                         ["decode tok/s", "fused4 round"], "\n".join(lines))

    def test_rewrite_scenario_definition(self):
        self.assertEqual(self.saved["rewrite24"][0], 4)             # streams
        self.assertEqual(self.saved["rewrite24"][1], 4 * 24000)     # prompt tokens of all streams
        self.assertEqual(self.saved["rewrite24"][3], 1536)          # max_tokens
        self.assertEqual(perf_gate.REWRITE_SCENARIOS, ("rewrite24",))
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "perf_gate_baseline.json")) as f:
            base = json.load(f)
        # placeholders until the first production run: limits that cannot fail, no round limit
        self.assertEqual(base["scenarios"]["rewrite24"], {"min_decode_tps": 1, "max_prefill_s": 600})
        self.assertEqual(len([c for c in base["_comment"] if "rewrite24" in c and "placeholder" in c]), 1)
        r = {"name": "rewrite24", "ok": True, "failed_requests_delta": 0, "cached_tokens_total": 0, "decode_tps": 1.0,
             "prefill_s": 600.0, "max_context_tokens": 302160, "kv_host_blocks_total": 0.0, "rr_reason_blocks": 0,
             "victim_pauses": 0, "jobs_no_fused": 0, "tokens_per_fused_round": 0.0, "status": {}, "metrics": {}}
        lines, _ = perf_gate.check([r], dict(base, expect_status={}, counters_gt0=[], counters_any_gt0=[]))
        self.assertEqual([l for l in lines if not l.startswith("PASS")], [], "\n".join(lines))
        self.assertFalse(any("tokens per fused round" in l for l in lines))

    def test_rewrite_prompt_builder(self):
        cpt, target = perf_gate.CPT, 24000
        seeds = [self.saved["rewrite24"][2] + 17 * i for i in range(4)]
        head = "# gate run n1\n"
        prompts = [perf_gate.build_rewrite_prompt(target, s, head) for s in seeds]
        self.assertEqual(len(set(prompts)), 4)
        self.assertEqual(prompts, [perf_gate.build_rewrite_prompt(target, s, head) for s in seeds])   # same nonce
        other = perf_gate.build_rewrite_prompt(target, seeds[0], "# gate run n2\n")
        self.assertNotEqual(other, prompts[0])
        self.assertEqual(other.split("\n", 1)[1], prompts[0].split("\n", 1)[1])   # only the nonce line differs
        for seed, p in zip(seeds, prompts):
            self.assertTrue(p.startswith(head))
            self.assertTrue(p.isascii())
            path, const, old, new = perf_gate.rewrite_spec(seed)
            self.assertNotEqual(old, new)
            begin, end = perf_gate.rewrite_markers(path)
            self.assertIn(path, begin); self.assertIn(path, end)
            lines = p.split("\n")
            self.assertEqual(lines.count(begin), 1); self.assertEqual(lines.count(end), 1)
            self.assertLess(abs(len(p) / cpt - target), 0.10 * target)             # length by the estimate of the script
            b, e = p.index(begin + "\n"), p.index("\n" + end + "\n") + len(end) + 2
            self.assertTrue(3500 <= (e - b) / cpt <= 4500, (e - b) / cpt)          # the file to rewrite
            tail = (len(p) - e) / cpt                                              # after the file: other code + task
            self.assertLess(abs(tail - 13000), 0.05 * 13000)
            self.assertGreater(tail, 8192 * 1.4)                                   # out of a window of 8,192 tokens
            body = p[b:e].split("\n", 1)[1].rsplit("\n", 2)[0]
            self.assertEqual(body.split("\n").count("%s = %d" % (const, old)), 1)  # the constant: one line in the file
            self.assertEqual(p.count(const), 4)                                    # and nowhere else but in the task
            compile(body, path, "exec")                                            # the file is Python source
            # the other code text: marked files with other paths, no function name occurs two times
            self.assertEqual(p[e:].count("=== BEGIN FILE billing/helpers_"), 3)
            self.assertEqual(p[:b].count("=== BEGIN FILE billing/helpers_"), 2)
            names = [l.split("(")[0] for l in lines if l.startswith(("def ", "class "))]
            self.assertEqual(len(names), len(set(names)))
            # the instruction is the end of the prompt and names the file, the markers, the constant and both values
            task = p[p.rindex("\nTask: "):]
            self.assertLess(len(task), 1000)
            for want in (path, '"%s"' % begin, '"%s"' % end, "exactly one change", "%s has the value %d now, set it to %d" % (const, old, new),
                         '"%s = %d" becomes "%s = %d"' % (const, old, const, new), "explanation", "reasoning text"):
                self.assertIn(want, task)
            self.assertTrue(task.endswith('The first line of your answer is "%s".' % begin))
        self.assertEqual(len({perf_gate.rewrite_spec(s)[2:] for s in seeds}), 4)   # other values in each stream
        # a small target (as in the fake-server runs) gives a complete prompt too
        small = perf_gate.build_rewrite_prompt(40, 1)
        self.assertIn("%s = %d\n" % perf_gate.rewrite_spec(1)[1:3], small)
        self.assertNotIn("billing/helpers_", small)

    def test_rewrite_scenario_run(self):
        seen = []
        orig = perf_gate.run_streams
        perf_gate.run_streams = lambda url, key, prompts, mt: (seen.append((prompts, mt)), orig(url, key, prompts, mt))[1]
        try:
            rc, txt = self.gate(self.BASE, "--scenarios", "rewrite24", "--nonce", "n1")
            self.assertEqual(rc, 0, txt)
            self.gate(self.BASE, "--scenarios", "rewrite24,short1", "--nonce", "n1")
            self.gate(self.BASE, "--scenarios", "rewrite24")
        finally:
            perf_gate.run_streams = orig
        ways, total, seed0, max_tok = perf_gate.SCENARIOS["rewrite24"]
        self.assertEqual(seen[0], ([perf_gate.build_rewrite_prompt(total // ways, seed0 + 17 * i, "# gate run n1\n")
                                    for i in range(4)], max_tok))
        self.assertEqual(len(set(seen[0][0])), 4)
        self.assertNotIn("=== BEGIN FILE", seen[1][0][0])           # short1 before it: the usual prompt
        self.assertEqual(seen[2], seen[0])                          # same nonce: same prompts
        self.assertNotEqual(seen[3][0], seen[0][0])                 # new nonce: new prompts
        self.assertEqual([p.split("\n", 1)[1] for p in seen[3][0]], [p.split("\n", 1)[1] for p in seen[0][0]])
        self.assertIn("[gate] rewrite24: ", txt)
        self.assertIn("tokens per fused round 10.00", txt)

    def test_tokens_per_fused_round_limit(self):
        def base(lim):
            sc = dict(self.BASE["scenarios"], rewrite24=({} if lim is None else {"min_tokens_per_fused_round": lim}))
            return dict(self.BASE, scenarios=sc)
        # each request of the fake server: 100 fused tokens in 10 fused4 rounds
        rc, txt = self.gate(base(10.0), "--scenarios", "rewrite24")
        self.assertEqual(rc, 0, txt)
        self.assertRegex(txt, "PASS rewrite24 +tokens per fused round +10.000 \\(min 10.0\\)")
        res = json.loads(pathlib.Path(self.tmp, "o.json").read_text())["results"][0]
        self.assertEqual((res["tokens_per_fused_round"], res["fused_rounds"], res["fused_tokens"]), (10.0, 40, 400))
        rc, txt = self.gate(base(10.5), "--scenarios", "rewrite24")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL rewrite24 +tokens per fused round +10.000 \\(min 10.5\\)")
        rc, txt = self.gate(base(None), "--scenarios", "short4,rewrite24")     # no limit: no check
        self.assertEqual(rc, 0, txt)
        self.assertNotIn("tokens per fused round", "".join(l for l in txt.splitlines() if not l.startswith("[gate]")))
        # rounds of all widths count: 100 tokens in 10 + 6 + 4 rounds
        self.fk.sched.update(fused2_rounds=0, fused3_rounds=0)
        self.fk.step.update(fused2_rounds=6, fused3_rounds=4)
        rc, txt = self.gate(base(5.0), "--scenarios", "rewrite24")
        self.assertEqual(rc, 0, txt)
        self.assertRegex(txt, "PASS rewrite24 +tokens per fused round +5.000 \\(min 5.0\\)")
        # no fused round at all: 0, a FAIL
        self.fk.step = {"multi_decode_tokens_single": 100}
        rc, txt = self.gate(base(5.0), "--scenarios", "rewrite24")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL rewrite24 +tokens per fused round +0.000 \\(min 5.0\\)")
        # a server without the round counters: no value (FAIL with require_counters, else SKIP)
        self.fk.drop = ("fused2_rounds", "fused3_rounds", "fused4_rounds")
        rc, txt = self.gate(base(5.0), "--scenarios", "rewrite24")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL rewrite24 +tokens per fused round +\\(the server does not report it\\)")
        rc, txt = self.gate(dict(base(5.0), require_counters=False), "--scenarios", "rewrite24")
        self.assertEqual(rc, 0, txt)
        self.assertRegex(txt, "SKIP rewrite24 +tokens per fused round")

    def test_fallback_to_single_steps_fails(self):
        self.fk.step = {"multi_decode_tokens_single": 100, "single_decode_steps": 30, "single_decode_steps_multi": 30,
                        "rr_reason_blocks": 30}
        rc, txt = self.gate(self.BASE, "--scenarios", "short4")
        self.assertEqual(rc, 1, txt)
        for what in ("fused coverage", "rr_reason_blocks", "single_decode_steps_multi", "single_decode_steps", "fused4 rounds"):
            self.assertRegex(txt, "FAIL short4 +%s" % what)

    def test_slow_round_and_wrong_config_fail(self):
        self.fk.step["fused4_iter_ms_sum"] = 2000.0
        self.fk.chunk = 512
        self.fk.fast_launches = 0
        self.fk.host_blocks = 3
        rc, txt = self.gate(self.BASE, "--scenarios", "short4")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL short4 +fused4 round ms +200.000")
        self.assertRegex(txt, "FAIL config +prefill_chunk +512")
        self.assertRegex(txt, "FAIL counters +%s 0 \\+ missing \\(sum > 0; served by none\\)" % self.ATTN)
        self.assertRegex(txt, "FAIL short4 +kv_host_blocks_total")

    def test_missing_counter(self):
        self.fk.drop = ("multi_decode_tokens_fused", "jobs_no_fused")
        rc, txt = self.gate(self.BASE, "--scenarios", "short4")
        self.assertEqual(rc, 2, txt)                             # exe without the guard counters: no verdict
        self.assertIn("PERF GATE: ERROR the server does not report the guard counters", txt)
        self.fk.drop = ("jobs_no_fused",)
        rc, txt = self.gate(self.BASE, "--scenarios", "short4")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL short4 +jobs_no_fused +\\(the server does not report it\\)")
        rc, txt = self.gate(dict(self.BASE, require_counters=False), "--scenarios", "short4")
        self.assertEqual(rc, 0, txt)
        self.assertRegex(txt, "SKIP short4 +jobs_no_fused")

    def test_missing_metrics(self):
        self.fk.metrics_ok = False
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 1, txt)
        self.assertIn("missing in /metrics", txt)
        self.assertRegex(txt, "FAIL counters +%s missing \\+ missing" % self.ATTN)

    def test_failed_request(self):
        self.fk.fail_chat = True
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL short1 +requests ok")
        self.assertRegex(txt, "FAIL short1 +failed_requests_delta")

    def test_no_multi_stream_decode_is_coverage_zero(self):
        self.fk.step = {"single_decode_steps": 0}
        rc, txt = self.gate(self.BASE, "--scenarios", "short4")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL short4 +fused coverage +0.000")

    def test_cache_hit_in_a_miss_scenario_fails(self):
        rc, txt = self.gate(dict(self.BASE, defaults=dict(self.BASE["defaults"], max_cached_tokens=8)), "--scenarios", "short1")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL short1 +cached prompt tokens +16 \\(max 8\\)")

    def test_nonce(self):
        seen = []
        orig = perf_gate.run_streams
        perf_gate.run_streams = lambda url, key, prompts, mt: (seen.append(prompts[0].splitlines()[0]), orig(url, key, prompts, mt))[1]
        try:
            self.gate(self.BASE, "--scenarios", "long74_full,long74_hit")
            self.gate(self.BASE, "--scenarios", "short1")
            self.gate(self.BASE, "--scenarios", "short1", "--nonce", "")
        finally:
            perf_gate.run_streams = orig
        self.assertTrue(seen[0].startswith("# gate run "))
        self.assertEqual(seen[0], seen[1])          # same prompts in the miss and the hit scenario
        self.assertNotEqual(seen[0], seen[2])       # new prompts per gate run
        self.assertFalse(seen[3].startswith("# gate run"))

    def test_stream_without_text_fails(self):
        self.fk.no_text = True
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 1, txt)
        self.assertRegex(txt, "FAIL short1 +requests ok")

    def test_bad_arguments(self):
        for extra in (("--scenarios", "nope"), ("--scenarios", ""), ("--scenarios", "short1,nope")):
            rc, txt = self.gate(self.BASE, *extra)
            self.assertEqual(rc, 2, txt); self.assertIn("PERF GATE: ERROR scenarios", txt)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = perf_gate.main(["--url", self.url, "--baseline", os.path.join(self.tmp, "none.json")])
        self.assertEqual(rc, 2); self.assertIn("PERF GATE: ERROR baseline", out.getvalue())

    def test_postcheck_script(self):
        sh = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "perf_gate_postcheck.sh")
        bp = os.path.join(self.tmp, "b.json")

        def run(base_path, scen):
            p = subprocess.run(["bash", sh, self.url, os.path.join(self.tmp, "pc"), base_path], capture_output=True,
                               text=True, env=dict(os.environ, PERF_GATE_SCENARIOS=scen))
            return p.returncode, p.stdout
        pathlib.Path(bp).write_text(json.dumps(self.BASE))
        rc, txt = run(bp, "short1")
        self.assertEqual(rc, 0, txt); self.assertIn("PERF GATE: PASS", txt); self.assertNotIn("POSTCHECK", txt)
        self.fk.chunk = 512
        rc, txt = run(bp, "short1")
        self.assertEqual(rc, 1, txt); self.assertIn("POSTCHECK: ROLLBACK NEEDED (perf gate FAIL", txt)
        rc, txt = run(os.path.join(self.tmp, "none.json"), "short1")
        self.assertEqual(rc, 2, txt); self.assertIn("POSTCHECK REVIEW: FAIL perf gate did not run", txt)
        self.assertNotIn("ROLLBACK", txt)

    def test_deploy_hook(self):
        import perf_gate_hook
        repo = os.path.join(self.tmp, "repo")                               # a copy: the repository baseline is not touched
        shutil.copytree(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"), os.path.join(repo, "scripts"))
        post = ("#!/bin/bash\nU=%s\nO=%s\nbad=(); review=()\nmkdir -p $O\n# 4. server log since the bench start\n"
                "for r in \"${review[@]}\"; do echo \"POSTCHECK REVIEW: FAIL $r\"; done\n"
                "if [ ${#bad[@]} -eq 0 ]; then echo \"POSTCHECK: OK\"; else echo \"POSTCHECK: ROLLBACK NEEDED (${bad[*]})\"; fi\n"
                % (self.url, os.path.join(self.tmp, "post")))
        sh = os.path.join(self.tmp, "postcheck.sh"); pathlib.Path(sh).write_text(post)
        self.assertEqual(perf_gate_hook.main([sh, repo]), 0)
        self.assertEqual(perf_gate_hook.main([]), 2)
        with self.assertRaises(ValueError):
            perf_gate_hook.main([sh])                                   # second call: the hook is there
        for bad_text in ("no anchor", post.replace("review=()", ""), post + "# 4. server log since the bench start\n"):
            with self.assertRaises(ValueError):
                perf_gate_hook.add_gate(bad_text)
        base = os.path.join(repo, "scripts", "perf_gate_baseline.json")

        def run():
            p = subprocess.run(["bash", sh], capture_output=True, text=True, env=dict(os.environ, PERF_GATE_SCENARIOS="short1"))
            return p.stdout
        pathlib.Path(base).write_text(json.dumps(self.BASE))
        txt = run(); self.assertIn("PERF GATE: PASS", txt); self.assertTrue(txt.rstrip().endswith("POSTCHECK: OK"), txt)
        self.fk.chunk = 512
        txt = run(); self.assertRegex(txt, "POSTCHECK: ROLLBACK NEEDED \\(perf gate FAIL: 1 checks")
        os.remove(base)
        txt = run(); self.assertIn("POSTCHECK REVIEW: FAIL perf gate did not run (rc 2", txt); self.assertIn("POSTCHECK: OK", txt)

    def test_out_file_error_keeps_the_verdict(self):
        bp = os.path.join(self.tmp, "base.json"); pathlib.Path(bp).write_text(json.dumps(self.BASE))
        self.fk.chunk = 512
        out = io.StringIO()
        with redirect_stdout(out):
            rc = perf_gate.main(["--url", self.url, "--baseline", bp, "--scenarios", "short1",
                                 "--out", os.path.join(self.tmp, "no-dir", "o.json")])
        self.assertEqual(rc, 1); self.assertIn("PERF GATE: FAIL", out.getvalue()); self.assertIn("could not write", out.getvalue())

    def test_cannot_run(self):
        self.srv.shutdown(); self.srv.server_close()
        rc, txt = self.gate(self.BASE, "--scenarios", "short1")
        self.assertEqual(rc, 2, txt)
        self.assertIn("PERF GATE: ERROR", txt)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.fk))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    # ---- fused_watch ----
    def watch(self, *extra):
        d = os.path.join(self.tmp, "w")
        self.assertEqual(fused_watch.main(["--url", self.url, "--dir", d, *extra]), 0)
        p = os.path.join(d, "watch.log")
        return pathlib.Path(p).read_text() if os.path.exists(p) else ""

    def test_watch(self):
        self.fk.host_blocks = 2
        self.assertIn("HOST_KV_BLOCKS 2", self.watch_fresh3())   # first call of a watch: the level is logged
        self.fk.host_blocks = 0
        self.assertEqual(self.watch(), "")                       # first call: state only
        self.assertIn("START", self.watch_fresh("--heartbeat"))
        self.fk.sched["multi_decode_tokens_fused"] += 1000; self.fk.sched["iterations"] += 5
        self.assertEqual(self.watch(), "")                       # all fused: no finding
        self.assertIn("OK fused 0 single 0", self.watch("--heartbeat"))
        for k, v in (("multi_decode_tokens_fused", 100), ("multi_decode_tokens_single", 900), ("rr_reason_blocks", 7),
                     ("victim_pauses", 1), ("rr_reason_width", 2), ("jobs_no_fused", 1), ("iterations", 9)):
            self.fk.sched[k] += v
        self.fk.failed += 1; self.fk.host_blocks = 4
        log = self.watch()
        for s in ("LOW_FUSED_COVERAGE 0.100", "FUSED_REFUSED_FOR_BLOCKS +7", "STREAM_PAUSED_FOR_BLOCKS +1",
                  "MORE_STREAMS_THAN_FUSED_WIDTH +2", "FAILED_REQUESTS +1", "JOBS_WITHOUT_FUSED_ROUNDS +1", "HOST_KV_BLOCKS 4"):
            self.assertIn(s, log)
        self.assertEqual(self.watch().count("HOST_KV_BLOCKS"), 1)   # a level: one line per change
        self.fk.sched["iterations"] = 0; self.fk.host_blocks = 6            # restart with another host tier
        log = self.watch(); self.assertIn("RESTART", log); self.assertIn("HOST_KV_BLOCKS 6", log)
        self.fk.host_blocks = 0
        pathlib.Path(self.tmp, "w", "state.json").write_text("{bad")          # damaged state: start again
        self.assertEqual(fused_watch.main(["--url", self.url, "--dir", os.path.join(self.tmp, "w")]), 0)
        self.fk.sched["rr_reason_blocks"] += 1
        big = self.watch("--max-log-kb", "0")                                 # rotation keeps one old file
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "w", "watch.log.1")))
        self.assertEqual(big.count("\n"), 1)
        self.fk.metrics_ok = False                               # /metrics missing: no host-block check, no error
        n = len(self.watch())
        self.srv.shutdown(); self.srv.server_close()
        log = self.watch(); self.assertIn("UNREACHABLE", log[n:])
        self.assertEqual(len(self.watch()), len(log))            # one line per outage
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.fk))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def test_watch_gpu(self):
        MiB = 1024 * 1024
        gpu = {"gpu_clock_mem_mhz": 405, "gpu_clock_sm_mhz": 210, "gpu_power_w": 8.7,
               "gpu_load_samples": 0, "gpu_load_clock_mem_mhz": 0, "gpu_load_clock_sm_mhz": 0, "gpu_load_power_w": 0.0,
               "gpu_process_dedicated_mib": 15087.4, "gpu_process_shared_mib": 952.0, "vram_physical_free_mib": 679.0,
               "ram_used_bytes": 0}
        self.fk.status_extra = gpu
        d = os.path.join(self.tmp, "wg")
        logp = pathlib.Path(d, "watch.log")

        def run(*extra):
            n = len(logp.read_text()) if logp.exists() else 0
            self.assertEqual(fused_watch.main(["--url", self.url, "--dir", d, *extra]), 0)
            return logp.read_text()[n:] if logp.exists() else ""

        # Idle GPU, no under-load reading: the idle clocks are not a finding; the values are in the heartbeat line.
        first = run("--heartbeat")
        self.assertIn("START", first)
        self.assertIn("gpu now mem_clk=405 sm_clk=210 power=9W | under load (0 readings) mem_clk=0 sm_clk=0 power=0W | "
                      "dedicated=15087 shared=952 (excess 0) physical_free=679 MiB", first)
        self.assertEqual(run(), "")
        # Under-load reading with the offset: no finding. Without it: one line, and one line when it is back.
        gpu.update(gpu_load_samples=1, gpu_load_clock_mem_mhz=9951, gpu_load_clock_sm_mhz=2805, gpu_load_power_w=158.0)
        self.assertEqual(run(), "")
        self.assertIn("under load (1 readings) mem_clk=9951 sm_clk=2805 power=158W", run("--heartbeat"))
        gpu.update(gpu_load_samples=2, gpu_load_clock_mem_mhz=8751, gpu_load_clock_sm_mhz=2790)
        self.assertIn("MEM_CLOCK_LOW 8751 MHz at SM clock 2790 MHz under load (limit 9900", run())
        self.assertEqual(run(), "")                                   # a level: one line
        gpu.update(gpu_load_clock_mem_mhz=0)                          # a reading without a memory clock: no check
        self.assertEqual(run(), "")
        gpu.update(gpu_load_clock_mem_mhz=8751)
        del gpu["gpu_load_clock_sm_mhz"]                              # no SM clock: no error (the level is low already, so no new line)
        self.assertEqual(run(), "")
        gpu.update(gpu_load_clock_sm_mhz=2790)
        self.assertEqual(run("--min-mem-clock-mhz", "0"), "")         # check off: the level stays
        gpu.update(gpu_load_samples=3, gpu_load_clock_mem_mhz=9951)
        self.assertIn("MEM_CLOCK_OK 9951 MHz", run())
        self.assertEqual(run(), "")
        self.assertIn("MEM_CLOCK_LOW 9951", run("--min-mem-clock-mhz", "10200"))   # another limit (P0 state)
        self.assertIn("MEM_CLOCK_OK", run())
        # Shared memory: the RAM tier of the prefix cache and the slack are not a finding; more is.
        gpu.update(gpu_process_shared_mib=952.0 + 2000.0 + 64.0, ram_used_bytes=2000 * MiB)
        self.assertEqual(run(), "")
        gpu.update(gpu_process_shared_mib=952.0 + 2000.0 + 128.0, gpu_process_dedicated_mib=15023.4)
        out = run()
        self.assertIn("SHARED_GPU_MEMORY_HIGH shared 3080 MiB = 128 above pinned base 952 + RAM tier 2000 MiB "
                      "(dedicated 15023 MiB, physical free 679 MiB)", out)
        self.assertEqual(run(), "")
        self.assertIn("(excess 128)", run("--heartbeat"))
        self.assertEqual(run("--shared-slack-mib", "-1"), "")         # check off: the level stays
        self.assertIn("SHARED_GPU_MEMORY_OK shared 3080 MiB (128 above", run("--shared-slack-mib", "200"))
        self.assertIn("SHARED_GPU_MEMORY_HIGH", run("--shared-base-mib", "900"))
        gpu.update(gpu_process_shared_mib=952.0 + 2000.0)
        self.assertIn("SHARED_GPU_MEMORY_OK shared 2952 MiB (0 above", run())
        # A server restart starts the levels again: a low clock that is still there gives a new line.
        gpu.update(gpu_load_samples=4, gpu_load_clock_mem_mhz=8751)
        self.assertIn("MEM_CLOCK_LOW", run())
        self.fk.sched["iterations"] += 50
        self.assertEqual(run(), "")
        self.fk.sched["iterations"] = 0
        gpu.update(gpu_load_samples=1)
        out = run()
        self.assertIn("RESTART", out)
        self.assertIn("MEM_CLOCK_LOW", out)
        # Values that the server cannot read (-1), that are missing, or that are not numbers: no check, no error.
        gpu.update(gpu_process_shared_mib=-1, gpu_process_dedicated_mib=-1, vram_physical_free_mib=-1,
                   gpu_load_clock_mem_mhz="x", gpu_power_w=True)
        del gpu["ram_used_bytes"]
        out = run("--heartbeat")
        self.assertIn("power=?W", out)
        self.assertIn("mem_clk=? sm_clk=2790", out)
        self.assertIn("dedicated=? shared=? (excess ?) physical_free=? MiB", out)
        self.assertNotIn("MEM_CLOCK", out)
        self.assertNotIn("SHARED_GPU", out)
        self.fk.status_extra = {}                                    # an older server: the levels stay, no line
        self.assertEqual(run(), "")
        self.assertEqual(fused_watch.num(None), None)
        self.assertEqual(fused_watch.fmt(None), "?")

    def watch_fresh3(self):
        d = os.path.join(self.tmp, "w3")
        fused_watch.main(["--url", self.url, "--dir", d])
        return pathlib.Path(d, "watch.log").read_text()

    def watch_fresh(self, *extra):
        d = os.path.join(self.tmp, "w2")
        fused_watch.main(["--url", self.url, "--dir", d, *extra])
        return pathlib.Path(d, "watch.log").read_text()


if __name__ == "__main__":
    unittest.main()
