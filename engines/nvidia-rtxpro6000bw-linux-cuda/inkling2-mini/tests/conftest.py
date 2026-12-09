"""Shared set-up of the unit tests of the Python tools of this engine (baselines/ and probes/).

No GPU, no network outside 127.0.0.1, standard library plus pytest only. Run from the repository root:

  python3 -m pytest -q -p no:cacheprovider engines/nvidia-rtxpro6000bw-linux-cuda/inkling2-mini/tests
"""
import http.server
import json
import pathlib
import sys
import threading

import pytest

# The tested files are not packages: import them from their directories, and do not write
# __pycache__ next to them (those directories are not owned by the tests).
sys.dont_write_bytecode = True
ENGINE = pathlib.Path(__file__).resolve().parent.parent
BASELINES = ENGINE / "baselines"
PROBES = ENGINE / "probes"
for p in (BASELINES, PROBES):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def sse(obj):
    """One SSE data line."""
    return "data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n"


def default_events(body, state):
    """A normal stream: role chunk, noise lines, content chunks, finish, usage, [DONE]."""
    pieces = state["pieces"]
    evs = [sse({"choices": [{"delta": {"role": "assistant"}}]}), "data: \n\n", ": comment\n\n", "event: x\n\n"]
    for p in pieces:
        evs.append(sse({"choices": [{"delta": {"content": p}}]}))
    evs.append(sse({"choices": [{"delta": {}, "finish_reason": "length"}]}))
    if (body.get("stream_options") or {}).get("include_usage") and state["usage"]:
        evs.append(sse({"choices": [], "usage": {"prompt_tokens": state["prompt_tokens"],
                                                 "completion_tokens": len(pieces),
                                                 "prompt_tokens_details": {"cached_tokens": state["cached"]}}}))
    evs.append(sse("[DONE]"))
    return evs


class FakeOpenAI(http.server.BaseHTTPRequestHandler):
    """A small OpenAI-compatible streaming server. state["mode"] selects the reply of POST."""

    state = None
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        st = self.state
        if self.path.endswith("/v1/models") and st["models_code"] == 200:
            body = json.dumps({"data": [{"id": st["model"]}]}).encode()
            self.send_response(200)
        else:
            body = b"{}"
            self.send_response(st["models_code"] if self.path.endswith("/v1/models") else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        st = self.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with st["lock"]:
            st["log"].append({"server": st["name"], "path": self.path, "body": body,
                              "auth": self.headers.get("Authorization")})
        mode = st["mode"]
        if callable(mode):
            mode = mode(body)
        if mode == "http500":
            msg = b"boom"
            self.send_response(500)
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if mode == "stall":
            self.wfile.flush()
            st["release"].wait(5)
            return
        evs = st["events"](body, st) if mode == "custom" else default_events(body, st)
        for ev in evs:
            self.wfile.write(ev.encode() if isinstance(ev, str) else ev)
            self.wfile.flush()


class Server:
    def __init__(self, name, log, lock):
        self.state = {"name": name, "mode": "ok", "pieces": ["Hel", "lo", " wor", "ld"], "usage": True,
                      "prompt_tokens": 40, "cached": 8, "model": "fake-model-" + name, "models_code": 200,
                      "log": log, "lock": lock, "release": threading.Event(), "events": None}
        handler = type("H", (FakeOpenAI,), {"state": self.state})
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.srv.daemon_threads = True
        self.thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def requests(self):
        return [r for r in self.state["log"] if r["server"] == self.state["name"]]

    def close(self):
        self.state["release"].set()
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def servers():
    """factory: servers("A", "B") -> list of Server on ephemeral ports of 127.0.0.1 with one shared request log."""
    made, log, lock = [], [], threading.Lock()

    def make(*names):
        out = [Server(n, log, lock) for n in names]
        made.extend(out)
        return out

    yield make
    for s in made:
        s.close()


@pytest.fixture
def server(servers):
    return servers("A")[0]
