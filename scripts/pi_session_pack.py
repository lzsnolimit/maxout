#!/usr/bin/env python3
"""Pack the recorded requests of a coding-agent session into one compact replay file (standard library only).

Input: a directory of request bodies (OpenAI chat completions form, one JSON file per request) and a list of the
requests (JSON). Each item of the list has: tag, chain (one conversation: the main session or one subagent), pred
(the tag of the request whose end starts this one, or "-"), delay (ms after the end of pred; for pred "-" the
start offset), name (body file name without ".json"). Within one chain each body must extend the messages of the
body before it (the packer stops with an error if a chain breaks this rule).

Output (the "pisub" scenario of scripts/perf_gate.py reads it):
  {"format": "pi-session-1",
   "chains": {<chain>: {"params": {...fixed body fields...}, "tools": [...], "messages": [...last body...]}},
   "plan": [{"tag", "chain", "pred", "delay_ms", "cut"}, ...]}
The body of a plan item is params + tools + messages[:cut] of its chain.

Sanitising (the recording comes from a private machine):
  - each system message: the blocks <tag>...</tag> of --drop-tag are removed, and the lines that contain a text
    of --drop-line; a block of neutral guidance text takes their place, so that the length in characters stays
    near the original length (the prompt size is part of the workload). Identical system messages stay identical.
  - all strings: the --replace pairs, then --work-dir -> /work/repo, then home directories -> /home/user, then
    the user name (--user, a whole word) -> "user".
  - model -> --model, max_tokens -> --max-tokens, prompt_cache_key -> "<--cache-key-prefix>-<chain>".
After the write, scan() reads the output file. A finding (private path, address, e-mail address, forbidden word)
gives exit code 1.

  python3 scripts/pi_session_pack.py --requests requests.json --bodies bodies --select t=g \\
      --work-dir <path of the work directory> --replace '<private text>=<neutral text>' \\
      --drop-line '<private text>' --out tests/data/pi_session/pisub.json
"""
import argparse, hashlib, json, os, re, sys

MODEL = "ink4060-inkling-2-mini"
WORK = "/work/repo"
HOME = "/home/user"
DROP_TAGS = ("docs", "addendum", "project_context", "skills", "mcp_servers")
# sha256 of lower-case words that must not occur in a packed file (names of the private hosts, accounts and tools
# of the recording machine). Only the hashes are here, so that the words themselves are not in the repository.
FORBIDDEN_WORD_SHA256 = frozenset((
    "2868adbaff89e0488da6cf6e282956f95574f9429d259265c334ac72cf3fb53e",
    "b1b40dcb8dfab37fbc24c70e867c80c9bb9fb04a5d0ea6ec9e3ef8672d8ec396",
    "9565a1a69c5d91b2d2d68ebf91bc3b9af5a7f1e4e21b291608f39fa57427cdd1",
    "44eb92b46360c22af3395633b6e3014a30afa97b02305b385c51d3feebceda9c",
    "244b8435061420f6b2887681bbe2d24b18fc8f790a75c5bf16937bb8417e651a",
    "13951bc797e3c38c0fe7da75837b6e637e73966b5dd1dcbcd3406a5ba1c4fb41",
    "79f43c3b9c23fbdf293bdba80dab38ba194fc1da79187091b3d3760dad840bf8",
    "d58fc8daf00e9bc3e284c85326a8486df284212d7cc69cf562e7254b6d34a931",
    "76a796208b71779c0331e79e8ac17df979c7d2c5bd10b491c94bd1e16d422088",
    "3e3ff9aa4fe679c1bf76383e69bfb5e2167afb945aa30e15f05406cc8f55ad14",
))
FORBIDDEN_TEXT = ("/Users/", "AGENTS.md", "CLAUDE.md", ".config/ai-agents")
IPV4 = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")
EMAIL = re.compile(r"(?<![\\\w.%+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
NEUTRAL_GUIDANCE = """\
Work in small steps. Read the code that a change touches before you change it, and read the tests that cover it. \
Find the function, the caller and the data that the task names. When the task is not clear, look for the answer \
in the code, in the tests and in the documentation of the project first. Ask a question only when the code cannot \
give the answer.

Use the read tool to examine a file. For a large file, read it in parts with offset and limit, and continue until \
you have the part that you need. Use the bash tool for commands that list, search or build: ls, find, grep, git \
status, git diff and the test commands of the project. Do not use the bash tool to show a file that the read tool \
can show.

Use the edit tool for a targeted change. Each old text must match one region of the file exactly. Keep each match \
short, and put the changes of one file into one call. Use the write tool only for a new file or for a full rewrite \
of a small file. After an edit, read the changed region again when the change is not simple.

Keep each change to the scope of the task. Do not rename, move or format code that the task does not touch. Do \
not add an option, a fallback or a special case that the task does not need. When you find a problem out of the \
scope, report it and do not fix it.

Verify each change. Compile the changed files, and run the tests that cover the change. When a test fails, read \
the error and find the cause before you change the code again. Do not change a test to make it pass unless the \
test is wrong; when the test is wrong, say why. Report the commands that you ran and their results.

A good change is easy to review. It has a clear purpose, a small diff and tests that show the new behavior. The \
names of functions and variables tell what they hold or do. A comment tells why the code does a thing, not what \
the code does. Remove code that has no use, and remove a debug print before you finish.

Errors must be visible. Do not catch an exception only to hide it. When a function cannot do its work, it must \
raise an error or return a value that the caller checks. A log line must give the value and the context that a \
person needs to find the cause.

Treat the data of the user with care. Do not write a secret, a password or a key into a file, a log or an answer. \
Do not send data to a service that the task does not name. Before a command deletes or overwrites data, make sure \
that the task needs it and that the target is correct.

For a performance change, measure before and after the change with the same input and the same settings. Report \
the numbers, the number of runs and the spread between runs. A change that makes one case faster and another \
case slower must show both results.

When several tasks do not depend on each other, start them at the same time. When a task depends on the result \
of another task, wait for that result first. A subagent does not see the conversation: give it the goal, the \
paths of the files, the limits of its work and the form of the result that you need.

At the end, give a short report. Start with the result. Then list the changed files, the checks that you ran and \
their results, and the open points. Do not repeat the content of the files. Do not claim a result that you did \
not verify.
"""


def sha(word):
    return hashlib.sha256(word.encode()).hexdigest()


def scan(text, extra=()):
    """The findings in a packed file: private paths, addresses other than 127.0.0.1 and 0.0.0.0, e-mail
    addresses, forbidden words (FORBIDDEN_WORD_SHA256) and the texts of `extra` (case-insensitive)."""
    found = ["text %r" % t for t in FORBIDDEN_TEXT if t in text]
    found += ["address %s" % a for a in sorted(set(IPV4.findall(text)) - {"127.0.0.1", "0.0.0.0"})]
    found += ["e-mail %s" % a for a in sorted(set(EMAIL.findall(text)))]
    found += ["word sha256 %s" % sha(w) for w in sorted(set(re.findall(r"[a-z0-9]+", text.lower())))
              if sha(w) in FORBIDDEN_WORD_SHA256]
    found += ["text %r" % t for t in extra if t and t.lower() in text.lower()]
    return found


class Cleaner:
    """The string rules of the module doc, in that order."""

    def __init__(self, work_dir=None, home=None, user=None, replace=()):
        self.pairs = list(replace) + ([(work_dir.rstrip("/"), WORK)] if work_dir else [])
        if home:
            self.pairs.append((home.rstrip("/"), HOME))
        self.user = re.compile(r"\b%s\b" % re.escape(user), re.I) if user else None

    def __call__(self, s):
        for old, new in self.pairs:
            s = s.replace(old, new)
        s = re.sub(r"/(?:Users|home)/(?!user/)[^/\s\"'`]+", HOME, s)
        return self.user.sub("user", s) if self.user else s

    def tree(self, x):
        if isinstance(x, str):
            return self(x)
        if isinstance(x, list):
            return [self.tree(v) for v in x]
        if isinstance(x, dict):
            return {k: self.tree(v) for k, v in x.items()}
        return x


def neutral_system(text, clean, drop_tags=DROP_TAGS, drop_lines=()):
    """The sanitised system prompt: drop the private blocks and lines, put neutral guidance at the place of the
    first dropped block (else before <cwd>, else at the end), up to the length of the original text."""
    marker = "\0GUIDANCE\0"
    spans = sorted(m.span() for tag in drop_tags for m in re.finditer(r"<%s>.*?</%s>\n*" % (tag, tag), text, re.S))
    out, pos = "", 0
    for i, (a, b) in enumerate(spans):
        out += text[pos:a] + (marker if i == 0 else "")
        pos = b
    out += text[pos:]
    out = "".join(l for l in out.splitlines(True) if not any(d in l for d in drop_lines))
    if marker not in out:
        i = out.find("<cwd>")
        out = out[:i] + marker + out[i:] if i >= 0 else out + "\n\n" + marker
    out = clean(out)
    need = len(text) - (len(out) - len(marker)) - len("<guidelines>\n\n</guidelines>\n\n")
    body = (NEUTRAL_GUIDANCE + "\n") * (max(need, 0) // len(NEUTRAL_GUIDANCE) + 1)
    cut = body.rfind(" ", 0, need + 1) if need > 0 else -1   # the end of the last whole word that fits
    block = "<guidelines>\n%s\n</guidelines>\n\n" % body[:cut] if cut > 0 else ""
    return out.replace(marker, block)


def pack(requests, bodies_dir, clean, model=MODEL, max_tokens=2048, cache_key_prefix="pisub", drop_tags=DROP_TAGS,
         drop_lines=()):
    """The packed session (dict) from the request list and the body directory."""
    chains, plan, last, systems = {}, [], {}, {}
    for r in requests:
        with open(os.path.join(bodies_dir, r["name"] + ".json")) as f:
            body = json.load(f)
        ch = r["chain"]
        msgs = body.pop("messages")
        tools = body.pop("tools", [])
        prev = last.get(ch)
        if prev is not None:
            if msgs[:len(prev["messages"])] != prev["messages"]:
                raise ValueError("chain %s: the messages of %s do not extend the body before it" % (ch, r["tag"]))
            if (body, tools) != (prev["params"], prev["tools"]):
                raise ValueError("chain %s: the parameters or tools of %s differ from the body before it" % (ch, r["tag"]))
        last[ch] = {"params": body, "tools": tools, "messages": msgs}
        plan.append({"tag": r["tag"], "chain": ch, "pred": r["pred"], "delay_ms": int(r["delay"]), "cut": len(msgs)})
    tags = {p["tag"] for p in plan}
    for p in plan:
        if p["pred"] != "-" and p["pred"] not in tags:
            raise ValueError("%s: pred %s is not in the plan" % (p["tag"], p["pred"]))
    for ch, c in last.items():
        params = dict(c["params"], model=model, max_tokens=max_tokens)
        if "prompt_cache_key" in params:
            params["prompt_cache_key"] = "%s-%s" % (cache_key_prefix, ch)
        msgs = []
        for m in c["messages"]:
            if m.get("role") == "system" and isinstance(m.get("content"), str):
                s = m["content"]
                if s not in systems:
                    systems[s] = neutral_system(s, clean, drop_tags, drop_lines)
                m = dict(clean.tree(m), content=systems[s])
            else:
                m = clean.tree(m)
            msgs.append(m)
        chains[ch] = {"params": clean.tree(params), "tools": clean.tree(c["tools"]), "messages": msgs}
    return {"format": "pi-session-1", "chains": chains, "plan": plan}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", required=True, help="JSON list of the recorded requests")
    ap.add_argument("--bodies", required=True, help="directory of the request bodies (<name>.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", default=None, help="FIELD=VALUE: use only the requests with this value")
    ap.add_argument("--work-dir", default=None, help="work directory of the session (becomes %s)" % WORK)
    ap.add_argument("--home", default=os.path.expanduser("~"), help="home directory (becomes %s)" % HOME)
    ap.add_argument("--user", default=None, help="user name, a whole word (becomes 'user'; default: last part of --home)")
    ap.add_argument("--replace", action="append", default=[], help="OLD=NEW, a literal replacement in all strings")
    ap.add_argument("--drop-tag", action="append", default=None, help="system prompt block to remove (default: %s)" % ",".join(DROP_TAGS))
    ap.add_argument("--drop-line", action="append", default=[], help="remove the system prompt lines that contain this text")
    ap.add_argument("--forbid", action="append", default=[], help="more text that the scan refuses (case-insensitive)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--cache-key-prefix", default="pisub")
    args = ap.parse_args(argv)
    with open(args.requests) as f:
        reqs = json.load(f)
    if args.select:
        k, v = args.select.split("=", 1)
        reqs = [r for r in reqs if str(r.get(k)) == v]
    user = args.user if args.user is not None else os.path.basename(args.home.rstrip("/"))
    clean = Cleaner(args.work_dir, args.home, user, [tuple(p.split("=", 1)) for p in args.replace])
    try:
        sess = pack(reqs, args.bodies, clean, args.model, args.max_tokens, args.cache_key_prefix,
                    tuple(args.drop_tag or DROP_TAGS), tuple(args.drop_line))
    except (OSError, ValueError, KeyError) as e:
        print("PACK: ERROR %s" % (e,)); return 2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(sess, f, indent=1, ensure_ascii=True)
        f.write("\n")
    with open(args.out) as f:
        text = f.read()
    found = scan(text, [user] + args.forbid)
    for x in found:
        print("PACK: FOUND %s" % x)
    print("PACK: %s %s, %d bytes, %d chains, %d requests" % ("FAIL" if found else "OK", args.out, len(text),
                                                            len(sess["chains"]), len(sess["plan"])))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
