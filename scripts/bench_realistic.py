#!/usr/bin/env python3
"""Realistic concurrent decode benchmark for the ink4060 HTTP server.

Standard library only (Python 3.8+). It sends realistic, non-repetitive chat
prompts (code / chat / math / Chinese, optional ~4K and ~8K token long prompts)
to POST /v1/chat/completions with SSE streaming, runs N concurrent streams and
measures client-side TTFT and decode speed. A background thread polls
GET /api/status every second for the server dashboard numbers.

Server API facts (src/server/http_server.cpp):
  * /v1/chat/completions: OpenAI body {messages, stream, max_tokens, temperature,
    top_p, top_k, seed, stream_options.include_usage, draft (bool, DSpark on/off),
    reasoning_effort}. temperature <= 0 selects argmax (greedy) in
    src/core/sampling.cpp and model_runner.cpp, so greedy = temperature 0.
  * The final SSE chunk carries usage {prompt_tokens, completion_tokens,
    prompt_tokens_details.cached_tokens} and timings {predicted_ms,
    predicted_per_second, draft_proposed, draft_accepted}.
  * /api/status: last_total_decode_tps, last_stream_decode_tps, last_decode_ways,
    max_context_tokens, dspark_accept_rate (cumulative since server start),
    dspark_drafted, dspark_accepted, active_requests. It is a management endpoint
    (loopback, or LAN/Tailscale when Allow LAN is on); a 403 is recorded, not fatal.

Examples:
  python3 scripts/bench_realistic.py --ways 4 --rounds 3 --out /tmp/b4.json
  python3 scripts/bench_realistic.py --ways 4 --rounds 2 --long --out b4l.json
  python3 scripts/bench_realistic.py --check-exact --out exact.json
  python3 scripts/bench_realistic.py --list-prompts --long
"""

import argparse
import http.client
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

# ---------------------------------------------------------------------------
# Prompt set
# ---------------------------------------------------------------------------

SHORT_PROMPTS = [
    # ---- code ----
    ("code-py-intervals", "code",
     "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
     "that merges overlapping and touching closed intervals. Handle empty input and unsorted input. "
     "Then give three pytest test cases, including one with nested intervals, and state the time complexity."),
    ("code-rust-explain", "code",
     "Explain what this Rust function does, line by line, and say whether it can panic:\n\n"
     "```rust\n"
     "fn top_words(text: &str, k: usize) -> Vec<(String, usize)> {\n"
     "    let mut counts = std::collections::HashMap::new();\n"
     "    for w in text.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()) {\n"
     "        if w.is_empty() { continue; }\n"
     "        *counts.entry(w).or_insert(0usize) += 1;\n"
     "    }\n"
     "    let mut v: Vec<_> = counts.into_iter().collect();\n"
     "    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));\n"
     "    v.truncate(k);\n"
     "    v\n"
     "}\n"
     "```\n"
     "Also suggest how to make it faster for a 2 GB input file."),
    ("code-js-debounce-fix", "code",
     "My debounce helper fires the callback with the wrong `this` and sometimes with stale arguments. "
     "Find the bugs and give a corrected version with a short explanation:\n\n"
     "```js\n"
     "function debounce(fn, wait) {\n"
     "  let timer;\n"
     "  let lastArgs;\n"
     "  return (...args) => {\n"
     "    if (!lastArgs) lastArgs = args;\n"
     "    clearTimeout(timer);\n"
     "    timer = setTimeout(() => fn(lastArgs), wait);\n"
     "  };\n"
     "}\n"
     "```"),
    ("code-go-workerpool", "code",
     "In Go, write a worker pool that downloads a list of URLs with at most 8 concurrent requests, a "
     "per-request timeout of 5 seconds taken from a parent context, and returns a map from URL to either "
     "the response size or the error. Cancel all work when the parent context is cancelled. Keep it in one file "
     "with a small main function."),
    ("code-sql-topn", "code",
     "Tables: customers(id, name, region), orders(id, customer_id, created_at, total_cents). "
     "Write a PostgreSQL query that returns, for each region, the top 3 customers by revenue in 2025, "
     "with ties broken by customer name. Explain why you chose ROW_NUMBER or RANK, and which index helps."),
    ("code-cpp-uaf", "code",
     "This C++ code crashes randomly. Explain the root cause and fix it without changing the public API:\n\n"
     "```cpp\n"
     "struct Registry {\n"
     "  std::vector<Widget> items;\n"
     "  Widget* add(const Widget& w) { items.push_back(w); return &items.back(); }\n"
     "};\n"
     "Registry reg;\n"
     "Widget* a = reg.add(Widget{\"a\"});\n"
     "Widget* b = reg.add(Widget{\"b\"});\n"
     "a->resize(10);\n"
     "```"),
    # ---- chat ----
    ("chat-career-ux", "chat",
     "I have taught high-school biology for nine years and want to move into UX research. I have no design "
     "degree. What skills transfer, what should I learn first, and how would you structure the next six months "
     "if I can study about ten hours per week?"),
    ("chat-sky-color", "chat",
     "Explain to a curious 12-year-old why the sky is blue during the day but red and orange at sunset. "
     "Use one simple experiment they can do at home with a glass of water and a flashlight."),
    ("chat-houseplants", "chat",
     "My apartment faces north and gets little direct light. My pothos is fine but my fiddle-leaf fig drops leaves "
     "and my basil is leggy. What is likely going wrong with each plant, and what practical changes would help?"),
    ("chat-index-etf", "chat",
     "What is the practical difference between a traditional index mutual fund and an ETF that tracks the same "
     "index? Cover costs, taxes in a US taxable account, trading, and minimum investments, and say who should "
     "prefer each one."),
    # ---- math ----
    ("math-trains", "math",
     "A train leaves City A at 9:00 traveling toward City B at 72 km/h. A second train leaves City B at 9:40 "
     "traveling toward City A at 88 km/h. The cities are 340 km apart. At what time do the trains meet, and how "
     "far from City A? Solve step by step."),
    ("math-dice", "math",
     "Step by step: what is the probability of rolling at least one six with two fair dice? With three dice? "
     "How many dice do you need before the probability of at least one six exceeds 90%?"),
    ("math-mortgage", "math",
     "A family borrows $380,000 at a fixed 6.25% annual rate for 30 years with monthly payments. Derive the "
     "monthly payment formula, compute the payment, and compute how much total interest they pay. Then estimate "
     "how many months they save if they pay an extra $300 per month."),
    ("math-ladder", "math",
     "A 5 m ladder leans against a vertical wall. The bottom slides away from the wall at 0.4 m/s. How fast is "
     "the top sliding down when the bottom is 3 m from the wall? Show the related-rates setup and every step."),
    ("math-mixture", "math",
     "A chemist has a 15% saline solution and a 40% saline solution. How many liters of each must she mix to "
     "get 25 liters of a 28% solution? Solve with a system of equations, then check the answer."),
    # ---- Chinese ----
    ("zh-essay-autumn", "zh",
     "请写一篇约400字的散文，题目是《秋天回老家》，要求有具体的场景细节（比如院子、饭菜、亲人的对话），"
     "情感真挚但不煽情，结尾留有余味。"),
    ("zh-south-cold", "zh",
     "为什么很多人觉得中国南方冬天比北方更冷？请从湿度、导热、室内供暖和人体感受几个方面解释，"
     "并给出南方家庭冬天保暖的实用建议。"),
    ("zh-career-advice", "zh",
     "我是一名刚毕业的后端程序员，进了一家中等规模的互联网公司。请给我分点的职业建议："
     "前两年应该重点提升哪些能力，如何和导师、产品经理相处，以及怎样避免只做重复的增删改查工作。"),
    ("zh-quantum", "zh",
     "请用通俗的语言向高中生介绍什么是量子纠缠，举一个生活中的类比，然后明确指出这个类比在哪些地方不准确。"),
    ("zh-poem-rain", "zh",
     "请写一首七言绝句，主题是江南春雨，然后逐句解释你用了哪些意象和修辞，以及想表达的情绪。"),
]

# ---- long prompt generators (deterministic, seeded) ----

_ENTITIES = ["invoice", "shipment", "sensor", "customer", "ticket", "warehouse", "payment", "route",
             "subscription", "device", "order", "employee", "vendor", "claim", "lease", "batch", "meter",
             "carrier", "refund", "coupon", "station", "patient", "booking", "parcel", "account", "contract"]
_FIELDS = ["amount", "weight", "status", "region", "priority", "created_at", "due_date", "score", "latency",
           "temperature", "quantity", "discount", "rating", "balance", "voltage", "distance", "duration",
           "tax_rate", "capacity", "owner_id", "currency", "label", "version", "retries"]
# Verbs per template index in _code_function, so a function name matches what it does.
_VERBS = [("summarize", "total", "aggregate"), ("validate", "check", "verify"), ("export", "write", "dump"),
          ("cache",), ("fetch", "pull", "download"), ("bucket", "group", "partition"),
          ("transition", "advance", "next_state"), ("smooth", "rolling_mean", "moving_average"),
          ("normalize", "clean", "canonicalize"), ("rank", "top", "select_top"), ("reconcile", "diff", "compare"),
          ("load", "query", "read_changed")]


def _code_function(rng, used):
    """Return one Python function or class built from a random template."""
    t = rng.randrange(len(_VERBS))
    while True:
        ent, fld, fld2 = rng.choice(_ENTITIES), rng.choice(_FIELDS), rng.choice(_FIELDS)
        name = "%s_%s_%s" % (rng.choice(_VERBS[t]), ent, fld)
        if name not in used and fld != fld2:
            used.add(name)
            break
    k = rng.randint(2, 97)
    f = round(rng.uniform(0.05, 3.5), 3)
    if t == 0:
        return ('def %s(rows):\n    """Sum %s.%s per %s, ignoring rows without a %s."""\n'
                '    totals = {}\n    for row in rows:\n        key = row.get("%s")\n'
                '        if key is None:\n            continue\n'
                '        totals[key] = totals.get(key, 0) + float(row.get("%s", 0)) * %s\n'
                '    return totals\n') % (name, ent, fld, fld2, fld2, fld2, fld, f)
    if t == 1:
        return ('def %s(record):\n    """Validate a %s record before it is stored."""\n'
                '    errors = []\n    if "%s" not in record:\n        errors.append("missing %s")\n'
                '    elif not isinstance(record["%s"], (int, float)):\n        errors.append("%s must be numeric")\n'
                '    elif record["%s"] < 0 or record["%s"] > %d:\n        errors.append("%s out of range 0..%d")\n'
                '    if record.get("%s") in ("", None):\n        errors.append("%s is required")\n'
                '    return errors\n') % (name, ent, fld, fld, fld, fld, fld, fld, k * 100, fld, k * 100,
                                         fld2, fld2)
    if t == 2:
        return ('def %s(path, rows):\n    """Write %s rows to a CSV file at path (performs file I/O)."""\n'
                '    import csv\n    with open(path, "w", newline="", encoding="utf-8") as fh:\n'
                '        writer = csv.writer(fh)\n        writer.writerow(["id", "%s", "%s"])\n'
                '        for r in rows:\n            writer.writerow([r["id"], r.get("%s"), r.get("%s")])\n'
                '    return len(rows)\n') % (name, ent, fld, fld2, fld, fld2)
    if t == 3:
        cls = "".join(p.capitalize() for p in (ent, fld, "cache"))
        if cls in used:
            cls += str(k)
        used.add(cls)
        d = "_%s_by_%s" % (ent, fld)
        return ('class %s:\n    """LRU cache of %s lookups keyed by %s, max %d entries."""\n\n'
                '    def __init__(self, loader, max_items=%d):\n        from collections import OrderedDict\n'
                '        self._loader = loader\n        self._max = max_items\n        self.%s = OrderedDict()\n\n'
                '    def get(self, %s):\n        if %s in self.%s:\n            self.%s.move_to_end(%s)\n'
                '            return self.%s[%s]\n        value = self._loader(%s)\n        self.%s[%s] = value\n'
                '        if len(self.%s) > self._max:\n            self.%s.popitem(last=False)\n'
                '        return value\n') % (cls, ent, fld, k * 8, k * 8, d, fld, fld, d, d, fld, d, fld, fld,
                                            d, fld, d, d)
    if t == 4:
        return ('def %s(client, %s_id, attempts=%d):\n    """Fetch a %s over HTTP with retries (performs network I/O)."""\n'
                '    import time\n    delay = %s\n    for i in range(attempts):\n'
                '        resp = client.get("/api/%ss/%%s" %% %s_id, timeout=%d)\n'
                '        if resp.status_code == 200:\n            return resp.json().get("%s")\n'
                '        if resp.status_code not in (429, 502, 503):\n            break\n'
                '        time.sleep(delay * (2 ** i))\n    return None\n') % (
                    name, ent, (k % 5) + 2, ent, f, ent, ent, (k % 9) + 3, fld)
    if t == 5:
        return ('def %s(items, bucket_days=%d):\n    """Group %s items into %%d-day buckets by %s."""\n'
                '    import datetime as _dt\n    out = {}\n    for it in items:\n'
                '        day = _dt.date.fromisoformat(it["%s"][:10])\n'
                '        start = day - _dt.timedelta(days=day.toordinal() %% bucket_days)\n'
                '        out.setdefault(start.isoformat(), []).append(it)\n    return out\n') % (
                    name, (k % 13) + 2, ent, fld, fld)
    if t == 6:
        states = rng.sample(["draft", "open", "pending", "approved", "rejected", "shipped", "closed",
                             "paused", "active", "expired"], 4)
        return ('def %s(current, event):\n    """Next state of a %s for an event, or ValueError."""\n'
                '    table = {\n        ("%s", "submit"): "%s",\n        ("%s", "approve"): "%s",\n'
                '        ("%s", "cancel"): "%s",\n        ("%s", "reopen"): "%s",\n    }\n'
                '    try:\n        return table[(current, event)]\n    except KeyError:\n'
                '        raise ValueError("bad transition %%s -> %%s" %% (current, event))\n') % (
                    name, ent, states[0], states[1], states[1], states[2], states[1], states[3],
                    states[3], states[0])
    if t == 7:
        return ('def %s(values, window=%d):\n    """Moving average of %s %s values over a sliding window."""\n'
                '    if window <= 0:\n        raise ValueError("window must be positive")\n'
                '    out, acc = [], 0.0\n    for i, v in enumerate(values):\n        acc += v\n'
                '        if i >= window:\n            acc -= values[i - window]\n'
                '        out.append(acc / min(i + 1, window))\n    return out\n') % (name, (k % 11) + 2, ent, fld)
    if t == 8:
        return ('def %s(text):\n    """Normalize a free-text %s %s field."""\n    import re\n'
                '    s = text.strip().lower()\n    s = re.sub(r"[^a-z0-9%s ]+", "", s)\n'
                '    s = re.sub(r"\\s+", " ", s)\n    return s[:%d]\n') % (
                    name, ent, fld, rng.choice(["_", "-", "."]), k + 20)
    if t == 9:
        return ('def %s(entries, k=%d):\n    """Return the k %s entries with the highest %s, stable on ties."""\n'
                '    import heapq\n    return heapq.nlargest(k, entries, key=lambda e: (e.get("%s", 0), -e["id"]))\n') % (
                    name, (k % 7) + 3, ent, fld, fld)
    if t == 10:
        return ('def %s(a, b):\n    """Reconcile two %s ledgers by id; report %s mismatches above %s."""\n'
                '    index = {x["id"]: x for x in b}\n    diffs = []\n    for x in a:\n'
                '        y = index.get(x["id"])\n        if y is None:\n            diffs.append((x["id"], "missing"))\n'
                '        elif abs(x["%s"] - y["%s"]) > %s:\n            diffs.append((x["id"], x["%s"] - y["%s"]))\n'
                '    return diffs\n') % (name, ent, fld, f, fld, fld, f, fld, fld)
    return ('def %s(conn, since):\n    """Load %s rows changed since a timestamp from the database (performs I/O)."""\n'
            '    cur = conn.cursor()\n    cur.execute(\n        "SELECT id, %s, %s FROM %ss WHERE updated_at >= %%s ORDER BY id LIMIT %d",\n'
            '        (since,),\n    )\n    return [dict(zip(("id", "%s", "%s"), r)) for r in cur.fetchall()]\n') % (
                name, ent, fld, fld2, ent, k * 50, fld, fld2)


_BUGGY_FN = (
    'def apply_late_fee(invoice, today):\n'
    '    """Add a 2% late fee per full week overdue, capped at 10%."""\n'
    '    overdue_days = (today - invoice["due_date"]).days\n'
    '    weeks = overdue_days // 7\n'
    '    fee_rate = min(0.02 * weeks, 0.10)\n'
    '    if overdue_days > 0:\n'
    '        invoice["amount"] = invoice["amount"] * fee_rate\n'
    '    return invoice\n')


def build_long_code(target_tokens, seed, chars_per_token=3.6):
    rng = random.Random(seed)
    used = set()
    parts = ['"""billing_core.py - internal helpers for the billing and logistics service."""\n',
             "import logging\n\nlog = logging.getLogger(__name__)\n"]
    target_chars = int(target_tokens * chars_per_token)
    size = sum(len(p) for p in parts)
    insert_at = None
    while size < target_chars:
        fn = _code_function(rng, used)
        parts.append(fn)
        size += len(fn) + 2
        if insert_at is None and size > target_chars * 0.55:
            parts.append(_BUGGY_FN)
            insert_at = len(parts)
            size += len(_BUGGY_FN) + 2
    code = "\n\n".join(parts)
    question = ("You are reviewing the Python module below.\n\n```python\n%s\n```\n\n"
                "Questions:\n1. List every function or method in this module that performs file, network or "
                "database I/O.\n2. The function `apply_late_fee` has a bug. Explain it and give a fixed version.\n"
                "3. Suggest two refactorings that would make the module easier to test.") % code
    return question


_CITIES = ["Arlowen", "Briscombe", "Calderwick", "Dunmara", "Elsworth", "Fenhollow", "Garrowby", "Halston",
           "Iverbridge", "Jessamine", "Kirkwell", "Lowmoor", "Marrowgate", "Northcliff", "Oakhaven",
           "Pellingham", "Quarrystone", "Redmere", "Saltcombe", "Thornbury", "Ulverholt", "Valewood",
           "Westerly", "Yarrowfield", "Ashgrove", "Bellmont", "Corrigan Bay", "Drayford", "Eastmarch",
           "Fallowby", "Glenshire", "Highcross", "Ironmouth", "Juniper Falls", "Kestrel Point", "Larkspur",
           "Millbrook", "Nethercott", "Orchard Hill", "Pinecrest", "Ravensholm", "Stonebridge"]
_MEASURES = ["metered every household connection", "repaired leaking trunk mains", "introduced tiered tariffs",
             "constructed a stormwater capture basin", "subsidized low-flow fixtures", "started recycling treated "
             "wastewater for parks", "signed a transfer agreement with a neighboring utility", "dredged its "
             "main reservoir", "launched a school conservation program", "installed pressure management valves",
             "drilled monitoring boreholes", "restored upstream wetlands", "banned daytime lawn irrigation",
             "offered rebates for rainwater tanks", "replaced lead service lines", "digitized meter reading"]
_OPENERS = ["%s, a %s town of about %s residents, relies on %s.",
            "With roughly %s people, %s is a %s community whose supply comes from %s.",
            "The %s municipality of %s (population near %s) draws water from %s.",
            "%s has around %s inhabitants and, being %s, depends mainly on %s."]
_TERRAIN = ["coastal", "upland", "river-valley", "plains", "lakeside", "former mining", "market"]
_SOURCES = ["a single upland reservoir", "two linked reservoirs", "a river intake and a small dam",
            "groundwater from a chalk aquifer", "a mix of boreholes and imported bulk water",
            "a desalination plant built in 2019", "a glacial lake via a 30 km pipeline"]
_RAIN = ["Annual rainfall averaged %d mm over the last decade, %s the national mean.",
         "Over the past ten years it received about %d mm of rain per year, which is %s the national mean.",
         "Rain gauges recorded a ten-year average of %d mm, %s the national figure."]
_CAP = ["Storage capacity stands at %.1f million cubic meters.",
        "The utility can hold %.1f million cubic meters in storage.",
        "Total usable storage is %.1f million cubic meters."]
_EVENT = ["In %d the town declared a drought emergency after storage fell to %d%%.",
          "A dry summer in %d pushed storage down to %d%% and triggered hosepipe restrictions.",
          "Storage dipped to %d%% in %d, the lowest level since records began.",
          "Leakage was estimated at %d%% of supply in %d before repairs began."]
_CLOSERS = ["Officials in %s say the next priority is %s.", "The %s council's ten-year plan focuses on %s.",
            "Residents of %s surveyed in 2025 ranked %s as the most useful next step.",
            "Engineers working for %s argue that %s would give the best return per dollar."]


def build_long_article(target_tokens, seed, chars_per_token=4.4):
    rng = random.Random(seed)
    cities = list(_CITIES)
    rng.shuffle(cities)
    paras = ["Regional Water Resilience Review\n\nThis review summarizes how individual towns in the region "
             "manage water supply, storage and demand. Figures are from utility filings."]
    target_chars = int(target_tokens * chars_per_token)
    size = len(paras[0])
    i = 0
    while size < target_chars:
        base = cities[i % len(cities)]
        city = base if i < len(cities) else "%s %s" % (rng.choice(["North", "South", "Upper", "Lower", "Old"]), base)
        i += 1
        pop = rng.randrange(8, 420) * 1000
        op = rng.choice(_OPENERS)
        terrain, src = rng.choice(_TERRAIN), rng.choice(_SOURCES)
        if op.startswith("%s, a"):
            s1 = op % (city, terrain, "{:,}".format(pop), src)
        elif op.startswith("With"):
            s1 = op % ("{:,}".format(pop), city, terrain, src)
        elif op.startswith("The"):
            s1 = op % (terrain, city, "{:,}".format(pop), src)
        else:
            s1 = op % (city, "{:,}".format(pop), terrain, src)
        rain = rng.randrange(380, 1900)
        s2 = rng.choice(_RAIN) % (rain, "above" if rain > 900 else "below")
        s3 = rng.choice(_CAP) % (pop * rng.uniform(40, 900) / 1e6)
        ev = rng.choice(_EVENT)
        yr, pct = rng.randrange(2011, 2026), rng.randrange(9, 41)
        s4 = ev % ((pct, yr) if ev.startswith(("Storage dipped", "Leakage")) else (yr, pct))
        ms = rng.sample(_MEASURES, rng.randint(2, 3))
        s5 = "Since %d, %s has %s and %s." % (yr, city, ", ".join(ms[:-1]), ms[-1])
        nxt = rng.choice([m for m in _MEASURES if m not in ms]).replace("ed ", "ing ", 1)
        s6 = rng.choice(_CLOSERS) % (city, nxt)
        para = " ".join([s1, s2, s3, s4, s5, s6])
        paras.append(para)
        size += len(para) + 2
    article = "\n\n".join(paras)
    return ("Read the report below and answer the question after it.\n\n%s\n\nQuestion: Using the population "
            "and storage figures, which three towns have the lowest storage per resident? For each, list the "
            "measures it adopted, and then say which single measure you would recommend to all three and why. "
            "Show your calculation briefly.") % article


def build_prompts(include_long, seed):
    prompts = [{"id": pid, "group": grp, "text": txt} for pid, grp, txt in SHORT_PROMPTS]
    if include_long:
        prompts += [
            {"id": "long-code-4k", "group": "long", "text": build_long_code(4096, seed + 1)},
            {"id": "long-article-4k", "group": "long", "text": build_long_article(4096, seed + 2)},
            {"id": "long-code-8k", "group": "long", "text": build_long_code(8192, seed + 3)},
            {"id": "long-article-8k", "group": "long", "text": build_long_article(8192, seed + 4)},
        ]
    for p in prompts:
        p["chars"] = len(p["text"])
        p["est_tokens"] = estimate_tokens(p["text"])
    # Interleave groups (code, chat, math, zh, long, code, ...) so every run mixes kinds and lengths.
    groups = []
    for p in prompts:
        if p["group"] not in groups:
            groups.append(p["group"])
    queues = [[p for p in prompts if p["group"] == g] for g in groups]
    mixed = []
    while any(queues):
        for q in queues:
            if q:
                mixed.append(q.pop(0))
    return mixed


def estimate_tokens(text):
    """Rough token estimate (no tokenizer in stdlib): CJK ~1.4 chars/token, other ~3.8 chars/token."""
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef")
    return int(cjk / 1.4 + (len(text) - cjk) / 3.8) + 8


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def parse_base(url):
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https"):
        raise SystemExit("unsupported URL scheme: %s" % url)
    return u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80), u.path.rstrip("/")


def get_json(base, path, timeout=3.0, api_key=None):
    req = urllib.request.Request(base.rstrip("/") + path)
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_chat(args, prompt, t0):
    """Send one streaming chat request. Returns a row dict; times are seconds since t0."""
    scheme, host, port, prefix = parse_base(args.url)
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt["text"]}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.seed_param is not None:
        body["seed"] = args.seed_param
    if args.draft != "default":
        body["draft"] = args.draft == "on"
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    row = {"prompt_id": prompt["id"], "group": prompt["group"], "prompt_chars": prompt["chars"],
           "prompt_est_tokens": prompt["est_tokens"], "error": None, "finish_reason": None,
           "prompt_tokens": None, "cached_tokens": None, "completion_tokens": None, "server_timings": None,
           "chunk_t": [], "content": "", "reasoning_content": ""}
    content, reasoning = [], []
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=args.timeout)
    row["t_send"] = time.monotonic() - t0
    try:
        conn.request("POST", prefix + "/v1/chat/completions", json.dumps(body).encode("utf-8"), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            row["error"] = "HTTP %d: %s" % (resp.status, resp.read(500).decode("utf-8", "replace"))
            return row
        while True:
            line = resp.readline()
            if not line:
                break
            now = time.monotonic() - t0
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                ev = json.loads(payload.decode("utf-8"))
            except ValueError:
                continue
            if "error" in ev:
                row["error"] = "SSE error: %s" % json.dumps(ev["error"])[:300]
                continue
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                c, rc = delta.get("content"), delta.get("reasoning_content")
                if c or rc:
                    row["chunk_t"].append(round(now, 4))
                    if c:
                        content.append(c)
                    if rc:
                        reasoning.append(rc)
                if ch.get("finish_reason"):
                    row["finish_reason"] = ch["finish_reason"]
            if ev.get("usage"):
                u = ev["usage"]
                row["prompt_tokens"] = u.get("prompt_tokens")
                row["completion_tokens"] = u.get("completion_tokens")
                row["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            if ev.get("timings"):
                row["server_timings"] = ev["timings"]
    except (OSError, http.client.HTTPException) as e:
        row["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        row["t_end"] = time.monotonic() - t0
        conn.close()
        row["content"] = "".join(content)
        row["reasoning_content"] = "".join(reasoning)
        finalize_row(row)
    return row


def finalize_row(row):
    ct = row["chunk_t"]
    row["n_chunks"] = len(ct)
    if row["completion_tokens"] is not None:
        row["token_source"] = "usage"
        toks = row["completion_tokens"]
    else:
        row["token_source"] = "sse_chunks"
        toks = len(ct)
    row["tokens"] = toks
    row["t_first"] = ct[0] if ct else None
    row["t_last"] = ct[-1] if ct else None
    row["ttft_s"] = (ct[0] - row["t_send"]) if ct else None
    row["decode_s"] = (ct[-1] - ct[0]) if len(ct) > 1 else None
    # decode tokens exclude the first token (it comes out of prefill), as the server does.
    row["decode_tokens"] = max(0, toks - 1)
    row["decode_tps"] = (row["decode_tokens"] / row["decode_s"]) if row["decode_s"] else None
    st = row["server_timings"] or {}
    row["server_decode_tps"] = st.get("predicted_per_second")
    row["draft_proposed"] = st.get("draft_proposed")
    row["draft_accepted"] = st.get("draft_accepted")


# ---------------------------------------------------------------------------
# Status poller
# ---------------------------------------------------------------------------

STATUS_KEYS = ("last_total_decode_tps", "last_stream_decode_tps", "last_decode_ways", "dspark_accept_rate",
               "dspark_drafted", "dspark_accepted", "active_requests", "queued_requests", "max_context_tokens",
               "gpu_util_pct", "gpu_power_w")


class StatusPoller(threading.Thread):
    def __init__(self, base, t0, interval, api_key):
        threading.Thread.__init__(self, daemon=True)
        self.base, self.t0, self.interval, self.api_key = base, t0, interval, api_key
        self.samples, self.errors = [], []
        self.stop_ev = threading.Event()

    def poll_once(self):
        t = time.monotonic() - self.t0
        try:
            st = get_json(self.base, "/api/status", timeout=max(1.0, self.interval * 2), api_key=self.api_key)
            s = {"t": round(t, 3)}
            s.update({k: st.get(k) for k in STATUS_KEYS})
            self.samples.append(s)
            return st
        except Exception as e:  # noqa: BLE001 - record any poll failure, never stop the benchmark
            self.errors.append({"t": round(t, 3), "error": "%s: %s" % (type(e).__name__, e)})
            return None

    def run(self):
        while not self.stop_ev.is_set():
            t_next = time.monotonic() + self.interval
            self.poll_once()
            self.stop_ev.wait(max(0.0, t_next - time.monotonic()))


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def run_concurrent(args, prompts, t0):
    lock = threading.Lock()
    cursor = [0]
    rows = []

    def worker(stream_id):
        for rnd in range(args.rounds):
            with lock:
                p = prompts[cursor[0] % len(prompts)]
                cursor[0] += 1
            row = stream_chat(args, p, t0)
            row["stream"], row["round"] = stream_id, rnd
            with lock:
                rows.append(row)
            if not args.quiet:
                print("  stream %d round %d %-18s tok=%-4s ttft=%s tps=%s%s" % (
                    stream_id, rnd, p["id"], row["tokens"], fmt(row["ttft_s"], 2), fmt(row["decode_tps"], 1),
                    "  ERROR " + row["error"] if row["error"] else ""), flush=True)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.ways)]
    for i, th in enumerate(threads):
        th.start()
        if args.stagger > 0 and i + 1 < len(threads):
            time.sleep(args.stagger)
    for th in threads:
        th.join()
    rows.sort(key=lambda r: r["t_send"])
    return rows


def run_check_exact(args, prompts, t0):
    rows, checks = [], []
    for p in prompts:
        pair = []
        for rep in range(2):
            row = stream_chat(args, p, t0)
            row["stream"], row["round"], row["repeat"] = 0, len(rows), rep
            rows.append(row)
            pair.append(row)
        a, b = pair
        ta = a["reasoning_content"] + "\x00" + a["content"]
        tb = b["reasoning_content"] + "\x00" + b["content"]
        same = (ta == tb) and not a["error"] and not b["error"]
        diff_at = None
        if ta != tb:
            diff_at = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        checks.append({"prompt_id": p["id"], "identical": same, "first_diff_char": diff_at,
                       "tokens": [a["tokens"], b["tokens"]], "finish": [a["finish_reason"], b["finish_reason"]],
                       "errors": [a["error"], b["error"]]})
        if not args.quiet:
            print("  %-18s %s tok=%s/%s%s" % (p["id"], "IDENTICAL" if same else "DIFFERENT", a["tokens"],
                                              b["tokens"], "" if diff_at is None else " first_diff_char=%d" % diff_at),
                  flush=True)
    return rows, checks


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def fmt(v, nd=1):
    return "-" if v is None else ("%.*f" % (nd, v))


def stats(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "p90": None}
    return {"n": len(vals), "mean": statistics.mean(vals), "median": statistics.median(vals),
            "min": vals[0], "max": vals[-1], "p90": vals[min(len(vals) - 1, int(round(0.9 * (len(vals) - 1))))]}


def full_way_intervals(rows, ways):
    """Time intervals where `ways` requests are all in their decode phase (first..last token)."""
    ev = []
    for r in rows:
        if r["decode_s"]:
            ev.append((r["t_first"], 1))
            ev.append((r["t_last"], -1))
    ev.sort(key=lambda e: (e[0], e[1]))
    out, active, start = [], 0, None
    for t, d in ev:
        active += d
        if active >= ways and start is None:
            start = t
        elif active < ways and start is not None:
            if t > start:
                out.append((start, t))
            start = None
    return out


def weighted_chunks(rows):
    """(time, decode tokens) per SSE chunk; the first chunk is not counted, the rest share decode_tokens."""
    pts = []
    for r in rows:
        ct = r["chunk_t"]
        if len(ct) > 1 and r["decode_tokens"]:
            w = r["decode_tokens"] / (len(ct) - 1)
            pts.extend((t, w) for t in ct[1:])
    pts.sort()
    return pts


def summarize(args, rows, poller, status0, status1, wall_s):
    ok = [r for r in rows if not r["error"] and r["tokens"]]
    summary = {
        "requests": len(rows), "ok": len(ok), "failed": len(rows) - len(ok),
        "token_source": sorted(set(r["token_source"] for r in rows)),
        "wall_s": wall_s,
        "completion_tokens_total": sum(r["tokens"] for r in ok),
        "decode_tokens_total": sum(r["decode_tokens"] for r in ok),
        "ttft_s": stats(r["ttft_s"] for r in ok),
        "per_request_decode_tps": stats(r["decode_tps"] for r in ok),
        "per_request_server_decode_tps": stats(r["server_decode_tps"] for r in ok),
        "prompt_tokens": stats(r["prompt_tokens"] for r in ok),
        "finish_reasons": {},
    }
    for r in rows:
        k = r["finish_reason"] or ("error" if r["error"] else "none")
        summary["finish_reasons"][k] = summary["finish_reasons"].get(k, 0) + 1
    dec = [r for r in ok if r["decode_s"]]
    if dec:
        w0, w1 = min(r["t_first"] for r in dec), max(r["t_last"] for r in dec)
        summary["run_decode_window_s"] = w1 - w0
        summary["run_aggregate_decode_tps"] = (sum(r["decode_tokens"] for r in dec) / (w1 - w0)) if w1 > w0 else None
    pts = weighted_chunks(ok)
    ivs = full_way_intervals(ok, args.ways)
    span = sum(b - a for a, b in ivs)
    toks = 0.0
    j = 0
    for a, b in ivs:
        while j < len(pts) and pts[j][0] <= a:
            j += 1
        k = j
        while k < len(pts) and pts[k][0] <= b:
            toks += pts[k][1]
            k += 1
    summary["full_way"] = {"ways": args.ways, "intervals": len(ivs), "window_s": span,
                           "decode_tokens": toks, "aggregate_decode_tps": (toks / span) if span > 0 else None}
    # Per-step concurrent sum: fixed bins fully inside a full-way interval; sum of all streams' tokens / bin.
    bins = []
    bw = args.bin_sec
    for a, b in ivs:
        t = a
        while t + bw <= b:
            bins.append((t, t + bw))
            t += bw
    sums = []
    j = 0
    for a, b in bins:
        while j < len(pts) and pts[j][0] <= a:
            j += 1
        s, k = 0.0, j
        while k < len(pts) and pts[k][0] <= b:
            s += pts[k][1]
            k += 1
        sums.append(s / bw)
    summary["step_concurrent_sum_tps"] = dict(stats(sums), bin_s=bw)
    # Dashboard (/api/status) samples during the run.
    run0 = min((r["t_send"] for r in rows), default=0.0)
    run1 = max((r["t_end"] for r in rows), default=0.0)
    samp = [s for s in poller.samples if run0 <= s["t"] <= run1]
    at_n = [s for s in samp if s.get("last_decode_ways") == args.ways]
    at_n_active = [s for s in at_n if (s.get("active_requests") or 0) >= args.ways]
    dash = {
        "samples_total": len(poller.samples), "samples_in_run": len(samp), "poll_errors": len(poller.errors),
        "samples_ways_eq_n": len(at_n),
        "last_total_decode_tps_ways_eq_n": stats(s.get("last_total_decode_tps") for s in at_n),
        "last_stream_decode_tps_ways_eq_n": stats(s.get("last_stream_decode_tps") for s in at_n),
        "samples_ways_eq_n_and_active_ge_n": len(at_n_active),
        "last_total_decode_tps_ways_eq_n_active_ge_n": stats(s.get("last_total_decode_tps") for s in at_n_active),
        "dspark_accept_rate_cumulative_end": (status1 or {}).get("dspark_accept_rate"),
    }
    if status0 and status1:
        dd = (status1.get("dspark_drafted") or 0) - (status0.get("dspark_drafted") or 0)
        da = (status1.get("dspark_accepted") or 0) - (status0.get("dspark_accepted") or 0)
        dash["dspark_run_drafted"], dash["dspark_run_accepted"] = dd, da
        dash["dspark_run_accept_rate"] = (da / dd) if dd > 0 else None
    pd = sum(r["draft_proposed"] or 0 for r in ok)
    pa = sum(r["draft_accepted"] or 0 for r in ok)
    dash["per_request_draft_accept_rate"] = (pa / pd) if pd else None
    summary["dashboard"] = dash
    return summary


def print_summary(args, summary, checks):
    s = summary
    print("\n=== bench_realistic summary ===")
    print("mode=%s ways=%d rounds=%d max_tokens=%d temperature=%s draft=%s long=%s" % (
        "check-exact" if args.check_exact else "concurrent", args.ways, args.rounds, args.max_tokens,
        args.temperature, args.draft, args.long))
    print("requests %d ok %d failed %d  wall %.1f s  completion tokens %d  token_source=%s" % (
        s["requests"], s["ok"], s["failed"], s["wall_s"], s["completion_tokens_total"], ",".join(s["token_source"])))
    print("TTFT s: median %s  mean %s  p90 %s" % (fmt(s["ttft_s"]["median"], 3), fmt(s["ttft_s"]["mean"], 3),
                                                  fmt(s["ttft_s"]["p90"], 3)))
    print("per-request decode tok/s (client): median %s  mean %s  min %s  (server timings median %s)" % (
        fmt(s["per_request_decode_tps"]["median"]), fmt(s["per_request_decode_tps"]["mean"]),
        fmt(s["per_request_decode_tps"]["min"]), fmt(s["per_request_server_decode_tps"]["median"])))
    print("aggregate decode tok/s: whole run %s (window %s s)  |  all-%d-ways window %s (%s s)  |  "
          "per-%ss-step concurrent sum mean %s median %s (n=%d)" % (
              fmt(s.get("run_aggregate_decode_tps")), fmt(s.get("run_decode_window_s")), args.ways,
              fmt(s["full_way"]["aggregate_decode_tps"]), fmt(s["full_way"]["window_s"]),
              fmt(args.bin_sec, 1), fmt(s["step_concurrent_sum_tps"]["mean"]),
              fmt(s["step_concurrent_sum_tps"]["median"]), s["step_concurrent_sum_tps"]["n"]))
    d = s["dashboard"]
    lt = d["last_total_decode_tps_ways_eq_n"]
    print("dashboard last_total_decode_tps while ways==%d: median %s mean %s (n=%d of %d in-run samples, "
          "%d poll errors)" % (args.ways, fmt(lt["median"]), fmt(lt["mean"]), lt["n"], d["samples_in_run"],
                               d["poll_errors"]))
    print("DSpark accept rate: this run %s  per-request %s  cumulative %s" % (
        fmt(d.get("dspark_run_accept_rate"), 3), fmt(d.get("per_request_draft_accept_rate"), 3),
        fmt(d.get("dspark_accept_rate_cumulative_end"), 3)))
    if checks is not None:
        same = sum(1 for c in checks if c["identical"])
        print("check-exact: %d/%d prompts identical" % (same, len(checks)))
        for c in checks:
            if not c["identical"]:
                print("  DIFFERENT %s first_diff_char=%s tokens=%s errors=%s" % (
                    c["prompt_id"], c["first_diff_char"], c["tokens"], c["errors"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("INK4060_URL", "http://100.98.114.39:18080"))
    ap.add_argument("--api-key", default=os.environ.get("INK4060_API_KEY"), help="or env INK4060_API_KEY")
    ap.add_argument("--model", default="ink4060")
    ap.add_argument("--ways", type=int, default=4, help="concurrent streams, 1..4")
    ap.add_argument("--rounds", type=int, default=2, help="requests per stream")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (server argmax)")
    ap.add_argument("--seed-param", type=int, default=None, help="send this 'seed' (only matters if temperature>0)")
    ap.add_argument("--draft", choices=("default", "on", "off"), default="default",
                    help="DSpark speculative decode: server default, or force on/off per request")
    ap.add_argument("--reasoning-effort", default=None, help="pass reasoning_effort (server default is 'none')")
    ap.add_argument("--long", action="store_true", help="add ~4K and ~8K token prompts (code file, report)")
    ap.add_argument("--groups", default=None, help="comma list to keep: code,chat,math,zh,long")
    ap.add_argument("--prompt-seed", type=int, default=4060, help="seed for prompt order and long-prompt content")
    ap.add_argument("--shuffle", action="store_true", help="shuffle prompt order with --prompt-seed")
    ap.add_argument("--check-exact", action="store_true", help="each prompt twice, 1 way; compare outputs")
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between stream starts")
    ap.add_argument("--poll-interval", type=float, default=1.0)
    ap.add_argument("--bin-sec", type=float, default=1.0, help="step width for the concurrent-sum metric")
    ap.add_argument("--timeout", type=float, default=600.0, help="socket timeout per request")
    ap.add_argument("--out", default=None, help="JSON output path (default bench_realistic_<time>.json)")
    ap.add_argument("--list-prompts", action="store_true", help="print the prompt set and exit")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if not 1 <= args.ways <= 4:
        ap.error("--ways must be 1..4")
    if args.rounds < 1 or args.max_tokens < 1:
        ap.error("--rounds and --max-tokens must be >= 1")

    prompts = build_prompts(args.long, args.prompt_seed)
    if args.groups:
        keep = set(g.strip() for g in args.groups.split(","))
        prompts = [p for p in prompts if p["group"] in keep]
        if not prompts:
            ap.error("no prompts left after --groups")
    if args.shuffle:
        random.Random(args.prompt_seed).shuffle(prompts)
    if args.list_prompts:
        for p in prompts:
            print("%-18s %-5s chars=%-6d est_tokens=%d" % (p["id"], p["group"], p["chars"], p["est_tokens"]))
        return 0
    if args.check_exact:
        args.ways = 1

    t0 = time.monotonic()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    poller = StatusPoller(args.url, t0, args.poll_interval, args.api_key)
    status0 = poller.poll_once()
    if status0 is None:
        print("warning: /api/status not readable (%s); dashboard numbers will be missing" %
              poller.errors[-1]["error"], file=sys.stderr)
    else:
        mct = status0.get("max_context_tokens")
        too_big = [p["id"] for p in prompts if mct and p["est_tokens"] + args.max_tokens + 16 > mct]
        if too_big:
            print("warning: prompts may exceed max_context_tokens=%s: %s" % (mct, too_big), file=sys.stderr)
    poller.start()
    print("bench_realistic: %s  %d prompts  mode=%s ways=%d rounds=%d" % (
        args.url, len(prompts), "check-exact" if args.check_exact else "concurrent", args.ways, args.rounds),
        flush=True)
    t_run = time.monotonic()
    checks = None
    if args.check_exact:
        rows, checks = run_check_exact(args, prompts, t0)
    else:
        rows = run_concurrent(args, prompts, t0)
    wall_s = time.monotonic() - t_run
    poller.stop_ev.set()
    poller.join(timeout=5)
    status1 = poller.poll_once()

    summary = summarize(args, rows, poller, status0, status1, wall_s)
    if checks is not None:
        summary["check_exact"] = {"prompts": len(checks), "identical": sum(1 for c in checks if c["identical"]),
                                  "details": checks}
    result = {
        "tool": "bench_realistic.py", "started_utc": started_utc, "url": args.url,
        "config": {k: v for k, v in vars(args).items() if k != "api_key"},
        "sampling_note": "temperature=%s sent per request; server uses argmax when temperature<=0 "
                         "(greedy supported)" % args.temperature,
        "metric_notes": {
            "ttft_s": "request send -> first SSE chunk with content or reasoning_content",
            "decode_tps": "(completion_tokens - 1) / (last chunk time - first chunk time); matches the server formula",
            "run_aggregate_decode_tps": "sum decode tokens / (latest last token - earliest first token)",
            "full_way.aggregate_decode_tps": "decode tokens arriving while all N streams are decoding / that time; "
                                             "chunk tokens = (completion_tokens-1)/(chunks-1)",
            "step_concurrent_sum_tps": "per bin fully inside an all-N window: tokens of all streams / bin width",
            "dashboard": "last_total_decode_tps is a server 'last value' (avg per-stream lifetime tok/s x ways); "
                         "samples filtered to last_decode_ways == N within the run time",
        },
        "status_start": status0, "status_end": status1,
        "prompts": [{k: p[k] for k in ("id", "group", "chars", "est_tokens")} for p in prompts],
        "summary": summary, "rows": rows,
        "status_samples": poller.samples, "status_errors": poller.errors,
    }
    out = args.out or "bench_realistic_%s.json" % time.strftime("%Y%m%d_%H%M%S")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print_summary(args, summary, checks)
    print("JSON: %s" % os.path.abspath(out))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
