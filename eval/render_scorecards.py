#!/usr/bin/env python3
"""Render scorecards/README.md leaderboard directly from scorecards/*/*/latest.json."""

import json
import pathlib

from eval_common import SCORECARDS_DIR, load_hardware


def fmt(v, suffix=""):
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.1f}{suffix}" if abs(v) >= 100 else f"{v:.2f}{suffix}"
    return f"{v}{suffix}"


def http_cell(http: dict) -> str:
    """Multi-way cell: the hand-written summary, the old total, or the levels that bench_speed.py recorded."""
    if http.get("summary"):
        return http["summary"]
    if http.get("total_tps") is not None:
        return fmt(http.get("total_tps"), " tok/s")
    levels = sorted((int(k[1:]), v) for k, v in http.items() if k[:1] == "c" and k[1:].isdigit() and isinstance(v, dict))
    parts = [f"`{fmt(v.get('total_tps'))}` C={c}" for c, v in levels if v.get("total_tps") is not None]
    return (" / ".join(parts) + " HTTP") if parts else "--"


def quality_cell(card: dict) -> str:
    q = card["quality"]
    gate = q.get("gate_pass")
    if "levels" in q:
        # Level-by-level gate (check_quality.py, gate_ink4060): a failed level and a level that did not run are shown.
        bad = [f"{k} {v}" for k, v in sorted(q["levels"].items()) if not v.startswith("pass")]
        q_str = "**PASS**" if gate else ("**FAIL**" if gate is False else
                                         ("**PASS (partial)**" if q.get("gate_pass_partial") else "INCOMPLETE"))
        if bad:
            q_str += " (" + ", ".join(bad) + ")"
    else:
        q_str = "**PASS**" if gate else "PENDING"
    if q.get("delta_nll_vs_ref") is not None:
        q_str += f" (`dNLL {q['delta_nll_vs_ref']:+.4f}`)"
    n = sum(1 for k in (card.get("unsupported") or {}) if k.startswith("quality."))
    if n:
        q_str += f"; {n} parts not supported"
    return q_str


def main() -> int:
    hw_map = load_hardware()
    cards = []
    for p in sorted(SCORECARDS_DIR.glob("*/*/latest.json")):
        cards.append(json.loads(p.read_text(encoding="utf-8")))

    lines = [
        "# Maxout Scorecards Leaderboard",
        "",
        "Auto-generated from `scorecards/*/*/latest.json` by `python3 eval/render_scorecards.py`.",
        "",
        "## Cross-Engine Performance, Quality & Quantization Matrix",
        "",
        "| Engine | Hardware | Quant / KV | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Speculative 1-Way | Multi-Way / HTTP SSE | Quality Gate | Quant Fidelity |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in cards:
        eid = c["engine_id"]
        hw_id = c["hardware"]["device"]
        hw_name = hw_map.get(hw_id, {}).get("name", hw_id)
        qprof = c["artifact"].get("quant_profile") or "--"
        pp = c["speed"].get("pp_tps") or {}
        pp_str = f"`{fmt(pp.get('2048'))} -> {fmt(pp.get('65536'))}`"
        if pp.get("300000"):
            pp_str += f" (`{fmt(pp.get('300000'))}` @ 300K)"
        tg = c["speed"].get("tg_tps") or {}
        tg_str = f"`{fmt(tg.get('1way_d512'))} -> {fmt(tg.get('1way_d65536'))}`"
        spec = c["speed"].get("spec") or {}
        spec_str = spec.get("summary") or fmt(spec.get("eff_tps"), " tok/s")
        http = c["speed"].get("http") or {}
        multi_str = http_cell(http)
        q_str = quality_cell(c)
        qn = c["quant"]
        qf_parts = []
        if qn.get("kld") is not None:
            qf_parts.append(f"KLD `{qn['kld']:.4f}`")
        if qn.get("top1_agree") is not None:
            qf_parts.append(f"Top-1 `{qn['top1_agree']:.1f}%`")
        if qn.get("needle_pass"):
            qf_parts.append("Needle `PASS`")
        qf_str = " / ".join(qf_parts) if qf_parts else "--"
        lines.append(
            f"| [`{eid}`](../engines/{eid}/README.md) | {hw_name} | `{qprof}` | {pp_str} | {tg_str} | {spec_str} | {multi_str} | {q_str} | {qf_str} |"
        )

    lines.extend([
        "",
        "## History & Schema",
        "",
        "Each engine stores its authoritative latest snapshot at `scorecards/<hardware>/<model>/latest.json` "
        "and an append-only milestone log at `scorecards/<hardware>/<model>/history.jsonl`.",
        "",
    ])
    out = SCORECARDS_DIR / "README.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rendered {out} ({len(cards)} engines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
