#!/usr/bin/env python3
"""Put the performance gate into a deploy postcheck script (text in, text out; standard library only).

The deploy package generator calls add_gate() on its postcheck.sh text. The hook runs
scripts/perf_gate_postcheck.sh against the server of the postcheck ($U) and writes into its output directory
($O). A gate FAIL goes into the rollback reasons (bash array "bad"); a gate that could not run goes into the
list for a person ("review"). The hook is put before the server-log / restart / failed-request checks, so that
these checks also cover the gate run.

  python3 scripts/perf_gate_hook.py postcheck.sh [repo]      (changes the file in place)
"""
import sys

ANCHOR = "# 4. server log since the bench start"
MARK = "# 3d. performance gate"


def hook(repo):
    return (MARK + " (scripts/perf_gate.py, limits: scripts/perf_gate_baseline.json): a FAIL is a rollback reason\n"
            "GATE_REPO=${GATE_REPO:-%s}\n"
            "bash $GATE_REPO/scripts/perf_gate_postcheck.sh $U $O/gate > $O/perf_gate.out 2>&1; grc=$?\n"
            "grep -E \"^(\\[gate\\]|PASS|FAIL|SKIP|PERF GATE)\" $O/perf_gate.out\n"
            "if [ $grc -eq 1 ]; then bad+=(\"perf gate FAIL: $(grep -c '^FAIL' $O/perf_gate.out) checks, see $O/perf_gate.out\")\n"
            "elif [ $grc -ne 0 ]; then review+=(\"perf gate did not run (rc $grc, see $O/perf_gate.out)\"); fi\n") % repo


def add_gate(postcheck_text, repo="/home/jolu/Workplace/ink4060"):
    """Returns the postcheck text with the gate hook. The text must have the anchor line one time and no hook."""
    if MARK in postcheck_text:
        raise ValueError("the postcheck text already has the gate hook")
    if postcheck_text.count(ANCHOR) != 1:
        raise ValueError("anchor line %r: %d times in the postcheck text" % (ANCHOR, postcheck_text.count(ANCHOR)))
    for need in ("bad=()", "review=()", "\nO=", "\nU="):
        if need not in postcheck_text:
            raise ValueError("the postcheck text does not set %r" % need)
    return postcheck_text.replace(ANCHOR, hook(repo) + ANCHOR)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not 1 <= len(argv) <= 2:
        print(__doc__); return 2
    with open(argv[0], newline="") as f:
        text = f.read()
    text = add_gate(text, *argv[1:])
    with open(argv[0], "w", newline="") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
