#!/usr/bin/env python3
"""Strict contributor and commit-attribution guard for maxout.

Enforces an allowlist so only the repository owner identity can author or
commit changes, and rejects all Co-Authored-By / AI attribution trailers.
"""

import argparse
import os
import re
import subprocess
import sys
from typing import List, Tuple

ALLOWED_NAMES = {"lzsnolimit"}
ALLOWED_EMAILS = {
    "lzsnolimit@gmail.com",
    "3475931+lzsnolimit@users.noreply.github.com",
}

FORBIDDEN_MSG_PATTERNS = [
    (re.compile(r"(?im)^\s*co-authored-by\s*:"), "Co-Authored-By trailer is forbidden"),
    (re.compile(r"(?im)^\s*authored-by\s*:"), "Authored-By trailer is forbidden"),
    (re.compile(r"(?i)noreply@anthropic\.com"), "Anthropic/Claude attribution email is forbidden"),
    (re.compile(r"(?i)generated\s+with\s+.*claude"), "AI tool attribution is forbidden"),
    (re.compile(r"(?i)claude\s+code"), "Claude Code attribution is forbidden"),
]


def parse_ident(ident: str) -> Tuple[str, str]:
    m = re.match(r"^\s*(.*?)\s*<([^>]+)>", ident)
    if not m:
        return ident.strip(), ""
    return m.group(1).strip(), m.group(2).strip().lower()


def check_pair(role: str, name: str, email: str, ctx: str = "") -> List[str]:
    errs: List[str] = []
    prefix = f"[{ctx}] " if ctx else ""
    if name not in ALLOWED_NAMES:
        errs.append(
            f"{prefix}Blocked {role} name {name!r}; allowed: {sorted(ALLOWED_NAMES)}"
        )
    if email.lower() not in ALLOWED_EMAILS:
        errs.append(
            f"{prefix}Blocked {role} email {email!r}; allowed: {sorted(ALLOWED_EMAILS)}"
        )
    return errs


def check_message(msg: str, ctx: str = "") -> List[str]:
    errs: List[str] = []
    prefix = f"[{ctx}] " if ctx else ""
    for pat, reason in FORBIDDEN_MSG_PATTERNS:
        if pat.search(msg):
            errs.append(f"{prefix}Blocked commit message: {reason}")
    if any(ord(ch) > 127 for ch in msg):
        errs.append(f"{prefix}Blocked commit message: non-ASCII characters detected")
    return errs


def current_git_idents() -> List[str]:
    errs: List[str] = []
    for var, role in [("GIT_AUTHOR_IDENT", "author"), ("GIT_COMMITTER_IDENT", "committer")]:
        raw = subprocess.check_output(["git", "var", var], text=True).strip()
        name, email = parse_ident(raw)
        errs.extend(check_pair(role, name, email))
    return errs


def check_commit_range(rev_range: str) -> List[str]:
    errs: List[str] = []
    out = subprocess.check_output(
        ["git", "log", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e", rev_range],
        text=True,
    )
    for rec in out.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        parts = rec.split("\x1f")
        if len(parts) < 6:
            continue
        sha, an, ae, cn, ce, body = parts[0][:8], parts[1], parts[2], parts[3], parts[4], parts[5]
        errs.extend(check_pair("author", an, ae, sha))
        errs.extend(check_pair("committer", cn, ce, sha))
        errs.extend(check_message(body, sha))
    return errs


def mode_pre_commit() -> int:
    errs = current_git_idents()
    if errs:
        print("ERROR: maxout contributor guard rejected this commit:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        print("Fix: run `make setup-hooks` to configure local git identity.", file=sys.stderr)
        return 1
    return 0


def mode_commit_msg(msg_path: str) -> int:
    errs = current_git_idents()
    with open(msg_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [ln for ln in f.readlines() if not ln.startswith("#")]
    errs.extend(check_message("".join(lines)))
    if errs:
        print("ERROR: maxout contributor guard rejected this commit message:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    return 0


def mode_pre_push() -> int:
    errs: List[str] = []
    zero = "0" * 40
    stdin_lines = [ln.strip() for ln in sys.stdin.readlines() if ln.strip()]
    for ln in stdin_lines:
        parts = ln.split()
        if len(parts) != 4:
            continue
        _lref, lsha, _rref, rsha = parts
        if lsha == zero:
            continue
        if rsha == zero:
            # New branch/tag: check commits not already on origin/main, fallback to HEAD^..lsha
            try:
                base = subprocess.check_output(
                    ["git", "merge-base", "origin/main", lsha],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                rev_range = f"{base}..{lsha}"
            except subprocess.CalledProcessError:
                rev_range = f"{lsha}~1..{lsha}"
        else:
            rev_range = f"{rsha}..{lsha}"
        errs.extend(check_commit_range(rev_range))
    if errs:
        print("ERROR: maxout contributor guard blocked git push:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    return 0


def mode_ci(rev_range: str) -> int:
    errs = check_commit_range(rev_range)
    if errs:
        print("ERROR: maxout contributor guard failed in CI:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"OK: all commits in {rev_range} passed contributor guard.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pre-commit", "commit-msg", "pre-push", "ci"])
    ap.add_argument("arg", nargs="?")
    args = ap.parse_args()
    if args.mode == "pre-commit":
        return mode_pre_commit()
    if args.mode == "commit-msg":
        if not args.arg:
            print("Missing commit message file path", file=sys.stderr)
            return 2
        return mode_commit_msg(args.arg)
    if args.mode == "pre-push":
        return mode_pre_push()
    if args.mode == "ci":
        return mode_ci(args.arg or "HEAD~1..HEAD")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
