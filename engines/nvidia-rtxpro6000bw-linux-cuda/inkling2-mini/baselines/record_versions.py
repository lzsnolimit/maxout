#!/usr/bin/env python3
"""Print the installed versions of a framework venv as JSON (run it with the python of that venv).

usage: record_versions.py <main-package> [--min X.Y.Z] [more packages ...]
Exit code 3 when the release part (X.Y.Z) of the main package is lower than --min; a pre-release or nightly
of X.Y.Z (for example 0.35.0rc1.dev12) counts as X.Y.Z.
"""
import json
import platform
import re
import subprocess
import sys
from importlib import metadata


def release(v):
    m = re.match(r"(\d+(?:\.\d+)*)", v or "")
    parts = [int(x) for x in m.group(1).split(".")] if m else []
    while parts and parts[-1] == 0:  # 0.11 and 0.11.0 are equal (PEP 440)
        parts.pop()
    return tuple(parts)


def dist_info(name):
    try:
        d = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    info = {"version": d.version}
    try:
        du = d.read_text("direct_url.json")
        if du:
            j = json.loads(du)
            info["direct_url"] = j.get("url")
            info["commit_id"] = (j.get("vcs_info") or {}).get("commit_id")
            info["requested_revision"] = (j.get("vcs_info") or {}).get("requested_revision")
    except (OSError, ValueError):
        pass
    return info


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    main_pkg, minv, extra = args[0], None, []
    i = 1
    while i < len(args):
        if args[i] == "--min":
            minv = args[i + 1]
            i += 2
        else:
            extra.append(args[i])
            i += 1
    out = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
           "packages": {}}
    for p in [main_pkg] + extra:
        out["packages"][p] = dist_info(p)
    try:
        import torch  # noqa: PLC0415 - optional
        out["torch_cuda"] = torch.version.cuda
        out["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["capability"] = list(torch.cuda.get_device_capability(0))
    except Exception as e:  # noqa: BLE001 - record, never fail here
        out["torch_error"] = "%s: %s" % (type(e).__name__, e)
    try:
        out["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        out["nvidia_smi"] = "unavailable: %s" % e
    rc = 0
    mi = out["packages"].get(main_pkg)
    if mi is None:
        out["check"] = "%s is not installed" % main_pkg
        rc = 3
    elif minv:
        ok = release(mi["version"]) >= release(minv)
        out["check"] = "%s %s %s minimum %s (release part compared)" % (
            main_pkg, mi["version"], ">=" if ok else "<", minv)
        rc = 0 if ok else 3
    print(json.dumps(out, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
