# Loaded by Python at start when this directory is in PYTHONPATH.
# It installs the measurement hooks only when S4_MEAS_DIR is set. See s4_hook.py.
import os

if os.environ.get("S4_MEAS_DIR"):
    try:
        import s4_hook

        s4_hook.install()
    except Exception as e:  # noqa: BLE001 - a hook problem must be visible, not fatal
        print("s4_hook: install failed: %r" % (e,))

# This file hides the sitecustomize module of the system (if there is one). Run that one too.
import sys

_here = os.path.dirname(os.path.abspath(__file__))
for _d in sys.path:
    _p = os.path.join(_d or ".", "sitecustomize.py")
    if os.path.abspath(_d or ".") != _here and os.path.isfile(_p):
        try:
            with open(_p) as _f:
                exec(compile(_f.read(), _p, "exec"), {"__name__": "sitecustomize", "__file__": _p})
        except Exception:  # noqa: BLE001
            pass
        break
