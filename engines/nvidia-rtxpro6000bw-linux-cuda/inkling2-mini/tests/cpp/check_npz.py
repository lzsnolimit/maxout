#!/usr/bin/env python3
"""Loads the .npz file that test_io wrote and checks its content. Exit code 77: numpy is absent (test skipped)."""
import json
import sys

try:
    import numpy as np
except ImportError:
    sys.exit(77)

z = np.load(sys.argv[1])
assert sorted(z.files) == ["f", "i", "meta"], z.files
assert z["f"].dtype == np.float32 and z["f"].shape == (2, 3)
assert z["f"].tolist() == [[1.5, -2.0, 3.25], [4.0, 5.0, 6.0]]
assert z["i"].dtype == np.int32 and z["i"].tolist() == [7, -8, 9]
assert json.loads(bytes(z["meta"]).decode()) == {"k": 1}
print("check_npz: OK")
