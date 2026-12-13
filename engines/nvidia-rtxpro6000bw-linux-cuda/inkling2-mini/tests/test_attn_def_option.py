"""The option --attn-def of tools/mx_server at the command line (node A3: the value 3 is valid; docs/ARCHITECTURE.md
section 4.2). The server must refuse a value that is not 1, 2 or 3, and it must refuse 2 and 3 with the fake
engine, before it starts. Needs the built mx_server: env MX_SERVER_BIN (ctest sets it; cmake/attn_v3.cmake).
"""
import os
import subprocess

import pytest

SERVER = os.environ.get("MX_SERVER_BIN", "")
pytestmark = pytest.mark.skipif(not (SERVER and os.path.isfile(SERVER)), reason="MX_SERVER_BIN not set or absent")


def run(*args):
    p = subprocess.run([SERVER, *args], capture_output=True, text=True, timeout=60)
    return p.returncode, p.stderr


@pytest.mark.parametrize("value", ["0", "4", "33", "3x", ""])
def test_refuses_a_value_that_is_not_a_definition(value):
    rc, err = run("--fake-engine", "--attn-def", value)
    assert rc == 2
    assert "--attn-def must be 1, 2 or 3" in err


@pytest.mark.parametrize("value", ["2", "3"])
def test_definitions_2_and_3_need_the_device_engine(value):
    rc, err = run("--fake-engine", "--attn-def", value)
    assert rc == 2
    assert "--attn-def 2 or 3 needs --real-engine" in err


def test_missing_value():
    rc, err = run("--fake-engine", "--attn-def")
    assert rc == 2
    assert "missing value for --attn-def" in err
