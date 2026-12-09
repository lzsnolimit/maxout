"""Shell syntax check (bash -n) of the measurement scripts in tools/meas/ and of tools/card_test.sh."""
import subprocess

from test_meas_fakes import MEAS, TOOLS


def test_shell_scripts_parse():
    scripts = sorted(MEAS.glob("*.sh")) + [TOOLS / "card_test.sh"]
    assert [p.name for p in scripts] == ["a_noise_chain.sh", "b_experts_run.sh", "c_run_path.sh", "c_seq.sh",
                                         "card_test.sh"]
    bad = {}
    for p in scripts:
        r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            bad[p.name] = r.stderr
    assert bad == {}
