"""The default command lines of baselines/serve_vllm.sh and serve_sglang.sh equal the commands of
baselines/RESULTS.md (review of 2026-12-09, item N9), and run_baselines.sh defaults to the protocol cells
(256 tokens, ignore_eos, warm pass). Since 2026-12-12 serve_vllm.sh gives vLLM the snapshot directory of the
revision in the local cache and --served-model-name in place of the model id and --revision (the offline hub
lookup does not find a short hash); the flags are the same.

The scripts run with BASELINES_DIR pointing to a copy of common.sh and a stub serve_lib.sh that prints the
command instead of starting a server; a fake venv holds the executables that the scripts check.
"""
import os
import pathlib
import shutil
import subprocess

ENGINE = pathlib.Path(__file__).resolve().parent.parent
BASELINES = ENGINE / "baselines"

STUB = """
start_server() { shift 3; printf '%s\\n' "$@" > "$SERVER_DIR/argv.txt"; mkdir -p "$SERVER_DIR"; }
wait_healthy() { :; }
"""

COMMIT = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
VLLM_FLAGS = ["--tensor-parallel-size", "1", "--reasoning-parser", "inkling", "--max-model-len", "131072",
              "--max-num-seqs", "16", "--gpu-memory-utilization", "0.93", "--limit-mm-per-prompt",
              '{"image":0,"video":0}', "--host", "127.0.0.1", "--port", "8000"]
SGL_RESULTS = ["serve", "--model-path", "thinkingmachines/Inkling-2-Mini", "--tp", "1", "--ep", "1",
               "--attention-backend", "fa4", "--dtype", "bfloat16", "--page-size", "128", "--grammar-backend",
               "xgrammar", "--reasoning-parser", "inkling", "--tool-call-parser", "inkling2", "--host", "127.0.0.1",
               "--port", "30000", "--revision", "fcd43a42"]
SGL_DSPARK = ["--speculative-algorithm", "DSPARK", "--speculative-num-draft-tokens", "8", "--max-running-requests",
              "4"]


def setup(tmp_path):
    d = tmp_path / "b"
    d.mkdir()
    shutil.copy(str(BASELINES / "common.sh"), str(d / "common.sh"))
    (d / "serve_lib.sh").write_text(STUB)
    for venv, exe in (("venv-vllm", "vllm"), ("venv-sglang", "python"), ("venv-sglang", "sglang")):
        p = tmp_path / venv / "bin" / exe
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "SGL_", "MODEL_"))}
    env.update(BASELINES_DIR=str(d), BASE_DIR=str(tmp_path), SERVER_DIR=str(tmp_path / "srv"))
    env.pop("HF_HOME", None)
    env.pop("HF_HUB_CACHE", None)
    env.pop("HF_HUB_OFFLINE", None)
    (tmp_path / "srv").mkdir()
    repo = tmp_path / "hf_home" / "hub" / "models--thinkingmachines--Inkling-2-Mini"
    (repo / "snapshots" / COMMIT).mkdir(parents=True)
    (repo / "snapshots" / COMMIT / "config.json").write_text("{}")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    return env


def snapshot(tmp_path):
    return str(tmp_path / "hf_home" / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / COMMIT)


def argv(tmp_path, env, script, *args, **extra):
    e = dict(env, **extra)
    subprocess.run(["bash", str(BASELINES / script)] + list(args), env=e, check=True, capture_output=True,
                   text=True, timeout=30)
    return (tmp_path / "srv" / "argv.txt").read_text().splitlines()


def test_vllm_defaults_equal_results_md(tmp_path):
    env = setup(tmp_path)
    vllm_results = ["serve", snapshot(tmp_path), "--served-model-name", "thinkingmachines/Inkling-2-Mini"] + VLLM_FLAGS
    cmd = argv(tmp_path, env, "serve_vllm.sh")
    assert cmd[0].endswith("venv-vllm/bin/vllm") and cmd[1:] == vllm_results
    ds = argv(tmp_path, env, "serve_vllm.sh", "dspark")
    assert ds[1:] == vllm_results + ["--speculative-config",
                                     '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']
    k = argv(tmp_path, env, "serve_vllm.sh", VLLM_EXTRA_FLAGS="--gpu-memory-utilization 0.97", MODEL_REVISION="main")
    assert "--revision" not in k and k[-2:] == ["--gpu-memory-utilization", "0.97"]


def test_sglang_defaults_equal_results_md(tmp_path):
    env = setup(tmp_path)
    cmd = argv(tmp_path, env, "serve_sglang.sh")
    assert cmd[0] == "env" and cmd[1].endswith("venv-sglang/bin/sglang") and cmd[2:] == SGL_RESULTS
    assert "--enable-multimodal" not in cmd and "--inkling2-loop-share-cache" not in cmd
    ds = argv(tmp_path, env, "serve_sglang.sh", "dspark")
    envs = [x for x in ds[1:] if x.startswith("SGLANG_OPT_")]
    assert len(envs) == 4 and ds[5].endswith("sglang") and ds[6:] == SGL_RESULTS + SGL_DSPARK
    ds16 = argv(tmp_path, env, "serve_sglang.sh", "dspark", SGL_DSPARK_MAX_RUNNING="16")
    assert ds16[-2:] == ["--max-running-requests", "16"]
    loop = argv(tmp_path, env, "serve_sglang.sh", SGL_LOOP_SHARE_CACHE="1")
    assert "--inkling2-loop-share-cache" in loop


def test_run_baselines_defaults_are_the_protocol_cells():
    text = (BASELINES / "run_baselines.sh").read_text()
    assert 'MAX_TOKENS=${MAX_TOKENS:-"256"}' in text
    assert 'BENCH_ARGS=${BENCH_ARGS:-"--warm --ignore-eos"}' in text
    for p in ("run_baselines.sh", "serve_vllm.sh", "serve_sglang.sh"):
        assert subprocess.run(["bash", "-n", str(BASELINES / p)], capture_output=True).returncode == 0
