"""The rival's start must find the model in the local Hugging Face cache without the network, and the download
step must not depend on the text output of the download tool (2026-12-11: three failed starts of vLLM).

Facts of the failure (cache layout after huggingface_hub.snapshot_download with a full commit hash): the cache has
blobs/, snapshots/<full hash>/ and no refs/ directory; vLLM with --revision fcd43a42 and HF_HUB_OFFLINE=1 raised
LocalEntryNotFoundError; the `hf download` CLI prints "  path: DIR" (or "path=DIR") as its last line.

Tested: resolve_snapshot (common.sh), serve_vllm.sh (stub serve_lib.sh records the command), download_model.sh
(fake venv python in place of huggingface_hub, fake uv). No network, no GPU.
"""
import os
import pathlib
import shutil
import subprocess

ENGINE = pathlib.Path(__file__).resolve().parent.parent
BASELINES = ENGINE / "baselines"
MODEL = "thinkingmachines/Inkling-2-Mini"
FULL = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
OTHER = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

STUB = """
start_server() { shift 3; printf '%s\\n' "$@" > "$SERVER_DIR/argv.txt"; mkdir -p "$SERVER_DIR"; }
wait_healthy() { :; }
"""

# Fake venv python for download_model.sh: "-c 'import huggingface_hub'" succeeds; the download code gets
# MODEL REVISION OUT and writes the snapshot path to OUT, like snapshot_download. It also prints the text of
# the hf CLI to stdout, which the script must not use. FAKE_DL_MODE changes what it does.
FAKE_PY = r"""#!/bin/bash
if [ "$1" = -c ] && [ "$2" = "import huggingface_hub" ]; then exit 0; fi
if [ "$1" = -c ] && [ $# -eq 2 ]; then echo "2.7.0"; exit 0; fi
model=$3 rev=$4 out=$5
repo="$HF_HOME/hub/models--${model//\//--}"
commit=${FAKE_DL_COMMIT:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}
case "${FAKE_DL_MODE:-ok}" in
  fail) echo "network error" >&2; exit 1 ;;
  nofile) exit 0 ;;
esac
mkdir -p "$repo/snapshots/$commit" "$repo/blobs"
echo '{}' > "$repo/snapshots/$commit/config.json"
if [ "${FAKE_DL_MODE:-ok}" = elsewhere ]; then mkdir -p "$HF_HOME/x"; printf '%s' "$HF_HOME/x" > "$out"; exit 0; fi
printf '\033[32m\xe2\x9c\x93 Downloaded\033[0m\n  path: %s\n' "$repo/snapshots/$commit"
printf '%s' "$repo/snapshots/$commit" > "$out"
"""


def make_env(tmp_path):
    d = tmp_path / "b"
    d.mkdir()
    shutil.copy(str(BASELINES / "common.sh"), str(d / "common.sh"))
    (d / "serve_lib.sh").write_text(STUB)
    vllm = tmp_path / "venv-vllm" / "bin" / "vllm"
    vllm.parent.mkdir(parents=True)
    vllm.write_text("#!/bin/sh\n")
    vllm.chmod(0o755)
    py = tmp_path / "venv-hf" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    (fakebin / "uv").write_text("#!/bin/sh\nexit 0\n")
    (fakebin / "uv").chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("VLLM_", "SGL_", "MODEL_", "HF_", "FAKE_DL_"))}
    env.update(BASELINES_DIR=str(d), BASE_DIR=str(tmp_path), SERVER_DIR=str(tmp_path / "srv"),
               HF_HOME=str(tmp_path / "hf"), PATH=str(fakebin) + os.pathsep + env.get("PATH", ""))
    (tmp_path / "srv").mkdir()
    return env


def repo_dir(tmp_path):
    return tmp_path / "hf" / "hub" / "models--thinkingmachines--Inkling-2-Mini"


def add_snapshot(tmp_path, commit, config=True):
    s = repo_dir(tmp_path) / "snapshots" / commit
    s.mkdir(parents=True)
    if config:
        (s / "config.json").write_text("{}")
    return str(s)


def resolve(env, model, rev):
    script = 'source "$BASELINES_DIR/common.sh"; resolve_snapshot "$1" "$2"'
    return subprocess.run(["bash", "-c", script, "x", model, rev], env=env, capture_output=True, text=True,
                          timeout=30)


def serve(tmp_path, env, **extra):
    r = subprocess.run(["bash", str(BASELINES / "serve_vllm.sh")], env=dict(env, **extra), capture_output=True,
                       text=True, timeout=30)
    argv = (tmp_path / "srv" / "argv.txt")
    return r, (argv.read_text().splitlines() if argv.exists() else None)


# --- resolve_snapshot -----------------------------------------------------------------------------------------

def test_resolve_cache_of_the_failed_session(tmp_path):
    """The cache of 2026-12-11 (no refs/): the short hash, the full hash and a 7-character prefix resolve."""
    env = make_env(tmp_path)
    snap = add_snapshot(tmp_path, FULL)
    (repo_dir(tmp_path) / "blobs").mkdir()
    for rev in ("fcd43a42", FULL, FULL[:7]):
        r = resolve(env, MODEL, rev)
        assert r.returncode == 0 and r.stdout == snap + "\n", (rev, r.stderr)


def test_resolve_refs_branch_and_hf_hub_cache(tmp_path):
    env = make_env(tmp_path)
    snap = add_snapshot(tmp_path, OTHER)
    (repo_dir(tmp_path) / "refs").mkdir()
    (repo_dir(tmp_path) / "refs" / "main").write_text(OTHER)
    r = resolve(env, MODEL, "main")
    assert r.returncode == 0 and r.stdout == snap + "\n"
    # HF_HUB_CACHE wins over HF_HOME/hub, as in huggingface_hub
    alt = tmp_path / "alt" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / FULL
    alt.mkdir(parents=True)
    (alt / "config.json").write_text("{}")
    r = resolve(dict(env, HF_HUB_CACHE=str(tmp_path / "alt")), MODEL, "fcd43a42")
    assert r.returncode == 0 and r.stdout == str(alt) + "\n"


def test_resolve_directory_model_is_kept(tmp_path):
    env = make_env(tmp_path)
    d = tmp_path / "local_model"
    d.mkdir()
    r = resolve(env, str(d), "fcd43a42")
    assert r.returncode == 0 and r.stdout == str(d) + "\n"


def test_resolve_failures(tmp_path):
    env = make_env(tmp_path)
    # nothing in the cache
    r = resolve(env, MODEL, "fcd43a42")
    assert r.returncode == 1 and r.stdout == "" and "no complete snapshot" in r.stderr
    # a snapshot without config.json (partial download) is not complete
    add_snapshot(tmp_path, FULL, config=False)
    for rev in ("fcd43a42", FULL):
        r = resolve(env, MODEL, rev)
        assert r.returncode == 1 and "no complete snapshot" in r.stderr, rev
    # a branch without a refs/ file, a prefix shorter than 7, a prefix of no snapshot
    for rev in ("main", "fcd43a", "0123abcd"):
        r = resolve(env, MODEL, rev)
        assert r.returncode == 1 and "no complete snapshot" in r.stderr, rev
    # a refs/ file that points to a missing snapshot
    (repo_dir(tmp_path) / "refs").mkdir()
    (repo_dir(tmp_path) / "refs" / "main").write_text(OTHER)
    r = resolve(env, MODEL, "main")
    assert r.returncode == 1 and "no complete snapshot" in r.stderr


def test_resolve_ambiguous_prefix(tmp_path):
    env = make_env(tmp_path)
    add_snapshot(tmp_path, "fcd43a42" + "0" * 32)
    add_snapshot(tmp_path, "fcd43a42" + "1" * 32)
    r = resolve(env, MODEL, "fcd43a42")
    assert r.returncode == 1 and "matches 2 snapshots" in r.stderr
    r = resolve(env, MODEL, "fcd43a420")
    assert r.returncode == 0 and r.stdout.strip().endswith("fcd43a42" + "0" * 32)


# --- serve_vllm.sh ----------------------------------------------------------------------------------------------

def test_serve_uses_snapshot_dir_without_revision(tmp_path):
    env = make_env(tmp_path)
    snap = add_snapshot(tmp_path, FULL)
    r, cmd = serve(tmp_path, env)
    assert r.returncode == 0, r.stderr
    assert cmd[1:5] == ["serve", snap, "--served-model-name", MODEL]
    assert "--revision" not in cmd and MODEL not in cmd[2:3]
    # a later --served-model-name in VLLM_EXTRA_FLAGS stays last (it wins)
    r, cmd = serve(tmp_path, env, VLLM_EXTRA_FLAGS="--served-model-name other")
    assert cmd[-2:] == ["--served-model-name", "other"]


def test_serve_offline_without_snapshot_fails_before_start(tmp_path):
    env = make_env(tmp_path)
    r, cmd = serve(tmp_path, env)
    assert r.returncode != 0 and cmd is None
    assert "is not in the cache" in r.stderr and "download_model.sh" in r.stderr


def test_serve_online_without_snapshot_keeps_old_form(tmp_path):
    env = make_env(tmp_path)
    r, cmd = serve(tmp_path, env, HF_HUB_OFFLINE="0")
    assert r.returncode == 0, r.stderr
    assert cmd[1:3] == ["serve", MODEL] and cmd[-2:] == ["--revision", "fcd43a42"]
    r, cmd = serve(tmp_path, env, HF_HUB_OFFLINE="0", MODEL_REVISION="main")
    assert cmd[1:3] == ["serve", MODEL] and "--revision" not in cmd


# --- download_model.sh -------------------------------------------------------------------------------------------

def download(tmp_path, env, **extra):
    e = dict(env, HFDL_VENV=str(tmp_path / "venv-hf"), RUN_DIR=str(tmp_path / "run"))
    e.update(extra)
    return subprocess.run(["bash", str(BASELINES / "download_model.sh")], env=e, capture_output=True, text=True,
                          timeout=30)


def test_download_default_revision_is_the_results_commit(tmp_path):
    env = make_env(tmp_path)
    r = download(tmp_path, env)
    assert r.returncode == 0, r.stderr
    model_txt = (tmp_path / "run" / "model.txt").read_text()
    assert "requested_revision=%s\n" % FULL in model_txt
    assert "snapshot_commit=%s\n" % FULL in model_txt
    # the serve step then finds the same snapshot offline
    r2, cmd = serve(tmp_path, env)
    assert r2.returncode == 0 and cmd[2] == str(repo_dir(tmp_path) / "snapshots" / FULL)


def test_download_does_not_parse_cli_text(tmp_path):
    """The fake prints the hf CLI text ("  path: DIR"); the script takes the path from the file."""
    env = make_env(tmp_path)
    r = download(tmp_path, env, MODEL_REVISION="fcd43a42")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "run" / "snapshot_path.txt").read_text() == str(repo_dir(tmp_path) / "snapshots" / FULL)
    assert "snapshot_dir=%s\n" % (repo_dir(tmp_path) / "snapshots" / FULL) in r.stdout


def test_download_failures_are_clear(tmp_path):
    cases = [({"FAKE_DL_MODE": "fail"}, "snapshot_download of %s revision %s failed" % (MODEL, FULL)),
             ({"FAKE_DL_MODE": "nofile"}, "No such file"),
             ({"FAKE_DL_MODE": "elsewhere"}, "the offline lookup finds"),
             # the hub returns another commit than the requested full hash: the offline lookup does not find it
             ({"FAKE_DL_COMMIT": OTHER}, "the offline lookup does not find the download")]
    for i, (extra, text) in enumerate(cases):
        t = tmp_path / str(i)
        t.mkdir()
        r = download(t, make_env(t), **extra)
        assert r.returncode != 0 and text in r.stderr, (extra, r.stderr)
        assert not (t / "run" / "model.txt").exists()


def test_download_installs_hub_when_venv_lacks_it(tmp_path):
    env = make_env(tmp_path)
    log = tmp_path / "uv.log"
    (tmp_path / "fakebin" / "uv").write_text('#!/bin/sh\necho "$@" >> "%s"\n' % log)
    empty = tmp_path / "venv-empty"
    r = download(tmp_path, env, HFDL_VENV=str(empty))
    assert r.returncode != 0   # the fake uv creates no python; the script stops
    text = log.read_text()
    assert "venv" in text and 'huggingface_hub[hf_xet]' in text
