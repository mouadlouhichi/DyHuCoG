"""Locked Stage C on A10: engineering, tuning, stress test, gated campaign."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic
import urllib.request

import modal

# CPU solver isolation retains the original algorithms and avoids mixing native
# SciPy/Fortran state with a process which has initialized GPU TensorFlow.
RUNTIME_BACKENDS = {
    "DYHUCOG_LIGHTGCL_SVD": "isolated_arpack",
    "DYHUCOG_GATE_SOLVER": "isolated_lbfgsb",
}
REMOTE = Path("/opt/stage_c")
HOST = Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE
APP = modal.App("dyhucog-stage-c-preflight")
VOLUME = modal.Volume.from_name("dyhucog-stage-c-preflight-v1", create_if_missing=True)
IMAGE = (modal.Image.debian_slim(python_version="3.11")
         .run_commands(
             "if test -f /etc/apt/sources.list.d/debian.sources; then "
             "sed -i -E '/^Components:/ s/$/ non-free/' /etc/apt/sources.list.d/debian.sources; "
             "else sed -i -E '/^deb .* main/ s/$/ non-free/' /etc/apt/sources.list; fi",
             "apt-get update -qq && apt-get install -y g++ unrar libarchive-dev")
         .pip_install("tensorflow[and-cuda]==2.18.0", "numpy==1.26.4", "scipy==1.15.3",
                      "libarchive-c==5.3", "pandas==2.2.3", "threadpoolctl==3.6.0", "psutil==7.0.0")
         .add_local_dir(HOST / "dyhucog", remote_path=str(REMOTE / "dyhucog"),
                        ignore=["**/__pycache__/**", "**/*.pyc"])
         .add_local_file(HOST / "experiments/stage_c_preflight.py",
                         remote_path=str(REMOTE / "experiments/stage_c_preflight.py"))
         .add_local_file(HOST / "tests/test_stage_c_controls.py",remote_path=str(REMOTE / "tests/test_stage_c_controls.py"))
         .add_local_file(HOST / "tests/test_stage_c_preflight.py",remote_path=str(REMOTE / "tests/test_stage_c_preflight.py")))


def obtain(url, path, sha):
    from experiments.stage_c_preflight import digest
    if path.exists():
        if digest(path) != sha:
            raise ValueError("Cached archive hash mismatch: " + str(path))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
        import shutil
        shutil.copyfileobj(src, dst)
    if digest(tmp) != sha:
        raise ValueError("Downloaded archive hash mismatch: " + str(path))
    tmp.replace(path)
    return path


@APP.function(image=IMAGE, gpu="A10", cpu=4, memory=32768, timeout=14700,
              max_containers=1, volumes={"/data": VOLUME})
def profile(dataset: str, stage: str, run_id: str, review: str="", diagnostic_sha: str="", validation_sha: str=""):
    sys.path.insert(0, str(REMOTE))
    from experiments.stage_c_preflight import (command, inspect, digest, expected_models, ORDER,
        checked_stage, check_tuning, project, prepare_approval, read, write)
    from dyhucog.data import ML1M_SHA256, AMAZON_SHA256, IHGCL_REVISION, IHGCL_HASHES
    import re
    import tensorflow as tf

    expected_models(dataset, stage)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", run_id):
        raise ValueError("Invalid run ID")
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) != 1 or "A10" not in tf.config.experimental.get_device_details(devices[0]).get("device_name", ""):
        raise ValueError("Expected one A10")
    started = monotonic()
    source = {str(p.relative_to(REMOTE)): digest(p) for p in sorted((REMOTE / "dyhucog").rglob("*.py"))}
    source["launcher_helper"] = digest(REMOTE / "experiments/stage_c_preflight.py")
    source["launcher"] = digest(Path(__file__))
    for test in sorted((REMOTE/"tests").glob("test_stage_c*.py")):source[test.name]=digest(test)
    source["runtime_backends"] = RUNTIME_BACKENDS
    identity = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    # A new source or run ID cannot accidentally resume old artifacts.
    root = Path("/data") / "profiles" / identity / run_id / dataset
    out = root / stage
    cache = Path("/data") / "archives"
    if dataset == "ml1m":
        archive = obtain("https://files.grouplens.org/datasets/movielens/ml-1m.zip", cache / "ml-1m.zip", ML1M_SHA256)
        assignments = cache / IHGCL_REVISION
        for name, sha in IHGCL_HASHES.items():
            obtain(f"https://raw.githubusercontent.com/wangyu0627/IHGCL/{IHGCL_REVISION}/data/movielens-1m/{name}",
                   assignments / name, sha)
    else:
        archive = obtain("https://raw.githubusercontent.com/akaxlh/HCCF/main/Data/amazon.rar",
                         cache / "amazon.rar", AMAZON_SHA256)
        assignments = None
    VOLUME.commit()
    for prior in ORDER[:ORDER.index(stage)]:
        checked_stage(root,dataset,prior)
    if stage == "validation120":check_tuning(root,dataset)
    if stage == "campaign":
        approval=prepare_approval(root,dataset,review,diagnostic_sha,validation_sha)
        path=root/"diagnostic_approval.json"
        if path.exists():
            if read(path)!=approval:raise ValueError("Approval changed; do not modify an active campaign")
        else:write(path,approval)
        VOLUME.commit()
    elapsed_file=root/(stage+"_elapsed.json")
    elapsed_before=float(read(elapsed_file)["seconds"]) if elapsed_file.exists() else 0.
    existing=inspect(out,dataset,stage)
    if existing["complete"]:
        existing.update(invocation_seconds=0.,cumulative_stage_seconds=elapsed_before,
                        source_identity=identity,volume_path=str(out),runtime_backends=RUNTIME_BACKENDS)
        if stage=="validation120":existing["budget_forecast"]=project(root,dataset)
        return existing
    root.mkdir(parents=True,exist_ok=True)
    time_limit=14400.
    if stage=="campaign":
        remaining=(approval["forecast"]["budget_hours"]-approval["forecast"]["measured_validation_hours"])*3600-elapsed_before
        if remaining<=60:raise ValueError("Measured campaign budget exhausted; no automatic extension")
        time_limit=min(time_limit,remaining-60)
    def commit_timing():
        write(elapsed_file,dict(seconds=elapsed_before+monotonic()-started))
        VOLUME.commit()
    # The native runner validates archive payloads, split identity, and resume environment.
    args = command(sys.executable, dataset, stage, archive, out, assignments)
    env = dict(os.environ, PYTHONPATH=str(REMOTE), PYTHONUNBUFFERED="1",
               TF_CPP_MIN_LOG_LEVEL="2", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONFAULTHANDLER="1", **RUNTIME_BACKENDS)
    if stage=="preflight":
        # Fresh process with CPU-only TensorFlow for numerical checkpoint tests.
        subprocess.run([sys.executable,"-m","unittest","discover","-s",str(REMOTE/"tests"),
                        "-p","test_stage_c*.py","-v"],cwd=REMOTE,env=dict(env,CUDA_VISIBLE_DEVICES="-1"),
                       check=True,timeout=300)
    print("LOCKED CPU SOLVERS:", RUNTIME_BACKENDS, flush=True)
    print("OUTPUT:", out, flush=True)
    print("COMMAND:", args, flush=True)
    # Keep volume checkpoints durable across preemption. Explicit approval only.
    child = subprocess.Popen(args, cwd=REMOTE, env=env, start_new_session=True)
    try:
        while child.poll() is None:
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                commit_timing()
                if monotonic() - started > time_limit:
                    print("Capped invocation; resume with same run ID",flush=True)
                    break
        if child.returncode not in (0,None):
            raise RuntimeError(f"Reviewer runner failed: {child.returncode}; see faulthandler/solver output above; receipts in {out}")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        commit_timing()
    report = inspect(out, dataset, stage)
    report.update(invocation_seconds=monotonic() - started, source_identity=identity, volume_path=str(out), runtime_backends=RUNTIME_BACKENDS)
    report["cumulative_stage_seconds"]=read(elapsed_file)["seconds"]
    if stage=="validation120" and report["complete"]:report["budget_forecast"]=project(root,dataset)
    if not report["complete"] and child.returncode==0:raise ValueError("Runner exited without complete receipts")
    return report


@APP.local_entrypoint()
def main(dataset: str = "ml1m", stage: str = "baseline_check",
         run_id: str = "stage-c-v2", output: str = "stage_c_profile.json",
         review: str="", diagnostic_sha: str="", validation_sha: str=""):
    if dataset not in ("ml1m", "amazon") or stage not in ("baseline_check","preflight","diagnostic","validation120","campaign"):
        raise ValueError("Unknown Stage C stage")
    if stage=="campaign" and not all((review.strip(),diagnostic_sha,validation_sha)):
        raise ValueError("Explicit validation review and both summary hashes required")
    result = profile.remote(dataset, stage, run_id, review, diagnostic_sha, validation_sha)
    Path(output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Wrote", output, "complete",result["complete"],"runtime seconds", result["invocation_seconds"])
