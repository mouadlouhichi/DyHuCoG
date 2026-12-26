"""Modal launcher: validation-only baseline frontier screen.

    modal run notebooks/baseline_frontier_modal.py --stage smoke
    modal run notebooks/baseline_frontier_modal.py --stage screen

Every stage resumes from the last completed epoch when the same command is repeated.
"""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import urllib.request

import modal

APP = modal.App("dyhucog-baseline-frontier")
VOLUME = modal.Volume.from_name("dyhucog-baseline-frontier-v1", create_if_missing=True)
REMOTE = Path("/opt/baseline_frontier")
HOST = Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE
IMAGE = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("g++")
         .pip_install("tensorflow[and-cuda]==2.18.0", "numpy==1.26.4", "scipy==1.15.3",
                      "pandas==2.2.3", "threadpoolctl==3.6.0", "psutil==7.0.0")
         .add_local_dir(HOST / "dyhucog", remote_path=str(REMOTE / "dyhucog"),
                        ignore=["**/__pycache__/**", "**/*.pyc"]))
for name in ("attention_shapley_slate.py", "combined_rerank.py", "slate_v17.py",
             "historical_fusion_worker.py", "historical_fusion_ease.py", "historical_fusion_ease.cpp",
             "baseline_frontier_screen.py", "baseline_frontier_worker.py"):
    IMAGE = IMAGE.add_local_file(HOST / "experiments" / name, remote_path=str(REMOTE / "experiments" / name))
ENV = dict(PYTHONPATH=str(REMOTE), PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", TF_CPP_MIN_LOG_LEVEL="2",
           TF_FORCE_GPU_ALLOW_GROWTH="true", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           DYHUCOG_GATE_SOLVER="isolated_lbfgsb", DYHUCOG_LIGHTGCL_SVD="isolated_arpack")


def child(command):
    """Run one stage, committing checkpoints to the volume while it works."""
    process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.baseline_frontier_screen", *command],
                               cwd=REMOTE, env=dict(os.environ, **ENV), start_new_session=True)
    try:
        while process.poll() is None:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                VOLUME.commit()
        if process.returncode:
            raise RuntimeError(f"Stage failed with exit code {process.returncode}; see the log above")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
        VOLUME.commit()


def folder(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
        raise ValueError("Invalid run ID")
    sys.path.insert(0, str(REMOTE))
    from experiments.attention_shapley_slate import identity,digest
    import hashlib
    key=hashlib.sha256((identity(None)+digest(REMOTE/"experiments/baseline_frontier_screen.py")+digest(REMOTE/"experiments/baseline_frontier_worker.py")+digest(REMOTE/"experiments/historical_fusion_worker.py")).encode()).hexdigest()[:16]
    return Path("/data/runs") / key / run_id


def archive():
    from dyhucog.data import ML1M_SHA256
    from experiments.attention_shapley_slate import digest
    path = Path("/data/archives/ml-1m.zip")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        urllib.request.urlretrieve("https://files.grouplens.org/datasets/movielens/ml-1m.zip", tmp)
        tmp.replace(path)
    if digest(path) != ML1M_SHA256:
        raise ValueError("ml-1m.zip hash mismatch")
    return path


@APP.function(image=IMAGE,gpu="A10",cpu=4,memory=32768,timeout=21600,max_containers=1,volumes={"/data":VOLUME})
def run(stage:str,run_id:str):
    root=folder(run_id)
    if stage=="smoke":
        probe=subprocess.check_output([sys.executable,"-m","experiments.historical_fusion_worker","--probe"],
                                      cwd=REMOTE,env=dict(os.environ,**ENV),text=True)
        print(probe,flush=True)
        out=root/"smoke"
        child(["--synthetic","--output",str(out)])
    else:
        out=root/"screen"
        child(["--data",str(archive()),"--output",str(out)])
    result=json.loads((out/"summary.json").read_text())
    result["volume_path"]=str(out)
    return result

@APP.local_entrypoint()
def main(stage:str="smoke",run_id:str="ml1m-baseline-frontier-v1",output:str=""):
    if stage not in ("smoke","screen"):raise ValueError("Only smoke and screen are available")
    result=run.remote(stage,run_id)
    path=Path(output or f"ml1m_baseline_frontier_{stage}.json")
    path.write_text(json.dumps(result,indent=2,allow_nan=False))
    print("Wrote",path,"selected",result["selected"],"gate",result["gate"],flush=True)
