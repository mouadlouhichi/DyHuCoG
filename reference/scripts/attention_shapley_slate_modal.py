"""Modal launcher: attention-weighted DyHuCoG + exact slate-Shapley reranker.

    modal run notebooks/attention_shapley_slate_modal.py --stage smoke
    modal run notebooks/attention_shapley_slate_modal.py --stage screen
    modal run notebooks/attention_shapley_slate_modal.py --stage confirm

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

APP = modal.App("dyhucog-attention-shapley-slate")
VOLUME = modal.Volume.from_name("dyhucog-attention-shapley-slate-v1", create_if_missing=True)
REMOTE = Path("/opt/attention_shapley_slate")
HOST = Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE
IMAGE = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("g++")
         .pip_install("tensorflow[and-cuda]==2.18.0", "numpy==1.26.4", "scipy==1.15.3",
                      "pandas==2.2.3", "threadpoolctl==3.6.0", "psutil==7.0.0")
         .add_local_dir(HOST / "dyhucog", remote_path=str(REMOTE / "dyhucog"),
                        ignore=["**/__pycache__/**", "**/*.pyc"]))
for name in ("attention_shapley_slate.py", "combined_rerank.py", "slate_v17.py",
             "historical_fusion_worker.py", "historical_fusion_ease.py", "historical_fusion_ease.cpp"):
    IMAGE = IMAGE.add_local_file(HOST / "experiments" / name, remote_path=str(REMOTE / "experiments" / name))
ENV = dict(PYTHONPATH=str(REMOTE), PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", TF_CPP_MIN_LOG_LEVEL="2",
           TF_FORCE_GPU_ALLOW_GROWTH="true", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           DYHUCOG_GATE_SOLVER="isolated_lbfgsb", DYHUCOG_LIGHTGCL_SVD="isolated_arpack")


def child(command):
    """Run one stage, committing checkpoints to the volume while it works."""
    process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.attention_shapley_slate", *command],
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
            process.wait()
        VOLUME.commit()


def folder(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
        raise ValueError("Invalid run ID")
    sys.path.insert(0, str(REMOTE))
    from experiments.attention_shapley_slate import identity
    return Path("/data/runs") / identity(None)[:16] / run_id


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


@APP.function(image=IMAGE, gpu="A10", cpu=4, memory=32768, timeout=21600, max_containers=5, volumes={"/data": VOLUME})
def run(stage: str, run_id: str, split: int = 0):
    root = folder(run_id)
    if stage == "smoke":
        probe = subprocess.check_output([sys.executable, "-m", "experiments.historical_fusion_worker", "--probe"],
                                        cwd=REMOTE, env=dict(os.environ, **ENV), text=True)
        print(probe, flush=True)
        out = Path("/tmp/smoke")
        child(["screen", "--synthetic", "--output", str(out)])
        done = json.loads((out / "summary.json").read_text())
        return dict(stage="smoke", complete=True, synthetic=True, gpu=json.loads(probe.strip().splitlines()[-1]),
                    arms=len(done["choice"]["models"]), note="Planted toy data. Checks wiring only; not a result.")
    data = ["--data", str(archive())]
    if stage == "screen":
        child(["screen", *data, "--output", str(root / "screen")])
        return json.loads((root / "screen/summary.json").read_text())
    child(["confirm", *data, "--screen", str(root / "screen"), "--split", str(split),
           "--output", str(root / "confirm" / str(split))])
    return dict(split=split, complete=True)


@APP.function(image=IMAGE, cpu=1, memory=2048, timeout=600, volumes={"/data": VOLUME})
def collect(run_id: str, what: str):
    VOLUME.reload()
    root = folder(run_id)
    if what == "screen":
        path = root / "screen/summary.json"
        return json.loads(path.read_text()) if path.exists() else None
    child(["summary", "--output", str(root / "confirm")])
    return json.loads((root / "confirm/summary.json").read_text())


@APP.local_entrypoint()
def main(stage: str = "smoke", run_id: str = "ml1m-v1", output: str = ""):
    if stage not in ("smoke", "screen", "confirm"):
        raise SystemExit("--stage must be smoke, screen or confirm")
    if stage == "confirm":
        screened = collect.remote(run_id, "screen")
        if screened is None:
            raise SystemExit("No completed screen for this run ID and this exact code. Run --stage screen first.")
        if not screened["go"]:
            raise SystemExit("The screen did not pass its declared rule, so confirmation does not run.\n" +
                             json.dumps({k: screened[k] for k in ("checks", "baselines_lost", "controls_lost", "quality_change",
                                                                  "shapley_gain_over_no_credit")}, indent=1))
        splits = (9311, 9312, 9313, 9314, 9315)
        for row in run.starmap([("confirm", run_id, s) for s in splits]):
            print("Finished split", row["split"])
        result = collect.remote(run_id, "confirm")
    else:
        result = run.remote(stage, run_id)
    path = Path(output or f"attention_shapley_slate_{stage}.json")
    path.write_text(json.dumps(result, indent=1, allow_nan=False))
    keys = ("stage", "complete", "gpu", "arms", "go", "checks", "reranked_baseline_wins", "reranked_baselines_lost",
            "quality_change", "baseline_wins", "baselines_lost", "shapley_gain_over_no_credit",
            "controls_beaten", "controls_total", "controls_lost", "gates", "all_gates")
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=1))
    print("Wrote", path)
