"""Resumable MovieLens confirmation using the existing Stage C data volume."""
from pathlib import Path
import os, subprocess, sys, time, re
import modal

REMOTE=Path("/opt/confirmation")
ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE
VOLUME=modal.Volume.from_name("dyhucog-stage-c-preflight-v1",create_if_missing=False)
APP=modal.App("dyhucog-ml1m-route-confirmation")
app=APP
IMAGE=(modal.Image.debian_slim(python_version="3.11")
       .apt_install("g++","libarchive-dev")
       .pip_install_from_requirements(str(ROOT/"ml1m-loss/requirements-reference.txt"))
       .add_local_dir(ROOT/"ml1m-loss",remote_path=str(REMOTE/"ml1m-loss"),ignore=["**/__pycache__/**","**/*.pyc"])
       .add_local_dir(ROOT/"confirmation",remote_path=str(REMOTE/"confirmation"),ignore=["**/__pycache__/**","**/*.pyc","*.zip"]))
SEEDS=list(range(7201,7209))
@APP.function(image=IMAGE, gpu="A10", cpu=4, memory=32768, timeout=10800,max_containers=4,volumes={"/data":VOLUME})
def worker(run_id:str, seed:int):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",run_id):raise ValueError("Invalid run ID")
    folder=Path("/data/confirmation")/run_id
    data=Path("/data/archives/ml-1m.zip")
    assignments=Path("/data/archives/e99132f3de5a279567d6985ea5357fb10b80a0bb")
    if not data.is_file() or not (assignments/"train.txt").is_file() or not (assignments/"test.txt").is_file():
        raise FileNotFoundError("Existing Stage C MovieLens data archives are required")
    args=[sys.executable,"-u",str(REMOTE/"confirmation/confirm_loss.py"),"--data",str(data),"--assignments",str(assignments),"--output",str(folder)]
    args+=(["--aggregate"] if seed==0 else ["--seed",str(seed)])
    env=dict(os.environ,OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0, str(REMOTE/"confirmation"))
    from runtime import runtime_env
    env=runtime_env(REMOTE/"ml1m-loss", env)
    child=subprocess.Popen(args,env=env)
    try:
        while child.poll() is None:
            time.sleep(15)
            VOLUME.commit()
        if child.returncode:raise RuntimeError(f"Confirmation failed: {child.returncode}")
    finally:
        if child.poll() is None:child.terminate();child.wait()
        VOLUME.commit()
    print("Saved",folder,seed,flush=True)
    if seed==0:return (folder/"summary.json").read_text()

@APP.local_entrypoint()
def main(stage:str="fit",run_id:str="ml1m-route-confirm-v2",seed:int=0,output:str="ml1m_route_confirm_v2.json"):
    if stage=="fit":
        if seed:
            if seed not in SEEDS:raise ValueError("Seed 7201–7208 required")
            worker.remote(run_id,seed)
        else:
            list(worker.starmap([(run_id,s) for s in SEEDS]))
    elif stage=="aggregate":
        Path(output).write_text(worker.remote(run_id,0))
    else:raise ValueError("Use fit or aggregate")
