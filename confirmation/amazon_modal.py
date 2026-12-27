"""Run only the nine final comparison arms, on the recovered Stage C V2 volume."""
from pathlib import Path
import os, re, subprocess, sys, time
import modal
REMOTE=Path("/opt/amazon-final")
HERE=Path(__file__).resolve().parent if modal.is_local() else REMOTE/"confirmation"
sys.path.insert(0,str(HERE))
from amazon_campaign import verify_source
from runtime import runtime_env, check_amazon_import
from prepare_amazon import ensure_source
SOURCE=(verify_source(os.environ["DYHUCOG_AMAZON_SOURCE"]) if "DYHUCOG_AMAZON_SOURCE" in os.environ else verify_source(ensure_source(HERE.parent/"runs"/"amazon-exact-source"))) if modal.is_local() else REMOTE/"dyhucog"
APP=modal.App("dyhucog-amazon-targeted-final")
app=APP
VOLUME=modal.Volume.from_name("dyhucog-stage-c-preflight-v1",create_if_missing=False)
IMAGE=(modal.Image.debian_slim(python_version="3.11")
       .apt_install("g++","libarchive-dev")
       .pip_install("tensorflow[and-cuda]==2.18.0","numpy==1.26.4","scipy==1.15.3","libarchive-c==5.3","pandas==2.2.3","threadpoolctl==3.6.0","psutil==7.0.0")
       .add_local_dir(SOURCE,remote_path=str(REMOTE/"dyhucog"),ignore=["**/__pycache__/**","**/*.pyc"])
       .add_local_dir(HERE,remote_path=str(REMOTE/"confirmation"),ignore=["**/__pycache__/**","**/*.pyc","*.zip"]))
SEEDS=(42,43,44,45,46)
GPU=os.environ.get("DYHUCOG_AMAZON_GPU","A10").upper()
if GPU not in ("A10","L4","T4"):raise ValueError("Choose A10, L4 or T4")
IMAGE=IMAGE.env({"DYHUCOG_AMAZON_GPU":GPU})
@APP.function(image=IMAGE,gpu=GPU,cpu=4,memory=32768,timeout=14400,max_containers=4,volumes={"/data":VOLUME})
def worker(run_id:str,seed:int):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",run_id):raise ValueError("Invalid run ID")
    root=Path("/data/profiles/6a5f79cc934bf019/stage-c-v2/amazon")
    out=Path("/data/confirmation")/run_id
    args=[sys.executable,"-u",str(REMOTE/"confirmation/amazon_campaign.py"),"--source",str(REMOTE),"--receipts",str(root),"--data","/data/archives/amazon.rar","--output",str(out),"--gpu",GPU]
    args+=(["--aggregate"] if seed==0 else ["--seed",str(seed)])
    env=dict(os.environ,DYHUCOG_GATE_SOLVER="isolated_lbfgsb",DYHUCOG_LIGHTGCL_SVD="isolated_arpack",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    env=runtime_env(REMOTE, env)
    check_amazon_import(REMOTE, env)
    child=subprocess.Popen(args,env=env)
    try:
        while child.poll() is None:
            time.sleep(20);VOLUME.commit()
        if child.returncode:raise RuntimeError(f"Final comparison failed: {child.returncode}")
    finally:
        if child.poll() is None:child.terminate();child.wait()
        VOLUME.commit()
    if seed==0:return (out/"summary.json").read_text()

@APP.local_entrypoint()
def main(stage:str="fit",run_id:str="",seed:int=0,output:str="amazon_targeted_final.json"):
    run_id=run_id or f"amazon-targeted-v3-{GPU.lower()}"
    if stage=="fit":
        if seed:
            if seed not in SEEDS:raise ValueError("Seed 42–46 required")
            worker.remote(run_id,seed)
        else:list(worker.starmap([(run_id,s) for s in SEEDS]))
    elif stage=="aggregate":Path(output).write_text(worker.remote(run_id,0))
    else:raise ValueError("Use fit or aggregate")
