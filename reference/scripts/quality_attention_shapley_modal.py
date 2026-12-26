"""Standalone A10 diagnostic, separate persistent volume from the locked campaign."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import urllib.request
import modal

APP = modal.App("dyhucog-quality-attention-shapley")
VOLUME = modal.Volume.from_name("dyhucog-quality-attention-shapley-v1", create_if_missing=True)
REMOTE = Path("/opt/quality_attention_shapley")
HOST = Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE
IMAGE = (modal.Image.debian_slim(python_version="3.11")
    .run_commands("if test -f /etc/apt/sources.list.d/debian.sources; then sed -i -E '/^Components:/ s/$/ non-free/' /etc/apt/sources.list.d/debian.sources; else sed -i -E '/^deb .* main/ s/$/ non-free/' /etc/apt/sources.list; fi",
                  "apt-get update -qq && apt-get install -y g++ unrar libarchive-dev")
    .pip_install("tensorflow[and-cuda]==2.18.0","numpy==1.26.4","scipy==1.15.3",
        "libarchive-c==5.3","pandas==2.2.3","threadpoolctl==3.6.0","psutil==7.0.0")
    .add_local_dir(HOST/"dyhucog",remote_path=str(REMOTE/"dyhucog"),ignore=["**/__pycache__/**","**/*.pyc"])
    .add_local_file(HOST/"experiments/utility_decomposition_screen.py",
        remote_path=str(REMOTE/"experiments/utility_decomposition_screen.py"))
    .add_local_file(HOST/"experiments/historical_fusion_recovery.py",
        remote_path=str(REMOTE/"experiments/historical_fusion_recovery.py"))
    .add_local_file(HOST/"experiments/historical_fusion_worker.py",
        remote_path=str(REMOTE/"experiments/historical_fusion_worker.py"))
    .add_local_file(HOST/"experiments/historical_fusion_ease.py",
        remote_path=str(REMOTE/"experiments/historical_fusion_ease.py"))
    .add_local_file(HOST/"experiments/historical_fusion_ease.cpp",
        remote_path=str(REMOTE/"experiments/historical_fusion_ease.cpp"))
    .add_local_file(HOST/"experiments/attention_shapley_hybrid.py",remote_path=str(REMOTE/"experiments/attention_shapley_hybrid.py"))
    .add_local_file(HOST/"experiments/quality_attention_shapley.py",remote_path=str(REMOTE/"experiments/quality_attention_shapley.py"))
    .add_local_file(HOST/"experiments/quality_attention_worker.py",remote_path=str(REMOTE/"experiments/quality_attention_worker.py")))


@APP.function(image=IMAGE,gpu="A10",cpu=4,memory=32768,timeout=10800,
              max_containers=1,volumes={"/data":VOLUME})
def screen(run_id: str, smoke_only: bool=False, recover_v1: bool=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",run_id): raise ValueError("Invalid run ID")
    sys.path.insert(0,str(REMOTE))
    from dyhucog.data import ML1M_SHA256, IHGCL_REVISION, IHGCL_HASHES
    from dyhucog.experiment import digest
    def obtain(url, path, sha):
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            tmp=path.with_suffix(path.suffix+".download")
            import shutil
            with urllib.request.urlopen(url,timeout=120) as src,tmp.open("wb") as dst:
                shutil.copyfileobj(src,dst)
            if digest(tmp)!=sha: raise ValueError("Downloaded file hash mismatch")
            tmp.replace(path)
        if digest(path)!=sha: raise ValueError("Cached file hash mismatch")
        return path
    env=dict(os.environ,PYTHONPATH=str(REMOTE),PYTHONUNBUFFERED="1",
             TF_CPP_MIN_LOG_LEVEL="2",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",PYTHONFAULTHANDLER="1",DYHUCOG_GATE_SOLVER="isolated_lbfgsb",
             DYHUCOG_LIGHTGCL_SVD="isolated_arpack")
    if smoke_only:
        result=subprocess.check_output([sys.executable,"-u","-m","experiments.historical_fusion_worker",
            "--probe","--threads","4"],cwd=REMOTE,env=env,text=True)
        print(result,flush=True)
        return dict(smoke_only=True,complete=True,device=json.loads(result.strip().splitlines()[-1]))
    cache=Path("/data/archives")
    archive=obtain("https://files.grouplens.org/datasets/movielens/ml-1m.zip",cache/"ml-1m.zip",ML1M_SHA256)
    assignments=cache/IHGCL_REVISION
    for name,sha in IHGCL_HASHES.items():
        obtain(f"https://raw.githubusercontent.com/wangyu0627/IHGCL/{IHGCL_REVISION}/data/movielens-1m/{name}",assignments/name,sha)
    source={str(p.relative_to(REMOTE)):digest(p) for p in sorted((REMOTE/"dyhucog").rglob("*.py"))}
    for p in sorted((REMOTE/"experiments").iterdir()):
        if p.suffix in (".py",".cpp"):source[p.name]=digest(p)
    source["launcher"]=digest(Path(__file__))
    identity=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()[:16]
    out=Path("/data/screens")/identity/run_id
    VOLUME.commit()
    command=[sys.executable,"-m","experiments.quality_attention_shapley",
        "--data",str(archive),"--assignment-dir",str(assignments),"--output",str(out)]
    if recover_v1:
        old=Path("/data/screens/633c4054f26275f4/ml1m-quality-hybrid-v1")
        if not (old/"declaration.json").is_file():raise FileNotFoundError("Original V1 checkpoint directory unavailable")
        command.extend(["--recover-from",str(old)])
    child=subprocess.Popen(command,cwd=REMOTE,env=env,start_new_session=True)
    try:
        while child.poll() is None:
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired: VOLUME.commit()
        if child.returncode: raise RuntimeError(f"Screen failed: {child.returncode}")
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        VOLUME.commit()
    result=json.loads((out/"summary.json").read_text())
    result["volume_path"]=str(out)
    return result


@APP.local_entrypoint()
def main(run_id: str="ml1m-quality-hybrid-v2",output: str="ml1m_quality_attention_shapley.json",smoke_only: bool=False,recover_v1: bool=False):
    result=screen.remote(run_id,smoke_only,recover_v1)
    if smoke_only:
        print(json.dumps(result,indent=2))
        return
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print("Wrote",output)
