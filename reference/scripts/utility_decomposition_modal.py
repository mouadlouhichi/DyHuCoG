"""Standalone A10 diagnostic, separate persistent volume from the locked campaign."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request
import modal

APP = modal.App("dyhucog-utility-decomposition-screen")
VOLUME = modal.Volume.from_name("dyhucog-utility-screen-v1", create_if_missing=True)
REMOTE = Path("/opt/utility_screen")
HOST = Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE
IMAGE = (modal.Image.debian_slim(python_version="3.11")
    .run_commands("if test -f /etc/apt/sources.list.d/debian.sources; then sed -i -E '/^Components:/ s/$/ non-free/' /etc/apt/sources.list.d/debian.sources; else sed -i -E '/^deb .* main/ s/$/ non-free/' /etc/apt/sources.list; fi",
                  "apt-get update -qq && apt-get install -y g++ unrar libarchive-dev")
    .pip_install("tensorflow[and-cuda]==2.18.0","numpy==1.26.4","scipy==1.15.3",
        "libarchive-c==5.3","pandas==2.2.3","threadpoolctl==3.6.0","psutil==7.0.0")
    .add_local_dir(HOST/"dyhucog",remote_path=str(REMOTE/"dyhucog"),ignore=["**/__pycache__/**","**/*.pyc"])
    .add_local_file(HOST/"experiments/utility_decomposition_screen.py",
        remote_path=str(REMOTE/"experiments/utility_decomposition_screen.py")))


@APP.function(image=IMAGE,gpu="A10",cpu=4,memory=32768,timeout=10800,
              max_containers=1,volumes={"/data":VOLUME})
def screen(run_id: str):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",run_id): raise ValueError("Invalid run ID")
    sys.path.insert(0,str(REMOTE))
    from dyhucog.data import AMAZON_SHA256
    from dyhucog.experiment import digest
    archive=Path("/data/archives/amazon.rar")
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        tmp=archive.with_suffix(".download")
        import shutil
        with urllib.request.urlopen("https://raw.githubusercontent.com/akaxlh/HCCF/main/Data/amazon.rar",timeout=120) as src,tmp.open("wb") as dst:
            shutil.copyfileobj(src,dst)
        if digest(tmp)!=AMAZON_SHA256: raise ValueError("Archive hash mismatch")
        tmp.replace(archive)
    if digest(archive)!=AMAZON_SHA256: raise ValueError("Cached archive hash mismatch")
    source={str(p.relative_to(REMOTE)):digest(p) for p in sorted((REMOTE/"dyhucog").rglob("*.py"))}
    source["runner"]=digest(REMOTE/"experiments/utility_decomposition_screen.py")
    identity=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()[:16]
    out=Path("/data/screens")/identity/run_id
    VOLUME.commit()
    env=dict(os.environ,PYTHONPATH=str(REMOTE),PYTHONUNBUFFERED="1",
             TF_CPP_MIN_LOG_LEVEL="2",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",PYTHONFAULTHANDLER="1",DYHUCOG_GATE_SOLVER="isolated_lbfgsb",
             DYHUCOG_LIGHTGCL_SVD="isolated_arpack")
    child=subprocess.Popen([sys.executable,"-m","experiments.utility_decomposition_screen",
        "--data",str(archive),"--output",str(out),"--threads","4"],cwd=REMOTE,env=env)
    try:
        while child.poll() is None:
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired: VOLUME.commit()
        if child.returncode: raise RuntimeError(f"Screen failed: {child.returncode}")
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        VOLUME.commit()
    result=json.loads((out/"summary.json").read_text())
    result["volume_path"]=str(out)
    return result


@APP.local_entrypoint()
def main(run_id: str="amazon-utility-v1",output: str="amazon_utility_screen.json"):
    result=screen.remote(run_id)
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print("Wrote",output)
