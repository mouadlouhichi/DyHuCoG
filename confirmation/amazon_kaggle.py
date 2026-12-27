"""Kaggle T4 launcher: one isolated process per seed, persistent checkpoint output."""
import argparse, concurrent.futures, os, shutil, subprocess, sys
from pathlib import Path
from amazon_campaign import SEEDS, require
from prepare_amazon import stage_inputs
from runtime import runtime_env, check_amazon_import

HERE = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--work",type=Path,default=Path("/kaggle/working/amazon-v2-inputs"))
    p.add_argument("--output",type=Path,default=Path("/kaggle/working/amazon-targeted-v3-t4"))
    p.add_argument("--resume",type=Path,help="Previously saved run directory; copied only if output does not exist")
    p.add_argument("--devices",default="0",choices=("0","1","0,1"))
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument("--aggregate",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    require(len(set(a.seeds))==len(a.seeds),"Duplicate seeds")
    source, root, archive = stage_inputs(a.inputs, a.work)
    env = runtime_env(source, dict(os.environ, DYHUCOG_GATE_SOLVER="isolated_lbfgsb", DYHUCOG_LIGHTGCL_SVD="isolated_arpack", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1"))
    check_amazon_import(source, env)
    print("Exact source, dataset and original validation receipts verified.", flush=True)
    if a.verify_only:return
    if a.resume:
        require(a.resume.is_dir(),"Missing previous run directory")
        require(not a.output.exists(),"Resume copy requires a new output directory; omit --resume when continuing an existing output")
        shutil.copytree(a.resume,a.output)
    a.output.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,"-u",str(HERE/"amazon_campaign.py"),"--source",str(source),"--receipts",str(root),"--data",str(archive),"--output",str(a.output),"--gpu","T4"]
    if a.aggregate:
        subprocess.run([*cmd,"--aggregate"],env=dict(env,CUDA_VISIBLE_DEVICES=""),check=True);return
    devices=a.devices.split(",")
    gpu_names=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).splitlines()
    require(all(int(d)<len(gpu_names) and "T4" in gpu_names[int(d)].split() for d in devices),f"Requested T4 devices unavailable: {gpu_names}")
    if len(devices)>1:
        import psutil
        available=psutil.virtual_memory().available
        require(available>=28*1024**3,"Two simultaneous workers require at least 28 GiB available host RAM; rerun --devices 0")
    def worker(device,seeds):
        for seed in seeds:
            print(f"GPU {device}: seed {seed}",flush=True)
            subprocess.run([*cmd,"--seed",str(seed)],env=dict(env,CUDA_VISIBLE_DEVICES=device),check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs=[pool.submit(worker,d,a.seeds[i::len(devices)]) for i,d in enumerate(devices)]
        for job in jobs:job.result()
    if all((a.output/str(s)/"completed.json").is_file() for s in SEEDS):
        subprocess.run([*cmd,"--aggregate"],env=dict(env,CUDA_VISIBLE_DEVICES=""),check=True)
    else:print("Selected fits finished. Preserve the entire output directory for the next session.",flush=True)

if __name__=="__main__":main()
