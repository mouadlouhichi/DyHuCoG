"""Run the original R80 clean confirmation only, with the frozen archive."""
import argparse
from pathlib import Path
import time
from replay_v17 import isolated_source, read, sha
from clean80 import confirm
from clean78 import EXPECTED

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","clean-archive","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hours", type=float, default=8.)
    z=p.parse_args()
    for name in ("data","clean_archive","out"):
        setattr(z,name,getattr(z,name).resolve())
    if z.hours<=0 or z.threads<1 or z.out==z.clean_archive or z.clean_archive in z.out.parents or z.out in z.clean_archive.parents:
        raise ValueError("Invalid budget or output/archive overlap")
    src=isolated_source(None,None)
    p=read(z.clean_archive/"policy.json")
    if p["weights"]!=dict(neural=1.,knn=0.,ease=.35,genre=0.,tail=.15) or p["backbone"]!=dict(p["weights"],rp6=.15):
        raise ValueError("Unexpected frozen score fusion")
    for k,h in p["sources"].items():
        if sha(src/k)!=h:raise ValueError("Frozen V17 source mismatch: "+k)
    import torch
    torch.set_num_threads(z.threads)
    if z.device=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA unavailable")
    confirm(z,src,time.monotonic()+3600*z.hours)

if __name__=="__main__":main()
