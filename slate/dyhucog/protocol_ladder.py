"""Validation-only protocol ladder. Separate roots and same source version.
The public released test is never scored by this runner."""
import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd
from .download import ensure_dataset
from .released import ensure_released

CASES={
    "temporal-4":("ml1m","temporal",4,"v3-full"),
    "random-4":("ml1m","random",4,"v3-full"),
    "random-1":("ml1m","random",1,"v3-full"),
    "released-v2":("ihgcl","released",1,"v2-full"),
    "released-v3":("ihgcl","released",1,"v3-full"),
    "temporal-v2":("ml1m","temporal",4,"v2-full"),
}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="runs/v3-ladder");p.add_argument("--data-root",default="data")
    p.add_argument("--epochs",type=int,default=200);p.add_argument("--warm",type=int,default=5)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--split-seed",type=int,default=20261205)
    p.add_argument("--batch",type=int,default=4096);p.add_argument("--threads",type=int,default=4);p.add_argument("--device",default="auto")
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    a=p.parse_args();root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in a.cases:
        ds,protocol,rating,preset=CASES[name];out=root/name
        path=ensure_released(Path(a.data_root)/"ihgcl-ml1m") if ds=="ihgcl" else ensure_dataset(ds,Path(a.data_root)/"ml-1m.zip")
        cmd=[sys.executable,"-m","dyhucog.experiment","--suite","bridge","--dataset",ds,"--protocol",protocol,
             "--min-rating",str(rating),"--preset",preset,"--split-seed",str(a.split_seed),"--data",str(path),"--out",str(out),
             "--seeds",str(a.seed),"--epochs",str(a.epochs),"--warm",str(a.warm),"--batch",str(a.batch),
             "--threads",str(a.threads),"--device",a.device,"--resume"]
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,"-m","dyhucog.report",str(out)],check=True)
        d=pd.read_csv(out/"report_val"/"seed_metrics.csv");d.insert(0,"case",name);rows.append(d)
        pd.concat(rows,ignore_index=True).to_csv(root/"validation_ladder.csv",index=False)
    print(pd.concat(rows,ignore_index=True)[["case","arm","ndcg","recall","coverage","ild","seconds"]].to_string(index=False))
if __name__=="__main__":main()
