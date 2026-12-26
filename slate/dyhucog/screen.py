"""Validation-only, predeclared screening; no final test option."""
import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd
from .presets import PRESETS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="ml100k",choices=["ml100k","ml1m","amazon","synthetic","ihgcl"])
    p.add_argument("--protocol",default="temporal",choices=["temporal","random","released"])
    p.add_argument("--min-rating",type=int,default=4)
    p.add_argument("--data");p.add_argument("--out",default="runs/v2-screen")
    p.add_argument("--epochs",type=int,default=200);p.add_argument("--warm",type=int,default=5)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--device",default="auto")
    p.add_argument("--threads",type=int,default=4);p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--presets",nargs="+",choices=[k for k in PRESETS if not k.startswith("paper-fixed")],default=[k for k in PRESETS if not k.startswith("paper-fixed")])
    a=p.parse_args();root=Path(a.out);root.mkdir(parents=True,exist_ok=True);rows=[]
    for preset in a.presets:
        out=root/preset
        cmd=[sys.executable,"-m","dyhucog.experiment","--suite","pilot","--preset",preset,"--dataset",a.dataset,
             "--out",str(out),"--protocol",a.protocol,"--min-rating",str(a.min_rating),"--epochs",str(a.epochs),"--warm",str(a.warm),"--seeds",str(a.seed),"--device",a.device,
             "--threads",str(a.threads),"--batch",str(a.batch),"--resume"]
        if a.data:cmd+=["--data",a.data]
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,"-m","dyhucog.report",str(out)],check=True)
        df=pd.read_csv(out/"report_val"/"seed_metrics.csv");df["preset"]=preset;rows.append(df)
        pd.concat(rows,ignore_index=True).to_csv(root/"screen_summary.csv",index=False)
    df=pd.concat(rows,ignore_index=True)
    full=df[df.arm=="dyhucog__shapley__none__none"].set_index("preset")
    uniform=df[df.arm=="dyhucog__uniform__none__none"].set_index("preset")
    full=full.copy();full["shapley_delta"]=full.ndcg-uniform.ndcg
    full.sort_values("ndcg",ascending=False).to_csv(root/"screen_ranked.csv")
    print(full[["ndcg","recall","coverage","ild","shapley_delta"]].sort_values("ndcg",ascending=False).to_string())
if __name__=="__main__":main()
