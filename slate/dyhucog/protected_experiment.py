"""Shared-reference, matched-continuation DyHuCoG campaign.
All arms use identical core/probe/validation/test matrices per seed.
Reference selection and residual selection use validation only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from .game import CREDITS
from .train import save_json
from .download import ensure_dataset
from .released import ensure_released
from .report import report

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="ihgcl",choices=["ihgcl","ml1m","ml100k","synthetic"])
    p.add_argument("--protocol",default="released-dense",choices=["released-dense","released","temporal","random"])
    p.add_argument("--data");p.add_argument("--out",default="runs/protected-v3")
    p.add_argument("--seeds",nargs="+",type=int,default=[42]);p.add_argument("--split-seed",type=int,default=20261205)
    p.add_argument("--reference-epochs",type=int,default=200);p.add_argument("--reference-warm",type=int,default=5)
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--warm",type=int,default=2)
    p.add_argument("--batch",type=int,default=4096);p.add_argument("--dim",type=int,default=64);p.add_argument("--layers",type=int,default=2)
    p.add_argument("--cl-samples",type=int,default=1024);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--view-mode",choices=["topk","factorized","binary"],default="topk")
    p.add_argument("--reference-lr",type=float,default=.005);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--local-scale",type=float,default=.12);p.add_argument("--residual-cap",type=float,default=.20)
    p.add_argument("--kappa",type=float,default=.8);p.add_argument("--distill",type=float,default=.05)
    p.add_argument("--min-rating",type=int,default=4);p.add_argument("--hard-negatives",type=int,default=4)
    p.add_argument("--refresh",type=int,default=2);p.add_argument("--permutations",type=int,default=50)
    p.add_argument("--credits",nargs="+",choices=CREDITS,default=["uniform","shapley"])
    p.add_argument("--repair",action="store_true")
    p.add_argument("--transfer",choices=["both","local","global"],default="both")
    p.add_argument("--final-test",action="store_true")
    return p

def run(a):
    if a.dataset=="ihgcl":
        if a.protocol not in ("released","released-dense"):raise ValueError("Use released or released-dense")
        a.data=str(ensure_released(a.data));a.min_rating=1
    elif a.dataset!="synthetic":
        if a.protocol not in ("temporal","random"):raise ValueError("Use temporal or random")
        a.data=str(ensure_dataset(a.dataset,a.data))
    elif a.protocol not in ("temporal","random"):raise ValueError("Use temporal for synthetic")
    if not (0<=a.reference_warm<a.reference_epochs and 0<=a.warm<a.epochs):raise ValueError("Invalid training budgets")
    if not {"uniform","shapley"}.issubset(a.credits):raise ValueError("Uniform and Shapley controls required")
    if len(set(a.credits))!=len(a.credits) or len(set(a.seeds))!=len(a.seeds):raise ValueError("Duplicate arms/seeds")
    root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    refroot=root/"reference";armroot=root/"arms"
    lock=root/"campaign.json"
    decl={k:v for k,v in vars(a).items() if k not in ("out","final_test")}
    decl["source"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    if lock.exists() and json.loads(lock.read_text())!=decl:raise RuntimeError("Campaign changed; choose a new root")
    if not lock.exists():
        if a.final_test or list(root.rglob("manifest.json")):raise RuntimeError("No matching frozen campaign")
        save_json(lock,decl)
    refarm="ihgcl_rebuilt__uniform__none__none"
    arms=[("ihgcl_rebuilt","uniform")]+[("dyhucog",c) for c in a.credits]
    tasks=[]
    for seed in a.seeds:
        ref=refroot/a.dataset/str(seed)/refarm
        tasks.append((seed,ref,"ihgcl_rebuilt","uniform",None))
        for model,credit in arms:
            path=armroot/a.dataset/str(seed)/"__".join((model,credit,"none","none"))
            tasks.append((seed,path,model,credit,ref/"selected.pt"))
    if a.final_test:
        missing=[str(path) for _,path,_,_,_ in tasks if not (path/"complete.json").exists()]
        if missing:raise RuntimeError("Complete every declared training arm before test: "+str(missing))
    for seed,path,model,credit,checkpoint in tasks:
        if (path/("test.json" if a.final_test else "complete.json")).exists():continue
        reference=checkpoint is None
        opts=[sys.executable,"-m","dyhucog.train","--dataset",a.dataset,"--protocol",a.protocol,
              "--min-rating",str(a.min_rating),"--split-seed",str(a.split_seed),"--seed",str(seed),
              "--model",model,"--credit",credit,"--version","v2","--intent-mode","metapath","--view-mode",a.view_mode,
              "--dim",str(a.dim),"--layers",str(a.layers),"--batch",str(a.batch),"--threads",str(a.threads),
              "--device",a.device,"--patience","0","--cl-samples",str(a.cl_samples),"--schedule","constant",
              "--hard-negatives",str(1 if reference else a.hard_negatives),"--refresh",str(a.refresh),"--permutations",str(a.permutations),
              "--epochs",str(a.reference_epochs if reference else a.epochs),
              "--warm",str(a.reference_warm if reference else a.warm),
              "--lr",str(a.reference_lr if reference else a.lr),"--out",str(path)]
        if a.data:opts+=["--data",a.data]
        if checkpoint is not None:
            opts+=["--backbone-checkpoint",str(checkpoint),"--epoch-offset",str(a.reference_epochs)]
        if model=="dyhucog":
            if a.repair:opts+=["--repair","--transfer",a.transfer]
            opts+=["--fusion","protected","--local-scale",str(a.local_scale),"--residual-cap",str(a.residual_cap),
                   "--kappa",str(a.kappa),"--ema",".35","--credit-schedule","ramp","--loss-schedule","decay","--distill",str(a.distill)]
        if a.final_test:opts+=["--final-test"]
        elif (path/"manifest.json").exists():opts+=["--resume"]
        print("RUN",path,flush=True);subprocess.run(opts,check=True)
    split="test" if a.final_test else "val"
    report(refroot,split,reference=refarm);report(armroot,split)
    ref=pd.read_csv(refroot/("report_"+split)/"seed_metrics.csv");ref["arm"]="ihgcl_rebuilt_frozen_reference"
    table=pd.concat([ref,pd.read_csv(armroot/("report_"+split)/"seed_metrics.csv")],ignore_index=True)
    table.to_csv(root/(split+"_comparison.csv"),index=False)
    p=table.pivot(index="seed",columns="arm",values="ndcg")
    full=p["dyhucog__shapley__none__none"]
    targets=["ihgcl_rebuilt_frozen_reference",refarm]+["dyhucog__"+c+"__none__none" for c in a.credits if c!="shapley"]
    evidence={}
    for target in targets:
        delta=full-p[target];margin=.002 if target=="dyhucog__uniform__none__none" else 0.
        success=bool(delta.mean()>=margin and (delta>0).all())
        evidence[target]={"margin":margin,"mean_delta":float(delta.mean()),"positive":int((delta>0).sum()),
                          "seeds":len(delta),"status":"pass" if len(delta)>=5 and success else "fail" if len(delta)>=5 else "screen-only",
                          "screen_margin_met":success}
    # Preserve recall, coverage and semantic diversity relative to the matched uniform.
    for metric,margin in (("recall",-.002),("coverage",0.),("ild",0.)):
        q=table.pivot(index="seed",columns="arm",values=metric)
        delta=(q["dyhucog__shapley__none__none"]-q["dyhucog__uniform__none__none"]).dropna()
        evidence[metric]={"margin":margin,"mean_delta":float(delta.mean()) if len(delta) else None,
                          "seeds":len(delta),"status":"insufficient" if len(delta)<5 else "pass" if delta.mean()>=margin else "fail"}
    save_json(root/(split+"_gate.json"),dict(comparisons=evidence,scope="Paired engineering gates; no statistical superiority claim. Frozen reference shared by arms; continuation uses same additional epoch and pair budget."))
    print(table[["seed","arm","ndcg","recall","coverage","ild","seconds"]].to_string(index=False))
    print(json.dumps(evidence,indent=2))
if __name__=="__main__":run(parser().parse_args())
