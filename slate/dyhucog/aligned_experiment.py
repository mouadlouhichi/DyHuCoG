"""Fixed-budget released-split accuracy benchmark; never select on test.
Independent IHGCL rebuild, not official source reproduction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
from .train import save_json
from .released import ensure_released,audit_release
from .report import report
from .game import CREDITS

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/ihgcl-ml1m")
    p.add_argument("--out",default="runs/aligned-v1")
    p.add_argument("--dataset",choices=["ihgcl","synthetic"],default="ihgcl")
    p.add_argument("--seeds",nargs="+",type=int,default=[2024])
    p.add_argument("--reference-epochs",type=int,default=60)
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--dim",type=int,default=64)
    p.add_argument("--cl-samples",type=int,default=1024)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--view-mode",choices=["released","factorized","topk"],default="released")
    p.add_argument("--reference-lr",type=float,default=.005)
    p.add_argument("--lr",type=float,default=.0005)
    p.add_argument("--credits",nargs="+",choices=CREDITS,default=["uniform","shapley"])
    p.add_argument("--baselines",nargs="+",choices=["lightgcn","hpcf","mf","ncf","sgl","simgcl","lightgcl","recdcl","hccf","genremf"],default=["lightgcn","hpcf"])
    p.add_argument("--transfer",choices=["both","local","global"],default="both")
    p.add_argument("--permutations",type=int,default=50)
    p.add_argument("--final-test",action="store_true")
    return p

def run(a):
    if not (a.reference_epochs>=2 and a.epochs>=2):raise ValueError("Need at least two epochs per stage")
    if not {"uniform","shapley"}.issubset(a.credits):raise ValueError("Matched controls required")
    for seq in (a.seeds,a.credits,a.baselines):
        if len(set(seq))!=len(seq):raise ValueError("Duplicate declaration")
    if a.dataset=="synthetic" and a.view_mode=="released":raise ValueError("Synthetic needs factorized/topk")
    root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    if a.dataset=="ihgcl":
        a.data=str(ensure_released(a.data,graphs=a.view_mode=="released"))
        if a.view_mode=="released":
            evidence=audit_release(a.data,root/"release_support.json")
            if not evidence["all_released_graphs_supported"]:raise RuntimeError("Released topology audit failed")
    else:a.data=None
    decl={k:v for k,v in vars(a).items() if k not in ("out","final_test")}
    decl["source"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    lock=root/"campaign.json"
    if lock.exists():
        if json.loads(lock.read_text())!=decl:raise RuntimeError("Campaign changed; use new root")
    elif a.final_test or list(root.rglob("manifest.json")):raise RuntimeError("No matching campaign")
    else:save_json(lock,decl)
    tasks=[]
    refarm="ihgcl_rebuilt__uniform__none__none"
    for seed in a.seeds:
        ref=root/"reference"/a.dataset/str(seed)/refarm
        tasks.append((seed,ref,"ihgcl_rebuilt","uniform","reference",None))
        for model in a.baselines:
            tasks.append((seed,root/"arms"/a.dataset/str(seed)/(model+"__uniform__none__none"),model,"uniform","baseline",None))
        tasks.append((seed,root/"arms"/a.dataset/str(seed)/refarm,"ihgcl_rebuilt","uniform","continuation",ref/"selected.pt"))
        for credit in a.credits:
            tasks.append((seed,root/"arms"/a.dataset/str(seed)/("dyhucog__"+credit+"__none__none"),"dyhucog",credit,"continuation",ref/"selected.pt"))
    if a.final_test and any(not (path/"complete.json").exists() for _,path,*_ in tasks):
        raise RuntimeError("All declared training arms must complete before final test")
    for seed,path,model,credit,stage,ref in tasks:
        if (path/("test.json" if a.final_test else "complete.json")).exists():continue
        continuation=stage=="continuation"
        budget=a.epochs if continuation else a.reference_epochs+(a.epochs if stage=="baseline" else 0)
        # Baselines receive at least the total number of pair updates of DyHuCoG.
        opts=[sys.executable,"-m","dyhucog.train","--dataset",a.dataset,
              "--protocol","released-fixed" if a.dataset=="ihgcl" else "temporal","--fixed-epoch",
              "--min-rating","1","--seed",str(seed),"--model",model,"--credit",credit,
              "--epochs",str(budget),"--warm",str(min(2,budget-1)),"--patience","0",
              "--batch",str(a.batch),"--dim",str(a.dim),"--device",a.device,"--threads",str(a.threads),
              "--lr",str(a.lr if continuation else a.reference_lr),"--cl-samples",str(a.cl_samples),
              "--hard-negatives","1","--intent-mode","metapath","--view-mode",a.view_mode if model in ("ihgcl_rebuilt","dyhucog") else "factorized",
              "--paper-loss","--permutations",str(a.permutations),"--out",str(path)]
        if a.data:opts+=["--data",a.data]
        if ref:opts+=["--backbone-checkpoint",str(ref),"--epoch-offset",str(a.reference_epochs)]
        if model=="dyhucog":
            opts+=["--fusion","protected","--repair","--aligned-fixed","--transfer",a.transfer,
                   "--local-scale",".12","--residual-cap",".20","--distill",".10","--kappa",".8",
                   "--ema",".35","--credit-schedule","ramp","--loss-schedule","decay"]
        if a.final_test:opts+=["--final-test"]
        elif (path/"manifest.json").exists():opts+=["--resume"]
        print("RUN",path,flush=True);subprocess.run(opts,check=True)
    if not a.final_test:
        print("All training complete. Test unopened. Explicit --final-test required.")
        return
    report(root/"reference","test",reference=refarm);report(root/"arms","test")
    ref=pd.read_csv(root/"reference"/"report_test"/"seed_metrics.csv");ref["arm"]="ihgcl_rebuilt_frozen_reference"
    tab=pd.concat([ref,pd.read_csv(root/"arms"/"report_test"/"seed_metrics.csv")],ignore_index=True)
    tab.to_csv(root/"test_comparison.csv",index=False)
    p=tab.pivot(index="seed",columns="arm",values="ndcg")
    full=p["dyhucog__shapley__none__none"]
    evidence={}
    for name in p.columns:
        if name==full.name:continue
        delta=full-p[name];margin=.002 if name=="dyhucog__uniform__none__none" else 0.
        ok=bool(delta.mean()>=margin and (delta>0).all())
        evidence[name]=dict(mean_delta=float(delta.mean()),margin=margin,positive=int((delta>0).sum()),seeds=len(delta),screen_margin_met=ok,status=("pass" if ok else "fail") if len(delta)>=5 else "screen-only")
    for metric,margin in (("recall",-.002),("coverage",0.),("ild",0.)):
        q=tab.pivot(index="seed",columns="arm",values=metric);delta=(q[full.name]-q["dyhucog__uniform__none__none"]).dropna()
        evidence[metric]=dict(mean_delta=float(delta.mean()) if len(delta) else None,margin=margin,seeds=len(delta),status="insufficient" if len(delta)<5 else "pass" if delta.mean()>=margin else "fail")
    save_json(root/"test_gate.json",dict(target_ndcg=.27,target_observed=bool(full.mean()>=.27),mean_ndcg=float(full.mean()),comparisons=evidence,scope="Fixed-budget benchmark; in-sample local training queries, not independent attribution probes. Target is not a checkpoint selection criterion."))
    print(tab[["seed","arm","ndcg","recall","coverage","ild","seconds"]].to_string(index=False))
    print(json.dumps(evidence,indent=2))
if __name__=="__main__":run(parser().parse_args())
