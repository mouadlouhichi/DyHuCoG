"""Validation-only DyHuCoG confidence + explanation campaign.

Accuracy is attributed to the train-only confidence teacher, not Shapley.
The legacy Shapley optimizer remains an explicit matched comparator.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from .train import dataset,save_json
from .download import ensure_dataset
from .released import ensure_released
from .confidence import build,MAX_ITEMS
from .explain_confidence import audit
from .report import paired,holm

PRIMARY="confidence_both"
SCREEN=7101
CONFIRM=(7102,7103,7104,7105,7106)
# name, model, graph credit, policy, placement, component ablation
CORE=(
    ("continuation","ihgcl_rebuilt","uniform",None,None,"none"),
    ("dyhucog_uniform","dyhucog","uniform",None,None,"none"),
    ("dyhucog_shapley","dyhucog","shapley",None,None,"none"),
    ("confidence_uniform","dyhucog","uniform","uniform","both","none"),
    ("confidence_random","dyhucog","uniform","random","both","none"),
    (PRIMARY,"dyhucog","uniform","base","both","none"),
    ("confidence_graph","dyhucog","uniform","base","graph","none"),
    ("confidence_rank","dyhucog","uniform","base","rank","none"),
    *((f"confidence_{p}","dyhucog","uniform",p,"both","none") for p in ("singleton","loss","knn","ease")),
)
ABLATIONS=("no_hyper","no_dynamic","no_hierarchy","no_attention","no_context","no_preference","no_autoencoder","no_contrast","no_diversity","no_ib")
BASELINES=("lightgcn","hpcf","mf","ncf","hccf","sgl","simgcl")
ACCURACY_CONTROLS=("reference","continuation","dyhucog_uniform","dyhucog_shapley","confidence_uniform","confidence_random","confidence_singleton","confidence_loss","confidence_knn","confidence_ease","confidence_graph","confidence_rank")

def src():
    root=Path(__file__).parent
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}

def declaration(a):
    return dict(config={k:v for k,v in vars(a).items() if k not in ("out","stage")},source=src())

def run_task(a,seed,split_seed,path,model,credit="uniform",policy=None,placement=None,ablation="none",ref=None,teacher=None,budget=None):
    if (path/"test.json").exists():raise RuntimeError("Test result found in development root")
    if (path/"complete.json").exists():return
    budget=budget or a.epochs
    opts=[sys.executable,"-m","dyhucog.train","--validation-only","--dataset",a.dataset,
          "--protocol",a.protocol,"--seed",str(seed),"--split-seed",str(split_seed),"--min-rating",str(1 if a.dataset=="ihgcl" else 4),
          "--model",model,"--credit",credit,"--ablation",ablation,"--epochs",str(budget),"--warm",str(min(2,budget-1)),
          "--patience","0","--batch",str(a.batch),"--dim",str(a.dim),"--layers","2","--device",a.device,"--threads",str(a.threads),
          "--lr",str(a.lr if ref else a.reference_lr),"--cl-samples",str(a.cl_samples),"--hard-negatives","1",
          "--intent-mode","metapath","--view-mode","topk","--paper-loss","--permutations","32","--max-players","8","--out",str(path)]
    if a.data:opts+=["--data",a.data]
    if ref:opts+=["--backbone-checkpoint",str(ref),"--epoch-offset",str(a.reference_epochs)]
    if model=="dyhucog":
        opts+=["--fusion","protected","--repair","--direct-diversity","--transfer","both","--local-scale",".12","--residual-cap",".20",
               "--distill",".10","--kappa",".8","--diversity",".02","--ema",".35","--credit-schedule","ramp","--loss-schedule","decay"]
        if policy:opts+=["--confidence-file",str(teacher),"--confidence-policy",policy,"--confidence-placement",placement]
    if (path/"manifest.json").exists():opts+=["--resume"]
    print("RUN",path,flush=True);subprocess.run(opts,check=True)

def read_arm(path,d,arm,seed):
    m=json.loads((path/"manifest.json").read_text());v=json.loads((path/"validation.json").read_text());done=json.loads((path/"complete.json").read_text())
    if m["split_sha"]!=d.fingerprint or m["source"]!=src():raise RuntimeError("Arm provenance mismatch")
    if hashlib.sha256((path/"selected.pt").read_bytes()).hexdigest()!=done["checkpoint_sha256"]:raise RuntimeError("Checkpoint digest mismatch")
    h=json.loads((path/"history.json").read_text())
    with np.load(path/"validation_users.npz") as z:rows={k:z[k].copy() for k in ("users","ndcg","recall","ild","cold_item_recall")}
    result=dict(seed=seed,arm=arm,epoch=v["epoch"],split_sha=m["split_sha"],seconds=float(sum(r["seconds"] for r in h)),**v["metrics"])
    return result,rows

def finite_json(x):
    if isinstance(x,dict):return {k:finite_json(v) for k,v in x.items()}
    if isinstance(x,list):return [finite_json(v) for v in x]
    if isinstance(x,(np.floating,float)) and not np.isfinite(x):return None
    if isinstance(x,np.generic):return x.item()
    return x

def per_seed(a,root,seed):
    split_seed=20261300+seed-7100 # fixed integer seed, not a calendar date
    d=dataset(SimpleNamespace(dataset=a.dataset,data=a.data,protocol=a.protocol,seed=seed,split_seed=split_seed,
                              model="ihgcl_rebuilt",view_mode="topk",min_rating=1 if a.dataset=="ihgcl" else 4))
    if d.shape[1]>MAX_ITEMS:raise ValueError("Dataset exceeds exact EASE teacher budget")
    folder=root/str(seed);folder.mkdir(parents=True,exist_ok=True)
    dev="cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device
    teacher=folder/"confidence.npz"
    teacher_meta=build(d,teacher,seed+21,a.threads,dev,a.teacher_epochs,200,.5,.2)
    ref=folder/"reference";run_task(a,seed,split_seed,ref,"ihgcl_rebuilt",budget=a.reference_epochs)
    for name,model,credit,policy,placement,abl in CORE:
        run_task(a,seed,split_seed,folder/name,model,credit,policy,placement,abl,ref/"selected.pt",teacher)
    if a.stage=="confirm":
        for name in BASELINES:run_task(a,seed,split_seed,folder/name,name,budget=a.reference_epochs+a.epochs)
        for abl in ABLATIONS:
            run_task(a,seed,split_seed,folder/abl,"dyhucog","uniform","base","both",abl,ref/"selected.pt",teacher)
    names=["reference"]+[x[0] for x in CORE]+(list(BASELINES)+list(ABLATIONS) if a.stage=="confirm" else [])
    records=[];cache={}
    for arm in names:
        r,v=read_arm(folder/arm,d,arm,seed);records.append(r);cache[arm]=v
        if not np.array_equal(v["users"],cache["reference"]["users"]):raise RuntimeError("Unmatched users")
    tab=pd.DataFrame(records);tab.to_csv(folder/"metrics.csv",index=False)
    t=tab.set_index("arm");p=t.loc[PRIMARY];u=t.loc["dyhucog_uniform"];refrow=t.loc["reference"]
    checks={f"beats_{k}":bool(p.ndcg>t.loc[k,"ndcg"]) for k in ACCURACY_CONTROLS}
    checks.update(margin_vs_uniform=bool(p.ndcg-t.loc["confidence_uniform","ndcg"]>=.002),
                  recall_guard=bool(p.recall>=u.recall-.002),coverage_guard=bool(p.coverage>=u.coverage),
                  diversity_guard=bool(pd.notna(p.ild) and pd.notna(u.ild) and p.ild>=u.ild) if d.item_meta.shape[1] else bool(p.latent_ild>=u.latent_ild))
    names_=[k for k in names if k!=PRIMARY]
    stats={}
    for metric in ("ndcg","recall","ild","cold_item_recall"):
        r=[paired(cache[PRIMARY][metric]-cache[k][metric]) for k in names_]
        stats[metric]={k:dict(**v,t_p_holm=float(q)) for k,v,q in zip(names_,r,holm([v.get("t_p",np.nan) for v in r]))}
    explanation=audit(folder/PRIMARY,users=a.audit_users,groups=8,seed=seed+31)
    legacy=audit(folder/"dyhucog_shapley",users=a.audit_users,groups=8,seed=seed+31)
    result=dict(seed=seed,split_sha=d.fingerprint,accuracy_checks=checks,accuracy_pass=all(checks.values()),
                explanation_fidelity_pass=explanation["pass_fidelity"],legacy_explanation_fidelity_pass=legacy["pass_fidelity"],
                teacher_seconds=teacher_meta["seconds"],summary=records,paired_user=stats,
                explanation_summary={k:explanation[k] for k in ("users","checks","max_score_error","max_efficiency","seconds","mean")},
                scope="Development validation only; confidence is the learning mechanism, Shapley explains the conditional local margin")
    save_json(folder/"result.json",finite_json(result));print(json.dumps(finite_json(result),indent=2),flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["ihgcl","ml1m","ml100k","synthetic"],default="ihgcl")
    p.add_argument("--data");p.add_argument("--out",default="runs/confidence-final")
    p.add_argument("--stage",choices=["screen","confirm"],default="screen")
    p.add_argument("--reference-epochs",type=int,default=60);p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--teacher-epochs",type=int,default=12);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--batch",type=int,default=4096);p.add_argument("--dim",type=int,default=64);p.add_argument("--cl-samples",type=int,default=1024)
    p.add_argument("--reference-lr",type=float,default=.005);p.add_argument("--lr",type=float,default=.0005);p.add_argument("--audit-users",type=int,default=256)
    a=p.parse_args()
    if min(a.reference_epochs,a.epochs)<2 or min(a.teacher_epochs,a.threads,a.audit_users,a.batch,a.dim)<1:raise ValueError("Invalid budget")
    a.protocol="released" if a.dataset=="ihgcl" else "temporal"
    if a.dataset=="ihgcl":a.data=str(ensure_released(a.data or "data/ihgcl-ml1m"))
    elif a.dataset!="synthetic":a.data=str(ensure_dataset(a.dataset,a.data))
    else:a.data=None
    if a.data:a.data=str(Path(a.data).resolve())
    root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    decl=declaration(a);lp=root/"campaign.json"
    if lp.exists() and json.loads(lp.read_text())!=decl:raise RuntimeError("Campaign mismatch")
    if not lp.exists():save_json(lp,decl)
    if a.stage=="confirm":
        screen=json.loads((root/str(SCREEN)/"result.json").read_text())
        if not screen["accuracy_pass"] or not screen["explanation_fidelity_pass"]:raise RuntimeError("Screen failed; preserve evidence rather than retuning")
    seeds=(SCREEN,) if a.stage=="screen" else CONFIRM
    results=[per_seed(a,root,s) for s in seeds]
    if a.stage=="confirm":
        tab=pd.DataFrame([v for r in results for v in r["summary"]]);tab.to_csv(root/"confirmation_metrics.csv",index=False)
        p=tab.pivot(index="seed",columns="arm",values="ndcg")
        names=list(ACCURACY_CONTROLS)+list(BASELINES);raw=[paired(p[PRIMARY]-p[k]) for k in names];adj=holm([r["t_p"] for r in raw])
        stats={k:dict(**v,t_p_holm=float(q)) for k,v,q in zip(names,raw,adj)}
        checks={k:bool(v["positive"]==len(seeds) and np.isfinite(v["t_p_holm"]) and v["t_p_holm"]<.05) for k,v in stats.items()}
        evidence=dict(seeds=list(seeds),mean_ndcg={k:float(p[k].mean()) for k in p},paired_seed=stats,checks=checks,
                      accuracy_pass=all(r["accuracy_pass"] for r in results) and all(checks.values()),
                      explanation_fidelity_pass=all(r["explanation_fidelity_pass"] for r in results),
                      scope="Five development splits; not independent external validation; no final test")
        save_json(root/"confirmation.json",finite_json(evidence));print(json.dumps(finite_json(evidence),indent=2))
if __name__=="__main__":main()
