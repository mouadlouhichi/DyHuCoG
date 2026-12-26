"""Predeclared validation-only campaign. Never evaluates the opened released test."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
from .train import save_json
from .released import ensure_released
from .download import ensure_dataset
from .report import report
from .models import ABLATIONS

CONTROLS=("uniform","shapley","gradient","singleton","random","shuffle","inverse","popularity","attention","off","banzhaf","loo","loss","prune_shapley","prune_random","prune_loss")
ABLATION_CHOICES=tuple(x for x in ABLATIONS if x not in ("none","no_attention","no_dynamic"))+("no_cold_prior",)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["ihgcl","ml1m","ml100k","ml10m","amazon","synthetic"],default="ihgcl")
    p.add_argument("--protocol",choices=["released","released-dense","temporal","random"],default="released")
    p.add_argument("--data");p.add_argument("--out",default="runs/transfer-v1")
    p.add_argument("--seeds",nargs="+",type=int,default=[3101])
    p.add_argument("--split-seed",type=int,default=20261206)
    p.add_argument("--reference-epochs",type=int,default=60)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--reference-lr",type=float,default=.005);p.add_argument("--lr",type=float,default=.0005)
    p.add_argument("--dim",type=int,default=64);p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch",type=int,default=4096);p.add_argument("--cl-samples",type=int,default=1024)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--view-mode",choices=["factorized","topk","binary"],default="topk")
    p.add_argument("--credits",nargs="+",choices=CONTROLS,default=["uniform","shapley","gradient","singleton","random","shuffle","inverse","popularity"])
    p.add_argument("--ablations",nargs="*",choices=ABLATION_CHOICES,default=[])
    p.add_argument("--baselines",nargs="*",choices=["lightgcn","hpcf","mf","ncf","sgl","simgcl","lightgcl","recdcl","hccf","genremf"],default=[])
    p.add_argument("--hard-negatives",type=int,default=4)
    p.add_argument("--local-scale",type=float,default=.12);p.add_argument("--residual-cap",type=float,default=.20)
    p.add_argument("--kappa",type=float,default=.8);p.add_argument("--diversity",type=float,default=.02)
    p.add_argument("--distill",type=float,default=.10);p.add_argument("--refresh",type=int,default=2)
    p.add_argument("--max-players",type=int,default=12)
    p.add_argument("--cold-prior",action="store_true")
    p.add_argument("--audit-users",type=int,default=256)
    p.add_argument("--representation-learning",action="store_true")
    p.add_argument("--data-valuation",action="store_true")
    p.add_argument("--dv-preflight")
    p.add_argument("--dv-positive-control")
    p.add_argument("--dv-version",choices=["conditional","trajectory"],default="conditional")
    p.add_argument("--dv-steps",type=int,default=3)
    p.add_argument("--dv-inner-lr",type=float,default=.0005)
    p.add_argument("--dv-episodes",type=int,default=512)
    p.add_argument("--dv-radius",type=float,default=.02)
    p.add_argument("--dv-beta",type=float,default=.5)
    p.add_argument("--interest-cap",type=float,default=.20)
    p.add_argument("--probe-loss",type=float,default=.20)
    p.add_argument("--guide-loss",type=float,default=.10)
    p.add_argument("--attention-loss",type=float,default=.10)
    return p

def run(a):
    if a.reference_epochs<2 or a.epochs<2:raise ValueError("Need at least two epochs")
    if a.data_valuation:
        from .data_valuation import CONTROLS as DV_CONTROLS
        if a.dv_version=="trajectory":
            from .trajectory import PRUNE_CONTROLS
            DV_CONTROLS=DV_CONTROLS+PRUNE_CONTROLS
        if a.representation_learning or a.ablations or a.audit_users or not set(a.credits).issubset(DV_CONTROLS) or not {"off","uniform","shapley"}.issubset(a.credits):
            raise ValueError("DV requires off/uniform/shapley, no legacy audit/ablations/representation")
        if a.dataset!="synthetic":
            if not a.dv_preflight:raise ValueError("Run exact DV preflight first")
            result=json.loads(Path(a.dv_preflight).read_text())
            required={"enough_episodes","efficiency","action_separation","interaction_share","loss_gain","margin","backbone","recall","coverage","ild","gradient","singleton","banzhaf","loo","loss","random","shuffle","inverse"}
            if a.dv_version=="trajectory":
                required.remove("loss_gain");required.update(("surrogate_skill","surrogate_credit","pruning_shapley"))
            if not result.get("pass_gate") or set(result.get("checks",{}))!=required or not all(result["checks"].values()):
                raise RuntimeError("DV preflight did not pass; do not launch full campaign")
            decl=result["declaration"]
            expected=hashlib.sha256((Path(__file__).parent/"data_valuation.py").read_bytes()).hexdigest()
            if a.dv_version=="trajectory":
                source=hashlib.sha256((Path(__file__).parent/"trajectory.py").read_bytes()).hexdigest()
                if decl["code"]["trajectory.py"]!=source or decl["code"]["data_valuation.py"]!=expected or decl["steps"]!=a.dv_steps or decl["lr"]!=a.dv_inner_lr or decl["beta"]!=a.dv_beta or decl["fit_episodes"]!=a.dv_episodes:
                    raise RuntimeError("Trajectory preflight configuration mismatch")
                if not a.dv_positive_control:raise ValueError("Run independent denoising positive control first")
                positive=json.loads(Path(a.dv_positive_control).read_text())
                from .svv_control import REQUIRED as required_pc
                if set(positive.get("checks",{}))!=required_pc or not positive.get("pass_gate") or not all(positive["checks"].values()):
                    raise RuntimeError("Positive control did not pass")
                svv_sha=hashlib.sha256((Path(__file__).parent/"svv_control.py").read_bytes()).hexdigest()
                if positive.get("dataset")!="cds" or positive.get("method")!="full-cds-dae-repaired" or positive.get("objective")!="multdae" or positive.get("source_sha256")!=svv_sha:
                    raise RuntimeError("Use matching full-CDs DAE positive control, not old MF or synthetic fixture")
            elif decl["code"]["data_valuation.py"]!=expected or decl["radius"]!=a.dv_radius or decl["beta"]!=a.dv_beta:
                raise RuntimeError("Preflight source/valuation configuration mismatch")
    elif a.representation_learning:
        from .representation import CONTROLS as REP_CONTROLS
        if not set(a.credits).issubset(REP_CONTROLS):raise ValueError("Unsupported representation controls")
        if a.audit_users:raise ValueError("Legacy edge transfer audit is not valid for representation learning; use --audit-users 0")
    elif "no_cooperative" in a.ablations:raise ValueError("no_cooperative requires representation learning")
    if not a.data_valuation and set(a.credits)&{"off","banzhaf","loo","loss","prune_shapley","prune_random","prune_loss"}:raise ValueError("DV-only credit control")
    if not {"uniform","shapley"}.issubset(a.credits):raise ValueError("Uniform and Shapley required")
    if not 2<=a.max_players<=12:raise ValueError("Use 2-12 history edges for exact paired games")
    for seq in (a.seeds,a.credits,a.ablations,a.baselines):
        if len(set(seq))!=len(seq):raise ValueError("Duplicate declaration")
    if "no_cold_prior" in a.ablations and not a.cold_prior:raise ValueError("Cold-prior ablation needs --cold-prior")
    if a.dataset=="ihgcl":
        if a.protocol not in ("released","released-dense"):raise ValueError("Use released inner validation")
        a.data=str(ensure_released(a.data))
    elif a.dataset=="synthetic":
        if a.protocol!="temporal":raise ValueError("Synthetic uses temporal label")
        a.data=None
    else:
        if a.protocol not in ("temporal","random"):raise ValueError("Use temporal/random")
        if a.dataset=="ml10m" and a.view_mode!="factorized":raise ValueError("ML10M requires factorized graph mode for scale")
        a.data=str(ensure_dataset(a.dataset,a.data))
    root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    decl={k:v for k,v in vars(a).items() if k!="out"}
    decl["source"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    if a.data_valuation and a.dv_preflight:decl["dv_preflight_sha256"]=hashlib.sha256(Path(a.dv_preflight).read_bytes()).hexdigest()
    if a.data_valuation and a.dv_positive_control:decl["dv_positive_control_sha256"]=hashlib.sha256(Path(a.dv_positive_control).read_bytes()).hexdigest()
    lock=root/"campaign.json"
    if lock.exists():
        if json.loads(lock.read_text())!=decl:raise RuntimeError("Campaign changed; choose new root")
    elif list(root.rglob("manifest.json")):raise RuntimeError("Existing legacy runs")
    else:save_json(lock,decl)
    tasks=[]
    refarm="ihgcl_rebuilt__uniform__none__none"
    for seed in a.seeds:
        ref=root/"reference"/a.dataset/str(seed)/refarm
        tasks.append((seed,ref,"ihgcl_rebuilt","uniform","none","reference",None))
        for model in a.baselines:
            tasks.append((seed,root/"arms"/a.dataset/str(seed)/(model+"__uniform__none__none"),model,"uniform","none","baseline",None))
        for model,credit,abl in [("ihgcl_rebuilt","uniform","none")]+[("dyhucog",c,"none") for c in a.credits]+[("dyhucog","shapley",ab) for ab in a.ablations]:
            path=root/"arms"/a.dataset/str(seed)/"__".join((model,credit,abl,"none"))
            tasks.append((seed,path,model,credit,abl,"continuation",ref/"selected.pt"))
    for seed,path,model,credit,abl,stage,ref in tasks:
        if (path/"test.json").exists():raise RuntimeError("Test result found in validation-only root")
        if (path/"complete.json").exists():continue
        continuation=stage=="continuation"
        budget=a.epochs if continuation else a.reference_epochs+(a.epochs if stage=="baseline" else 0)
        opts=[sys.executable,"-m","dyhucog.train","--validation-only","--dataset",a.dataset,
              "--protocol",a.protocol,"--min-rating",str(1 if a.dataset=="ihgcl" else 4),
              "--split-seed",str(a.split_seed),"--seed",str(seed),"--model",model,"--credit","shapley" if a.data_valuation and model=="dyhucog" else credit,"--ablation",abl,
              "--epochs",str(budget),"--warm",str(min(2,budget-1)),"--patience","0",
              "--batch",str(a.batch),"--dim",str(a.dim),"--layers",str(a.layers),"--device",a.device,"--threads",str(a.threads),
              "--lr",str(a.lr if continuation else a.reference_lr),"--cl-samples",str(a.cl_samples),
              "--hard-negatives",str(a.hard_negatives if continuation else 1),"--intent-mode","metapath","--view-mode",a.view_mode,
              "--paper-loss","--refresh",str(a.refresh),"--max-players",str(a.max_players),"--out",str(path)]
        if a.data:opts+=["--data",a.data]
        if ref:opts+=["--backbone-checkpoint",str(ref),"--epoch-offset",str(a.reference_epochs)]
        if model=="dyhucog":
            opts+=["--fusion","protected","--repair","--direct-diversity",
                   "--local-scale",str(a.local_scale),"--residual-cap",str(a.residual_cap),
                   "--distill",str(a.distill),"--kappa",str(a.kappa),"--diversity",str(a.diversity),
                   "--ema",".35","--credit-schedule","ramp","--loss-schedule","decay"]
            if a.data_valuation:
                opts+=["--transfer","both","--dv-credit",credit,"--dv-episodes",str(a.dv_episodes),"--dv-radius",str(a.dv_radius),"--dv-beta",str(a.dv_beta),"--dv-version",a.dv_version,"--dv-steps",str(a.dv_steps),"--dv-inner-lr",str(a.dv_inner_lr)]
            elif a.representation_learning:
                opts+=["--representation-learning","--transfer","both","--interest-cap",str(a.interest_cap),
                       "--probe-loss",str(a.probe_loss),"--guide-loss",str(a.guide_loss),"--attention-loss",str(a.attention_loss)]
            else:opts+=["--paired-transfer","--transfer","local"]
            if a.cold_prior and abl!="no_cold_prior":opts+=["--cold-prior"]
        if (path/"manifest.json").exists():opts+=["--resume"]
        print("RUN",path,flush=True);subprocess.run(opts,check=True)
    report(root/"reference","val",reference=refarm);report(root/"arms","val")
    reference=pd.read_csv(root/"reference"/"report_val"/"seed_metrics.csv")
    reference["arm"]="ihgcl_rebuilt_frozen_reference"
    tab=pd.concat([reference,pd.read_csv(root/"arms"/"report_val"/"seed_metrics.csv")],ignore_index=True)
    if tab.groupby("seed").split_sha.nunique().max()!=1:raise RuntimeError("Unmatched split")
    tab.to_csv(root/"val_comparison.csv",index=False)
    p=tab.pivot(index="seed",columns="arm",values="ndcg")
    full=p["dyhucog__shapley__none__none"]
    evidence={}
    from .report import paired
    for name in p.columns:
        if name==full.name:continue
        delta=full-p[name];margin=.002 if name=="dyhucog__uniform__none__none" else 0.
        success=bool(delta.mean()>=margin and (delta>0).all())
        evidence[name]=dict(mean_delta=float(delta.mean()),margin=margin,positive=int((delta>0).sum()),seeds=len(delta),
                            screen_margin_met=success,status=("pass" if success else "fail") if len(delta)>=5 else "screen-only")
    for metric,margin in (("recall",-.002),("coverage",0.),("ild",0.)):
        q=tab.pivot(index="seed",columns="arm",values=metric);delta=(q[full.name]-q["dyhucog__uniform__none__none"]).dropna()
        evidence[metric]=dict(mean_delta=float(delta.mean()) if len(delta) else None,margin=margin,seeds=len(delta),
                              screen_margin_met=bool(len(delta) and delta.mean()>=margin),status="insufficient" if len(delta)<5 else "pass" if delta.mean()>=margin else "fail")
    save_json(root/"val_gate.json",dict(comparisons=evidence,screen_pass=all(v.get("screen_margin_met",False) for v in evidence.values()),
        scope="Validation-only development; same engineering margins, no test or significance claim."))
    print(tab[["seed","arm","ndcg","recall","coverage","ild","seconds"]].to_string(index=False))
    print(json.dumps(evidence,indent=2))
    if a.audit_users>0:
        from .transfer_audit import audit
        for seed,path,model,credit,abl,stage,ref in tasks:
            if model=="dyhucog" and credit=="shapley" and abl=="none":
                audit(path,a.audit_users)
if __name__=="__main__":run(parser().parse_args())
