"""Exploratory validation-only optimization screen; no official test scoring."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from dyhucog import epoch_checkpoint as ec
from dyhucog.data import fingerprint
from dyhucog.experiment import expected_ledger
from dyhucog.native.catalogue import EncoderConfig
from dyhucog.native import training as tr, curve
from experiments import attention_shapley_slate as ex, combined_rerank as rr

SPLIT=9321
SEED=2032
EPOCHS=120
SCHEDULE=(20,40,60,80,100,120)
NATIVE={
    "attention":dict(),
    "constant":dict(decay=1.),
    "bpr":dict(rank="bpr"),
    "sampled_l2":dict(sampled_regularization=True),
    "bpr_constant":dict(rank="bpr",decay=1.),
    "contrast":dict(contrast_weight=.001),
    "combined":dict(rank="bpr",decay=1.,sampled_regularization=True,contrast_weight=.001),
}
ARMS=tuple(NATIVE)+("simgcl",)
RATES={a:([.01,.03] if a=="simgcl" else [.002,.004]) for a in ARMS}
POLICY=dict(rr.V17_POLICY)
QUALITY=dict(ex.QUALITY)
MARGIN=.002
STOP=("Exploratory, same validation used for selection and screen. Advance to separately declared "
      "full campaign only if a nonreference backbone gains .002 over Attention and beats short-budget "
      "SimGCL, its fixed Shapley policy gains .002 over its own raw ranking, beats every fixed-policy "
      "control and fixed-policy reranked SimGCL, and retains all quality metrics. Never score test.")

def config(arm,lr,epochs):
    options=dict(NATIVE.get(arm,{}))
    decay=options.pop("decay",.96)
    return EncoderConfig(seed=SEED,epochs=epochs,learning_rate=lr,decay=decay),tr.BackboneOptimization(**options)

def schedule(args):
    return (2,4) if args.synthetic else SCHEDULE

def data(args):
    x,ctx=ex.synthetic() if args.synthetic else ex.positives(args.data)
    train,val,_=ex.split(x,SPLIT)
    return train,val,ctx

def specification(args,train,val,ctx):
    root=Path(__file__).resolve().parents[1]
    return dict(source=ex.identity(None),runner=ex.digest(Path(__file__)),
        worker=ex.digest(root/"experiments/backbone_optimization_worker.py"),
        split=fingerprint(train,val,ctx),split_seed=SPLIT,training_seed=SEED,
        epochs=list(schedule(args)),arms=NATIVE,rates=RATES,policy=POLICY,
        quality=QUALITY,margin=MARGIN,stop=STOP,synthetic=args.synthetic,
        metric_split="validation",official_test_evaluated=False)

def fit(args):
    """Fresh process per fit. Best epoch uses raw full-catalogue validation NDCG only."""
    train,val,ctx=data(args)
    cfg,options=config(args.arm,args.lr,schedule(args)[-1])
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    receipt=out/"fit.json";factors=out/"factors.npz";resume=out/"epoch.npz"
    if receipt.exists():return
    users=rr.eligible_users(train,val)
    previous=ec.elapsed(resume);started=perf_counter();hist=[];audit=[]
    curve.EPOCHS=schedule(args)
    def score(epoch,arrays):
        top,_=rr.candidates(arrays,train,users,width=rr.K)
        hit=np.asarray(val[np.repeat(users,rr.K),top.ravel()]).reshape(top.shape)>0
        disc=1/np.log2(np.arange(2,rr.K+2))
        ideal=np.cumsum(disc)[np.minimum(val.getnnz(1)[users],rr.K)-1]
        ndcg=float((hit@disc/ideal).mean())
        if ndcg>max((r["ndcg"] for r in hist),default=-1.):
            ex.save_arrays(factors,arrays,epoch=epoch)
        print(args.arm,args.lr,epoch,"validation NDCG",ndcg,flush=True)
        return dict(epoch=epoch,ndcg=ndcg)
    if args.arm in NATIVE:
        ref=tr.EdgeRefresher(train,ctx,tr.RefreshConfig(credit_workers=4))
        model,*_=tr.train_weighted(train,cfg,ref,"attention",audit=audit,
            resume_path=resume,curve=hist,curve_fn=lambda e,f:score(e,dict(U=f.users,I=f.items)),
            route="joint",optimization=None if args.arm=="attention" else options)
    else:
        from dyhucog.native.baselines import _fit_single,freeze_baseline
        def hook(e,m):hist.append(score(e,freeze_baseline(m,"simgcl").arrays))
        hook.curve=hist
        model,_,audit=_fit_single("simgcl",cfg,train,dict(ex.BASELINES["simgcl"],learning_rate=args.lr),ctx,hook,resume_path=resume)
    best=max(hist,key=lambda r:(r["ndcg"],-r["epoch"]))
    _,md=ex.load_arrays(factors)
    if md["epoch"]!=best["epoch"]:raise ValueError("Best factors mismatch")
    ex.write(receipt,dict(arm=args.arm,lr=args.lr,config=asdict(cfg),optimization=asdict(options),
        best=best,curve=hist,audit=audit,sha=ex.digest(factors),seconds=previous+perf_counter()-started))
    ec.clear(resume)

def check_receipt(row,arm,lr,expected,args,path):
    cfg,options=config(arm,lr,schedule(args)[-1])
    if (row["arm"]!=arm or row["lr"]!=lr or row["config"]!=asdict(cfg)
        or row["optimization"]!=asdict(options) or row["audit"]!=expected
        or row["sha"]!=ex.digest(path/"factors.npz")
        or [r["epoch"] for r in row["curve"]]!=list(schedule(args))):
        raise ValueError("Fit receipt mismatch: "+arm)
    if row["best"]!=max(row["curve"],key=lambda r:(r["ndcg"],-r["epoch"])):
        raise ValueError("Invalid chosen epoch")

def gate(rows,selected,controls):
    h=rows[selected];ref=rows["attention"];sim=rows["simgcl"]
    delta={m:h["shapley"][m]-h["raw"][m] for m in ("ndcg",*QUALITY)}
    checks=dict(new_backbone=selected!="attention",
        backbone_gain=h["raw"]["ndcg"]-ref["raw"]["ndcg"]>=MARGIN,
        raw_beats_simgcl=h["raw"]["ndcg"]>sim["raw"]["ndcg"],
        reranked_beats_simgcl=h["shapley"]["ndcg"]>sim["shapley"]["ndcg"],
        shapley_margin=delta["ndcg"]>=MARGIN,
        shapley_specific=all(h["shapley"]["ndcg"]>m["ndcg"] for m in controls.values()),
        quality_retained=all(delta[m]>=-t for m,t in QUALITY.items()))
    return dict(checks=checks,advance=all(checks.values()),shapley_delta=delta,
        raw_delta_vs_attention=h["raw"]["ndcg"]-ref["raw"]["ndcg"],
        raw_delta_vs_simgcl=h["raw"]["ndcg"]-sim["raw"]["ndcg"],
        reranked_delta_vs_simgcl=h["shapley"]["ndcg"]-sim["shapley"]["ndcg"],
        controls_beaten=sum(h["shapley"]["ndcg"]>m["ndcg"] for m in controls.values()),
        controls_total=len(controls))

def run(args):
    start=perf_counter();out=args.output;out.mkdir(parents=True,exist_ok=True)
    train,val,ctx=data(args)
    d=json.loads(json.dumps(specification(args,train,val,ctx)))
    manifest=out/"declaration.json"
    if manifest.exists():
        if ex.read(manifest)!=d:raise ValueError("Resume declaration mismatch")
    elif any(out.iterdir()):raise ValueError("Expected empty run directory")
    else:ex.write(manifest,d)
    expected=expected_ledger(train,EncoderConfig(seed=SEED,epochs=schedule(args)[-1]))
    trials={};chosen={}
    for arm in ARMS:
        rows=[]
        for index,lr in enumerate(RATES[arm]):
            path=out/"fits"/arm/str(index);receipt=path/"fit.json"
            if not receipt.exists():
                cmd=[sys.executable,"-u","-m","experiments.backbone_optimization_worker","--arm",arm,
                     "--lr",str(lr),"--out",str(path)]
                cmd+=["--synthetic"] if args.synthetic else ["--data",str(args.data)]
                subprocess.run(cmd,check=True,cwd=ex.ROOT)
            row=ex.read(receipt);check_receipt(row,arm,lr,expected,args,path);rows.append(row)
        trials[arm]=rows
        chosen[arm]=max(range(len(rows)),key=lambda i:(rows[i]["best"]["ndcg"],-i))
        print("Selected",arm,rows[chosen[arm]]["best"],flush=True)
    selected=max(NATIVE,key=lambda a:trials[a][chosen[a]]["best"]["ndcg"])
    users=rr.eligible_users(train,val);sim=rr.profile_similarity(train);results={};controls={};credit_checks={}
    # Evaluate all selected models with the identical frozen R80 policy, not a new search.
    for arm in ARMS:
        arrays,_=ex.load_arrays(out/"fits"/arm/str(chosen[arm])/"factors.npz")
        sl=rr.Slates(arrays,train,users,ctx,SEED)
        rules=rr.STATIC if arm==selected else ("shapley",)
        raw,_=rr.metrics(sl.base(),users,train,val,ctx,sim)
        m,_=rr.metrics(sl.slate("shapley",POLICY,rules),users,train,val,ctx,sim)
        results[arm]=dict(raw=raw,shapley=m)
        credit_checks[arm]=sl.credits(POLICY["pool"],POLICY["game"],rules)[2]
        if arm==selected:
            for r in rr.CONTROLS:
                controls[r],_=rr.metrics(sl.slate(r,POLICY,rules),users,train,val,ctx,sim)
        sl.clear()
        print("Reranked",arm,raw["ndcg"],m["ndcg"],flush=True)
    decision=gate(results,selected,controls)
    report=dict(complete=True,confirmatory=False,synthetic=args.synthetic,official_test_evaluated=False,
        metric_split="validation",declaration=d,selected=selected,chosen=chosen,results=results,
        trials=trials,controls=controls,credit_checks=credit_checks,gate=decision,
        elapsed_this_invocation_seconds=perf_counter()-start,
        accumulated_fit_seconds=sum(r["seconds"] for rs in trials.values() for r in rs))
    ex.write(out/"summary.json",report);print(decision,flush=True)
    return report

def parse(worker=False):
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path);p.add_argument("--synthetic",action="store_true")
    if worker:
        p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--lr",type=float,required=True)
        p.add_argument("--out",type=Path,required=True)
    else:p.add_argument("--output",type=Path,required=True)
    return p.parse_args()

if __name__=="__main__":run(parse())
