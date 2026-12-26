"""Staged 10-baseline budget screen; exploratory validation only."""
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

SPLIT=9322
SEED=2033
EPOCHS=240
SCHEDULE=tuple(range(20,EPOCHS+1,20))
MODEL="attention"
FRONTIER=("simgcl","recdcl","lightgcn")
REMAINING=tuple(b for b in ex.BASELINES if b not in FRONTIER)
ARMS=(MODEL,*FRONTIER,*REMAINING)
# Equal number of predeclared trials and epochs. Native schedule is one
# tunable recipe; all baseline regularization/contrast settings stay fixed.
RECIPES={a:tuple(dict(lr=lr,decay=.96) for lr in
                ((.001,.002,.004,.008) if a=="hpcf" else (.003,.01,.03,.06)))
         for a in ex.BASELINES}
RECIPES[MODEL]=(dict(lr=.002,decay=.96),dict(lr=.004,decay=.96),
                dict(lr=.008,decay=.96),dict(lr=.004,decay=.98))
POLICY=dict(rr.V17_POLICY)
QUALITY=dict(ex.QUALITY)
MARGIN=.002
STOP=("Fresh validation split only. Same 4 trials, 240 epochs, pair ledger and "
      "raw NDCG selection grid per fitted model. Train Attention and the three "
      "historical blockers first; continue to the other seven only if Attention "
      "beats each in raw and fixed-policy reranked NDCG. Independent reranking "
      "margin, controls and quality are separate gates. No official test or "
      "confirmation; a full validation win still needs individually tuned "
      "reranked baselines and fresh five-split confirmation.")

def config(arm,trial,epochs):
    r=RECIPES[arm][trial]
    return EncoderConfig(seed=SEED,epochs=epochs,learning_rate=r["lr"],decay=r["decay"])

def schedule(args):
    return (2,4) if args.synthetic else SCHEDULE

def data(args):
    x,ctx=ex.synthetic() if args.synthetic else ex.positives(args.data)
    train,val,_=ex.split(x,SPLIT)
    return train,val,ctx

def specification(args,train,val,ctx):
    root=Path(__file__).resolve().parents[1]
    return dict(source=ex.identity(None),runner=ex.digest(Path(__file__)),
        worker=ex.digest(root/"experiments/baseline_frontier_worker.py"),
        initializer=ex.digest(root/"experiments/historical_fusion_worker.py"),
        split=fingerprint(train,val,ctx),split_seed=SPLIT,training_seed=SEED,
        epochs=list(schedule(args)),arms=ARMS,recipes=RECIPES,policy=POLICY,
        quality=QUALITY,margin=MARGIN,stop=STOP,synthetic=args.synthetic,
        metric_split="validation",official_test_evaluated=False)

def fit(args):
    """Fresh process per fit. Best epoch uses raw full-catalogue validation NDCG only."""
    train,val,ctx=data(args)
    cfg=config(args.arm,args.trial,schedule(args)[-1])
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    receipt=out/"fit.json";factors=out/"factors.npz";resume=out/"epoch.npz"
    if receipt.exists():return
    users=rr.eligible_users(train,val)
    previous=ec.elapsed(resume);started=perf_counter();hist=[];audit=[]
    curve.EPOCHS=schedule(args)
    def score(epoch,arrays):
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Nonfinite factor arrays: "+args.arm)
        top,_=rr.candidates(arrays,train,users,width=rr.K)
        hit=np.asarray(val[np.repeat(users,rr.K),top.ravel()]).reshape(top.shape)>0
        disc=1/np.log2(np.arange(2,rr.K+2))
        ideal=np.cumsum(disc)[np.minimum(val.getnnz(1)[users],rr.K)-1]
        ndcg=float((hit@disc/ideal).mean())
        if ndcg>max((r["ndcg"] for r in hist),default=-1.):
            ex.save_arrays(factors,arrays,epoch=epoch)
        print(args.arm,args.trial,epoch,"validation NDCG",ndcg,flush=True)
        return dict(epoch=epoch,ndcg=ndcg)
    if args.arm==MODEL:
        ref=tr.EdgeRefresher(train,ctx,tr.RefreshConfig(credit_workers=4))
        model,*_=tr.train_weighted(train,cfg,ref,"attention",audit=audit,
            resume_path=resume,curve=hist,curve_fn=lambda e,f:score(e,dict(U=f.users,I=f.items)),
            route="joint")
    else:
        from dyhucog.native.baselines import _fit_single,freeze_baseline
        def hook(e,m):hist.append(score(e,freeze_baseline(m,args.arm).arrays))
        hook.curve=hist
        model,_,audit=_fit_single(args.arm,cfg,train,dict(ex.BASELINES[args.arm],learning_rate=cfg.learning_rate),ctx,hook,resume_path=resume)
    best=max(hist,key=lambda r:(r["ndcg"],-r["epoch"]))
    _,md=ex.load_arrays(factors)
    if md["epoch"]!=best["epoch"]:raise ValueError("Best factors mismatch")
    ex.write(receipt,dict(arm=args.arm,trial=args.trial,config=asdict(cfg),
        best=best,curve=hist,audit=audit,sha=ex.digest(factors),seconds=previous+perf_counter()-started))
    ec.clear(resume)

def check_receipt(row,arm,trial,expected,args,path):
    cfg=config(arm,trial,schedule(args)[-1])
    if (row["arm"]!=arm or row["trial"]!=trial or row["config"]!=asdict(cfg)
        or row["audit"]!=expected or row["sha"]!=ex.digest(path/"factors.npz")
        or [r["epoch"] for r in row["curve"]]!=list(schedule(args))
        or not all(np.isfinite(r["ndcg"]) for r in row["curve"])):
        raise ValueError("Fit receipt mismatch: "+arm)
    if row["best"]!=max(row["curve"],key=lambda r:(r["ndcg"],-r["epoch"])):
        raise ValueError("Invalid chosen epoch")

def gate(rows,controls):
    h=rows[MODEL]
    rivals=[a for a in ARMS[1:] if a in rows]
    raw_wins=[a for a in rivals if h["raw"]["ndcg"]>rows[a]["raw"]["ndcg"]]
    plain_wins=[a for a in rivals if h["shapley"]["ndcg"]>rows[a]["raw"]["ndcg"]]
    reranked_wins=[a for a in rivals if h["shapley"]["ndcg"]>rows[a]["shapley"]["ndcg"]]
    delta={m:h["shapley"][m]-h["raw"][m] for m in ("ndcg",*QUALITY)}
    frontier_pass=all(a in raw_wins and a in reranked_wins for a in FRONTIER)
    checks=dict(raw_10_of_10=len(raw_wins)==10,shapley_vs_plain_10_of_10=len(plain_wins)==10,
                fixed_reranked_10_of_10=len(reranked_wins)==10,
                shapley_margin=delta["ndcg"]>=MARGIN,
                shapley_specific=set(controls)==set(rr.CONTROLS) and
                    all(h["shapley"]["ndcg"]>m["ndcg"] for m in controls.values()),
                quality_retained=all(delta[m]>=-t for m,t in QUALITY.items()))
    return dict(checks=checks,frontier_pass=frontier_pass,advance=all(checks.values()),
        baseline_evaluated=len(rivals),baseline_target=10,raw_wins=raw_wins,
        shapley_vs_plain_wins=plain_wins,fixed_reranked_wins=reranked_wins,
        raw_losses=[a for a in rivals if a not in raw_wins],
        fixed_reranked_losses=[a for a in rivals if a not in reranked_wins],
        not_evaluated=[a for a in ARMS[1:] if a not in rows],
        raw_deltas={a:h["raw"]["ndcg"]-rows[a]["raw"]["ndcg"] for a in rivals},
        reranked_deltas={a:h["shapley"]["ndcg"]-rows[a]["shapley"]["ndcg"] for a in rivals},
        shapley_delta=delta,controls_beaten=sum(h["shapley"]["ndcg"]>m["ndcg"] for m in controls.values()),
        controls_total=len(rr.CONTROLS))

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
    trials={};chosen={};results={};controls={};credit_checks={}
    users=rr.eligible_users(train,val);sim=rr.profile_similarity(train)
    def evaluate(arm):
        rows=[]
        for index,recipe in enumerate(RECIPES[arm]):
            path=out/"fits"/arm/str(index);receipt=path/"fit.json"
            if not receipt.exists():
                cmd=[sys.executable,"-u","-m","experiments.baseline_frontier_worker","--arm",arm,
                     "--trial",str(index),"--out",str(path)]
                cmd+=["--synthetic"] if args.synthetic else ["--data",str(args.data)]
                subprocess.run(cmd,check=True,cwd=ex.ROOT)
            row=ex.read(receipt);check_receipt(row,arm,index,expected,args,path);rows.append(row)
        trials[arm]=rows
        chosen[arm]=max(range(len(rows)),key=lambda i:(rows[i]["best"]["ndcg"],-i))
        print("Selected",arm,RECIPES[arm][chosen[arm]],rows[chosen[arm]]["best"],flush=True)
        arrays,_=ex.load_arrays(out/"fits"/arm/str(chosen[arm])/"factors.npz")
        sl=rr.Slates(arrays,train,users,ctx,SEED)
        rules=rr.STATIC if arm==MODEL else ("shapley",)
        raw,_=rr.metrics(sl.base(),users,train,val,ctx,sim)
        m,_=rr.metrics(sl.slate("shapley",POLICY,rules),users,train,val,ctx,sim)
        results[arm]=dict(raw=raw,shapley=m)
        credit_checks[arm]=sl.credits(POLICY["pool"],POLICY["game"],rules)[2]
        if arm==MODEL:
            for r in rr.CONTROLS:
                controls[r],_=rr.metrics(sl.slate(r,POLICY,rules),users,train,val,ctx,sim)
        sl.clear()
        print("Reranked",arm,raw["ndcg"],m["ndcg"],flush=True)
    def report(complete):
        decision=gate(results,controls)
        row=dict(complete=complete,all_baselines_evaluated=decision["baseline_evaluated"]==10,
            status=("running" if not complete else "smoke_complete" if args.synthetic else
                    "all_baselines_evaluated" if decision["baseline_evaluated"]==10 else "frontier_stopped"),
            confirmatory=False,synthetic=args.synthetic,
            official_test_evaluated=False,metric_split="validation",declaration=d,
            selected=MODEL,chosen=chosen,results=results,trials=trials,controls=controls,
            credit_checks=credit_checks,gate=decision,elapsed_this_invocation_seconds=perf_counter()-start,
            accumulated_fit_seconds=sum(r["seconds"] for rs in trials.values() for r in rs))
        ex.write(out/"summary.json",row);return row
    for arm in (MODEL,*FRONTIER):
        evaluate(arm);report(False)
    # Smoke is a bounded plumbing check, never a data-dependent scientific decision.
    if not args.synthetic and gate(results,controls)["frontier_pass"]:
        for arm in REMAINING:
            evaluate(arm);report(False)
    row=report(True)
    print(row["gate"],flush=True)
    return row

def parse(worker=False):
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path);p.add_argument("--synthetic",action="store_true")
    if worker:
        p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--trial",type=int,choices=range(4),required=True)
        p.add_argument("--out",type=Path,required=True)
    else:p.add_argument("--output",type=Path,required=True)
    return p.parse_args()

if __name__=="__main__":run(parse())
