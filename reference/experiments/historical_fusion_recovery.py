"""Exploratory Candidate A validation-only fusion recovery, not a historical replay."""
import argparse
from dataclasses import asdict
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from dyhucog import epoch_checkpoint as ec
from dyhucog.data import candidate_a_data, inner_candidate_a_split, fingerprint, ML1M_SHA256, IHGCL_HASHES, IHGCL_REVISION
from dyhucog.experiment import digest, expected_ledger, write
from dyhucog.native import training as tr
from dyhucog.native.catalogue import EncoderConfig
from dyhucog.native.diversity import item_profiles
from dyhucog.native.propagation import best
from experiments.utility_decomposition_screen import UtilityRefresher
from experiments.historical_fusion_ease import inverse_spd

BASE = "955c5ae5aa07fd09261d663a8a3773d0c89ee05b"
SEED = 2024
EPOCHS = 40
K = 20
NATIVE = ("uniform", "shapley", "fixed_shuffle", "banzhaf", "attention")
# Exact frozen Stage C ML-1M tuning parameters (source report recorded in manifest).
BASELINES = {"mf":{"learning_rate":.003,"regularization":.0001},
 "ncf":{"learning_rate":.003,"regularization":.001},
 "lightgcn":{"learning_rate":.003,"regularization":.0001},
 "sgl":{"learning_rate":.003,"regularization":.0001,"contrast_weight":.01},
 "simgcl":{"learning_rate":.003,"regularization":.0001,"contrast_weight":.001},
 "lightgcl":{"learning_rate":.003,"regularization":.0001,"contrast_weight":.01},
 "hpcf":{"learning_rate":.001,"regularization":.001},
 "recdcl":{"learning_rate":.003,"regularization":.0001,"contrast_weight":.01},
 "hccf":{"learning_rate":.003,"regularization":.0001,"contrast_weight":.01},
 "genremf":{"learning_rate":.003,"regularization":.001}}
NAMES = ("knn","ease","genre","tail")
# All methods see exactly the same finite calibration opportunity, including identity.
GRID = [(0.,0.,0.,0.)] + [tuple(w if i==j else 0. for i in range(4))
    for j in range(3) for w in (.10,.25,.50,1.)] + [(0.,0.,0.,w) for w in (.025,.05,.10)] + [
    (.25,.50,.10,.05),(.50,.50,.10,.05)]
BANK_GRID = [(1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,-1.),(.25,.50,.10,.05),(.5,.5,0.,0.)]
TOL = dict(recall=.002, coverage=.02, diversity=.01)
STOP = "No advancement unless validation-only individually tuned Shapley exceeds every external baseline and common-policy Shapley beats Uniform and fixed Shuffle, while both fusion policies retain quality within tolerance and the individually tuned result exceeds the standalone bank. Historical +0.002 reported separately."


def eligible_mask(train, users):
    seen = np.ones((len(users),train.shape[1]),dtype=bool)
    rr,cc=train[users].nonzero()
    seen[rr,cc]=False
    return seen


def normalize(scores, mask):
    x=np.asarray(scores,dtype=np.float64)
    if x.shape!=mask.shape or not np.isfinite(x).all() or not mask.any(axis=1).all():
        raise ValueError("Invalid normalization input")
    n=mask.sum(1,keepdims=True)
    mean=np.where(mask,x,0.).sum(1,keepdims=True)/n
    sd=np.sqrt(np.where(mask,(x-mean)**2,0.).sum(1,keepdims=True)/n)
    return ((x-mean)/np.maximum(sd,1e-6)).astype(np.float32)


def rank_top20(score, eligible, k=K):
    if score.shape!=eligible.shape or np.any(eligible.sum(1)<k):
        raise ValueError("Invalid ranking support")
    if not np.isfinite(score[eligible]).all():
        raise ValueError("Nonfinite score")
    masked=np.where(eligible,score,-np.inf)
    items=np.arange(masked.shape[1])
    return np.stack([items[best(items,row,k)] for row in masked])


class Bank:
    """A common, unweighted training-only score bank inspired by historical fusion_v4."""
    def __init__(self,train,ctx,threads=4):
        self.train=train
        self.ctx=tr.row_normalize(ctx.astype(np.float64))
        self.profile=tr.row_normalize(train@self.ctx)
        degree=train.getnnz(axis=0).astype(np.float64)
        self.pop=np.log1p(degree)
        gram=(train.T@train).toarray().astype(np.float64)
        co=gram/np.maximum(np.sqrt(degree[:,None]*degree[None,:]),1e-8)*gram/(gram+10.)
        np.fill_diagonal(co,0.)
        rr=[];cc=[];vv=[]
        for i,row in enumerate(co):
            ids=np.flatnonzero(row>0)
            chosen=ids[best(ids,row[ids],min(80,len(ids)))] if len(ids) else ids
            rr.extend([i]*len(chosen));cc.extend(chosen);vv.extend(row[chosen])
        self.knn=sparse.csr_matrix((np.asarray(vv,np.float32),(rr,cc)),shape=gram.shape)
        del co
        # MovieLens-1M only; bounded 3706 x 3706 regularized inverse.
        if len(degree)>6000: raise ValueError("EASE only allowed for bounded MovieLens catalogue")
        gram.flat[::len(degree)+1]+=300.
        inv,self.ease_residual=inverse_spd(gram,threads=threads)
        self.ease=(-inv/np.diag(inv)[None,:]).astype(np.float32)
        np.fill_diagonal(self.ease,0.)
        p=item_profiles(train).astype(np.float64)
        self.sim=(p@p.T).toarray()

    def scores(self,users,mask):
        x=self.train[users]
        values=((x@self.knn).toarray(),x@self.ease,
                self.profile[users]@self.ctx.T,np.broadcast_to(-self.pop,mask.shape))
        return [normalize(v,mask) for v in values]


def score_factors(arrays,users):
    u=arrays["U"][users];i=arrays["I"]
    raw=u@i.T
    if "w1" in arrays:  # exact Stage C NCF adapter scoring
        d=u.shape[1]
        ip=i@arrays["w1"][d:]+arrays["b1"]
        for j,vec in enumerate(u):
            raw[j]+=(np.maximum(0.,ip+vec@arrays["w1"][:d])@arrays["w2"]+arrays["b2"]).ravel()
    return raw


def split_users(train,val):
    eligible=np.flatnonzero((val.getnnz(1)>0)&(train.shape[1]-train.getnnz(1)>=K))
    perm=np.random.default_rng(20261224).permutation(eligible)
    if len(perm)<2: raise ValueError("Not enough validation users")
    return np.sort(perm[:len(perm)//2]),np.sort(perm[len(perm)//2:])


def panel_scores(bank,val,users,arrays,grid,chunk=128):
    """Every grid policy ranks the complete training-unseen catalogue."""
    q=len(grid)
    sums=np.zeros((q,4),dtype=np.float64)
    exposed=np.zeros((q,val.shape[1]),dtype=bool)
    disc=1/np.log2(np.arange(2,K+2))
    ideal=np.r_[0.,np.cumsum(disc)]
    for start in range(0,len(users),chunk):
        ids=users[start:start+chunk]
        mask=eligible_mask(bank.train,ids)
        vals=bank.scores(ids,mask)
        raw=score_factors(arrays,ids) if arrays is not None else np.zeros(mask.shape,np.float32)
        norm=normalize(raw,mask)
        relevant=val[ids].toarray().astype(bool)
        count=relevant.sum(axis=1)
        for index,weights in enumerate(grid):
            score=raw if arrays is not None and not any(weights) else norm.copy()
            for w,z in zip(weights,vals):
                if w: score=score+w*z
            rank=rank_top20(score,mask)
            exposed[index,rank]=True
            hit=np.take_along_axis(relevant,rank,axis=1)
            sums[index,0]+=np.sum((hit@disc)/ideal[np.minimum(K,count)])
            sums[index,1]+=np.sum(hit.sum(1)/count)
            pair=bank.sim[rank[:,:,None],rank[:,None,:]]
            sums[index,2]+=np.sum(1.-(pair.sum((1,2))-np.trace(pair,axis1=1,axis2=2))/(K*(K-1)))
            sums[index,3]+=np.sum(np.mean(np.einsum("ukd,ud->uk",bank.ctx[rank],bank.profile[ids]),axis=1))
    rows=[]
    for j,w in enumerate(grid):
        a=sums[j]/len(users)
        rows.append(dict(weights=dict(zip(NAMES,w)), ndcg=float(a[0]), recall=float(a[1]),
            diversity=float(a[2]), contextual_relevance=float(a[3]),coverage=float(exposed[j].mean()),
            users=int(len(users))))
    return rows


def choose(rows):
    raw=rows[0]
    feasible=[i for i,row in enumerate(rows)
        if all(row[k]>=raw[k]-tol for k,tol in TOL.items())]
    return max(feasible,key=lambda i:(rows[i]["ndcg"],-i))


def read_fit(arm,out,expected):
    path=out/(arm+"_factors.npz"); receipt=out/(arm+"_fit.json")
    checkpoint=out/(arm+"_epoch.npz")
    if receipt.exists():
        row=json.loads(receipt.read_text())
        if not path.exists() or row["factor_sha256"]!=digest(path) or row["audit"]!=expected or row["arm"]!=arm:
            raise ValueError("Invalid fit receipt")
        with np.load(path,allow_pickle=False) as f: arrays={k:f[k] for k in f.files}
        ec.clear(checkpoint)
        return arrays,row
    return None


def factor_fit(arm,train,ctx,cfg,settings,out,expected):
    cached=read_fit(arm,out,expected)
    if cached is not None:return cached
    path=out/(arm+"_factors.npz"); receipt=out/(arm+"_fit.json")
    checkpoint=out/(arm+"_epoch.npz")
    start=perf_counter();prior=ec.elapsed(checkpoint)
    if arm in NATIVE:
        audit=[]
        ref=UtilityRefresher(train,ctx,settings,"full_fixed_shuffle") if arm=="fixed_shuffle" else tr.EdgeRefresher(train,ctx,settings)
        rule="shapley" if arm=="fixed_shuffle" else arm
        model,hist,pairs,_,_,weighted=tr.train_weighted(train,cfg,ref,rule,audit=audit,resume_path=checkpoint)
        arrays=dict(U=model.users,I=model.items)
        row=dict(refresh_stats=[dict(epoch=e,**s) for e,_,s in hist],
                 weighted_pair_fraction=sum(weighted)/sum(pairs))
    else:
        from dyhucog.native.baselines import _fit_single, freeze_baseline
        name=arm.removeprefix("baseline_")
        model,pairs,audit=_fit_single(name,cfg,train,BASELINES[name],ctx,resume_path=checkpoint)
        arrays=freeze_baseline(model,name).arrays
        row={}
    if audit!=expected or not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Factor fit audit failed: "+arm)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**arrays);tmp.replace(path)
    row.update(arm=arm,audit=audit,factor_sha256=digest(path),fit_seconds=prior+perf_counter()-start)
    write(receipt,row);ec.clear(checkpoint)
    return arrays,row


def summarize(results,common_index,bank_ndcg):
    # Common policy isolates intervention; individually calibrated rows give equal opportunity.
    ext=[k for k in results if k.startswith("baseline_")]
    shap=results["shapley"];uni=results["uniform"];shuffle=results["fixed_shuffle"]
    def panel(arm,index):return results[arm]["assessment"][index]
    raw=panel("shapley",0); shared=panel("shapley",common_index)
    selected=panel("shapley",shap["selected_index"])
    d_uniform=shared["ndcg"]-panel("uniform",common_index)["ndcg"]
    d_shuffle=shared["ndcg"]-panel("fixed_shuffle",common_index)["ndcg"]
    d_banzhaf=shared["ndcg"]-panel("banzhaf",common_index)["ndcg"]
    wins=[k for k in ext if selected["ndcg"]>panel(k,results[k]["selected_index"])["ndcg"]]
    quality=all(policy[k]>=raw[k]-tol for policy in (selected,shared) for k,tol in TOL.items())
    bank_delta=selected["ndcg"]-bank_ndcg
    return dict(common_index=common_index,common_weights=dict(zip(NAMES,GRID[common_index])),
       raw_ndcg=raw["ndcg"], selected_ndcg=selected["ndcg"], shared_ndcg=shared["ndcg"],
       common_delta_uniform=d_uniform,common_delta_shuffle=d_shuffle,common_delta_banzhaf=d_banzhaf,
       historical_002_reached=d_uniform>=.002,baseline_wins=wins,baseline_total=len(ext),
       quality_retained=quality,bank_delta=bank_delta,
       common_delta_attention=shared["ndcg"]-panel("attention",common_index)["ndcg"],
       advance=len(wins)==len(ext) and d_uniform>0 and d_shuffle>0 and quality and bank_delta>0,
       stop_rule=STOP,confirmatory=False)


def prepare_data(args):
    released,official_test,ctx=candidate_a_data(args.data,args.assignment_dir)
    # Test assignment is used by the pinned integrity check only. No test scoring.
    del official_test
    train,val=inner_candidate_a_split(released)
    return train,val,ctx


def worker_command(threads):
    return [sys.executable,"-u","-m","experiments.historical_fusion_worker","--threads",str(threads)]


def gpu_probe(threads):
    print("CPU coordinator: starting isolated GPU smoke test",flush=True)
    result=subprocess.check_output(worker_command(threads)+["--probe"],text=True)
    print(result,flush=True)
    identity=json.loads(result.strip().splitlines()[-1])
    if len(identity["gpu"])!=1:raise ValueError("Expected one GPU")
    return identity


def isolated_fit(arm,args,expected):
    cached=read_fit(arm,args.output,expected)
    if cached is not None:return cached
    print("CPU coordinator: starting isolated fit",arm,flush=True)
    subprocess.run(worker_command(args.threads)+["--arm",arm,"--data",str(args.data),
        "--assignment-dir",str(args.assignment_dir),"--output",str(args.output)],check=True)
    cached=read_fit(arm,args.output,expected)
    if cached is None:raise ValueError("Worker exited without a fit receipt: "+arm)
    return cached


def run(args):
    identity=gpu_probe(args.threads)
    print("CPU coordinator: loading pinned data",flush=True)
    train,val,ctx=prepare_data(args)
    cal,assessment=split_users(train,val)
    settings=tr.RefreshConfig(credit_workers=min(args.threads,4))
    cfg=EncoderConfig(seed=SEED,epochs=EPOCHS,learning_rate=.002)
    root=Path(__file__).resolve().parents[1]
    arms=list(NATIVE)+["baseline_"+x for x in BASELINES]
    d=dict(base=BASE,source={str(p.relative_to(root)):digest(p) for p in sorted((root/"dyhucog").rglob("*.py"))},
       runner=digest(__file__),worker=digest(root/"experiments/historical_fusion_worker.py"),
       ease_solver={name:digest(root/"experiments"/name) for name in ("historical_fusion_ease.py","historical_fusion_ease.cpp")},shuffle_source=digest(root/"experiments/utility_decomposition_screen.py"),
       data=ML1M_SHA256,assignments=IHGCL_HASHES,revision=IHGCL_REVISION,
       split=fingerprint(train,val,ctx),panels=dict(calibration=cal.tolist(),assessment=assessment.tolist()),
       config=asdict(cfg),refresh=asdict(settings),arms=arms,baselines=BASELINES,
       grid=[list(x) for x in GRID],bank_grid=[list(x) for x in BANK_GRID],quality_tolerance=TOL,
       tf=identity["tf"],numpy=np.__version__,gpu=identity["gpu"],threads=args.threads,
       process_isolation="CPU coordination and one fresh TensorFlow process per fit",
       official_test_evaluated=False,official_assignment_integrity_checked=True,
       scope="Retrospective validation screen: Stage C LR selected using the full prior inner validation; disjoint calibration/assessment users separate fusion selection only, not independent holdout.",
       stop_rule=STOP,stage_c_tuning_commit="c973b8ff810982ef19ac74754b9701a938c810ac")
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    manifest=out/"declaration.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=d:raise ValueError("Resume declaration mismatch")
    elif any(out.iterdir()):raise ValueError("Use empty output directory")
    else:write(manifest,d)
    print("CPU coordinator: computing expected workload",flush=True)
    expected=expected_ledger(train,cfg)
    write(out/"expected_workload.json",expected)
    print("CPU coordinator: building score bank",flush=True)
    start=perf_counter();bank=Bank(train,ctx,threads=args.threads)
    print("Bank built",perf_counter()-start,flush=True)
    bank_path=out/"bank_only.json"
    if bank_path.exists():
        bank_result=json.loads(bank_path.read_text())
    else:
        bcal=panel_scores(bank,val,cal,None,BANK_GRID)
        bi=max(range(len(bcal)),key=lambda i:(bcal[i]["ndcg"],-i))
        # Assessment of bank only at preselected calibration winner, no tuning.
        ba=panel_scores(bank,val,assessment,None,[BANK_GRID[bi]])[0]
        bank_result=dict(calibration=bcal,selected_index=bi,assessment=ba)
        write(bank_path,bank_result)
    if args.bank_check:
        write(out/"bank_check.json",dict(complete=True,bank_check=True,official_test_evaluated=False,
            declaration_sha256=digest(manifest),items=train.shape[1],ease_inverse_residual=bank.ease_residual,
            bank_only=bank_result))
        print("Bank check complete; no model training",flush=True)
        return
    results={}; common_index=None
    for arm in arms:
        arrays,fit=isolated_fit(arm,args,expected)
        path=out/(arm+"_scores.json")
        if path.exists():
            row=json.loads(path.read_text())
            if row["factor_sha256"]!=fit["factor_sha256"]:raise ValueError("Score/factor mismatch")
        else:
            start=perf_counter();cal_rows=panel_scores(bank,val,cal,arrays,GRID)
            selected=choose(cal_rows)
            if arm=="uniform":common_index=selected
            # Compute assessment only for predeclared raw, shared, and individual choices.
            # Never measure unused grid candidates on assessment.
            ids=sorted({0,common_index,selected})
            assessed=panel_scores(bank,val,assessment,arrays,[GRID[i] for i in ids])
            row=dict(arm=arm,factor_sha256=fit["factor_sha256"],calibration=cal_rows,
                     selected_index=selected,assessment={str(i):v for i,v in zip(ids,assessed)},
                     scoring_seconds=perf_counter()-start,fit_seconds=fit["fit_seconds"])
            write(path,row)
        if arm=="uniform":common_index=row["selected_index"]
        if row["selected_index"]!=choose(row["calibration"]) or set(row["assessment"])!={str(i) for i in {0,common_index,row["selected_index"]}}:
            raise ValueError("Invalid selection receipt")
        results[arm]=dict(row,assessment={int(k):v for k,v in row["assessment"].items()})
        print(arm,"raw",results[arm]["assessment"][0]["ndcg"],
              "selected",results[arm]["assessment"][row["selected_index"]]["ndcg"],flush=True)
    summary=dict(complete=True,metric_split="inner_validation_assessment",official_test_evaluated=False,
        declaration_sha256=digest(manifest),ease_inverse_residual=bank.ease_residual,policy=summarize(results,common_index,bank_result["assessment"]["ndcg"]),bank_only=bank_result,results=results)
    write(out/"summary.json",summary)
    print(summary["policy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--assignment-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--bank-check",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        run(a)
