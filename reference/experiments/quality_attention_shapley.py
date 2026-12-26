"""Train-only popularity/genre-balanced attention with matched cooperative residue."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import shutil
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

from dyhucog import epoch_checkpoint as ec
from dyhucog.data import fingerprint
from dyhucog.experiment import digest,expected_ledger,write
from dyhucog.native import training as tr
from dyhucog.native.catalogue import EncoderConfig
from experiments.historical_fusion_recovery import BASELINES,prepare_data,gpu_probe
from experiments.utility_decomposition_screen import fixed_permutation

from experiments.attention_shapley_hybrid import (
    HybridRefresher, checked_pair, rms, validate as original_validate,
    RHO, TOL, DOSE_TOL, configuration as original_configuration,
)

SEED=2031
EPOCHS=120
QUALITY_RHO=.5
NATIVE={"uniform":"uniform","loss_attention":"attention","loss_shapley":"shapley",
        "hybrid_shapley":"shapley","quality_attention":"attention",
        "quality_hybrid_shapley":"shapley","quality_hybrid_fixed_shuffle":"shapley",
        "quality_hybrid_banzhaf":"banzhaf"}
QUALITY_HYBRIDS=("quality_hybrid_shapley","quality_hybrid_fixed_shuffle","quality_hybrid_banzhaf")
QUALITY_ARMS=("quality_attention",)+QUALITY_HYBRIDS
STOP=("Require candidate >=.002 over original Attention and Uniform, >0 over quality Attention "
      "and fixed Shuffle, and original Recall/coverage/ILD tolerances relative to Uniform. "
      "Report +.002 versus quality Attention and fixed Shuffle separately. "
      "Only then run ten external baselines. No test scoring or automatic confirmation.")

def configuration():
    cfg,settings=original_configuration()
    return replace(cfg,seed=SEED),settings

def standardized(x):
    v=np.asarray(x,dtype=np.float64).copy()
    v-=v.mean()
    scale=np.linalg.norm(v)
    return v/scale if scale>1e-10 else np.zeros_like(v)

def quality_anchor(ref,quality):
    """Fixed angular rotation towards train-only quality, with unchanged user RMS."""
    ref=np.asarray(ref,np.float32)
    a=ref.astype(np.float64);a-=a.mean()
    n=np.linalg.norm(a)
    if len(a)<3 or n<=1e-10:return ref.copy(),False
    unit=a/n
    v=standardized(quality)
    for _ in range(2):
        v-=unit*np.dot(v,unit);v-=v.mean()
    nv=np.linalg.norm(v)
    if nv<=1e-8:return ref.copy(),False
    out=(1+np.sqrt(1-QUALITY_RHO**2)*a+QUALITY_RHO*n*v/nv).astype(np.float32)
    if (not np.isfinite(out).all() or out.min()<.2 or out.max()>1.8
        or np.dot(out.astype(np.float64)-ref,quality)<=1e-10
        or abs(rms(out)-rms(ref))>DOSE_TOL or abs(out.astype(np.float64).mean()-1)>DOSE_TOL):
        return ref.copy(),False
    return out,True

class QualityRefresher(tr.EdgeRefresher):
    def __init__(self,train,context,settings,arm):
        super().__init__(train,context,settings)
        if arm not in QUALITY_ARMS:raise ValueError("Unknown quality arm")
        self.arm=arm
        self._attention=np.ones(train.nnz,np.float32)
        self._attention_epoch=-settings.every_epochs
        self.delivery_stats={}

    def update(self,factors,weights,control,seed,epoch):
        if control!=NATIVE[self.arm]:raise ValueError("Unexpected credit")
        cfg=self.cfg
        if epoch<self._attention_epoch:raise ValueError("Nonmonotonic refresh")
        for tick in range(self._attention_epoch+cfg.every_epochs,epoch+1,cfg.every_epochs):
            super().update(None,self._attention,"attention",seed,tick)
        self._attention_epoch=epoch
        self.prepare(epoch//cfg.every_epochs)
        anchor=self._attention.copy()
        quality_edges=0;quality_changed=0;quality_error=0.;quality_mean=0.;quality_gain=0.
        for u,idx in self.upos.items():
            players=self.episodes[u][1]
            # Equal-norm directions: less popular and less genre-similar to the
            # reduced training profile. Neither uses held-out validation/test.
            score=standardized(-np.log1p(self.degrees[players]))+standardized(
                1.-self.context[players]@self.profiles[u])
            ref=self._attention[idx]
            q,active=quality_anchor(ref,score)
            anchor[idx]=q
            quality_edges+=len(idx)*int(active)
            quality_changed+=int(np.count_nonzero(np.abs(q-ref)>1e-7))
            quality_error=max(quality_error,abs(rms(q)-rms(ref)))
            quality_mean=max(quality_mean,abs(q.astype(np.float64).mean()-1.))
            quality_gain+=float(np.dot(q.astype(np.float64)-ref,score))
        if quality_edges<=0 or quality_changed<=0 or quality_gain<=0:
            raise ValueError("Quality anchor has no effective intervention")
        weights[:]=anchor
        self.delivery_stats=dict(quality_rho=QUALITY_RHO,quality_effective_edges=quality_edges,
            quality_changed_edges=quality_changed,quality_max_user_rms_error=quality_error,
            quality_max_mean_error=quality_mean,quality_proxy_gain=quality_gain,
            quality_original_attention_rms=rms(self._attention))
        if self.arm=="quality_attention":return weights
        if factors is None:raise ValueError("Missing cooperative factors")
        fresh=np.ones(self.train.nnz,np.float64)
        try:
            self.cfg=replace(cfg,ema=0.)
            super().update(factors,fresh,control,seed,epoch)
        finally:self.cfg=cfg
        effective=changed=position=repairs=neutral=support=0
        error=mean_error=0.
        for u,idx in self.upos.items():
            ref=anchor[idx];order=fixed_permutation(self.train,u,idx,seed)
            shuffle=self.arm=="quality_hybrid_fixed_shuffle"
            p,q,active,repaired,err,mean=checked_pair(ref,fresh[idx],order,shuffle)
            chosen=q if shuffle else p
            weights[idx]=chosen
            support+=len(idx);effective+=len(idx)*int(active)
            changed+=int(np.count_nonzero(np.abs(chosen-ref)>1e-7))
            position+=int(np.count_nonzero(np.abs(p-q)>1e-7))
            repairs+=int(repaired);neutral+=int(repaired and not active)
            error=max(error,err);mean_error=max(mean_error,mean)
        self.delivery_stats.update(hybrid_support_edges=support,hybrid_effective_edges=effective,
            hybrid_changed_edges=changed,hybrid_position_difference_edges=position,
            hybrid_max_user_rms_error=error,hybrid_max_mean_error=mean_error,
            hybrid_attention_rms=rms(anchor),hybrid_rho=RHO,
            hybrid_repaired_users=repairs,hybrid_repair_neutral_users=neutral)
        return weights

def gate(rows):
    h=rows["quality_hybrid_shapley"]["metrics"];u=rows["uniform"]["metrics"]
    deltas={k:h["ndcg"]-rows[k]["metrics"]["ndcg"] for k in NATIVE if k!="quality_hybrid_shapley"}
    quality_deltas={m:h[m]-u[m] for m in TOL}
    quality=all(quality_deltas[m]>=-t for m,t in TOL.items())
    advance=bool(deltas["loss_attention"]>=.002 and deltas["uniform"]>=.002
        and deltas["quality_attention"]>0 and deltas["quality_hybrid_fixed_shuffle"]>0 and quality)
    return dict(deltas=deltas,quality_deltas_vs_uniform=quality_deltas,quality_retained=quality,advance=advance,
        quality_attention_target_002=deltas["quality_attention"]>=.002,
        shuffle_target_002=deltas["quality_hybrid_fixed_shuffle"]>=.002,
        stop_rule=STOP,confirmatory=False)

def coverage_plan(train,settings):
    """Independent expected cumulative credited support, not active weights."""
    if settings.episode_users is not None or not settings.full_history:
        raise ValueError("Coverage plan requires full-history all-user configuration")
    masks={};seen=np.zeros(train.nnz,dtype=bool);schedule={}
    eligible=int(np.diff(train.indptr)[np.diff(train.indptr)>=3].sum())
    for phase in (0,1):
        _,episodes=tr.plan(train,range(train.shape[0]),full_history=True,phase=phase)
        mask=np.zeros(train.nnz,dtype=bool)
        for u,(_,players) in episodes.items():
            lo,hi=train.indptr[u:u+2]
            mask[lo+np.searchsorted(train.indices[lo:hi],players)]=True
        masks[phase]=mask
    for epoch in range(0,EPOCHS,settings.every_epochs):
        phase=(epoch//settings.every_epochs)%2
        seen|=masks[phase]
        schedule[epoch]=(int(seen.sum()),eligible,int(masks[phase].sum()))
    if int(seen.sum())!=eligible:raise ValueError("Rotation does not cover eligible edges")
    return schedule,masks

def validate_refresh(s,arm,schedule):
    epoch=s["epoch"]
    credited,eligible,support=schedule[epoch]
    checks={
        "graph_weight_rms":s["graph_weight_rms"]==0,
        "credited_edges":s["credited_edges"]==credited,
        "eligible_edges":s["eligible_edges"]==eligible,
        "quality_rho":s["quality_rho"]==QUALITY_RHO,
        "quality_effective_edges":0<s["quality_effective_edges"]<=support,
        "quality_changed_edges":0<s["quality_changed_edges"]<=support,
        "quality_proxy_gain":s["quality_proxy_gain"]>0,
        "quality_max_user_rms_error":0<=s["quality_max_user_rms_error"]<=DOSE_TOL,
        "quality_max_mean_error":0<=s["quality_max_mean_error"]<=DOSE_TOL,
        "quality_global_rms":abs(s["weight_rms"]-s["quality_original_attention_rms"])<=DOSE_TOL,
        "weight_bounds":0<=s["max_abs_deviation"]<=.8+DOSE_TOL,
    }
    if arm in QUALITY_HYBRIDS:
        checks.update({
            "hybrid_rho":s["hybrid_rho"]==RHO,
            "hybrid_max_user_rms_error":0<=s["hybrid_max_user_rms_error"]<=DOSE_TOL,
            "hybrid_max_mean_error":0<=s["hybrid_max_mean_error"]<=DOSE_TOL,
            "hybrid_support_edges":s["hybrid_support_edges"]==support,
            "hybrid_position_difference_edges":0<s["hybrid_position_difference_edges"]<=support,
            "hybrid_changed_edges":0<s["hybrid_changed_edges"]<=support,
            "hybrid_effective_edges":0<s["hybrid_effective_edges"]<=support,
            "hybrid_global_rms":abs(s["weight_rms"]-s["hybrid_attention_rms"])<=DOSE_TOL,
        })
    failed=[k for k,v in checks.items() if not v]
    if failed:
        raise ValueError(f"{arm} epoch={epoch} failed {failed}; expected cumulative={credited}, eligible={eligible}, phase support={support}; observed={s}")

def validate(row,arm,expected,token,schedule):
    original_validate(row,arm,expected,token)
    if arm not in QUALITY_ARMS:return
    if row["route"]!="loss" or row["weighted_pair_fraction"]<=0 or [s["epoch"] for s in row["refresh_stats"]]!=list(schedule):
        raise ValueError("Invalid quality delivery")
    for s in row["refresh_stats"]:
        validate_refresh(s,arm,schedule)


def matched_between_arms(rows):
    maximum=max(abs(a["weight_rms"]-h["weight_rms"])
        for arm in ("hybrid_shapley",)+QUALITY_ARMS
        for a,h in zip(rows["loss_attention"]["refresh_stats"],rows[arm]["refresh_stats"]))
    if maximum>DOSE_TOL:raise ValueError("Attention RMS mismatch")
    return maximum

def worker(args,identity):
    from dyhucog.native.evaluate import evaluate
    out=args.output;manifest=out/"declaration.json";d=json.loads(manifest.read_text())
    if identity!={k:d[k] for k in ("tf","gpu")}:raise ValueError("Device mismatch")
    cfg,settings=configuration()
    if d["config"]!=asdict(cfg) or d["refresh"]!=asdict(settings):raise ValueError("Frozen settings mismatch")
    train,val,ctx=prepare_data(args)
    if d["split"]!=fingerprint(train,val,ctx):raise ValueError("Split mismatch")
    expected=json.loads((out/"expected_workload.json").read_text())
    schedule,_=coverage_plan(train,settings)
    arm=args.arm;token=digest(manifest);path=out/(arm+".json");ep=out/(arm+"_epoch.npz")
    if path.exists():validate(json.loads(path.read_text()),arm,expected,token,schedule);ec.clear(ep);return
    audit=[];prior=ec.elapsed(ep);start=perf_counter()
    if arm in NATIVE:
        ref=(QualityRefresher(train,ctx,settings,arm) if arm in QUALITY_ARMS else
             HybridRefresher(train,ctx,settings,arm) if arm=="hybrid_shapley" else tr.EdgeRefresher(train,ctx,settings))
        model,hist,pairs,_,_,weighted=tr.train_weighted(train,cfg,ref,NATIVE[arm],audit=audit,resume_path=ep,route="loss")
        evidence=dict(route="loss",refresh_stats=[dict(epoch=e,**st) for e,_,st in hist],weighted_pair_fraction=sum(weighted)/sum(pairs))
    elif arm.startswith("baseline_") and arm[9:] in BASELINES:
        from dyhucog.native.baselines import _fit_single,freeze_baseline
        name=arm[9:];model,_,audit=_fit_single(name,cfg,train,BASELINES[name],ctx,resume_path=ep)
        model=freeze_baseline(model,name);evidence=dict(route="external")
    else:raise ValueError("Unknown arm")
    fit=prior+perf_counter()-start;start=perf_counter()
    metrics=evaluate(model,train,sparse.csr_matrix(train.shape,dtype=np.float32),val,context=ctx);metrics.pop("per_user")
    row=dict(arm=arm,declaration_sha256=token,audit=audit,metrics=metrics,metric_split="inner_validation",
             fit_seconds=fit,evaluation_seconds=perf_counter()-start,**evidence)
    validate(row,arm,expected,token,schedule);write(path,row);ec.clear(ep)
    print(arm,metrics["ndcg"],flush=True)


V1_RUNNER_SHA256="049aa6bba854d2127c597645a926a934617bb8cb599aa490bb9a2ff8f3928444"

def recover_v1(old,out,new_declaration,expected,schedule,masks):
    """Verified migration; only validation/recovery changed, not training."""
    expected_old=dict(new_declaration,source=dict(new_declaration["source"]))
    expected_old["source"]["experiments/quality_attention_shapley.py"]=V1_RUNNER_SHA256
    if json.loads((old/"declaration.json").read_text())!=expected_old:
        raise ValueError("V1 declaration mismatch; refusing checkpoint reuse")
    if json.loads((old/"expected_workload.json").read_text())!=expected:
        raise ValueError("V1 workload mismatch")
    old_token=digest(old/"declaration.json");new_token=digest(out/"declaration.json")
    marker=out/"v1_recovery.json"
    if marker.exists():
        result=json.loads(marker.read_text())
        if result["old_declaration"]!=old_token or result["new_declaration"]!=new_token:
            raise ValueError("Recovery marker mismatch")
        return result
    copied={}
    for arm in NATIVE:
        src=old/(arm+".json");dst=out/src.name
        if not src.exists():continue
        row=json.loads(src.read_text());validate(row,arm,expected,old_token,schedule)
        sha=digest(src)
        row.update(declaration_sha256=new_token,reused_v1_sha256=sha)
        if dst.exists():
            if json.loads(dst.read_text())!=row:raise ValueError("Recovery receipt differs")
        else:write(dst,row)
        copied[arm]=sha
    checkpoints={}
    for arm in QUALITY_ARMS:
        src=old/(arm+"_epoch.npz");dst=out/src.name
        if arm in copied or not src.exists():continue
        meta,arrays=ec.load(src);epoch=meta["epoch"]
        if not 1<=epoch<=EPOCHS or meta["route"]!="loss" or meta["ledger"]!=expected[:epoch]:
            raise ValueError("Invalid recovered workload")
        if (meta["counts"]!=[r["pairs"] for r in expected[:epoch]] or len(meta["weighted_counts"])!=epoch
            or any(not 0<=w<=n for w,n in zip(meta["weighted_counts"],meta["counts"]))):
            raise ValueError("Invalid recovered counts")
        refreshes=[e for e in schedule if e<epoch]
        if [e for e,_,_ in meta["refresh_history"]]!=refreshes:
            raise ValueError("Invalid recovered refresh history")
        mask=np.zeros_like(masks[0])
        for e,_,stats in meta["refresh_history"]:
            validate_refresh(dict(epoch=e,**stats),arm,schedule)
            mask|=masks[(e//new_declaration["refresh"]["every_epochs"])%2]
        if not np.array_equal(arrays["ever_credited"],mask):
            raise ValueError("Recovered credited support mismatch")
        w=arrays["weights"]
        active_mask=masks[(refreshes[-1]//new_declaration["refresh"]["every_epochs"])%2]
        if (w.shape!=mask.shape or arrays["ever_changed"].shape!=mask.shape
            or not all(np.isfinite(a).all() for a in arrays.values())
            or np.any(w<.2-DOSE_TOL) or np.any(w>1.8+DOSE_TOL)
            or np.any(w[~active_mask]!=1.)
            or abs(rms(w)-meta["refresh_history"][-1][2]["weight_rms"])>DOSE_TOL):
            raise ValueError("Invalid recovered weights")
        sha=digest(src)
        if dst.exists() and digest(dst)!=sha:raise ValueError("Recovered checkpoint differs")
        if not dst.exists():
            tmp=dst.with_suffix(".migration.npz");shutil.copyfile(src,tmp);tmp.replace(dst)
        checkpoints[arm]=dict(epoch=epoch,sha256=sha)
    result=dict(old_declaration=old_token,new_declaration=new_token,completed=copied,checkpoints=checkpoints)
    write(marker,result);print("Verified quality V1 recovery",result,flush=True)
    return result


def run(args):
    started=perf_counter()
    identity=gpu_probe(4);train,val,ctx=prepare_data(args)
    cfg,settings=configuration();root=Path(__file__).resolve().parents[1]
    source={str(p.relative_to(root)):digest(p) for p in sorted((root/"dyhucog").rglob("*.py"))}
    for name in ("quality_attention_shapley.py","quality_attention_worker.py","attention_shapley_hybrid.py","historical_fusion_ease.py","historical_fusion_worker.py","historical_fusion_recovery.py","utility_decomposition_screen.py"):
        source["experiments/"+name]=digest(root/"experiments"/name)
    d=dict(source=source,split=fingerprint(train,val,ctx),config=asdict(cfg),refresh=asdict(settings),seed=SEED,
           native=NATIVE,baselines=BASELINES,rho=RHO,quality_rho=QUALITY_RHO,tolerance=TOL,stop_rule=STOP,official_test_evaluated=False,threads=4,**identity)
    out=args.output;out.mkdir(parents=True,exist_ok=True);manifest=out/"declaration.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=d:raise ValueError("Resume mismatch")
    elif any(out.iterdir()):raise ValueError("Expected empty output directory")
    else:write(manifest,d)
    token=digest(manifest);expected=expected_ledger(train,cfg);write(out/"expected_workload.json",expected)
    schedule,masks=coverage_plan(train,settings)
    recovery=recover_v1(args.recover_from,out,d,expected,schedule,masks) if args.recover_from else None
    def fit(arm):
        path=out/(arm+".json")
        if not path.exists():
            subprocess.run([sys.executable,"-u","-m","experiments.quality_attention_worker","--arm",arm,
                "--data",str(args.data),"--assignment-dir",str(args.assignment_dir),"--output",str(out)],check=True)
        row=json.loads(path.read_text());validate(row,arm,expected,token,schedule);return row
    rows={arm:fit(arm) for arm in NATIVE}
    rms_error=matched_between_arms(rows)
    decision=gate(rows);write(out/"native_gate.json",decision);print("Native gate",decision,flush=True)
    if decision["advance"]:
        for name in BASELINES:
            arm="baseline_"+name;rows[arm]=fit(arm)
    external=[a for a in rows if a.startswith("baseline_")]
    wins=[a for a in external if rows["quality_hybrid_shapley"]["metrics"]["ndcg"]>rows[a]["metrics"]["ndcg"]]
    write(out/"summary.json",dict(complete=True,official_test_evaluated=False,metric_split="inner_validation",seed=SEED,epochs=EPOCHS,
        gate=decision,global_attention_rms_max_error=rms_error,external_baselines_run=len(external),external_wins=wins,
        external_all_won=len(external)==len(BASELINES) and len(wins)==len(BASELINES),
        results=rows,recovery=recovery,elapsed_this_invocation_seconds=perf_counter()-started,
        total_fit_evaluation_seconds=sum(r["fit_seconds"]+r["evaluation_seconds"] for r in rows.values()),
        confirmatory=False,declaration_sha256=token))


def parse_args(worker_mode=False):
    p=argparse.ArgumentParser()
    for name in ("data","assignment-dir","output"):p.add_argument("--"+name,type=Path,required=True)
    if worker_mode:p.add_argument("--arm",required=True)
    else:p.add_argument("--recover-from",type=Path)
    return p.parse_args()


if __name__=="__main__":run(parse_args())
