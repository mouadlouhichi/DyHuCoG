"""Fixed dose-matched attention + cooperative residual (exploratory, validation only)."""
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

SEED=2030
EPOCHS=120
RHO=.25
NATIVE={"uniform":"uniform","loss_attention":"attention","loss_shapley":"shapley",
        "hybrid_shapley":"shapley","hybrid_fixed_shuffle":"shapley","hybrid_banzhaf":"banzhaf"}
HYBRIDS=("hybrid_shapley","hybrid_fixed_shuffle","hybrid_banzhaf")
TOL={"recall":.002,"coverage":.02,"diversity":.01}
STOP=("Run matched external baselines only if hybrid Shapley beats Attention by >=.002, Uniform by >=.002, "
      "fixed-shuffled hybrid by >0, and retains Recall/coverage/ILD relative to Uniform within declared tolerances. "
      "Report +.002 versus fixed Shuffle separately. No automatic tuning or confirmation.")


def configuration():
    return EncoderConfig(seed=SEED,epochs=EPOCHS,learning_rate=.004),tr.RefreshConfig(every_epochs=20,credit_workers=4,weight_spread=.20,ema=.50)


def orthogonal_direction(credit,a):
    v=np.asarray(credit,np.float64)-np.mean(credit)
    v-=a*(np.dot(v,a)/np.dot(a,a))
    norm=np.linalg.norm(v)
    return None if norm<=1e-10 else v/norm


def matched_pair(attention,credit,permutation):
    """Two bounded unit-mean vectors with the same RMS and same residual dose.

    Norm is Euclidean (RMS = norm/sqrt(n)). If either direction is degenerate
    or violates bounds, both use the original attention vector.
    """
    a=np.asarray(attention,np.float64)-np.mean(attention)
    norm=np.linalg.norm(a)
    neutral=np.asarray(attention,np.float32).copy()
    if len(a)<3 or norm<=1e-10:return neutral,neutral.copy(),False
    s=orthogonal_direction(credit,a)
    p=orthogonal_direction(np.asarray(credit)[permutation],a)
    if s is None or p is None:return neutral,neutral.copy(),False
    if np.linalg.norm(s-p)<=1e-10:return neutral,neutral.copy(),False
    base=np.sqrt(1-RHO**2)*a
    left=1+base+RHO*norm*s
    right=1+base+RHO*norm*p
    if min(left.min(),right.min())<.2 or max(left.max(),right.max())>1.8:
        return neutral,neutral.copy(),False
    return left.astype(np.float32),right.astype(np.float32),True


DOSE_TOL=1e-6


def rms(v):
    return float(np.sqrt(np.mean((np.asarray(v,dtype=np.float64)-1.)**2)))


def delivery_error(ref,placed,shuffled,choose_shuffle):
    chosen=shuffled if choose_shuffle else placed
    if not all(np.isfinite(x).all() for x in (ref,placed,shuffled)):
        return float("inf"),float("inf"),False
    error=max(abs(rms(chosen)-rms(ref)),abs(rms(placed)-rms(shuffled)))
    mean_error=abs(float(chosen.astype(np.float64).mean())-1.)
    valid=error<=DOSE_TOL and mean_error<=DOSE_TOL and chosen.min()>=.2-DOSE_TOL and chosen.max()<=1.8+DOSE_TOL
    return error,mean_error,bool(valid)


def stable_pair(attention,credit,permutation):
    """Recovery only: double-centered, reorthogonalized near-degenerate residual."""
    ref=np.asarray(attention,np.float32)
    a=ref.astype(np.float64);a-=a.mean()
    n=np.linalg.norm(a)
    neutral=ref.copy()
    if len(a)<3 or n<=1e-10:return neutral,neutral.copy(),False
    unit=a/n
    def direction(x):
        v=np.array(x,dtype=np.float64,copy=True);v-=v.mean()
        initial=np.linalg.norm(v)
        # Reorthogonalization avoids amplification of FP32 attention mean
        # and cancellation in an almost-collinear direction.
        for _ in range(2):
            v-=unit*np.dot(v,unit);v-=v.mean()
        size=np.linalg.norm(v)
        if size<=max(1e-10,1e-8*initial):return None
        return v/size
    left=direction(credit);right=direction(np.asarray(credit)[permutation])
    if left is None or right is None or np.linalg.norm(left-right)<=1e-10:
        return neutral,neutral.copy(),False
    base=1+np.sqrt(1-RHO**2)*a
    p=(base+RHO*n*left).astype(np.float32)
    q=(base+RHO*n*right).astype(np.float32)
    if not (delivery_error(ref,p,q,False)[2] and delivery_error(ref,p,q,True)[2]
            and min(p.min(),q.min())>=.2 and max(p.max(),q.max())<=1.8):
        return neutral,neutral.copy(),False
    return p,q,True


def checked_pair(ref,credit,order,choose_shuffle):
    # Keep bit-identical original delivered values whenever the original
    # selected-arm guard passed. This enables verified v1 receipt reuse.
    p,q,active=matched_pair(ref,credit,order)
    error,mean_error,ok=delivery_error(ref,p,q,choose_shuffle)
    if ok:return p,q,active,False,error,mean_error
    p,q,active=stable_pair(ref,credit,order)
    error,mean_error,ok=delivery_error(ref,p,q,choose_shuffle)
    if not ok:raise ValueError(f"Attention reference itself violates delivery: rms={error:.9g}, mean={mean_error:.9g}")
    return p,q,active,True,error,mean_error


class HybridRefresher(tr.EdgeRefresher):
    """Deterministic replay of original attention EMA; fresh cooperative direction.

    The cooperative direction is refreshed from current factors, not averaged
    across refreshes. After projecting out attention, the angular dose is
    exactly matched before FP32 delivery. No graph weighting.
    """
    def __init__(self,train,context,settings,arm):
        super().__init__(train,context,settings)
        if arm not in HYBRIDS:raise ValueError("Unknown hybrid")
        self.arm=arm
        self._attention=np.ones(train.nnz,np.float32)
        self._attention_epoch=-settings.every_epochs
        self.delivery_stats={}

    def update(self,factors,weights,control,seed,epoch):
        if control!=NATIVE[self.arm] or factors is None:raise ValueError("Unexpected credit")
        cfg=self.cfg
        if epoch<self._attention_epoch:raise ValueError("Nonmonotonic refresh")
        # Resume reconstructs deterministic, factor-independent attention EMA
        # from epoch zero. A live fit incrementally updates the same shadow.
        for tick in range(self._attention_epoch+cfg.every_epochs,epoch+1,cfg.every_epochs):
            super().update(None,self._attention,"attention",seed,tick)
        self._attention_epoch=epoch
        self.prepare(epoch//cfg.every_epochs)
        fresh=np.ones(self.train.nnz,np.float64)
        try:
            self.cfg=replace(cfg,ema=0.)
            super().update(factors,fresh,control,seed,epoch)
        finally:self.cfg=cfg
        weights[:]=self._attention
        effective=0;support=0;changed=0;position_difference=0;max_error=0.;max_mean_error=0.;repairs=0;repair_neutral=0
        for u,idx in self.upos.items():
            ref=self._attention[idx]
            order=fixed_permutation(self.train,u,idx,seed)
            shuffled_arm=self.arm=="hybrid_fixed_shuffle"
            placed,shuffled,active,repaired,error,mean_error=checked_pair(ref,fresh[idx],order,shuffled_arm)
            chosen=shuffled if shuffled_arm else placed
            if repaired:
                repairs+=1
                repair_neutral+=int(not active)
            weights[idx]=chosen
            support+=len(idx)
            if active:effective+=len(idx)
            changed+=int(np.count_nonzero(np.abs(chosen-ref)>1e-7))
            position_difference+=int(np.count_nonzero(np.abs(placed-shuffled)>1e-7))
            # Compare actual delivered FP32 user-level RMS.
            max_error=max(max_error,error)
            max_mean_error=max(max_mean_error,mean_error)
        if max_error>1e-6 or max_mean_error>1e-6 or weights.min()<.2-1e-6 or weights.max()>1.8+1e-6:
            raise ValueError(f"Hybrid dose/mean/bounds failed: rms={max_error}, mean={max_mean_error}, min={weights.min()}, max={weights.max()}")
        self.delivery_stats=dict(hybrid_support_edges=support,hybrid_effective_edges=effective,
            hybrid_changed_edges=changed,hybrid_position_difference_edges=position_difference,
            hybrid_max_user_rms_error=max_error,hybrid_max_mean_error=max_mean_error,
            hybrid_attention_rms=float(np.sqrt(np.mean((self._attention-1)**2))),
            hybrid_rho=RHO,hybrid_repaired_users=repairs,hybrid_repair_neutral_users=repair_neutral)
        if repairs:print(f"Hybrid numerical repair epoch={epoch} users={repairs} neutral={repair_neutral}",flush=True)
        return weights


def gate(rows):
    h=rows["hybrid_shapley"]["metrics"];u=rows["uniform"]["metrics"]
    deltas={k:h["ndcg"]-rows[k]["metrics"]["ndcg"] for k in NATIVE if k!="hybrid_shapley"}
    quality=all(h[m]>=u[m]-t for m,t in TOL.items())
    advance=bool(deltas["loss_attention"]>=.002 and deltas["uniform"]>=.002 and deltas["hybrid_fixed_shuffle"]>0 and quality)
    return dict(deltas=deltas,quality_retained=quality,advance=advance,shuffle_target_002=deltas["hybrid_fixed_shuffle"]>=.002,stop_rule=STOP,confirmatory=False)


def validate(row,arm,expected,token):
    if row["arm"]!=arm or row["declaration_sha256"]!=token or row["audit"]!=expected or row["metric_split"]!="inner_validation":
        raise ValueError("Invalid fit receipt")
    if not all(np.isfinite(row["metrics"][m]) for m in ("ndcg","recall","coverage","diversity","contextual_relevance")):
        raise ValueError("Nonfinite metrics")
    if arm in NATIVE:
        hist=row["refresh_stats"]
        if row["route"]!="loss" or [s["epoch"] for s in hist]!=list(range(0,EPOCHS,20)) or any(s["graph_weight_rms"]!=0 for s in hist):
            raise ValueError("Invalid loss-only delivery")
        if arm=="uniform":
            if row["weighted_pair_fraction"]!=0 or any(s["weight_rms"]!=0 for s in hist):raise ValueError("Uniform drift")
        elif row["weighted_pair_fraction"]<=0 or hist[-1]["credited_edges"]!=hist[-1]["eligible_edges"]:
            raise ValueError("Incomplete delivery")
        if arm in HYBRIDS:
            for s in hist:
                if (s["hybrid_rho"]!=RHO or s["hybrid_max_user_rms_error"]>1e-6 or s["hybrid_max_mean_error"]>1e-6
                    or s["hybrid_position_difference_edges"]<=0 or s["hybrid_changed_edges"]<=0
                    or s["hybrid_effective_edges"]<=0 or abs(s["weight_rms"]-s["hybrid_attention_rms"])>1e-6):
                    raise ValueError("Hybrid intervention or matched dose failed")


def matched_between_arms(rows):
    attention=rows["loss_attention"]["refresh_stats"]
    maximum=0.
    for arm in HYBRIDS:
        for a,h in zip(attention,rows[arm]["refresh_stats"]):
            maximum=max(maximum,abs(a["weight_rms"]-h["weight_rms"]))
    if maximum>1e-6:raise ValueError("Delivered total weight RMS differs from Attention")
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
    arm=args.arm;token=digest(manifest);path=out/(arm+".json");ep=out/(arm+"_epoch.npz")
    if path.exists():validate(json.loads(path.read_text()),arm,expected,token);ec.clear(ep);return
    audit=[];prior=ec.elapsed(ep);start=perf_counter()
    if arm in NATIVE:
        ref=HybridRefresher(train,ctx,settings,arm) if arm in HYBRIDS else tr.EdgeRefresher(train,ctx,settings)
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
    validate(row,arm,expected,token);write(path,row);ec.clear(ep)
    print(arm,metrics["ndcg"],flush=True)


V1_RUNNER_SHA256="10d74b505100e6d38e80fb752f4e66811ab4d782309971e2989e3e62865ccb1b"


def recovery_declaration(old_dir,d):
    old=json.loads((old_dir/"declaration.json").read_text())
    expected=dict(d,source=dict(d["source"]))
    expected["source"]["experiments/attention_shapley_hybrid.py"]=V1_RUNNER_SHA256
    if old!=expected:raise ValueError("Incompatible v1 declaration; refusing reuse")
    return digest(old_dir/"declaration.json")


def recover_v1(old_dir,out,old_token,new_token,expected,train_nnz):
    """Copy verified completed receipts and optional Banzhaf epoch state.
    Original artifacts remain untouched; only a failed numerical guard differs.
    """
    marker=out/"v1_recovery.json"
    if marker.exists():
        prior=json.loads(marker.read_text())
        if prior["old_declaration"]!=old_token or prior["new_declaration"]!=new_token:
            raise ValueError("V1 recovery receipt mismatch")
        return prior
    if json.loads((old_dir/"expected_workload.json").read_text())!=expected:
        raise ValueError("V1 workload mismatch")
    copied={}
    for arm in NATIVE:
        src=old_dir/(arm+".json");dst=out/(arm+".json")
        if not src.exists():continue
        row=json.loads(src.read_text());validate(row,arm,expected,old_token)
        sha=digest(src)
        row.update(declaration_sha256=new_token,reused_v1_sha256=sha)
        if dst.exists():
            existing=json.loads(dst.read_text());validate(existing,arm,expected,new_token)
            if existing.get("reused_v1_sha256")!=sha:raise ValueError("Recovery destination receipt differs")
        else:write(dst,row)
        copied[arm]=sha
    checkpoint=old_dir/"hybrid_banzhaf_epoch.npz";dst=out/checkpoint.name
    ep=None
    if checkpoint.is_file() and not (out/"hybrid_banzhaf.json").exists():
        meta,arrays=ec.load(checkpoint);epoch=meta["epoch"]
        if not 1<=epoch<=EPOCHS or meta.get("route")!="loss" or meta["ledger"]!=expected[:epoch]:
            raise ValueError("V1 Banzhaf checkpoint workload mismatch")
        if len(meta["counts"])!=epoch or len(meta["weighted_counts"])!=epoch:
            raise ValueError("V1 Banzhaf checkpoint incomplete")
        if [v[0] for v in meta["refresh_history"]]!=list(range(0,epoch,20)):
            raise ValueError("V1 Banzhaf refresh mismatch")
        for _,_,stat in meta["refresh_history"]:
            if (stat["graph_weight_rms"]!=0 or stat["hybrid_max_user_rms_error"]>DOSE_TOL
                or stat["hybrid_max_mean_error"]>DOSE_TOL or stat["hybrid_rho"]!=RHO):
                raise ValueError("V1 Banzhaf checkpoint failed prior delivery gates")
        if arrays["weights"].shape!=(train_nnz,) or not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("V1 Banzhaf checkpoint invalid arrays")
        sha=digest(checkpoint)
        if dst.exists() and digest(dst)!=sha:raise ValueError("Existing migrated checkpoint differs")
        if not dst.exists():
            tmp=dst.with_suffix(".migration.npz");shutil.copyfile(checkpoint,tmp);tmp.replace(dst)
        ep=dict(epoch=epoch,sha256=sha)
    receipt=dict(old_directory=str(old_dir),old_declaration=old_token,new_declaration=new_token,completed=copied,banzhaf_checkpoint=ep)
    write(marker,receipt);print("Verified v1 recovery",receipt,flush=True)
    return receipt


def run(args):
    identity=gpu_probe(4);train,val,ctx=prepare_data(args)
    cfg,settings=configuration();root=Path(__file__).resolve().parents[1]
    source={str(p.relative_to(root)):digest(p) for p in sorted((root/"dyhucog").rglob("*.py"))}
    for name in ("attention_shapley_hybrid.py","attention_shapley_worker.py","historical_fusion_worker.py","historical_fusion_recovery.py","utility_decomposition_screen.py"):
        source["experiments/"+name]=digest(root/"experiments"/name)
    d=dict(source=source,split=fingerprint(train,val,ctx),config=asdict(cfg),refresh=asdict(settings),seed=SEED,
           native=NATIVE,baselines=BASELINES,rho=RHO,tolerance=TOL,stop_rule=STOP,official_test_evaluated=False,threads=4,**identity)
    old_token=None
    if args.recover_from is not None:
        old_token=recovery_declaration(args.recover_from,d)
        d["v1_recovery"]=dict(directory=str(args.recover_from),declaration=old_token)
    out=args.output;out.mkdir(parents=True,exist_ok=True);manifest=out/"declaration.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=d:raise ValueError("Resume mismatch")
    elif any(out.iterdir()):raise ValueError("Expected empty output directory")
    else:write(manifest,d)
    token=digest(manifest);expected=expected_ledger(train,cfg);write(out/"expected_workload.json",expected)
    recovery=recover_v1(args.recover_from,out,old_token,token,expected,train.nnz) if old_token else None
    def fit(arm):
        path=out/(arm+".json")
        if not path.exists():
            subprocess.run([sys.executable,"-u","-m","experiments.attention_shapley_worker","--arm",arm,
                "--data",str(args.data),"--assignment-dir",str(args.assignment_dir),"--output",str(out)],check=True)
        row=json.loads(path.read_text());validate(row,arm,expected,token);return row
    rows={arm:fit(arm) for arm in NATIVE}
    rms_error=matched_between_arms(rows)
    decision=gate(rows);write(out/"native_gate.json",decision);print("Native gate",decision,flush=True)
    if decision["advance"]:
        for name in BASELINES:
            arm="baseline_"+name;rows[arm]=fit(arm)
    external=[a for a in rows if a.startswith("baseline_")]
    wins=[a for a in external if rows["hybrid_shapley"]["metrics"]["ndcg"]>rows[a]["metrics"]["ndcg"]]
    write(out/"summary.json",dict(complete=True,official_test_evaluated=False,metric_split="inner_validation",seed=SEED,epochs=EPOCHS,
        gate=decision,global_attention_rms_max_error=rms_error,external_baselines_run=len(external),external_wins=wins,
        external_all_won=len(external)==len(BASELINES) and len(wins)==len(BASELINES),
        results=rows,recovery=recovery,confirmatory=False,declaration_sha256=token))


def parse_args(worker_mode=False):
    p=argparse.ArgumentParser()
    for name in ("data","assignment-dir","output"):p.add_argument("--"+name,type=Path,required=True)
    if worker_mode:p.add_argument("--arm",required=True)
    else:p.add_argument("--recover-from",type=Path)
    return p.parse_args()


if __name__=="__main__":run(parse_args())
