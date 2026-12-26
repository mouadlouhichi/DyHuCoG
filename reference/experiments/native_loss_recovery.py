"""Frozen historical loss-only native diagnostic; no official-test scoring or fusion."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

from dyhucog.data import fingerprint
from dyhucog.experiment import digest, expected_ledger, write
from dyhucog.native import training as tr
from dyhucog.native.catalogue import EncoderConfig
from dyhucog import epoch_checkpoint as ec
from experiments.historical_fusion_recovery import BASELINES, prepare_data, gpu_probe
from experiments.utility_decomposition_screen import UtilityRefresher
from experiments.candidate_a_confirmation import ShuffledRefresher

SEED=2027
EPOCHS=120
NATIVE={
    "uniform":("uniform","loss"),
    "joint_shapley":("shapley","joint"),
    "loss_shapley":("shapley","loss"),
    "loss_fixed_shuffle":("shapley","loss"),
    "loss_historical_shuffle":("shapley","loss"),
    "loss_banzhaf":("banzhaf","loss"),
    "loss_attention":("attention","loss"),
}
TOL={"recall":.002,"coverage":.02,"diversity":.01}
STOP="Proceed to external baselines only if loss Shapley exceeds Uniform by >=0.002, joint and fixed Shuffle by >0, and retains Recall, coverage and ILD versus Uniform within declared tolerances. Otherwise close route."
HISTORY_REF="c6c20e3b0162f27eac4db969ab14fc5d65bfaf78"
HISTORY_NOTE="Historical notebook describes +0.003105 reported in chat (archive not recovered); exact historic frozen settings transferred to current code, not an exact replication. Validation was previously used for model development. Single-seed exploratory only."


def configuration(seed=SEED):
    if seed not in (2027,2028,2029):raise ValueError("Undeclared training seed")
    return EncoderConfig(seed=seed,epochs=EPOCHS,learning_rate=.004),tr.RefreshConfig(every_epochs=20,credit_workers=4,weight_spread=.20,ema=.50)


def gate(rows):
    candidate=rows["loss_shapley"]["metrics"];uniform=rows["uniform"]["metrics"]
    contrasts={arm:candidate["ndcg"]-rows[arm]["metrics"]["ndcg"] for arm in NATIVE if arm!="loss_shapley"}
    quality=all(candidate[k]>=uniform[k]-v for k,v in TOL.items())
    return dict(deltas=contrasts,quality_retained=quality,
        advance=bool(contrasts["uniform"]>=.002 and contrasts["joint_shapley"]>0 and contrasts["loss_fixed_shuffle"]>0 and quality),
        stop_rule=STOP,confirmatory=False)


def validate(row,arm,expected,token):
    if row["arm"]!=arm or row["declaration_sha256"]!=token or row["audit"]!=expected:
        raise ValueError("Fit receipt mismatch: "+arm)
    if row["metric_split"]!="inner_validation" or not all(np.isfinite(row["metrics"][k]) for k in ("ndcg","recall","coverage","diversity","contextual_relevance")):
        raise ValueError("Invalid validation metrics")
    if arm in NATIVE:
        rule,route=NATIVE[arm]
        if row["route"]!=route or [s["epoch"] for s in row["refresh_stats"]]!=list(range(0,EPOCHS,20)):
            raise ValueError("Invalid native route/refresh receipt")
        hist=row["refresh_stats"]
        if route=="loss" and any(s["graph_weight_rms"]!=0 for s in hist):raise ValueError("Loss-only graph was changed")
        if rule=="uniform":
            if row["weighted_pair_fraction"]!=0 or any(s["weight_rms"]!=0 for s in hist):raise ValueError("Uniform drift")
        elif row["weighted_pair_fraction"]<=0 or hist[-1]["credited_edges"]!=hist[-1]["eligible_edges"]:
            raise ValueError("Incomplete delivery")


def worker(args,identity):
    from dyhucog.native.evaluate import evaluate
    out=args.output
    manifest=out/"declaration.json";d=json.loads(manifest.read_text())
    if identity!={k:d[k] for k in ("tf","gpu")}:raise ValueError("Device mismatch")
    cfg,settings=configuration(d["seed"])
    if d["config"]!=asdict(cfg) or d["refresh"]!=asdict(settings):raise ValueError("Frozen settings mismatch")
    train,val,ctx=prepare_data(args)
    if d["split"]!=fingerprint(train,val,ctx):raise ValueError("Split mismatch")
    expected=json.loads((out/"expected_workload.json").read_text())
    arm=args.arm;token=digest(manifest);path=out/(arm+".json");ep=out/(arm+"_epoch.npz")
    if path.exists():
        validate(json.loads(path.read_text()),arm,expected,token);ec.clear(ep);return
    audit=[];prior=ec.elapsed(ep);start=perf_counter()
    if arm in NATIVE:
        rule,route=NATIVE[arm]
        if arm=="loss_fixed_shuffle":ref=UtilityRefresher(train,ctx,settings,"full_fixed_shuffle")
        elif arm=="loss_historical_shuffle":ref=ShuffledRefresher(train,ctx,settings)
        else:ref=tr.EdgeRefresher(train,ctx,settings)
        model,hist,pairs,_,_,weighted=tr.train_weighted(train,cfg,ref,rule,audit=audit,resume_path=ep,route=route)
        evidence=dict(route=route,refresh_stats=[dict(epoch=e,**st) for e,_,st in hist],weighted_pair_fraction=sum(weighted)/sum(pairs))
    elif arm.startswith("baseline_") and arm[9:] in BASELINES:
        from dyhucog.native.baselines import _fit_single,freeze_baseline
        name=arm[9:]
        model,_,audit=_fit_single(name,cfg,train,BASELINES[name],ctx,resume_path=ep)
        model=freeze_baseline(model,name);evidence=dict(route="external")
    else:raise ValueError("Unknown arm")
    fit_seconds=prior+perf_counter()-start
    start=perf_counter()
    metrics=evaluate(model,train,sparse.csr_matrix(train.shape,dtype=np.float32),val,context=ctx)
    metrics.pop("per_user")
    row=dict(arm=arm,declaration_sha256=token,audit=audit,metrics=metrics,metric_split="inner_validation",fit_seconds=fit_seconds,
             evaluation_seconds=perf_counter()-start,**evidence)
    validate(row,arm,expected,token);write(path,row);ec.clear(ep)
    print(arm,metrics["ndcg"],flush=True)


def coordinator(args):
    identity=gpu_probe(args.threads)
    print("Loading pinned MovieLens data",flush=True)
    train,val,ctx=prepare_data(args)
    cfg,settings=configuration();root=Path(__file__).resolve().parents[1]
    source={str(p.relative_to(root)):digest(p) for p in sorted((root/"dyhucog").rglob("*.py"))}
    for name in ("native_loss_recovery.py","native_loss_worker.py","historical_fusion_worker.py","historical_fusion_recovery.py","utility_decomposition_screen.py","candidate_a_confirmation.py"):
        source["experiments/"+name]=digest(root/"experiments"/name)
    d=dict(source=source,split=fingerprint(train,val,ctx),config=asdict(cfg),refresh=asdict(settings),seed=SEED,
           native={k:list(v) for k,v in NATIVE.items()},baselines=BASELINES,tolerance=TOL,stop_rule=STOP,
           historical_commit=HISTORY_REF,note=HISTORY_NOTE,official_test_evaluated=False,threads=args.threads,**identity)
    out=args.output;out.mkdir(parents=True,exist_ok=True);manifest=out/"declaration.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=d:raise ValueError("Resume declaration mismatch")
    elif any(out.iterdir()):raise ValueError("Expected empty output directory")
    else:write(manifest,d)
    token=digest(manifest)
    expected=expected_ledger(train,cfg);write(out/"expected_workload.json",expected)
    def fit(arm):
        path=out/(arm+".json")
        if not path.exists():
            subprocess.run([sys.executable,"-u","-m","experiments.native_loss_worker","--arm",arm,
                "--data",str(args.data),"--assignment-dir",str(args.assignment_dir),"--output",str(out),"--threads",str(args.threads)],check=True)
        row=json.loads(path.read_text());validate(row,arm,expected,token);return row
    rows={arm:fit(arm) for arm in NATIVE}
    decision=gate(rows);write(out/"native_gate.json",decision);print("Native gate:",decision,flush=True)
    if decision["advance"]:
        for name in BASELINES:
            arm="baseline_"+name;rows[arm]=fit(arm)
    external=[a for a in rows if a.startswith("baseline_")]
    wins=[a for a in external if rows["loss_shapley"]["metrics"]["ndcg"]>rows[a]["metrics"]["ndcg"]]
    write(out/"summary.json",dict(complete=True,official_test_evaluated=False,metric_split="inner_validation",
        seed=SEED,epochs=EPOCHS,gate=decision,external_baselines_run=len(external),external_wins=wins,
        results=rows,confirmatory=False,declaration_sha256=token))


def parse_args(worker_mode=False):
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True);p.add_argument("--assignment-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--threads",type=int,default=4)
    if worker_mode:p.add_argument("--arm",required=True)
    a=p.parse_args()
    if a.threads!=4:p.error("Frozen screen uses four threads")
    return a


if __name__=="__main__":coordinator(parse_args())
