"""Fixed validation stress test. No configuration selection or final scores."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from dyhucog.experiment import (tr, ec, EncoderConfig, NATIVE_LRS, ResourceMeter,
    expected_ledger, write, digest, reviewer_data, evaluate, fingerprint)
from experiments.candidate_a_confirmation import ShuffledRefresher, DOSE, EMA, read

ARMS = ("uniform", "original_v4", "s06_e25", "shuffle06_e25")
CHECKS = ("lightgcn", "hccf")


def contrasts(rows):
    def delta(a, b, metric="ndcg"):
        return rows[a][metric] - rows[b][metric]
    return {a: dict(delta_uniform=delta(a,"uniform"),
                    delta_recall_uniform=delta(a,"uniform","recall"),
                    delta_diversity_uniform=delta(a,"uniform","diversity"),
                    delta_original=delta(a,"original_v4"),
                    delta_matched_shuffle=delta(a,"shuffle06_e25") if a=="s06_e25" else None,
                    reaches_002=delta(a,"uniform")>=.002)
            for a in ("original_v4","s06_e25")}


def run(a):
    import tensorflow as tf
    from dyhucog.native.baselines import tune_and_fit, default_grid
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    out=a.output
    pilot=out.parent/"diagnostic"
    d=read(pilot/"declaration.json")
    s=read(pilot/"summary.json")
    frozen=read(pilot/"frozen_config.json")
    root=Path(__file__).resolve().parents[1]
    src=root/"dyhucog"
    source={str(p.relative_to(src)):digest(p) for p in src.rglob("*.py")}
    train,val,held,ctx,lock=reviewer_data(a.data,a.dataset,"diagnostic",a.assignment_dir)
    if not (d["dataset"]==a.dataset and d["source"]==source and d["threads"]==a.threads
            and d["protocol_lock"]==lock and fingerprint(train,val,held,ctx)==d["split"]==lock["tuning_split"]
            and s["complete"] and s["mode"]=="diagnostic" and s["metric_split"]=="validation"
            and d["epochs"]==40 and d["seeds"]==[2024] and d["refresh_every"]==20
            and digest(a.data)==d["archive_sha256"] and digest(pilot/"frozen_config.json")==s["frozen_sha256"]
            and frozen["native_lr"] in NATIVE_LRS and all(frozen["baselines"][b] in default_grid(b) for b in CHECKS)):
        raise ValueError("Need matching complete 40-epoch validation tuning")
    del held
    empty=sparse.csr_matrix(train.shape,dtype=np.float32)
    cfg=replace(EncoderConfig(**d["config"]),seed=2024,epochs=120,learning_rate=frozen["native_lr"])
    settings=tr.RefreshConfig(**d["refresh_config"])
    if settings.every_epochs!=20 or settings.permutations!=50 or not settings.full_history or settings.episode_users is not None:
        raise ValueError("Unexpected refresh settings")
    declaration=dict(d,mode="validation120",epochs=120,metric_split="validation",config=asdict(cfg),
        native=list(ARMS),baseline=list(CHECKS),components=[],native_lrs=[cfg.learning_rate],
        baseline_grids={b:[frozen["baselines"][b]] for b in CHECKS},frozen=frozen,
        diagnostic_sha256=digest(pilot/"summary.json"),runner=digest(__file__),
        shuffle_source=digest(root/"experiments/candidate_a_confirmation.py"),
        pilot_tensorflow=tf.__version__,pilot_gpu=[tf.config.experimental.get_device_details(g).get("device_name",g.name)
            for g in tf.config.list_physical_devices("GPU")],
        supplemental=dict(weight_spread=DOSE,ema=EMA),selection="Fixed validation only. No retuning or replacement.")
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/"declaration.json"
    if manifest.exists():
        if read(manifest)!=declaration:raise ValueError("Pilot resume mismatch")
    elif any(out.iterdir()):raise ValueError("Missing pilot declaration")
    else:write(manifest,declaration)
    folder=out/"2024"
    folder.mkdir(exist_ok=True)
    expected=expected_ledger(train,cfg)
    if len(expected)!=120:raise ValueError("Invalid workload")
    write(folder/"expected_workload.json",expected)
    rows={}
    def measured(fn):
        meter=ResourceMeter(tf)
        start=perf_counter()
        try:result=fn()
        finally:cost=meter.stop()
        return result,dict(**cost,wall_seconds=perf_counter()-start)
    for name in (*CHECKS,*ARMS):
        path=folder/(name+".json")
        epoch=folder/(name+"_epoch.npz")
        if path.exists():
            row=read(path)
        elif name in CHECKS:
            row=tune_and_fit(name,cfg,train,val,empty,grid=[frozen["baselines"][name]],
                expected_pairs=[e["pairs"] for e in expected],expected_audit=expected,
                context=ctx,validation_only=True,cache_dir=folder/("check_"+name),
                diagnostic=True,measure_fit=measured)
            row["tuning_trials"]=0
            row["fixed_validation_check"]=True
        else:
            rule="uniform" if name=="uniform" else "shapley"
            policy=settings if name in ARMS[:2] else replace(settings,weight_spread=DOSE,ema=EMA)
            klass=ShuffledRefresher if name=="shuffle06_e25" else tr.EdgeRefresher
            audit=[]
            prior=ec.elapsed(epoch)
            def fit():
                ref=klass(train,ctx,policy)
                return tr.train_weighted(train,cfg,ref,rule,with_deletions=rule=="shapley",audit=audit,resume_path=epoch)
            (model,history,pairs,deleted,convergence,weighted),cost=measured(fit)
            stats=[dict(epoch=e,**v) for e,_,v in history]
            if [v["epoch"] for v in stats]!=list(range(0,120,20)) or stats[-1]["credited_edges"]!=stats[-1]["eligible_edges"]:
                raise ValueError("Incomplete refresh or credit coverage")
            start=perf_counter()
            row=evaluate(model,train,empty,val,context=ctx)
            fidelity={k:evaluate(m,train,empty,val,context=ctx) for k,m in deleted.items()}
            row.update(**cost,metric_split="validation",learning_rate=cfg.learning_rate,policy=asdict(policy),
                fit_seconds=prior+cost["wall_seconds"],evaluation_seconds=perf_counter()-start,
                credit_seconds=sum(v["credit_seconds"] for v in stats),pairs=pairs,audit=audit,
                weighted_pairs=weighted,weighted_pair_fraction=sum(weighted)/sum(pairs),
                refresh_stats=stats,convergence=convergence,graph_deletion=fidelity,
                highest_minus_random_drop=fidelity["random"]["ndcg"]-fidelity["highest"]["ndcg"] if fidelity else None)
        if row["audit"]!=expected or row["metric_split"]!="validation" or not np.isfinite(row["ndcg"]):
            raise ValueError("Pilot receipt mismatch")
        write(path,row)
        ec.clear(epoch)
        rows[name]=row
        print(name,"validation",row["ndcg"],row["recall"],flush=True)
    summary=dict(mode="validation120",complete=True,metric_split="validation",seed=2024,
        contrasts=contrasts(rows),curves={b:rows[b]["trials"][0]["learning_curve"] for b in CHECKS},
        note="Exploratory single tuning seed. Same validation split. Fresh credits shuffled within user before EMA. Realized RMS may differ.")
    write(out/"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True,choices=("ml1m","amazon"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--assignment-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
