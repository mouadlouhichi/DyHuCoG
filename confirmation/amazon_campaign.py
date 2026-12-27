"""Targeted five-seed final comparison; recover validation, never retune on test."""
from pathlib import Path
import argparse, hashlib, json, os, sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
LOCK=json.loads((HERE/"amazon_lock.json").read_text())
SEEDS=(42,43,44,45,46)
NATIVE=("shapley","uniform","attention")
BASELINES=("mf","ncf","lightgcn","recdcl","hccf","hpcf")
ARMS=NATIVE+tuple("baseline_"+x for x in BASELINES)

def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp");t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def require(ok,msg):
    if not ok:raise ValueError(msg)

def verify_source(source):
    source=Path(source).resolve()
    if (source/"dyhucog").is_dir():source=source/"dyhucog"
    actual={str(p.relative_to(source)):digest(p) for p in source.rglob("*.py")}
    diff=sorted(k for k in set(actual)|set(LOCK["source"]) if actual.get(k)!=LOCK["source"].get(k))
    require(not diff,"Original source mismatch: "+", ".join(diff))
    return source

def verify_receipts(root):
    from amazon_receipts import project
    root=Path(root)
    require(digest(root/"diagnostic"/"summary.json")==LOCK["diagnostic_summary_sha256"],"Diagnostic summary mismatch")
    require(digest(root/"validation120"/"summary.json")==LOCK["validation_summary_sha256"],"Validation summary mismatch")
    forecast=project(root,"amazon")
    d=read(root/"diagnostic"/"declaration.json")
    v=read(root/"validation120"/"declaration.json")
    require(d["source"]==LOCK["source"] and d["protocol_lock"]==LOCK["protocol_lock"] and v["frozen"]==LOCK["frozen"] and v["config"]==LOCK["config"] and v["refresh_config"]==LOCK["refresh_config"],"Receipt declaration mismatch")
    require(forecast["within_budget"],"Original campaign budget guard failed")
    return forecast

def specification(gpu_type="A10"):
    return dict(scope="Targeted original six external baselines and three native weight sources; fixed before final evaluation",lock_sha256=digest(HERE/"amazon_lock.json"),runner_sha256=digest(__file__),gpu_type=gpu_type,seed=list(SEEDS),arms=list(ARMS),epochs=120,metric_split="test",frozen=LOCK["frozen"],protocol_lock=LOCK["protocol_lock"],selection="No new tuning; shared uniform-selected native learning rate")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--receipts",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--gpu",choices=("A10","L4","T4"),default="A10")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify-source",action="store_true")
    g.add_argument("--verify-inputs",action="store_true")
    g.add_argument("--seed",choices=SEEDS,type=int)
    g.add_argument("--aggregate",action="store_true")
    a=p.parse_args();source=verify_source(a.source)
    print("Exact original source verified (50 files).",flush=True)
    if a.verify_source:return
    require(a.receipts is not None,"Specify archived receipts")
    forecast=verify_receipts(a.receipts)
    if not a.aggregate:
        require(a.data is not None and digest(a.data)==LOCK["protocol_lock"]["archive_sha256"],"Pinned Amazon archive mismatch")
    if a.verify_inputs:
        print("Source, all validation receipts and pinned archive verified.",flush=True);return
    require(a.output is not None,"Specify output directory")
    spec=specification(a.gpu)
    a.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(source.parent))
    from dyhucog.experiment import tr,ec,expected_ledger,reviewer_data,EncoderConfig,evaluate,ResourceMeter,paired
    import numpy as np
    if a.aggregate:
        # Aggregation never fits or selects models.
        summaries=[];times=[]
        for seed in SEEDS:
            folder=a.output/str(seed)
            decl=read(folder/"declaration.json")
            require(decl["spec"]==spec and decl["environment"]["gpu_type"]==a.gpu,"Seed declaration/GPU mismatch")
            ledger=read(folder/"ledger.json")
            done=read(folder/"completed.json")
            require(set(done)==set(ARMS),"Incomplete seed")
            rows={}
            for arm in ARMS:
                path=folder/(arm+".json")
                require(digest(path)==done[arm],"Changed seed result")
                row=read(path);require(row["metric_split"]=="test" and row["audit"]==ledger,"Invalid seed receipt")
                rows[arm]=row
            users=[np.asarray(r["per_user"])[:,0] for r in rows.values()]
            require(all(np.array_equal(users[0],u) for u in users[1:]),"Unpaired evaluation users")
            summaries.append({arm:{m:r[m] for m in ("ndcg","recall","coverage","diversity","contextual_relevance")} for arm,r in rows.items()})
            times.append({arm:r["fit_seconds"] for arm,r in rows.items()})
        means={k:{m:{"mean":float(np.mean([r[k][m] for r in summaries])),"sd":float(np.std([r[k][m] for r in summaries],ddof=1))} for m in summaries[0][k]} for k in ARMS}
        contrasts={}
        for ref in ("shapley","attention"):
            vals={k:paired([r[ref]["ndcg"]-r[k]["ndcg"] for r in summaries]) for k in ARMS if k!=ref}
            order=sorted((k for k,v in vals.items() if v["p"] is not None),key=lambda k:vals[k]["p"])
            adj=0.
            for i,k in enumerate(order):
                adj=max(adj,min(1.,(len(order)-i)*vals[k]["p"]));vals[k]["holm_p"]=adj
            contrasts[ref]=vals
        write(a.output/"summary.json",dict(spec=spec,complete=True,seed_metrics=summaries,mean_sd=means,fit_seconds=times,paired_ndcg=contrasts,forecast=forecast))
        print(json.dumps(means,indent=2),flush=True);return
    require(a.data is not None,"Specify pinned archive")
    import tensorflow as tf, scipy, platform
    from dataclasses import replace
    from dyhucog.native.baselines import tune_and_fit,default_grid
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    gpu=tf.config.list_physical_devices("GPU")
    require(len(gpu)==1,"Exactly one GPU required")
    device_name=tf.config.experimental.get_device_details(gpu[0]).get("device_name","")
    require(a.gpu in device_name.split(),"Expected one NVIDIA "+a.gpu+", got "+device_name)
    tf.config.experimental.set_memory_growth(gpu[0],True)
    env=dict(python=platform.python_version(),tf=tf.__version__,numpy=np.__version__,scipy=scipy.__version__,gpu=device_name,gpu_type=a.gpu,gate=os.environ.get("DYHUCOG_GATE_SOLVER"),svd=os.environ.get("DYHUCOG_LIGHTGCL_SVD"))
    require((env["tf"],env["numpy"],env["scipy"],env["gate"],env["svd"])==("2.18.0","1.26.4","1.15.3","isolated_lbfgsb","isolated_arpack"),"Runtime package/backend mismatch")
    train,val,test,ctx,protocol=reviewer_data(a.data,"amazon","campaign")
    require(protocol==LOCK["protocol_lock"],"Dataset identity mismatch")
    cfg=replace(EncoderConfig(**LOCK["config"]),seed=a.seed,learning_rate=LOCK["frozen"]["native_lr"])
    policy=tr.RefreshConfig(**LOCK["refresh_config"])
    folder=a.output/str(a.seed);folder.mkdir(exist_ok=True)
    declaration=folder/"declaration.json"
    meta=dict(spec=spec,environment=env,seed=a.seed)
    if declaration.exists():require(read(declaration)==meta,"Resume declaration mismatch")
    else:write(declaration,meta)
    ledger=expected_ledger(train,cfg)
    write(folder/"ledger.json",ledger)
    ref=None
    for arm in ARMS:
        path=folder/(arm+".json")
        if path.exists():
            row=read(path);require(row["audit"]==ledger and row["metric_split"]=="test","Invalid cached fit")
            continue
        print("Starting",a.seed,arm,flush=True)
        if arm in NATIVE:
            if ref is None:ref=tr.EdgeRefresher(train,ctx,policy)
            ep=folder/(arm+"_epoch.npz");prior=ec.elapsed(ep)
            audit=[];meter=ResourceMeter(tf);start=perf_counter()
            try:model,h,counts,_,_,weighted=tr.train_weighted(train,cfg,ref,arm,audit=audit,resume_path=ep)
            finally:resources=meter.stop()
            fit=prior+perf_counter()-start
            require(audit==ledger,"Unmatched ordered training workload")
            require([e for e,_,_ in h]==list(range(0,120,20)),"Refresh schedule mismatch")
            require(arm!="uniform" or sum(weighted)==0,"Uniform drift")
            if arm=="shapley":require(h[-1][2]["credited_edges"]==h[-1][2]["eligible_edges"] and sum(weighted)>0,"Incomplete Shapley delivery")
            tick=perf_counter();row=evaluate(model,train,val,test,context=ctx)
            row.update(**resources,fit_seconds=fit,evaluation_seconds=perf_counter()-tick,weighted_pairs=weighted,refresh_stats=[dict(epoch=e,**s) for e,_,s in h],metric_split="test",audit=audit,pairs=counts,learning_rate=cfg.learning_rate)
            write(path,row);ec.clear(ep)
        else:
            name=arm.removeprefix("baseline_");params=LOCK["frozen"]["baselines"][name]
            require(params in default_grid(name),"Unexpected frozen parameters")
            row=tune_and_fit(name,cfg,train,val,test,grid=[params],expected_pairs=[e["pairs"] for e in ledger],expected_audit=ledger,context=ctx,cache_dir=folder/("trials_"+name),frozen_only=True)
            require(row["audit"]==ledger and row["metric_split"]=="test" and row["selected_hyperparameters"]==params,"Baseline receipt mismatch")
            write(path,row)
        print("Finished",a.seed,arm,row["ndcg"],flush=True)
    write(folder/"completed.json",{k:digest(folder/(k+".json")) for k in ARMS})

if __name__=="__main__":main()
