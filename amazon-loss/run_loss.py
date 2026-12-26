import os, sys, json, platform, subprocess
from pathlib import Path
from dataclasses import replace, asdict
from time import perf_counter
import numpy as np
import scipy
from scipy import sparse
from threadpoolctl import threadpool_limits
from dyhucog.experiment import (EncoderConfig, tr, ec, ResourceMeter, expected_ledger,
    evaluate, digest, write, reviewer_data, fingerprint)
from experiments.candidate_a_confirmation import ShuffledRefresher, read

REF="e7d7ab13b20b45313b7296da3fae51af066cc3e6"
from time import time_ns
import inspect
ROUTES=("loss",)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def edges(base,w,rev,route):
    v=base*w if route=="graph" else base
    return v,v[rev]
def pairs(w,keys,pos,route):
    return w[np.searchsorted(keys,pos)] if route=="loss" else np.ones(len(pos),np.float32)

def make_fit():
    # Derive a private function from the pinned file, leaving V4's module untouched.
    require(digest(tr.__file__)=="6259b5e23fb4914786bf8b4d2463bd9598b868414859b50a968c820c1a4a1c60","Training source differs")
    source=inspect.getsource(tr.train_weighted)
    changes=[
      ("resume_path=None):","resume_path=None, *, route):"),
      ("return {model.edge_values: base * weights, model.reverse_values: (base * weights)[reverse]}",
       "forward,backward=edges(base,weights,reverse,route)\n            return {model.edge_values:forward,model.reverse_values:backward}"),
      ("pw = weights[np.searchsorted(edge_keys, pos_keys)]","pw = pairs(weights,edge_keys,pos_keys,route)"),
      ("perturbed = weights.copy()","perturbed = weights.copy() if route=='graph' else np.ones_like(weights)")]
    for before,after in changes:
        require(source.count(before)==1,"Unexpected native training code")
        source=source.replace(before,after)
    scope=dict(vars(tr),edges=edges,pairs=pairs)
    exec(compile(source,"<isolated V4 pathway>","exec"),scope)
    return scope["train_weighted"]
fit_route=make_fit()

def sanity():
    w=np.array([.6,1.4],np.float32)
    base=np.array([.2,.3],np.float32)
    for route in ROUTES:
        f,b=edges(base,w,[1,0],route)
        np.testing.assert_array_equal(f,base*w if route=="graph" else base)
        np.testing.assert_array_equal(b,f[::-1])
        np.testing.assert_array_equal(pairs(w,[4,9],[9,4],route),w[::-1] if route=="loss" else [1,1])

from dyhucog import reviewer_report as rr
from dyhucog.experiment import comparisons
import importlib.metadata as md
SEEDS=[42,43,44,45,46]
ARMS={"uniform":"uniform","shapley":"shapley","shuffled_shapley":"shapley","attention":"attention","degree":"degree","random":"random"}
CFG=EncoderConfig(epochs=120,learning_rate=.001,keep_probability=.5,regularization=.01)
POLICY=tr.RefreshConfig(every_epochs=20,credit_workers=4,weight_spread=.20,ema=.50)
require(POLICY.permutations==50 and POLICY.full_history and POLICY.episode_users is None and POLICY.loss_weighting,"Unexpected defaults")

def validate(row,arm,expected,users):
    require(row["metric_split"]=="test" and row["audit"]==expected and len(expected)==120 and row["learning_rate"]==.001,"Workload or split")
    a=np.asarray(row["per_user"],float)
    require(np.isfinite(a).all() and np.array_equal(a[:,0],users) and np.allclose(a[:,1:3].mean(0),[row["recall"],row["ndcg"]],rtol=0,atol=1e-9),"Unaligned test scores")
    h=row["refresh_stats"]
    require([v["epoch"] for v in h]==list(range(0,120,20)) and len(row["pairs"])==len(row["weighted_pairs"])==120,"Incomplete run")
    if arm=="uniform":
        require(sum(row["weighted_pairs"])==0 and all(v["weight_rms"]==0 for v in h),"Uniform drift")
    else:
        require(sum(row["weighted_pairs"])>0 and h[-1]["credited_edges"]==h[-1]["eligible_edges"]>0,"Coverage")
    if arm=="shapley":require(set(row["graph_deletion"])=={"highest","lowest","random"} and row["convergence"],"Missing diagnostics")

def prior(folder,spec,expected,users):
    d=read(folder/"declaration.json")
    s=read(folder/"summary.json") if (folder/"summary.json").is_file() else None
    for k in ("dataset","source","split","protocol_lock","threads","seeds","archive_sha256","epochs","environment"):
        require(d[k]==spec[k],"Campaign mismatch "+k)
    require(d["mode"]=="campaign" and d["metric_split"]=="test" and d["refresh_every"]==20,"Wrong campaign")
    if s is not None:require(s["complete"] and s["mode"]=="campaign" and s["metric_split"]=="test","Wrong summary")
    require(d["config"]==asdict(EncoderConfig(epochs=120,keep_probability=.5,regularization=.01))
        and d["refresh_config"]==asdict(replace(POLICY,weight_spread=.4))
        and d["native_lrs"]==[.001] and d["frozen"]==spec["frozen"],"Primary settings")
    hashes={}
    for i,seed in enumerate(SEEDS):
        p=folder/str(seed)/"uniform.json"
        try:
            r=read(p)
            validate(r,"uniform",expected[seed],users)
            if s is not None:
                require(all(r.get(k)==v for k,v in s["seed_metrics"][i]["uniform"].items()),"Campaign summary mismatch")
            else:
                require(read(p.parent/"expected_workload.json")==expected[seed],"Campaign workload")
                require(read(p.parent/"encoder_config.json")==dict(d["config"],seed=seed),"Campaign encoder")
            require(r["selected_trial"]==0 and r["trials"][0]["params"]=={"learning_rate":.001},"Uniform tuning")
            hashes[str(seed)]=digest(p)
        except (KeyError,OSError,ValueError,TypeError,IndexError) as err:
            print("Refit Uniform",seed,err,flush=True)
    return dict(hashes=hashes,declaration=digest(folder/"declaration.json"),summary=digest(folder/"summary.json") if s else None)

def tuning(base,spec):
    d=read(base/"diagnostic/declaration.json")
    s=read(base/"diagnostic/summary.json")
    f=read(base/"diagnostic/frozen_config.json")
    require(d["source"]==spec["source"] and d["protocol_lock"]==spec["protocol_lock"] and
        d["split"]==spec["split"] and d["dataset"]=="amazon" and d["archive_sha256"]==spec["archive_sha256"]
        and d["epochs"]==40 and d["seeds"]==[2024] and s["complete"] and s["mode"]=="diagnostic"
        and s["metric_split"]=="validation" and s["frozen_sha256"]==digest(base/"diagnostic/frozen_config.json")
        and f["native_lr"]==.001 and f["tuning_seed"]==2024,"Incompatible Amazon tuning")
    return f

def summarize(out,records,train):
    metrics=[{k:{m:r.get(m) for m in rr.METRICS} for k,r in rec.items()} for rec in records]
    paired=comparisons(records,"shapley")
    fidelity=[rec["shapley"]["graph_deletion"] for rec in records]
    groups={}
    for label,lo,hi in [("1-10",1,10),("11-50",11,50),("51+",51,np.inf)]:
        ids=np.asarray(records[0]["uniform"]["per_user"])[:,0].astype(int)
        size=np.diff(train.indptr)[ids]
        mask=(size>=lo)&(size<=hi)
        groups[label]=dict(users=int(mask.sum()),seed_ndcg=[{k:float(np.asarray(r["per_user"])[mask,2].mean()) for k,r in rec.items()} for rec in records]) if mask.any() else dict(users=0)
    tests={k:r["ndcg"]["seed"] for k,r in paired.items()}
    u=tests["uniform"]
    s=dict(mode="confirmation",metric_split="test",complete=True,seeds=SEEDS,seed_metrics=metrics,
        statistical_rule=rr.STAT_RULE,native_comparisons=paired,deletion_comparisons=comparisons(fidelity,"random"),
        descriptive_history=groups,ndcg_target_met=u["mean"]>=.002,ci_lower_above_target=u["ci95"][0]>.002,
        positive_holm={k:bool(v["mean"]>0 and v.get("holm_p",1)<.05) for k,v in tests.items()},
        mean_sd={k:{m:dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1))) if len(v)==5 else None
                for m in rr.METRICS for v in [[r[k][m] for r in metrics if r[k][m] is not None]]} for k in metrics[0]},
        note="Supplemental analysis on previously inspected Candidate A split. Seed uncertainty only. Matched Attention is loss-only. Deletion measures graph sensitivity, not retraining.")
    write(out/"summary.json",rr.export(out,SEEDS,records,s))

def main(archive,base,out,campaign):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    devices=tf.config.list_physical_devices("GPU")
    require(devices,"Enable GPU")
    for g in devices:tf.config.experimental.set_memory_growth(g,True)
    from verify_source import verify
    verify(REF)
    train,val,test,ctx,lock=reviewer_data(archive,"amazon","campaign")
    split=fingerprint(train,val,test,ctx)
    require(split==lock["reference_split"] and lock["tuning_split"]==split and val.nnz==320023,"Candidate A split")
    users=np.flatnonzero((test.getnnz(1)>0)&(train.shape[1]-train.maximum(val).getnnz(1)>=20))
    require((test.getnnz(1)>0).sum()==77259 and 0<len(users)<=77259 and train.nnz==2240156 and test.nnz==640045,"Reference counts")
    src=Path("dyhucog")
    env=dict(python=platform.python_version(),tensorflow=tf.__version__,numpy=np.__version__,scipy=scipy.__version__,
        gpu=[tf.config.experimental.get_device_details(g).get("device_name",g.name) for g in devices],
        tensorflow_build={str(k):str(v) for k,v in tf.sysconfig.get_build_info().items()},
        packages={k:md.version(k) for k in ("psutil","threadpoolctl","libarchive-c")},
        credit_compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
    env.update(lightgcl_svd_backend=os.environ["DYHUCOG_LIGHTGCL_SVD"],gate_solver=os.environ["DYHUCOG_GATE_SOLVER"])
    spec=dict(l4=digest(base/"l4_environment.json"),dataset="amazon",split=split,protocol_lock=lock,archive_sha256=digest(archive),source={str(p.relative_to(src)):digest(p) for p in src.rglob("*.py")},
        commit=REF,runner=digest(__file__),threads=4,epochs=120,environment=env,seeds=SEEDS,arms=ARMS,
        config={str(i):asdict(replace(CFG,seed=i)) for i in SEEDS},refresh=asdict(POLICY),metric_split="test",
        route="loss only, unweighted normalized graph, no history transform",statistical_rule=rr.STAT_RULE,
        primary="Shapley minus Uniform NDCG@20. Report mean >=0.002 separately from Holm tests against zero. Five paired contrasts per metric.",
        selection="ML-1M selected loss-only policy, Amazon validation LR, no new tuning. One fixed refit per method and seed. Assignment shared with primary Amazon campaign.",reuse=None)
    spec["frozen"]=tuning(base,spec)
    spec["pilot"]={k:digest(base/"diagnostic"/(k+".json")) for k in ("summary","declaration","frozen_config")}
    approval=base/"diagnostic_approval.json"
    if approval.is_file():
        review=read(approval)
        require(review["diagnostic_sha256"]==spec["pilot"]["summary"] and review["review"].strip(),"Invalid tuning approval")
        spec["approval"]=digest(approval)
    spec=json.loads(json.dumps(spec))
    out.mkdir(exist_ok=True,parents=True)
    manifest=out/"declaration.json"
    expected={seed:expected_ledger(train,replace(CFG,seed=seed)) for seed in SEEDS}
    if manifest.exists():
        old=read(manifest)
        spec["reuse"]=old["reuse"]
        require(spec==old,"Resume mismatch. Keep this run separate.")
    else:
        require(not any(out.iterdir()),"Missing declaration")
        if campaign.is_dir():
            try:spec["reuse"]=prior(campaign,spec,expected,users)
            except (KeyError,OSError,ValueError,TypeError,IndexError) as err: print("Uniform refits required",err)
        write(manifest,spec)
    token=digest(manifest)
    import shutil
    def copy_verified(source,target,sha):
        if target.is_file() and digest(target)==sha:return
        require(source.is_file() and digest(source)==sha,"Restore "+str(source))
        tmp=target.with_suffix(".copy")
        shutil.copyfile(source,tmp)
        require(digest(tmp)==sha,"Source changed during copy")
        tmp.replace(target)
    write(out/"protocol_statistics.json",rr.split_statistics(train,val,test))
    for key,sha in spec["pilot"].items():
        copy_verified(base/"diagnostic"/(key+".json"),out/("tuning_"+key+".json"),sha)
    if "approval" in spec:copy_verified(approval,out/"diagnostic_approval.json",spec["approval"])
    hashes={}
    if spec["reuse"]:
        hashes=spec["reuse"]["hashes"]
        for key in ("summary","declaration"):
            if spec["reuse"][key]:
                copy_verified(campaign/(key+".json"),out/("primary_campaign_"+key+".json"),spec["reuse"][key])
        for seed,sha in hashes.items():
            copy_verified(campaign/seed/"uniform.json",out/("source_uniform_"+seed+".json"),sha)
    # Preserve prior validation metadata separately. Never rank or select using these rows.
    for label in ("amazon_credit_quality_2024","amazon_reliability_2024","amazon_rank_gate_2024","amazon_loss_2024"):
        folder=out.parent/label
        if not (folder/"summary.json").is_file():continue
        try:
            d=read(folder/"declaration.json")
            s=read(folder/"summary.json")
            if d["source"]==REF and d["protocol"]==lock and d["split"]=="validation" and s["metric_split"]=="validation" and s["complete"] and s["seed"]==2024:
                dest=out/(label+"_validation.json")
                if not dest.exists():write(dest,dict(declaration=d,summary=s))
        except (ValueError,OSError,KeyError,TypeError): print("Skipped invalid validation metadata",label)
    print("Verified Uniform seeds",sorted(hashes),"new fits before resume",30-len(hashes),flush=True)
    print("Fresh or resumed work",[(i,k) for i in SEEDS for k in ARMS if not (out/str(i)/(k+".json")).exists() and not (k=="uniform" and str(i) in hashes)],flush=True)
    seen=train.maximum(val)
    records=[]
    shared=None
    for seed in SEEDS:
        cfg=replace(CFG,seed=seed)
        folder=out/str(seed)
        folder.mkdir(exist_ok=True)
        write(folder/"expected_workload.json",expected[seed])
        if (folder/"completed.json").exists():
            receipt=read(folder/"completed.json")
            require(receipt["seed"]==seed and receipt["hashes"]=={k:digest(folder/(k+".json")) for k in ARMS},"Changed completed seed")
        rec={}
        for arm,rule in ARMS.items():
            p=folder/(arm+".json")
            ep=folder/(arm+"_epoch.npz")
            print(seed,arm,"cached" if p.exists() else "starting",flush=True)
            if p.exists():
                row=read(p)
                require((row["manifest"],row["seed"],row["arm"])==(token,seed,arm),"Wrong cached fit")
            elif arm=="uniform" and str(seed) in hashes:
                origin=out/("source_uniform_"+str(seed)+".json")
                require(origin.is_file() and digest(origin)==spec["reuse"]["hashes"][str(seed)],"Restore the same campaign directory")
                row=read(origin)
                row["reused_sha256"]=digest(origin)
            else:
                if shared is None:
                    start=perf_counter()
                    setup_meter=ResourceMeter(tf)
                    shared=tr.EdgeRefresher(train,ctx,POLICY)
                    shared.prepare(1)
                    shared.prepare(0)
                    write(out/("setup_"+str(time_ns())+".json"),dict(seconds=perf_counter()-start,**setup_meter.stop()))
                cls=ShuffledRefresher if arm=="shuffled_shapley" else tr.EdgeRefresher
                ref=cls.__new__(cls)
                ref.__dict__=shared.__dict__.copy()
                audit=[]
                elapsed=ec.elapsed(ep)
                meter=ResourceMeter(tf)
                start=perf_counter()
                try:
                    model,h,counts,deleted,conv,weighted=fit_route(train,cfg,ref,rule,with_deletions=arm=="shapley",audit=audit,resume_path=ep,route="loss")
                    fit=elapsed+perf_counter()-start
                    t=perf_counter()
                    row=evaluate(model,train,val,test,context=ctx)
                    fidelity={k:evaluate(v,train,val,test,context=ctx) for k,v in deleted.items()}
                    examples=[]
                    if deleted:
                        for u,w in sorted(h[-1][1].items()):
                            if test[u].nnz and train.shape[1]-seen[u].nnz>=20:
                                examples.append(dict(user_internal_id=int(u),highest_weight_interactions=train[u].indices[np.argsort(-w,kind="stable")[:5]].tolist(),
                                    top20_before=model.recommend_batch([u],seen)[0].tolist(),
                                    top20_after_highest_graph_deletion=deleted["highest"].recommend_batch([u],seen)[0].tolist(),
                                    scope="Graph sensitivity only, weights applied to loss during training"))
                            if len(examples)==12:break
                    ev=perf_counter()-t
                finally:cost=meter.stop()
                row.update(**cost,metric_split="test",learning_rate=.001,fit_seconds=fit,evaluation_seconds=ev,
                    audit=audit,pairs=counts,weighted_pairs=weighted,convergence=conv,graph_deletion=fidelity,
                    refresh_stats=[dict(epoch=e,**stats) for e,_,stats in h],
                    refresh_weights=[dict(epoch=e,users={str(u):w.tolist() for u,w in sample.items()}) for e,sample,_ in h],
                    refresh_items={str(u):train[u].indices.tolist() for u in ref.stability_users},
                    explanation_examples=examples,**{k:sum(s.get(k,0.) for _,_,s in h) for k in ("credit_seconds","episode_seconds","convergence_seconds","deletion_seconds")})
            validate(row,arm,expected[seed],users)
            if not p.exists():
                row.update(arm=arm,seed=seed,manifest=token)
                write(p,row)
            if arm=="uniform" and str(seed) in hashes:
                require(row.get("reused_sha256")==hashes[str(seed)],"Reused file mismatch")
            ec.clear(ep)
            rec[arm]=row
        write(folder/"completed.json",dict(seed=seed,hashes={k:digest(folder/(k+".json")) for k in rec}))
        records.append(rec)
        print("Finished seed",seed,flush=True)
    summarize(out,records,train)
    print("Complete",out/"summary.json",flush=True)

def smoke():
    # Tiny CPU example executed separately before the L4 confirmation.
    rng=np.random.default_rng(77)
    x=sparse.csr_matrix((np.ones(48,np.float32),(np.repeat(np.arange(8),6),
        np.concatenate([rng.choice(30,6,replace=False) for _ in range(8)]))),shape=(8,30))
    ctx=np.random.default_rng(8).random((30,4)).astype(np.float32)
    cfg=EncoderConfig(seed=42,epochs=2,batch_size=4,users_per_epoch=8,samples_per_user=4,
        embedding_size=4,hyperedges=4,propagation_layers=1,hypergraph_steps=1,keep_probability=.5)
    policy=tr.RefreshConfig(every_epochs=1,credit_workers=1,weight_spread=.2)
    for route in ROUTES:
        audit=[]
        model,h,counts,deleted,conv,weighted=fit_route(x,cfg,tr.EdgeRefresher(x,ctx,policy),
            "shapley",with_deletions=True,audit=audit,route=route)
        require(audit==expected_ledger(x,cfg) and len(h)==2 and len(deleted)==3,"Smoke workload")
        require(np.isfinite(model.items).all() and (sum(weighted)==0)==(route=="graph"),"Smoke routing")
    print("Loss-only smoke tests passed")

if __name__=="__main__":
    sanity()
    if sys.argv[1:]==["--smoke"]:
        smoke()
        sys.exit(0)
    with threadpool_limits(limits=4):
        main(*map(Path,sys.argv[1:]))
