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

REF = "c6c20e3b0162f27eac4db969ab14fc5d65bfaf78"
SPLIT = "59966e3a0fc4d127fd473422ce3f23c9d8d778ae2eada88bb2727b9a743c145e"

from time import time_ns
import inspect
ROUTES=("loss",)
def require(ok,msg):
    if not ok: raise ValueError(msg)
HISTORY={'seed': 2026, 'metric_split': 'validation', 'metrics': {'uniform': {'ndcg': 0.15164081408635094, 'recall': 0.2351185746322223, 'fit_seconds': 137.395365, 'session_seconds': 144.97767}, 'v4': {'ndcg': 0.15242790965311762, 'recall': 0.2387966771127525, 'fit_seconds': 368.383204, 'session_seconds': 394.902347}, 'attention': {'ndcg': 0.16284251949023554, 'recall': 0.2484405674599754, 'fit_seconds': 153.215284, 'session_seconds': 161.33793}, 'stable': {'ndcg': 0.1507400087027483, 'recall': 0.23635120644712748, 'fit_seconds': 376.146067, 'session_seconds': 402.568987}, 'attention75': {'ndcg': 0.16376861334520065, 'recall': 0.24855087155270267, 'fit_seconds': 153.077683, 'session_seconds': 161.076342}, 'shuffle75': {'ndcg': 0.15144921382716656, 'recall': 0.23583340617205412, 'fit_seconds': 369.650293, 'session_seconds': 397.311585}, 'attention_fresh': {'ndcg': 0.16436504708932503, 'recall': 0.2513700856889478, 'fit_seconds': 151.828627, 'session_seconds': 159.958571}, 'shapley_fresh': {'ndcg': 0.15029194662581633, 'recall': 0.2353326191548349, 'fit_seconds': 364.85532, 'session_seconds': 392.070791}, 'shuffle': {'ndcg': 0.15080358590123258, 'recall': 0.23353569193983834, 'fit_seconds': 371.194764, 'session_seconds': 398.29695}, 'shuffle_fresh': {'ndcg': 0.14885371718020207, 'recall': 0.23150588181224815, 'fit_seconds': 375.040227, 'session_seconds': 403.253647}, 'shapley20': {'ndcg': 0.15293107363353334, 'recall': 0.23962875381866552, 'fit_seconds': 367.11789, 'session_seconds': 393.356242}, 'attention20': {'ndcg': 0.15735166495937292, 'recall': 0.24247675758239656, 'fit_seconds': 151.80486, 'session_seconds': 159.359635}, 'shuffle20': {'ndcg': 0.14992661532400578, 'recall': 0.23302433095506522, 'fit_seconds': 366.124396, 'session_seconds': 392.278032}, 'shapley15': {'ndcg': 0.15122913961433035, 'recall': 0.23660027218062446, 'fit_seconds': 362.517318, 'session_seconds': 388.71874}, 'attention15': {'ndcg': 0.15817054847979675, 'recall': 0.24379259336783018, 'fit_seconds': 151.786197, 'session_seconds': 159.411708}, 'shuffle15': {'ndcg': 0.15089578156484257, 'recall': 0.2343330873747513, 'fit_seconds': 365.013827, 'session_seconds': 391.901626}, 'shapley25': {'ndcg': 0.15233791579845188, 'recall': 0.2366270183761361, 'fit_seconds': 364.15596, 'session_seconds': 391.492228}, 'attention25': {'ndcg': 0.15748844903241646, 'recall': 0.24157366254348256, 'fit_seconds': 151.480225, 'session_seconds': 159.375733}, 'shuffle25': {'ndcg': 0.14983000724623396, 'recall': 0.23317926510251877, 'fit_seconds': 367.214967, 'session_seconds': 394.779156}, 'shapley30': {'ndcg': 0.15000576104090216, 'recall': 0.23443688065282173, 'fit_seconds': 368.671377, 'session_seconds': 396.10183}, 'attention30': {'ndcg': 0.16110784370838618, 'recall': 0.24887896158186182, 'fit_seconds': 151.574004, 'session_seconds': 159.569626}, 'shuffle30': {'ndcg': 0.14863139539212844, 'recall': 0.2326901828505121, 'fit_seconds': 367.118984, 'session_seconds': 394.834783}, 'candidate': {'ndcg': 0.1510871201837243, 'recall': 0.2369931673098638, 'fit_seconds': 388.799151, 'session_seconds': 416.740469}, 'attention_probe': {'ndcg': 0.1557567445307666, 'recall': 0.24217589780375806, 'fit_seconds': 161.929912, 'session_seconds': 170.014475}, 'shuffle_probe': {'ndcg': 0.1499991075497684, 'recall': 0.23221480611279588, 'fit_seconds': 386.959368, 'session_seconds': 414.8637}, 'rank_shapley': {'ndcg': 0.15085632496134466, 'recall': 0.236542458046363, 'fit_seconds': 386.294751, 'session_seconds': 413.763761}, 'attention_rank': {'ndcg': 0.15473208955919665, 'recall': 0.24019023460171574, 'fit_seconds': 163.923299, 'session_seconds': 172.115635}, 'shuffle_rank': {'ndcg': 0.14990926056585066, 'recall': 0.2357633010987326, 'fit_seconds': 385.54682, 'session_seconds': 412.831516}, 'shapley_graph': {'ndcg': 0.15066308994117592, 'recall': 0.2355995803948095, 'fit_seconds': 376.218624, 'session_seconds': 403.561032}, 'attention_graph': {'ndcg': 0.15012484355915964, 'recall': 0.23335021372234557, 'fit_seconds': 154.966263, 'session_seconds': 162.519136}, 'shuffle_graph': {'ndcg': 0.14935380355031055, 'recall': 0.23290415724375213, 'fit_seconds': 371.884515, 'session_seconds': 398.441086}, 'shapley_loss': {'ndcg': 0.15432133873526724, 'recall': 0.24140945001756964, 'fit_seconds': 397.862669, 'session_seconds': 427.974143}, 'attention_loss': {'ndcg': 0.1579462255198919, 'recall': 0.2441557853037994, 'fit_seconds': 161.938914, 'session_seconds': 170.159771}, 'shuffle_loss': {'ndcg': 0.1514093989775371, 'recall': 0.23506978114910898, 'fit_seconds': 387.747226, 'session_seconds': 416.510402}, 'shapley_long_loss': {'ndcg': 0.15346986822277586, 'recall': 0.2387129799732816, 'fit_seconds': 389.075013, 'session_seconds': 417.82834}, 'attention_long_loss': {'ndcg': 0.1583737644369601, 'recall': 0.24217519564761794, 'fit_seconds': 162.057834, 'session_seconds': 170.488412}, 'shuffle_long_loss': {'ndcg': 0.15216997744523783, 'recall': 0.23758554585978028, 'fit_seconds': 386.141157, 'session_seconds': 414.841487}}, 'selected': 'shapley_loss', 'runner': 'f9a8f163b3c7d32fdfb3dc06640957cb96dc86171371e64563d37508d9b00185'}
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
CFG=EncoderConfig(epochs=120,learning_rate=.004)
POLICY=tr.RefreshConfig(every_epochs=20,credit_workers=4,weight_spread=.20,ema=.50)
require(POLICY.permutations==50 and POLICY.full_history and POLICY.episode_users is None and POLICY.loss_weighting,"Unexpected defaults")

def validate(row,arm,expected,users):
    require(row["metric_split"]=="test" and row["audit"]==expected and len(expected)==120 and row["learning_rate"]==.004,"Workload or split")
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
    s=read(folder/"summary.json")
    for k in ("dataset","source","split","protocol_lock","threads","seeds","archive_sha256","epochs","environment"):
        require(d[k]==spec[k],"Campaign mismatch "+k)
    require(d["mode"]==s["mode"]=="campaign" and d["metric_split"]==s["metric_split"]=="test" and s["complete"],"Incomplete campaign")
    require(d["refresh_every"]==20,"Primary refresh period")
    require(d["config"]==asdict(EncoderConfig(epochs=120)) and d["refresh_config"]==asdict(replace(POLICY,weight_spread=.4)) and
        d["native_lrs"]==[.004] and d["frozen"]["native_lr"]==.004 and d["frozen"]["tuning_seed"]==2024,"Primary settings")
    # Preserve all prior results for contextual reporting. Only uniform is equivalent to a loss-only arm.
    hashes={}
    for i,seed in enumerate(SEEDS):
        p=folder/str(seed)/"uniform.json"
        r=read(p)
        validate(r,"uniform",expected[seed],users)
        require(all(r.get(k)==v for k,v in s["seed_metrics"][i]["uniform"].items()),"Campaign summary mismatch")
        require((r.get("selected_trial")==0 and r.get("trials",[{}])[0].get("params")=={"learning_rate":.004}),"Uniform tuning receipt")
        hashes[str(seed)]=digest(p)
    return dict(hashes=hashes,declaration=digest(folder/"declaration.json"),summary=digest(folder/"summary.json"),frozen=d["frozen"])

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

def main(archive,assignment,out,campaign):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    devices=tf.config.list_physical_devices("GPU")
    require(devices,"Enable GPU")
    for g in devices:tf.config.experimental.set_memory_growth(g,True)
    from verify_source import verify
    verify(REF)
    train,val,test,ctx,lock=reviewer_data(archive,"ml1m","campaign",assignment)
    split=fingerprint(train,val,test,ctx)
    require(split==lock["reference_split"] and lock["tuning_split"]==SPLIT and val.nnz==0,"Candidate A split")
    users=np.flatnonzero((test.getnnz(1)>0)&(train.shape[1]-train.getnnz(1)>=20))
    require(len(users)==5987 and train.nnz==460126 and test.nnz==115146,"Reference counts")
    src=Path("dyhucog")
    env=dict(python=platform.python_version(),tensorflow=tf.__version__,numpy=np.__version__,scipy=scipy.__version__,
        gpu=[tf.config.experimental.get_device_details(g).get("device_name",g.name) for g in devices],
        tensorflow_build={str(k):str(v) for k,v in tf.sysconfig.get_build_info().items()},
        packages={k:md.version(k) for k in ("psutil","threadpoolctl","libarchive-c")},
        credit_compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
    spec=dict(dataset="ml1m",split=split,protocol_lock=lock,archive_sha256=digest(archive),source={str(p.relative_to(src)):digest(p) for p in src.rglob("*.py")},
        commit=REF,runner=digest(__file__),threads=4,epochs=120,environment=env,seeds=SEEDS,arms=ARMS,
        config={str(i):asdict(replace(CFG,seed=i)) for i in SEEDS},refresh=asdict(POLICY),metric_split="test",
        route="loss only, unweighted normalized graph, no history transform",statistical_rule=rr.STAT_RULE,
        primary="Shapley minus Uniform NDCG@20. Report mean >=0.002 separately from Holm tests against zero. Five paired contrasts per metric.",
        selection="37 exploratory validation rows on seed 2026 after earlier studies. One fixed refit per method and seed. Same previously examined test assignment.",reuse=None)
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
    write(out/"validation_history.json",HISTORY)
    write(out/"protocol_statistics.json",rr.split_statistics(train,val,test))
    if spec["reuse"]:
        # Keep the original campaign, including ablations and matched baseline metrics, distinct.
        for name,sha in [("summary",spec["reuse"]["summary"]),("declaration",spec["reuse"]["declaration"])]:
            target=out/("primary_campaign_"+name+".json")
            if target.is_file():require(digest(target)==sha,"Original campaign receipt changed")
            else:
                source=campaign/(name+".json")
                require(source.is_file() and digest(source)==sha,"Restore original campaign receipt")
                import shutil
                shutil.copyfile(source,target)
        pilot=campaign.parent/"diagnostic"
        if (pilot/"summary.json").is_file() and (pilot/"frozen_config.json").is_file():
            pd=read(pilot/"summary.json");pc=read(pilot/"frozen_config.json")
            if pd.get("complete") and pd.get("metric_split")=="validation" and pc==spec["reuse"]["frozen"] and pd.get("frozen_sha256")==digest(pilot/"frozen_config.json"):
                write(out/"primary_tuning_summary.json",pd)

    print("Confirmed Uniform reuse" if spec["reuse"] else "Training Uniform for all five seeds",flush=True)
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
            elif arm=="uniform" and spec["reuse"]:
                origin=campaign/str(seed)/"uniform.json"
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
                            if test[u].nnz and train.shape[1]-train[u].nnz>=20:
                                examples.append(dict(user_internal_id=int(u),highest_weight_interactions=train[u].indices[np.argsort(-w,kind="stable")[:5]].tolist(),
                                    top20_before=model.recommend_batch([u],train)[0].tolist(),
                                    top20_after_highest_graph_deletion=deleted["highest"].recommend_batch([u],train)[0].tolist(),
                                    scope="Graph sensitivity only, weights applied to loss during training"))
                            if len(examples)==12:break
                    ev=perf_counter()-t
                finally:cost=meter.stop()
                row.update(**cost,metric_split="test",learning_rate=.004,fit_seconds=fit,evaluation_seconds=ev,
                    audit=audit,pairs=counts,weighted_pairs=weighted,convergence=conv,graph_deletion=fidelity,
                    refresh_stats=[dict(epoch=e,**stats) for e,_,stats in h],
                    refresh_weights=[dict(epoch=e,users={str(u):w.tolist() for u,w in sample.items()}) for e,sample,_ in h],
                    refresh_items={str(u):train[u].indices.tolist() for u in ref.stability_users},
                    explanation_examples=examples,**{k:sum(s.get(k,0.) for _,_,s in h) for k in ("credit_seconds","episode_seconds","convergence_seconds","deletion_seconds")})
            validate(row,arm,expected[seed],users)
            if not p.exists():
                row.update(arm=arm,seed=seed,manifest=token)
                write(p,row)
            ec.clear(ep)
            rec[arm]=row
        write(folder/"completed.json",dict(seed=seed,hashes={k:digest(folder/(k+".json")) for k in rec}))
        records.append(rec)
        print("Finished seed",seed,flush=True)
    summarize(out,records,train)

def smoke():
    # Tiny CPU example executed separately on Kaggle before the GPU diagnostic.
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
