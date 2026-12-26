"""Prospectively fixed supplemental V4 credit-dose confirmation; never replaces primary."""
import argparse, json, platform, subprocess
from pathlib import Path
from dataclasses import asdict, replace
from time import perf_counter
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from dyhucog.native import training as tr
from dyhucog.native.catalogue import EncoderConfig
from dyhucog.native.evaluate import evaluate
from dyhucog.data import reviewer_data, fingerprint
from dyhucog.experiment import expected_ledger, ResourceMeter, digest, write, NATIVE_LRS
from dyhucog import epoch_checkpoint as ec

class ShuffledRefresher(tr.EdgeRefresher):
    """Shuffle exact V4 targets per user, before the original EMA and recentering.

    The parent computes the current-state target with EMA disabled temporarily.
    No game, candidate, RNG permutation estimator or optimizer change. The
    distribution is matched on a common snapshot, not across learned trajectories.
    """
    def update(self,factors,weights,control,seed,epoch):
        if control!="shapley":raise ValueError("Shuffled control needs V4 Shapley")
        cfg=self.cfg
        fresh=np.ones(self.train.nnz,dtype=np.float64)
        try:
            self.cfg=replace(cfg,ema=0.)
            super().update(factors,fresh,control,seed,epoch)
        finally:
            self.cfg=cfg
        for u,indices in self.upos.items():
            perm=np.random.default_rng([seed,int(u),epoch,17041]).permutation(len(indices))
            target=fresh[indices][perm]
            blended=target if epoch==0 else cfg.ema*weights[indices]+(1-cfg.ema)*target
            delta=blended-blended.mean();peak=np.max(np.abs(delta),initial=0.)
            if peak>.8:delta*=.8/peak
            weights[self.train.indptr[u]:self.train.indptr[u+1]]=1.
            weights[indices]=1.+delta
        return weights

def selftest():
    rng=np.random.default_rng(84)
    train=sparse.csr_matrix(np.array([[1,1,1,1,0,0],[1,1,0,0,1,1],[0,1,1,0,1,1]],dtype=np.float32))
    ctx=rng.random((6,5)).astype("f");f=rng.normal(size=(6,8)).astype("f")
    for d,ema in ((.6,.25),):
        cfg=tr.RefreshConfig(every_epochs=1,weight_spread=d,ema=ema)
        original=tr.EdgeRefresher(train,ctx,cfg)
        shuffled=ShuffledRefresher(train,ctx,cfg)
        w=np.ones(train.nnz,"f");s=w.copy()
        for e in (0,1):
            prev=s.copy()
            original.update(f,w,"shapley",2025,e)
            # Derive same-state targets independently, compare the full expected EMA.
            orig_cfg=original.cfg
            try:
                original.cfg=replace(cfg,ema=0.)
                target=original.update(f,np.ones(train.nnz,dtype=np.float64),"shapley",2025,e)
            finally:original.cfg=orig_cfg
            expected=np.ones_like(s)
            for u,idx in original.upos.items():
                perm=np.random.default_rng([2025,int(u),e,17041]).permutation(len(idx))
                t=target[idx][perm]
                np.testing.assert_array_equal(np.sort(t),np.sort(target[idx]))
                blend=t if e==0 else cfg.ema*prev[idx]+(1-cfg.ema)*t
                delta=blend-blend.mean();peak=np.max(np.abs(delta),initial=0.)
                if peak>.8:delta*=.8/peak
                expected[idx]=1.+delta
            shuffled.update(f,s,"shapley",2025,e)
            np.testing.assert_allclose(s,expected,rtol=0,atol=1e-7)
            assert .2-1e-6<=s.min()<=s.max()<=1.8+1e-6
            np.testing.assert_allclose([s[train.indptr[u]:train.indptr[u+1]].mean() for u in range(train.shape[0])],1.,atol=1e-7)
    print("PASS: matched target permutation and EMA, both rotating phases")


SEEDS=[42,43,44,45,46]
DOSE=.6
EMA=.25

def read(p):
    return json.loads(Path(p).read_text())

def check_primary(base,dataset,source,lock,split,threads):
    primary=base/"campaign"
    d=read(primary/"declaration.json")
    s=read(primary/"summary.json")
    pilot=base/"diagnostic"
    frozen=read(pilot/"frozen_config.json")
    approval=read(base/"diagnostic_approval.json")
    pd=read(pilot/"declaration.json")
    ps=read(pilot/"summary.json")
    if not (s["complete"] and s["mode"]=="campaign" and s["metric_split"]=="test"
            and d["dataset"]==dataset and d["source"]==source and d["split"]==split
            and d["protocol_lock"]==lock and d["threads"]==threads and d["seeds"]==SEEDS
            and d["epochs"]==120 and d["refresh_every"]==20 and d["frozen"]==frozen
            and pd["source"]==source and pd["protocol_lock"]==lock and pd["split"]==lock["tuning_split"]
            and pd["seeds"]==[2024] and pd["epochs"]==40 and ps["complete"]
            and ps["metric_split"]=="validation" and ps["mode"]=="diagnostic"
            and ps["frozen_sha256"]==digest(pilot/"frozen_config.json")
            and approval["diagnostic_sha256"]==digest(pilot/"summary.json") and approval["review"].strip()
            and frozen["native_lr"] in NATIVE_LRS):
        raise ValueError("Need complete matching primary campaign and approved validation tuning")
    return d,frozen

def run(a):
    import tensorflow as tf
    from dyhucog import reviewer_report as rr
    from dyhucog.experiment import comparisons
    root=Path(__file__).resolve().parents[1]
    BASE=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    subprocess.run(["git","diff","--exit-code",BASE,"--","dyhucog","tests","experiments/candidate_a_confirmation.py"],cwd=root,check=True)
    source={str(p.relative_to(root/"dyhucog")):digest(p) for p in sorted((root/"dyhucog").rglob("*.py"))}
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g,True)
    train,val,test,context,lock=reviewer_data(a.data,a.dataset,"campaign",a.assignment_dir)
    split=fingerprint(train,val,test,context)
    base=a.output.parent
    d,frozen=check_primary(base,a.dataset,source,lock,split,a.threads)
    env=dict(python=platform.python_version(),tensorflow=tf.__version__,numpy=np.__version__,scipy=__import__("scipy").__version__,
             gpu=[tf.config.experimental.get_device_details(g).get("device_name",g.name) for g in tf.config.list_physical_devices("GPU")],
             tensorflow_build={str(k):str(v) for k,v in tf.sysconfig.get_build_info().items()},
             packages=d["environment"]["packages"],credit_compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
    import importlib.metadata
    env["packages"]={k:importlib.metadata.version(k) for k in env["packages"]}
    if env!=d["environment"]:raise ValueError("Primary and supplemental environments differ")
    cfg=replace(EncoderConfig(**d["config"]),learning_rate=frozen["native_lr"])
    settings=replace(tr.RefreshConfig(**d["refresh_config"]),weight_spread=DOSE,ema=EMA)
    primary=base/"campaign"
    reused={str(seed):{name:digest(primary/str(seed)/(name+".json")) for name in ("shapley","uniform")} for seed in SEEDS}
    declaration=dict(base=BASE,source=source,runner_sha256=digest(__file__),dataset=a.dataset,split=split,protocol_lock=lock,
        archive_sha256=d["archive_sha256"],mode="confirmation",metric_split="test",seeds=SEEDS,epochs=120,
        encoder=asdict(cfg),refresh=asdict(settings),environment=env,threads=a.threads,statistical_rule=rr.STAT_RULE,
        primary_declaration_sha256=digest(primary/"declaration.json"),primary_summary_sha256=digest(primary/"summary.json"),
        frozen_sha256=digest(base/"diagnostic"/"frozen_config.json"),reused_receipts=reused,
        selection="Exploratory ML-1M seed 2025 selected by user before final campaign; did not meet +0.002 screen; fixed dose/EMA, no further tuning or test selection; Amazon transfer hypothesis.",
        controls="Original V4 and uniform reused without refitting. Shuffle fresh targets per user on each arm's current snapshot, before EMA; realized RMS may differ.")
    out=a.output;out.mkdir(parents=True,exist_ok=True);p=out/"declaration.json"
    if p.exists():
        if read(p)!=declaration:raise ValueError("Resume declaration mismatch")
    else:
        if any(out.iterdir()):raise ValueError("Use empty confirmation directory")
        write(p,declaration)
    records=[];shared=None
    with threadpool_limits(limits=a.threads):
        for seed in SEEDS:
            folder=out/str(seed);folder.mkdir(exist_ok=True)
            config=replace(cfg,seed=seed)
            # The primary ledger has already been generated and checked against every primary fit.
            expected=read(primary/str(seed)/"expected_workload.json")
            rec={"original_v4":read(primary/str(seed)/"shapley.json"),"uniform":read(primary/str(seed)/"uniform.json")}
            for row in rec.values():
                if row["audit"]!=expected or row["metric_split"]!="test" or row["learning_rate"]!=cfg.learning_rate or len(expected)!=120:
                    raise ValueError("Primary receipt differs")
            for name in ("shapley","shuffled_shapley"):
                path=folder/(name+".json");epoch=folder/(name+"_epoch.npz")
                if path.exists():
                    row=read(path)
                    if row["audit"]!=expected or row["dose"]!=DOSE or row["ema"]!=EMA:raise ValueError("Cached workload or policy mismatch")
                else:
                    if shared is None:
                        tick=perf_counter();meter=ResourceMeter(tf)
                        shared=tr.EdgeRefresher(train,context,settings);shared.prepare(1);shared.prepare(0)
                        write(out/"setup.json",dict(seconds=perf_counter()-tick,**meter.stop()))
                    klass=ShuffledRefresher if name=="shuffled_shapley" else tr.EdgeRefresher
                    ref=klass.__new__(klass);ref.__dict__=shared.__dict__.copy()
                    audit=[];prior=ec.elapsed(epoch);meter=ResourceMeter(tf);tick=perf_counter()
                    try:
                        model,history,pairs,deleted,convergence,weighted=tr.train_weighted(train,config,ref,"shapley",
                            with_deletions=name=="shapley",audit=audit,resume_path=epoch)
                        fit=prior+perf_counter()-tick
                        if audit!=expected:raise ValueError("Different ordered pair workload")
                        if history[-1][2]["credited_edges"]!=history[-1][2]["eligible_edges"]:raise ValueError("Incomplete credit coverage")
                        tick=perf_counter();row=evaluate(model,train,val,test,context=context)
                        fidelity={k:evaluate(v,train,val,test,context=context) for k,v in deleted.items()}
                        refresh_weights=[dict(epoch=e,users={str(u):v.tolist() for u,v in sample.items()}) for e,sample,_ in history]
                        refresh_items={str(u):train[u].indices.tolist() for u in ref.stability_users}
                        examples=[]
                        if deleted:
                            seen=train.maximum(val);weights=refresh_weights[-1]["users"]
                            for u in [u for u in sorted(map(int,weights)) if test[u].nnz and train.shape[1]-seen[u].nnz>=20][:12]:
                                w=np.asarray(weights[str(u)]);ids=np.asarray(refresh_items[str(u)])
                                before=model.recommend_batch([u],seen)[0];after=deleted["highest"].recommend_batch([u],seen)[0]
                                examples.append(dict(user_internal_id=u,highest_weight_interactions=[dict(item_internal_id=int(ids[i]),weight=float(w[i])) for i in np.argsort(-w,kind="stable")[:5]],
                                    top20_before=before.tolist(),top20_after_highest_graph_deletion=after.tolist(),scope="joint graph deletion; not item-specific causal attribution"))
                        ev=perf_counter()-tick
                    finally:cost=meter.stop()
                    row.update(arm="shapley_06_e25" if name=="shapley" else "shuffle_06_e25",dose=DOSE,ema=EMA,metric_split="test",
                        learning_rate=cfg.learning_rate,audit=audit,pairs=pairs,weighted_pairs=weighted,fit_seconds=fit,evaluation_seconds=ev,
                        **cost,graph_deletion=fidelity,convergence=convergence,explanation_examples=examples,
                        refresh_stats=[dict(epoch=e,**stat) for e,_,stat in history],
                        refresh_weights=refresh_weights,refresh_items=refresh_items,**{k:float(sum(st.get(k,0.) for _,_,st in history)) for k in ("credit_seconds","episode_seconds","convergence_seconds","deletion_seconds")})
                    write(path,row);ec.clear(epoch)
                rec[name]=row
                print(seed,name,row["ndcg"],row["recall"],flush=True)
            records.append(rec)
            write(folder/"completed.json",dict(seed=seed,metric_split="test",epochs=120))
    metrics=[{k:{m:v.get(m) for m in rr.METRICS} for k,v in r.items()} for r in records]
    paired=comparisons(records,"shapley")
    fidelity=[{k:r["shapley"]["graph_deletion"][k] for k in ("highest","random","lowest")} for r in records]
    summary=dict(mode="confirmation",metric_split="test",complete=True,seed_metrics=metrics,statistical_rule=rr.STAT_RULE,
        reference="shapley = supplemental 0.6 / EMA 0.25; original_v4 = primary original; uniform and original_v4 reused",
        native_comparisons=paired,deletion_comparisons=comparisons(fidelity,"random"),
        mean_sd={k:{m:dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1))) if len(v)==len(SEEDS) else None
                    for m in rr.METRICS for v in [[r[k][m] for r in metrics if r[k][m] is not None]]} for k in metrics[0]},
        ndcg_target_met=paired["uniform"]["ndcg"]["seed"]["mean"]>=.002,
        shuffle_positive=paired["shuffled_shapley"]["ndcg"]["seed"]["mean"]>0,
        note="Report all outcomes. No replacement of primary V4 or test-driven policy selection. Seed uncertainty conditional on the previously inspected partition.")
    summary=rr.export(out,SEEDS,records,summary)
    write(out/"summary.json",summary)
    print("Complete supplemental confirmation:",out/"summary.json",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--dataset",choices=("ml1m","amazon"));p.add_argument("--data",type=Path)
    p.add_argument("--assignment-dir",type=Path);p.add_argument("--output",type=Path);p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.selftest:selftest()
    else:run(a)
