"""Run matched native controls and optional cooperative ranking."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import hashlib, json, resource, sys, platform, itertools, importlib.metadata, importlib.util
import numpy as np
from scipy import sparse, stats
from .data import reviewer_data, prepare_movielens, fingerprint, ML1M_SHA256, AMAZON_SHA256
from .native import training as tr
from .native.catalogue import EncoderConfig, PairSampler
from .native.evaluate import evaluate
from .native.ablations import fit_arm
from . import reviewer_report as rr
from . import epoch_checkpoint as ec

NATIVE=("shapley","uniform","degree","attention","random")
MATCHED_CONTROLS=("shuffled_shapley","banzhaf","frozen_shapley")
STRESS_BASELINES=("lightgcn","hccf","hpcf")
NATIVE_LRS=(5e-4,1e-3,2e-3,4e-3)
COMPONENTS=("no_context","no_diversity","no_global_hypergraph","uniform_transfer_gate","no_context_diversity")

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def paired(values):
    x=np.asarray(values,float);n=len(x);mean=float(x.mean())
    if n<2:return dict(mean=mean,ci95=None,p=None,n=n,df=n-1,t=None,cohens_dz=None,positive=int((x>0).sum()))
    sd=float(x.std(ddof=1))
    if sd==0:return dict(mean=mean,ci95=[mean,mean],p=1. if mean==0 else None,n=n,df=n-1,t=0. if mean==0 else None,cohens_dz=None,positive=int((x>0).sum()))
    se=sd/np.sqrt(n);half=stats.t.ppf(.975,n-1)*se
    return dict(mean=mean,ci95=[float(mean-half),float(mean+half)],p=float(2*stats.t.sf(abs(mean/se),n-1)),n=n,df=n-1,t=float(mean/se),cohens_dz=float(mean/sd),positive=int((x>0).sum()))

def comparisons(records,reference):
    names=[k for k in records[0] if k!=reference]
    rows={}
    for name in names:
        delta=[]
        for r in records:
            left=np.asarray(r[reference]["per_user"],float);right=np.asarray(r[name]["per_user"],float)
            if not np.array_equal(left[:,0],right[:,0]):raise ValueError("Unpaired users")
            delta.append(left[:,1:3]-right[:,1:3])
        a=np.stack(delta)
        rows[name]={key:dict(seed=paired(a[:,:,j].mean(1)),user=paired(a[:,:,j].mean(0))) for j,key in enumerate(("recall","ndcg"))}
        for j,key in enumerate(("recall","ndcg")):
            d=a[:,:,j].mean(0)
            sd=float(d.std(ddof=1)) if len(d)>1 else 0.
            rows[name][key]["user"]["cohens_dz"]=float(d.mean()/sd) if sd>0 else None
            rounded=np.round(d,12)
            w=stats.wilcoxon(rounded,method="approx") if np.any(rounded) else None
            rows[name][key]["user"].update(wilcoxon_p=float(w.pvalue) if w else 1.,wilcoxon_statistic=float(w.statistic) if w else 0.)
            sdeltas=a[:,:,j].mean(1)
            if len(sdeltas)<=15:
                observed=abs(sdeltas.mean())
                flips=[abs(np.mean(sdeltas*np.asarray(signs))) for signs in itertools.product((-1,1),repeat=len(sdeltas))]
                rows[name][key]["seed"]["exact_sign_flip_p"]=float(np.mean(np.asarray(flips)>=observed-1e-15))
    for metric in ("recall","ndcg"):
        for scope in ("seed","user"):
            names=sorted((k for k,v in rows.items() if v[metric][scope]["p"] is not None),key=lambda k:rows[k][metric][scope]["p"])
            prev=0.
            for i,k in enumerate(names):
                v=rows[k][metric][scope];prev=max(prev,min(1.,(len(names)-i)*v["p"]));v["holm_p"]=prev
    for metric in ("recall","ndcg"):
        keys=sorted(rows,key=lambda k:rows[k][metric]["user"]["wilcoxon_p"])
        prev=0.
        for i,k in enumerate(keys):
            v=rows[k][metric]["user"];prev=max(prev,min(1.,(len(keys)-i)*v["wilcoxon_p"]));v["wilcoxon_holm_p"]=prev
    return rows

def expected_ledger(train,cfg):
    sampler=PairSampler(train,cfg.seed)
    for _ in range(cfg.epochs):
        users=sampler.epoch_users(cfg.users_per_epoch)
        for j in range(0,len(users),cfg.batch_size):
            sampler.pairs(users[j:j+cfg.batch_size],cfg.samples_per_user)
    return sampler.ledger()


class ResourceMeter:
    """Sample current RSS during each job; GPU allocator peak reset before each job."""
    def __init__(self,tf):
        import threading,psutil
        self.tf=tf;self.proc=psutil.Process();self.peak=self.rss()
        self.stop_event=threading.Event()
        try:
            self.gpu=bool(tf.config.list_physical_devices("GPU"))
            if self.gpu:tf.config.experimental.reset_memory_stats("GPU:0")
        except (ValueError,RuntimeError):self.gpu=False
        def poll():
            while not self.stop_event.wait(.2):
                self.peak=max(self.peak,self.rss())
        self.worker=threading.Thread(target=poll,daemon=True);self.worker.start()
    def rss(self):
        import psutil
        total=0
        for proc in [self.proc,*self.proc.children(recursive=True)]:
            try:total+=proc.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        return total
    def stop(self):
        self.stop_event.set();self.worker.join()
        result=dict(sampled_process_peak_rss_mib=max(self.peak,self.rss())/2**20)
        if self.gpu:
            try:result["gpu_allocator_peak_mib"]=self.tf.config.experimental.get_memory_info("GPU:0")["peak"]/2**20
            except (ValueError,RuntimeError):pass
        return result


def save_factors(path,model,interventions):
    arrays={"users":model.users,"items":model.items}
    for k,v in interventions.items():
        arrays[k+"_users"]=v.users;arrays[k+"_items"]=v.items
    tmp=path.with_suffix(".tmp.npz");np.savez_compressed(tmp,**arrays);tmp.replace(path)


def run(args):
    import tensorflow as tf
    import scipy,platform
    from threadpoolctl import threadpool_limits
    if args.threads<1 or args.epochs<1 or len(set(args.seeds))!=len(args.seeds) or not args.seeds:
        raise ValueError("Run settings")
    stage_c=getattr(args,"stage_c",False)
    stress=args.mode=="validation120"
    if stress and (not stage_c or args.epochs!=120 or args.refresh_every!=20 or args.seeds!=[2024]):
        raise ValueError("Stage C validation120 uses frozen settings, 120 epochs, seed 2024")
    if args.mode=="campaign" and (args.epochs!=120 or args.refresh_every!=20 or args.seeds!=[42,43,44,45,46]):
        raise ValueError("Campaign is locked to 120 epochs, refresh 20, seeds 42–46.")
    if args.mode=="preflight" and (args.epochs!=2 or args.refresh_every!=1 or args.seeds!=[2024]):
        raise ValueError("Preflight uses two refreshes, validation only, seed 2024.")
    if args.mode=="diagnostic" and (args.epochs!=40 or args.refresh_every!=20 or args.seeds!=[2024]):
        raise ValueError("Diagnostic is 40 epochs, seed 2024, validation only.")
    if args.mode=="baseline_check" and (args.epochs!=10 or args.seeds!=[2024]):
        raise ValueError("Baseline check uses 10 epochs and validation seed 2024.")
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    for gpu in tf.config.list_physical_devices("GPU"):
        try:tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError:pass
    train,val,test,context,protocol_lock=reviewer_data(args.data,args.dataset,args.mode,args.assignment_dir)
    print("Verified reference:",json.dumps(protocol_lock,sort_keys=True),flush=True)
    from .native.baselines import BASELINE_MODELS,REPAIRED_BASELINES,default_grid,tune_and_fit
    baselines=list(BASELINE_MODELS)
    if args.dataset=="amazon":baselines.remove("genremf")
    checking=args.mode=="baseline_check"
    if checking:baselines=list(REPAIRED_BASELINES)
    validation_only=args.mode!="campaign"
    empty=sparse.csr_matrix(train.shape,dtype=np.float32)
    eval_seen,eval_target=(empty,val) if validation_only else (val,test)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    settings=tr.RefreshConfig(every_epochs=args.refresh_every,episode_users=None,full_history=True,credit_workers=min(args.threads,4))
    diagnostic=args.mode=="diagnostic"
    native_rules=() if checking else (("shapley","uniform") if diagnostic or stress else NATIVE)
    if stage_c and not checking:native_rules+=MATCHED_CONTROLS
    components=() if diagnostic or checking or stress else COMPONENTS
    campaign=args.mode=="campaign"
    fixed=campaign or stress
    frozen=None
    if fixed:
        # Independent pilot tunes once, without test scores; pinned source and exact split.
        pilot=out.parent/"diagnostic"
        declaration_p=json.loads((pilot/"declaration.json").read_text())
        summary_p=json.loads((pilot/"summary.json").read_text())
        approval=json.loads((out.parent/"diagnostic_approval.json").read_text()) if campaign else {}
        source={str(p.relative_to(Path(__file__).parent)):digest(p) for p in sorted(Path(__file__).parent.rglob("*.py"))}
        if not(summary_p.get("complete") and summary_p.get("mode")=="diagnostic" and summary_p.get("metric_split")=="validation" and
                declaration_p.get("dataset")==args.dataset and declaration_p.get("protocol_lock")==protocol_lock
                and declaration_p.get("split")==protocol_lock["tuning_split"]
                and declaration_p.get("source")==source and declaration_p.get("epochs")==40 and declaration_p.get("seeds")==[2024]
                and (not campaign or (approval.get("diagnostic_sha256")==digest(pilot/"summary.json") and approval.get("review","").strip()))):
            raise ValueError("Complete and review matching validation tuning before campaign")
        frozen=json.loads((pilot/"frozen_config.json").read_text())
        if summary_p.get("frozen_sha256")!=digest(pilot/"frozen_config.json"):raise ValueError("Frozen config hash mismatch")
        if set(frozen["baselines"])!=set(baselines) or frozen["native_lr"] not in NATIVE_LRS:raise ValueError("Frozen settings mismatch")
        for b in baselines:
            if frozen["baselines"][b] not in default_grid(b):raise ValueError("Frozen baseline outside declared grid")
        if stage_c:
            from experiments.stage_c_preflight import check_tuning, check_approval
            check_tuning(out.parent,args.dataset)
            if campaign:check_approval(out.parent,args.dataset,approval)
        if stress:baselines=list(STRESS_BASELINES)
    native_lrs=(frozen["native_lr"],) if fixed else ((2e-3,) if args.mode in ("preflight","baseline_check") else NATIVE_LRS)
    baseline_grids={b:([frozen["baselines"][b]] if fixed else (default_grid(b)[:1] if args.mode in ("preflight","baseline_check") else default_grid(b))) for b in baselines}
    cfg_base=EncoderConfig(epochs=args.epochs)
    if args.dataset=="amazon":cfg_base=replace(cfg_base,keep_probability=.5,regularization=.01)
    gpu_build={str(k):str(v) for k,v in tf.sysconfig.get_build_info().items()}
    import os, subprocess
    compiler=subprocess.check_output([os.environ.get("CXX","g++"),"--version"],text=True).splitlines()[0]
    package_versions={name:importlib.metadata.version(name) for name in ("psutil","threadpoolctl","libarchive-c") if importlib.util.find_spec({"libarchive-c":"libarchive"}.get(name,name)) is not None}
    declaration=dict(revision="reviewer-native-v4-candidate-a",mode=args.mode,dataset=args.dataset,
        archive_sha256=ML1M_SHA256 if args.dataset=="ml1m" else AMAZON_SHA256,split=fingerprint(train,val,test,context),protocol_lock=protocol_lock,
        seeds=args.seeds,epochs=args.epochs,refresh_every=args.refresh_every,threads=args.threads,
        native=list(native_rules),components=list(components),
        baseline=baselines,native_lrs=list(native_lrs),baseline_grids=baseline_grids,full_tuning_grids={b:default_grid(b) for b in baselines},frozen=frozen,
        config=asdict(cfg_base),refresh_config=asdict(settings),coverage="all histories with >=3 training interactions receive credits over two rotating phases; nonuniform weights and sampled weighted pairs measured separately",
        protocol_statistics=rr.split_statistics(train,val,test),historical_article=rr.HISTORICAL,
        statistical_rule=rr.STAT_RULE,weighting=dict(player="user-item training interaction",max_players=8,permutations=settings.permutations,
        ema=settings.ema,weight_bounds=[.2,1.8],random_raw_bounds=[-1.,1.],target_rms=settings.weight_spread,
        held_training_only=True,ranking_weight=1.,context_weight=settings.context,diversity_weight=settings.diversity,
        preference_weight=tr.PREFERENCE_LAMBDA,negative_sampling="one uniform unseen-training item per positive",positive_sampling="with replacement up to 40 per sampled user",
        raw_game="local cooccurrence plus affinity from current model; evaluate exact values on sampled permutation prefixes (all masks for exact diagnostics); neutral held edges",
        objective="weighted hinge + regularization; differentiable context and diversity pairwise surrogates"),
        selection="4 equal validation trials at 40 epochs on independent seed 2024; freeze uniform-selected native LR and baseline-specific settings for all five full-length seeds" if diagnostic else ("one frozen fit per method and seed, no test selection or retuning" if campaign else ("10-epoch one-config baseline-only validation check; not used for selection" if checking else "2-epoch one-config engineering preflight")),
        ranking="full catalogue K=20, exact FP32 exhaustive GPU scores when available, stable item-ID ties, no post-training policy selection",metric_split="validation" if validation_only else "test",
        protocol=protocol_lock["name"],
        context="real genre metadata" if args.dataset=="ml1m" else "training degree-bin proxy, not book metadata",
        users=train.shape[0],items=train.shape[1],split_counts=[int(m.nnz) for m in (train,val,test)],
        eligible_test_users=int(((test.getnnz(1)>0)&(train.shape[1]-(train+val).getnnz(1)>=20)).sum()),
        source={str(p.relative_to(Path(__file__).parent)):digest(p) for p in sorted(Path(__file__).parent.rglob("*.py"))},
        environment=dict(python=platform.python_version(),tensorflow=tf.__version__,numpy=np.__version__,scipy=scipy.__version__,
                         gpu=[tf.config.experimental.get_device_details(g).get("device_name",g.name) for g in tf.config.list_physical_devices("GPU")],tensorflow_build=gpu_build,packages=package_versions,credit_compiler=compiler,
                         lightgcl_svd_backend=os.environ.get("DYHUCOG_LIGHTGCL_SVD","inprocess_arpack"),
                         gate_solver=os.environ.get("DYHUCOG_GATE_SOLVER","inprocess_lbfgsb")))
    if stage_c:
        declaration["stage_c_matched_controls"]=dict(
            shuffle="Original V4 target permuted within user before EMA; matched on same snapshot, not realized dose",
            banzhaf="Exact full-coalition Banzhaf on identical game and mapping",
            frozen="Epoch-zero uniform-readout item factors; fixed phase-specific MC draws; original rotating support and EMA")
        if fixed:declaration["diagnostic_sha256"]=digest(out.parent/"diagnostic"/"summary.json")
        if stress:declaration["selection"]="Frozen validation120 check; no selection or retuning"
        if campaign:declaration["approval_sha256"]=digest(out.parent/"diagnostic_approval.json")
    if stage_c and args.mode!="baseline_check":
        from experiments.stage_c_preflight import ORDER, checked_stage
        for earlier in ORDER[:ORDER.index(args.mode)]:
            checked_stage(out.parent,args.dataset,earlier)
            prior= json.loads((out.parent/earlier/"declaration.json").read_text())
            for key in ("source","protocol_lock","environment","stage_c_matched_controls"):
                if prior[key]!=declaration[key]:raise ValueError("Earlier stage mismatch: "+earlier+"/"+key)
    decl=out/"declaration.json"
    if decl.exists():
        if not args.resume or json.loads(decl.read_text())!=declaration:raise ValueError("Resume requires identical declaration.")
    else:
        if any(out.iterdir()):raise ValueError("Use empty output directory.")
        write(decl,declaration)
    from .reuse import migrate, STAGES
    if args.reuse_from is not None and (stage_c or args.mode not in STAGES):
        raise ValueError("Validation stages only")
    write(out/"protocol.json",{k:declaration[k] for k in ("dataset","archive_sha256","split","protocol_lock","protocol","ranking","context","users","items","split_counts","protocol_statistics","historical_article")})
    write(out/"config.json",{k:declaration[k] for k in ("mode","seeds","epochs","threads","config","refresh_config","weighting","native","components","baseline","native_lrs","baseline_grids","selection","statistical_rule","source")})
    write(out/"environment.json",declaration["environment"])
    all_records=[]
    def measured(job):
        meter=ResourceMeter(tf);start=perf_counter()
        try:result=job()
        finally:
            resources=meter.stop()
        return result,dict(**resources,wall_seconds=perf_counter()-start)
    def checked(audit,expected):
        if audit!=expected:raise ValueError("Actual sampled triples or optimizer batch count differs.")
    curve_fn=None
    if stage_c and (diagnostic or stress):
        from .native.metrics import ranking_totals
        eligible=np.flatnonzero((val.getnnz(1)>0)&(train.shape[1]-train.getnnz(1)>=20))
        panel=np.sort(np.random.default_rng(2024).choice(eligible,min(2048,len(eligible)),replace=False))
        targets={int(u):val[u].indices for u in panel}
        def curve_fn(epoch,model):
            recall=ndcg=0.
            for start in range(0,len(panel),128):
                ids=panel[start:start+128]
                a,b=ranking_totals(np.asarray(model.recommend_batch(ids,train)),ids,targets)
                recall+=a;ndcg+=b
            return dict(epoch=epoch,users=len(panel),recall=float(recall/len(panel)),ndcg=float(ndcg/len(panel)),
                        split="validation_fixed_panel")
    def native_fit(folder,name,rule,cfg,refresher,expected,trial=False,deletion_trial=False):
        path=folder/(name+".json");fp=folder/(name+"_factors.npz")
        if path.exists():
            row=json.loads(path.read_text());checked(row["audit"],expected)
            if trial and digest(fp)!=row["factor_sha256"]:raise ValueError("Factor receipt mismatch.")
            return row
        audit=[];curve=[]
        ep_path=folder/(name+"_epoch.npz");prior=ec.elapsed(ep_path)
        start=perf_counter()
        (model,weights,pairs,interventions,convergence,weighted_pairs),cost=measured(
            lambda:tr.train_weighted(train,cfg,refresher,rule,with_deletions=deletion_trial,audit=audit,resume_path=ep_path,curve=curve if curve_fn else None,curve_fn=curve_fn))
        fit=prior+perf_counter()-start
        checked(audit,expected)
        target=val if trial else eval_target;seen=empty if trial else eval_seen
        row={"ndcg":None} if campaign and trial else evaluate(model,train,seen,target,context=context)
        row.update(**cost,fit_seconds=fit,evaluation_seconds=max(0.,prior+perf_counter()-start-fit),pairs=pairs,audit=audit,
            weighted_pairs=weighted_pairs,learning_curve=curve,learning_rate=cfg.learning_rate,metric_split="validation" if trial or validation_only else "test",
            credit_seconds=float(sum(st["credit_seconds"] for _,_,st in weights)),
            episode_seconds=float(sum(st["episode_seconds"] for _,_,st in weights)),
            convergence_seconds=float(sum(st["convergence_seconds"] for _,_,st in weights)),
            deletion_seconds=float(sum(st.get("deletion_seconds",0.) for _,_,st in weights)),
            refresh_stats=[dict(epoch=e,**st) for e,_,st in weights])
        if trial:
            save_factors(fp,model,interventions)
            row.update(factor_sha256=digest(fp),validation_ndcg=row["ndcg"],convergence=convergence,
                       refresh_weights=[dict(epoch=e,users={str(u):w.tolist() for u,w in values.items()}) for e,values,_ in weights],
                       refresh_items={str(u):train[u].indices.tolist() for u in refresher.stability_users})
        write(path,row);ec.clear(ep_path);return row
    with threadpool_limits(limits=args.threads):
        shared_refresher=None;shared_setup=None
        for seed in args.seeds:
            cfg=replace(cfg_base,seed=seed)
            expected=expected_ledger(train,cfg)
            if args.mode in STAGES:
                migrate(args.reuse_from,out,declaration,expected)
            folder=out/str(seed);folder.mkdir(exist_ok=True)
            write(folder/"encoder_config.json",asdict(cfg))
            write(folder/"expected_workload.json",expected)
            results={}
            if native_rules:
                setup_path=folder/"native_setup.json"
                def setup():
                    ref=tr.EdgeRefresher(train,context,settings)
                    ref.prepare(1);ref.prepare(0)
                    return ref
                if (out/"reuse_receipt.json").exists():
                    shared_setup=json.loads(setup_path.read_text())
                elif shared_refresher is None:shared_refresher,shared_setup=measured(setup)
                refresher=shared_refresher;setup_cost=shared_setup
                if not setup_path.exists():write(setup_path,setup_cost)
                setup_cost=json.loads(setup_path.read_text())
                uniform_trials=[]
                for k,lr in enumerate(native_lrs):
                    row=native_fit(folder,f"uniform_lr{k}","uniform",replace(cfg,learning_rate=lr),refresher,expected,trial=True)
                    uniform_trials.append(row)
                    print(seed,"uniform trial",k,lr,"validation",row["ndcg"],flush=True)
                best=0 if fixed else max(range(len(uniform_trials)),key=lambda k:(uniform_trials[k]["ndcg"],-k))
                trial_rows=[]
                for k,lr in enumerate(native_lrs):
                    row=native_fit(folder,f"shapley_lr{k}","shapley",replace(cfg,learning_rate=lr),refresher,expected,trial=True,deletion_trial=(k==best))
                    trial_rows.append(row)
                    print(seed,"shapley trial",k,lr,"validation",row["ndcg"],flush=True)
                cfg=replace(cfg,learning_rate=native_lrs[best])
                write(folder/"encoder_config.json",asdict(cfg))
                write(folder/"native_tuning.json",dict(shapley_trials=[dict(lr=lr,validation_ndcg=r["ndcg"]) for lr,r in zip(native_lrs,trial_rows)],uniform_trials=[dict(lr=lr,validation_ndcg=r["ndcg"]) for lr,r in zip(native_lrs,uniform_trials)],selection="frozen independent validation pilot" if fixed else "uniform validation only",selected_trial=best,selected_lr=cfg.learning_rate))
                selected=trial_rows[best]
                spath=folder/"shapley.json"
                if spath.exists():
                    full=json.loads(spath.read_text());checked(full["audit"],expected)
                else:
                    fp=folder/f"shapley_lr{best}_factors.npz"
                    if digest(fp)!=selected["factor_sha256"]:raise ValueError("factor hash")
                    tick=perf_counter()
                    with np.load(fp,allow_pickle=False) as z:
                        full={k:v for k,v in selected.items() if k not in ("ndcg","recall","diversity","coverage","per_user","cold_user","cold_item","cold_user_count","cold_item_user_count","contextual_relevance","metric_split")}
                        if campaign:
                            full.update(evaluate(tr.Factors(z["users"],z["items"]),train,eval_seen,eval_target,context=context))
                        else:
                            full.update({k:selected[k] for k in ("ndcg","recall","diversity","coverage","per_user","cold_user","cold_item","cold_user_count","cold_item_user_count","contextual_relevance") if k in selected})
                        full["graph_deletion"]={k:evaluate(tr.Factors(z[k+"_users"],z[k+"_items"]),train,eval_seen,eval_target,context=context) for k in ("highest","lowest","random")}
                        # Fixed sampled users, no test-selected examples: report high-weight
                        # interaction items and exact ranking under the graph deletion intervention.
                        weights=selected["refresh_weights"][-1]["users"]
                        seen=train.maximum(eval_seen)
                        sample=[u for u in sorted(map(int,weights)) if eval_target[u].nnz and train.shape[1]-seen[u].nnz>=20][:12]
                        full["explanation_examples"]=[]
                        standard=tr.Factors(z["users"],z["items"])
                        intervened=tr.Factors(z["highest_users"],z["highest_items"])
                        for u in sample:
                            w=np.asarray(weights[str(u)]);ids=np.asarray(selected["refresh_items"][str(u)])
                            order=np.argsort(-w,kind="stable")
                            before=standard.recommend_batch([u],seen)[0];after=intervened.recommend_batch([u],seen)[0]
                            full["explanation_examples"].append(dict(user_internal_id=u,
                                highest_weight_interactions=[dict(item_internal_id=int(ids[i]),weight=float(w[i])) for i in order[:min(5,len(order))]],
                                top20_before=before.tolist(),top20_after_highest_graph_deletion=after.tolist(),
                                removed_from_top20=sorted(map(int,set(before)-set(after))),added_to_top20=sorted(map(int,set(after)-set(before))),
                                scope="joint graph deletion; not item-specific causal attribution"))
                    
                    full["metric_split"]="validation" if validation_only else "test"
                    full["tuning_seconds"]=None if fixed else sum(r["fit_seconds"]+r["evaluation_seconds"] for r in trial_rows)
                    full["selected_fit_seconds"]=selected["fit_seconds"]-selected.get("deletion_seconds",0.)-selected.get("convergence_seconds",0.)
                    full["all_trial_fit_seconds"]=sum(r["fit_seconds"] for r in trial_rows)
                    full["setup_cost"]=setup_cost
                    full["evaluation_seconds"]=perf_counter()-tick+selected["evaluation_seconds"]
                    full["selected_trial"]=best
                    full["trials"]=[dict(params={"learning_rate":lr},val_ndcg=r["ndcg"],fit_seconds=r["fit_seconds"],seconds=r["fit_seconds"]+r["evaluation_seconds"],learning_curve=r.get("learning_curve",[])) for lr,r in zip(native_lrs,trial_rows)]
                    write(spath,full)
                results["shapley"]=full
                last=full["refresh_stats"][-1]
                if last["credited_edges"]!=last["eligible_edges"]:raise RuntimeError("Not all eligible player interactions observed.")
                if not last["distinct_active_edges"] or not sum(full["weighted_pairs"]):raise RuntimeError("Shapley has no effective training intervention")
                write(folder/"effective_weighting.json",rr.coverage(full))
                uniform_path=folder/"uniform.json"
                if uniform_path.exists():
                    uniform=json.loads(uniform_path.read_text());checked(uniform["audit"],expected)
                else:
                    urow=uniform_trials[best];uf=folder/f"uniform_lr{best}_factors.npz"
                    if digest(uf)!=urow["factor_sha256"]:raise ValueError("Uniform factor hash")
                    tick=perf_counter()
                    with np.load(uf,allow_pickle=False) as z:
                        uniform=dict(urow)
                        if campaign:
                            uniform.update(evaluate(tr.Factors(z["users"],z["items"]),train,eval_seen,eval_target,context=context))
                        else:
                            uniform.update({k:urow[k] for k in ("ndcg","recall","diversity","coverage","per_user","cold_user","cold_item","cold_user_count","cold_item_user_count","contextual_relevance") if k in urow})
                    uniform.update(metric_split=declaration["metric_split"],selected_trial=best,selected_fit_seconds=urow["fit_seconds"],
                        all_trial_fit_seconds=sum(r["fit_seconds"] for r in uniform_trials),
                        tuning_seconds=None if fixed else sum(r["fit_seconds"]+r["evaluation_seconds"] for r in uniform_trials),
                        evaluation_seconds=perf_counter()-tick+urow["evaluation_seconds"],
                        trials=[dict(params={"learning_rate":lr},val_ndcg=r["ndcg"],fit_seconds=r["fit_seconds"],seconds=r["fit_seconds"]+r["evaluation_seconds"],learning_curve=r.get("learning_curve",[])) for lr,r in zip(native_lrs,uniform_trials)])
                    if sum(uniform["weighted_pairs"])!=0:raise ValueError("Uniform weights changed")
                    write(uniform_path,uniform)
                results["uniform"]=uniform
                for rule in native_rules[2:]:
                    results[rule]=native_fit(folder,rule,rule,cfg,refresher,expected)
                    if rule in MATCHED_CONTROLS:
                        last=results[rule]["refresh_stats"][-1]
                        if last["credited_edges"]!=last["eligible_edges"] or not sum(results[rule]["weighted_pairs"]):
                            raise RuntimeError("Incomplete or ineffective matched credit control: "+rule)
                    print(seed,rule,results[rule]["ndcg"],flush=True)
                for arm in components:
                    path=folder/(arm+".json")
                    if path.exists():row=json.loads(path.read_text());checked(row["audit"],expected)
                    else:
                        audit=[]
                        ep_path=folder/(arm+"_epoch.npz");prior=ec.elapsed(ep_path)
                        (row,pairs,fit,ev),cost=measured(lambda:fit_arm(tr,train,eval_seen,eval_target,cfg,settings,context,arm,audit=audit,resume_path=ep_path,shared_refresher=refresher))
                        checked(audit,expected)
                        row.update(**cost,pairs=pairs,audit=audit,fit_seconds=prior+fit,evaluation_seconds=ev,learning_rate=cfg.learning_rate,metric_split=declaration["metric_split"]);write(path,row);ec.clear(ep_path)
                    results[arm]=row
            for name in baselines:
                path=folder/("baseline_"+name+".json")
                if path.exists():row=json.loads(path.read_text());checked(row["audit"],expected)
                else:
                    tick=perf_counter()
                    row=tune_and_fit(name,cfg,train,val,test,grid=baseline_grids[name],
                         expected_pairs=[e["pairs"] for e in expected],context=context,expected_audit=expected,validation_only=validation_only,
                         cache_dir=folder/("trials_"+name),diagnostic=diagnostic or checking or stress,measure_fit=measured,frozen_only=campaign)
                    if stress:row.update(tuning_seconds=None,tuning_trials=0)
                    row["invocation_wall_seconds"]=perf_counter()-tick;write(path,row)
                results["baseline_"+name]=row
                print(seed,name,row["ndcg"],flush=True)
            write(folder/"completed.json",dict(seed=seed,models=list(results),epochs=cfg.epochs,metric_split=declaration["metric_split"],actual_ordered_pair_audit=True))
            all_records.append(results)
        metrics=[{k:{m:v.get(m) for m in ("recall","ndcg","coverage","diversity","contextual_relevance","cold_user","cold_item")} for k,v in r.items()} for r in all_records]
        summary=dict(mode=args.mode,metric_split=declaration["metric_split"],seed_metrics=metrics,complete=True,statistical_rule=rr.STAT_RULE,historical_article=rr.HISTORICAL)
        if not validation_only:
            summary["native_comparisons"]=comparisons(all_records,"shapley")
            summary["mean_sd"]={k:{m:dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1))) if len(v)==len(all_records) else None
                for m in ("recall","ndcg","coverage","diversity","contextual_relevance","cold_user","cold_item")
                for v in [[r[k][m] for r in metrics if r[k][m] is not None]]} for k in metrics[0]}
            # Fidelity contrasts, paired on the same users and seeds.
            fidelity=[{"highest":r["shapley"]["graph_deletion"]["highest"],"random":r["shapley"]["graph_deletion"]["random"],"lowest":r["shapley"]["graph_deletion"]["lowest"]} for r in all_records]
            summary["deletion_comparisons"]=comparisons(fidelity,"random")
        if stage_c and not checking:
            summary["matched_control_deltas"]={name:{metric:[float(r["shapley"][metric]-r[name][metric]) for r in all_records]
                for metric in ("ndcg","recall","coverage","diversity")} for name in ("uniform",*MATCHED_CONTROLS)}
            if campaign:
                matched={}
                for metric in ("ndcg","recall","coverage","diversity"):
                    rows={name:paired(vals[metric]) for name,vals in summary["matched_control_deltas"].items()}
                    for row in rows.values():
                        if row["p"] is None:row["ci95"]=None
                    ordered=sorted((k for k in rows if rows[k]["p"] is not None),key=lambda k:rows[k]["p"])
                    prev=0.
                    for i,k in enumerate(ordered):
                        prev=max(prev,min(1.,(len(rows)-i)*rows[k]["p"]))
                        rows[k]["holm_p"]=prev
                    matched[metric]=rows
                summary["matched_control_seed_statistics"]=matched
        if diagnostic:
            only=all_records[0]
            freeze=dict(native_lr=only["uniform"]["learning_rate"],baselines={b:only["baseline_"+b]["selected_hyperparameters"] for b in baselines},
                        tuning_seed=2024,tuning_epochs=40,selection="validation NDCG@20; uniform chooses shared native LR")
            write(out/"frozen_config.json",freeze)
            summary["frozen_sha256"]=digest(out/"frozen_config.json")
        summary=rr.export(out,args.seeds,all_records,summary)
        write(out/"summary.json",summary)
        print("Complete:",out/"summary.json",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    d=sub.add_parser("prepare-ml1m");d.add_argument("archive",type=Path);d.add_argument("output",type=Path)
    r=sub.add_parser("run")
    r.add_argument("--data",required=True,type=Path,help="Exact raw archive file (not prepared NPZ directory)");r.add_argument("--output",required=True,type=Path)
    r.add_argument("--assignment-dir",type=Path,help="Required for ML-1M: directory containing exact IHGCL train.txt and test.txt")
    r.add_argument("--dataset",choices=["ml1m","amazon"],required=True)
    r.add_argument("--mode",choices=["preflight","diagnostic","validation120","campaign","baseline_check"],default="campaign")
    r.add_argument("--seeds",type=int,nargs="+",default=list(range(42,47)))
    r.add_argument("--epochs",type=int,default=120);r.add_argument("--threads",type=int,default=4)
    r.add_argument("--reuse-from",type=Path);r.add_argument("--refresh-every",type=int,default=20);r.add_argument("--resume",action="store_true")
    r.add_argument("--stage-c",action="store_true",help="Include prospectively fixed original-dose matched controls")
    a=p.parse_args()
    if a.command=="prepare-ml1m":prepare_movielens(a.archive,a.output)
    else:run(a)
if __name__=="__main__":main()
