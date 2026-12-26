"""Reproduction-first DyHuCoG campaign. Train-only tuning and graph credit,
lock all arms, then measure outer validation. Test is explicit and gated.
Historical paper target is reference-only unless exact producing split/code
provenance is recovered. Local baseline variants are not upstream parity.
"""
import argparse, hashlib, json, math, subprocess, sys, time, platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.reproduction_data_v4 import data_for
from tools.reproduction_training_v4 import BASE,train_to,make_model,restore,write,known_view,SessionBudgetReached
from tools.adaptive_dyhucog import explain,sha,ABLATIONS
from tools.fusion_v4 import Bank,FusionScorer
from tools.reproduction_credit_v4 import self_test as credit_test
from tools.shapley_personalized_v3 import test as action_test

PAPER_TARGETS={"ml1m":{"ndcg":.2775,"recall":.2362,"coverage":.397},
               "amazon":{"ndcg":.0306,"recall":.0417,"coverage":.336}}
GRAPH_CONTROLS=("uniform","shapley","singleton","loo","gradient","banzhaf","random","shuffle","inverse","attention","popularity","shapley_no_uncertainty","shapley_exact")
BASELINES=("mf","ncf","lightgcn","genremf","hccf","hpcf","recdcl","sgl","simgcl","lightgcl")
REVIEW_SEEDS=(7521,7522,7523,7524,7525)
RECIPE=(dict(BASE,mode="frozen",lr=.002,distill=.01,residual_cap=.35,local_scale=.08,
             hard_negatives=4,diversity=.06,cold_prior=True,tail=.05),
        dict(BASE,mode="embeddings",lr=.002,backbone_lr=.0015,intent_ratio=.5,distill=.01,
             residual_cap=.35,local_scale=.12,hard_negatives=4,diversity=.06,tail=.05,cold_prior=True),
        dict(BASE,mode="progressive",lr=.001,backbone_lr=.0007,intent_ratio=.5,distill=.01,
             residual_cap=.35,local_scale=.12,hard_negatives=4,diversity=.06,tail=.025,cold_prior=True))

def sources():
    root=Path(__file__).resolve().parents[1]
    names=[*sorted((root/"dyhucog").glob("*.py")),
           *sorted((root/"tools").glob("*v4.py")),
           root/"tools/shapley_action_pilot.py",root/"tools/shapley_personalized_v3.py",
           root/"tools/shapley_interaction_selection.py",root/"tools/adaptive_dyhucog.py",
           root/"tools/adaptive_training.py"]
    return {str(p.relative_to(root)):sha(p) for p in names}

def bind(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError("Manifest mismatch: "+str(path))
    else:write(path,value)

def config(args,seed):
    full=args.profile=="reviewer"
    r=args.reference_epochs or (60 if full else 36)
    n=args.adapt_epochs or (20 if full else 10)
    c=args.cycles or (20 if full else 8)
    return dict(dataset=args.dataset,data=str(Path(args.data).resolve()),split_seed=args.split_seed,
                seed=seed,dim=64,threads=args.threads,device=args.device,
                reference_epochs=r,control_epochs=n,batch=args.batch,cl_samples=args.cl_samples,
                rungs=[n],cycles=c,steps=args.steps,users=args.users,refresh=args.refresh,
                unfreeze_cycle=args.unfreeze_cycle,profile=args.profile,
                graph_refresh_batches=10 if args.paper_refresh else 0,
                graph_refresh_users=64,baseline_epochs=r+n,
                baselines=list(BASELINES) if full else ["genremf","lightgcn"],
                graph_controls=list(GRAPH_CONTROLS) if full else ["uniform","shapley","singleton","gradient"],
                ablations=list(ABLATIONS) if full else [],
                recipe_count=3 if full else 2)

def load_checkpoint(folder):
    p=folder/"selected.pt"
    if not p.is_file():raise ValueError("missing "+str(p))
    return torch.load(p,map_location="cpu",weights_only=False)

def entry(folder,cfg,kind,credit,best,ablation="none"):
    return dict(path=str(folder.resolve()),cfg=cfg,kind=kind,policy=None,placement="rank",
                best=best,credit=credit,ablation=ablation,sha256=sha(folder/"selected.pt"))

def prepare(a,d,device,root):
    entries={};a.reference_hash=None
    ref_cfg=dict(BASE,lr=.005,reg=.00005)
    ref_dir=root/"reference"
    best=train_to(a,d,device,ref_dir,ref_cfg,"reference",None,"rank",None,{},a.reference_epochs,a.reference_epochs)
    entries["reference"]=entry(ref_dir,ref_cfg,"reference","uniform",best)
    ref=load_checkpoint(ref_dir)["parameters"];a.reference_hash=entries["reference"]["sha256"]
    anchor=best["metrics"]
    # Choose the common architecture recipe exclusively with uniform graph
    # credit. Every graph-credit arm receives the same recipe, initialization,
    # batch count and checkpoint selection rule.
    recipes=[]
    for i,cfg0 in enumerate(RECIPE[:a.recipe_count]):
        cfg=dict(cfg0,refresh_batches=a.graph_refresh_batches,refresh_users=a.graph_refresh_users)
        folder=root/"recipes"/f"recipe_{i}"
        b=train_to(a,d,device,folder,cfg,"adaptive",None,"rank",ref,{},a.control_epochs,a.control_epochs,anchor,"uniform")
        recipes.append(entry(folder,cfg,"adaptive","uniform",b))
    win=max(range(len(recipes)),key=lambda i:(tuple(recipes[i]["best"]["key"]),-i))
    cfg=recipes[win]["cfg"]
    bind(root/"recipe_selection.json",dict(candidates=recipes,chosen=win,scope="uniform inner tuning only"))
    entries["graph_uniform"]=recipes[win]
    for credit in a.graph_controls:
        if credit=="uniform":continue
        folder=root/"adaptive_confidence"/"full" if credit=="shapley" else root/"graph_controls"/credit
        best=train_to(a,d,device,folder,cfg,"adaptive",None,"rank",ref,{},a.control_epochs,a.control_epochs,anchor,credit)
        entries["adaptive_confidence" if credit=="shapley" else "graph_"+credit]=entry(folder,cfg,"adaptive",credit,best)
    cont_cfg=dict(BASE,lr=.0015,reg=.00005)
    folder=root/"continuation"
    b=train_to(a,d,device,folder,cont_cfg,"continuation",None,"rank",ref,{},a.control_epochs,a.control_epochs)
    entries["equal_epoch_continuation"]=entry(folder,cont_cfg,"continuation","uniform",b)
    for abl in a.ablations:
        folder=root/"ablations"/abl
        b=train_to(a,d,device,folder,cfg,"adaptive",None,"rank",ref,{},a.control_epochs,a.control_epochs,anchor,"shapley",abl)
        entries[abl]=entry(folder,cfg,"adaptive","shapley",b,abl)
    # Independently fitted local baseline variants; equal positive pairs per
    # epoch and total epoch budget, but no claim of official tuning parity.
    a.reference_hash=None
    for name in a.baselines:
        folder=root/"baselines"/name
        bcfg=dict(BASE,lr=.001 if name in ("ncf","recdcl") else .003,reg=.0001)
        b=train_to(a,d,device,folder,bcfg,"baseline:"+name,None,"rank",None,{},a.baseline_epochs,a.baseline_epochs)
        entries["local_"+name]=entry(folder,bcfg,"baseline:"+name,"uniform",b)
    bind(root/"locked_candidates.json",dict(entries=entries,scope="all selected on inner tuning; no outer validation/test"))
    return entries

def model_from(a,d,device,e):
    folder=Path(e["path"]);p=folder/"selected.pt"
    if sha(p)!=e["sha256"]:raise ValueError("checkpoint digest mismatch: "+str(p))
    model=make_model(known_view(d),device,a.dim,e["cfg"],a.seed,e["kind"],None,e["ablation"])
    ck=load_checkpoint(folder);restore(model,ck["parameters"],ck["weights"])
    if hasattr(model,"clear_cache"):model.clear_cache()
    model.eval()
    return model

def action_model(a,d,device,e,lock):
    p=Path(lock["path"])
    if sha(p)!=lock["sha256"]:raise ValueError("action checkpoint digest")
    m=make_model(known_view(d),device,a.dim,e["cfg"],a.seed,"adaptive",None)
    ck=torch.load(p,map_location="cpu",weights_only=False);restore(m,ck["parameters"],ck["weights"])
    m.clear_cache();m.eval()
    return m

def counts(root,entries):
    out={}
    for name,e in entries.items():
        p=Path(e["path"])/"history.json";hist=json.loads(p.read_text())
        out[name]=dict(epochs=len(hist),pairs=sum(r.get("pairs",0) for r in hist),
                       batches=sum(r.get("batches",0) for r in hist),
                       seconds=sum(r["seconds"] for r in hist),
                       selected_epoch=e["best"]["epoch"],
                       refresh_seconds=sum((r.get("credit") or {}).get("seconds",0)+sum(q.get("seconds",0) for q in r.get("batch_refresh",[])) for r in hist))
    write(root/"workload.json",out);return out

def stability(folder):
    from scipy.stats import spearmanr
    paths=sorted(Path(folder).glob("credit_*.npz"));rows=[];seen=set();previous=None
    for p in paths:
        with np.load(p,allow_pickle=False) as z:
            phi=z["phi"];se=z["se"];ids=z["edge"] if "edge" in z else np.flatnonzero(np.isfinite(phi))
            if "edge" not in z:phi=phi[ids];se=se[ids];weights=z["weights"][ids]
            else:weights=z["weights"]
        now={int(i):float(w) for i,w in zip(ids,weights)};seen.update(now)
        row=dict(file=p.name,players=len(ids),mean_abs_credit=float(np.mean(np.abs(phi))) if len(ids) else None,
                 mean_se=float(np.mean(se)) if len(ids) else None)
        if previous is not None:
            common=sorted(set(previous)&set(now));row["common"]=len(common)
            if len(common)>2:
                x=np.array([previous[i] for i in common]);y=np.array([now[i] for i in common])
                row["spearman"]=float(spearmanr(x,y).statistic) if x.std()>0 and y.std()>0 else None
        rows.append(row);previous=now
    return dict(refreshes=len(paths),unique_edges=len(seen),rows=rows)

def comparisons(primary,metrics,rows):
    names=[k for k in metrics if k!=primary]
    raw=[paired(np.asarray(rows[primary])-np.asarray(rows[k])) for k in names]
    adjusted=holm([x["t_p"] for x in raw])
    return {k:dict(**r,t_p_holm=float(p)) for k,r,p in zip(names,raw,adjusted)}

def evaluate_campaign(a,d,assessment,device,root,entries,action,split):
    result_path=root/(split+"_campaign.json")
    if result_path.exists():
        result=json.loads(result_path.read_text())
        if result["source"]!=sources() or result["split"]!=assessment.fingerprint:
            raise ValueError("cached assessment lineage mismatch")
        return result
    # Same fixed bank and coefficients for every model, including baselines.
    fusion=action.get("fusion")
    bank=Bank(d) if fusion is not None else None
    weights=fusion["chosen"]["weights"] if fusion is not None else None
    metrics={};fused={};raw_rows={};fused_rows={};users=None
    od=root/(split+"_predictions");od.mkdir(exist_ok=True)
    all_entries={**{k:("graph",e) for k,e in entries.items()},
                 **{"action_"+k:("action",e) for k,e in action["lock"].items() if k!="initial"}}
    for name,(kind,e) in all_entries.items():
        m=model_from(a,d,device,e) if kind=="graph" else action_model(a,d,device,entries["adaptive_confidence"],e)
        met,r=evaluate(m,assessment,split,20,cutoffs=(5,10,20))
        if users is None:users=r["users"]
        if not np.array_equal(users,r["users"]):raise ValueError("unpaired users")
        metrics[name]=met;raw_rows[name]=r["ndcg"].tolist()
        np.savez_compressed(od/(name+".npz"),**r)
        if bank is not None:
            met,r=evaluate(FusionScorer(m,bank,weights,d.train),assessment,split,20,cutoffs=(5,10,20))
            fused[name]=met;fused_rows[name]=r["ndcg"].tolist()
            np.savez_compressed(od/(name+"_fusion.npz"),**r)
        del m
        print(json.dumps(dict(stage=split,arm=name,raw=metrics[name]["ndcg"],fused=fused.get(name,{}).get("ndcg"))),flush=True)
    primary="action_shapley";uniform="action_uniform"
    pm=metrics[primary];um=metrics[uniform];initial=metrics["adaptive_confidence"]
    pair=metrics["action_shapley_pair"]
    raw_comp=comparisons(primary,metrics,raw_rows)
    control_names=["action_"+k for k in ("uniform","singleton","loo","directional","banzhaf","random","shuffle","inverse")]
    checks=dict(action_margin=pm["ndcg"]-um["ndcg"]>=.002,
                credit_specificity=all(pm["ndcg"]>metrics[k]["ndcg"] for k in control_names),
                corrected_user_significance=all(raw_comp[k]["t_p_holm"]<.05 and pm["ndcg"]>metrics[k]["ndcg"] for k in control_names),
                graph_credit=initial["ndcg"]>metrics["graph_uniform"]["ndcg"],
                beats_reference=pm["ndcg"]>metrics["reference"]["ndcg"],
                beats_continuation=pm["ndcg"]>metrics["equal_epoch_continuation"]["ndcg"],
                coverage=pm["coverage"]>=max(um["coverage"],initial["coverage"])-.002,
                recall=pm["recall"]>=max(um["recall"],initial["recall"])-.002,
                diversity=pm["ild"] is not None and um["ild"] is not None and pm["ild"]>=um["ild"]-.005 if pm["ild"] is not None else False,
                pair_information=pair["ndcg"]>metrics["action_pair_additive"]["ndcg"] and pair["ndcg"]>metrics["action_pair_shuffle"]["ndcg"])
    target=PAPER_TARGETS.get({"ml1m-historical":"ml1m","hpcf-amazon":"amazon"}.get(a.dataset,a.dataset))
    # No automatic paper parity claim on reconstructed or alternative split.
    distance=None if target is None else {k:pm[k]-v for k,v in target.items()}
    if split=="val":
        m=action_model(a,d,device,entries["adaptive_confidence"],action["lock"]["shapley"])
        exdir=root/"explanation";exdir.mkdir(exist_ok=True)
        explanation=explain(m,assessment,a.seed+77,256,exdir)
        checks["conditional_explanation_math"]=explanation["pass_fidelity"]
        # This is an exact conditional local game, not a retraining or whole
        # graph counterfactual; static fusion is separately explained below.
        if bank is not None:
            from tools.reproduction_explain_v4 import audit_fused
            explanation["fused_conditional"]=audit_fused(m,bank,weights,assessment,d.train,a.seed+77,256,exdir)
            checks["fused_explanation_math"]=explanation["fused_conditional"]["pass_fidelity"]
        from tools.reproduction_deletion_v4 import audit as deletion_audit
        ck=torch.load(action["lock"]["shapley"]["path"],map_location="cpu",weights_only=False)
        deletion=deletion_audit(a,d,assessment,device,entries["adaptive_confidence"]["cfg"],ck,exdir,128)
        explanation["actual_graph_deletion"]=deletion
        checks["actual_graph_deletion"]=deletion["pass_diagnostic"]
        workload=counts(root,entries)
        stab=stability(entries["adaptive_confidence"]["path"])
    else:explanation=None;workload=None;stab=None
    result=dict(scope="locked outer "+split+"; "+d.protocol+"; paper parity not established",
                source=sources(),split=assessment.fingerprint,seed=a.seed,
                primary=primary,metrics=metrics,fused_metrics=fused,paired=raw_comp,
                fused_paired=comparisons(primary,fused,fused_rows) if fused else {},
                checks=checks,pass_gate=all(checks.values()),paper_targets=target,
                target_distance_not_parity=distance,explanation=explanation,
                workload=workload,refresh_stability=stab,locked_actions=action["lock"])
    write(result_path,result)
    pd.DataFrame(metrics).T.to_csv(root/(split+"_raw.csv"))
    if fused:pd.DataFrame(fused).T.to_csv(root/(split+"_fused.csv"))
    print(json.dumps(dict(checks=checks,pass_gate=result["pass_gate"],scope=result["scope"]),indent=2),flush=True)
    return result

def run_seed(args,seed):
    cfg=config(args,seed);a=SimpleNamespace(**cfg,deadline=None,reference_hash=None)
    if args.session_hours>0:a.deadline=time.monotonic()+args.session_hours*3600
    torch.set_num_threads(a.threads);device=torch.device(a.device)
    d,assessment=data_for(a)
    root=Path(args.out).resolve()/f"seed_{seed}";root.mkdir(parents=True,exist_ok=True)
    decl=dict(config=cfg,scope="V4 fixed inner tuning/probe and locked outer validation; original producing run unavailable",
              split=d.fingerprint,outer_split=assessment.fingerprint,protocol=d.protocol,
              counts=dict(shape=list(d.shape),core=d.core.nnz,probe=d.probe.nnz,tune=d.val.nnz,
                          outer_val=assessment.val.nnz,test=assessment.test.nnz),
              source=sources(),environment=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform()))
    bind(root/"declaration.json",decl)
    print(json.dumps(dict(seed=seed,protocol=d.protocol,counts=decl["counts"],profile=args.profile)),flush=True)
    lock=root/"locked_candidates.json"
    if args.stage=="test":
        if not lock.exists() or not (root/"val_campaign.json").exists():raise ValueError("complete validation campaign required")
        entries=json.loads(lock.read_text())["entries"]
    else:
        entries=prepare(a,d,device,root) if not lock.exists() else json.loads(lock.read_text())["entries"]
    for e in entries.values():
        if sha(Path(e["path"])/"selected.pt")!=e["sha256"]:raise ValueError("locked candidate changed")
    action_path=root/"action"/"result.json"
    if args.stage=="prepare":return None
    if args.stage!="test":
        cmd=[sys.executable,"-u","-m","tools.shapley_coverage_v4","--run",str(root),"--data",cfg["data"],
             "--out",str(action_path),"--device",a.device,"--rounds",str(a.cycles),"--steps",str(a.steps),
             "--users",str(a.users),"--batch",str(min(a.batch,2048)),"--refresh",a.refresh,
             "--unfreeze-cycle",str(a.unfreeze_cycle)]
        subprocess.run(cmd,check=True)
    action=json.loads(action_path.read_text())
    if "metrics" not in action:raise ValueError("incomplete action training")
    return evaluate_campaign(a,d,assessment,device,root,entries,action,"test" if args.stage=="test" else "val")

def aggregate(args,results):
    if not results:return
    from scipy.stats import spearmanr
    names=list(results[0]["metrics"])
    if any(set(x["metrics"])!=set(names) for x in results):raise ValueError("different seed arms")
    out={}
    for name in names:
        out[name]={}
        for metric in ("ndcg","recall","coverage","ild","gini"):
            v=[x["metrics"][name][metric] for x in results]
            out[name][metric]=dict(mean=float(np.mean(v)),std=float(np.std(v,ddof=1)) if len(v)>1 else None) if all(x is not None for x in v) else None
    primary="action_shapley";keys=[k for k in names if k!=primary]
    gaps={}
    for k in keys:
        v=np.array([x["metrics"][primary]["ndcg"]-x["metrics"][k]["ndcg"] for x in results])
        # Exact two-sided sign-flip across independently initialized model seeds.
        if len(v)>1:
            signs=((np.arange(1<<len(v))[:,None]>>np.arange(len(v)))&1)*2-1
            p=float(np.mean(np.abs((signs*v).mean(1))>=abs(v.mean())-1e-15))
        else:p=None
        gaps[k]=dict(mean=float(v.mean()),positive=int((v>0).sum()),exact_signflip_p=p,per_seed=v.tolist())
    if len(results)>1:
        for k,p in zip(keys,holm([gaps[k]["exact_signflip_p"] for k in keys])):gaps[k]["holm"]=float(p)
    stability_rows=[]
    for i,x in enumerate(results):
        for y in results[i+1:]:
            if x["split"]!=y["split"]:raise ValueError("seed split mismatch")
            w=[]
            for z in (x,y):
                p=Path(args.out)/f"seed_{z['seed']}"/"locked_candidates.json"
                e=json.loads(p.read_text())["entries"]["adaptive_confidence"]
                w.append(np.asarray(load_checkpoint(Path(e["path"]))["weights"]).ravel())
            if w[0].shape!=w[1].shape:raise ValueError("edge alignment mismatch")
            active=(np.abs(w[0]-1)>1e-8)|(np.abs(w[1]-1)>1e-8)
            u,v=w[0][active],w[1][active]
            rho=float(spearmanr(u,v).statistic) if len(u)>2 and u.std()>0 and v.std()>0 else None
            stability_rows.append(dict(seeds=[x["seed"],y["seed"]],active_union=int(active.sum()),spearman=rho))
    result=dict(cross_seed_graph_weight_stability=stability_rows,scope="paired model seeds; same split; no pooling recurring users as independent observations",
                seeds=[x["seed"] for x in results],summary=out,gaps=gaps,
                all_seed_gates=all(x["pass_gate"] for x in results),
                confirmation=bool(args.profile=="reviewer" and len(results)>=5 and all(x["pass_gate"] for x in results)),
                test=args.stage=="test")
    write(Path(args.out)/("test_summary.json" if args.stage=="test" else "validation_summary.json"),result)
    print(json.dumps(dict(seeds=result["seeds"],all_seed_gates=result["all_seed_gates"],confirmation=result["confirmation"]),indent=2))

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--dataset",choices=["ml1m","ml10m","amazon","ihgcl","external","synthetic","ml1m-historical","hpcf-ml10m","hpcf-amazon"],default="ml1m")
    p.add_argument("--data",default="data/ml1m");p.add_argument("--out",default="runs/reproduction-v4")
    p.add_argument("--profile",choices=["pilot","reviewer"],default="pilot")
    p.add_argument("--stage",choices=["prepare","validate","test"],default="validate")
    p.add_argument("--seeds",nargs="+",type=int,default=[7521])
    p.add_argument("--split-seed",type=int,default=20261521);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--reference-epochs",type=int);p.add_argument("--adapt-epochs",type=int)
    p.add_argument("--cycles",type=int);p.add_argument("--steps",type=int,default=4)
    p.add_argument("--users",type=int,default=384);p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--cl-samples",type=int,default=1024)
    p.add_argument("--refresh",choices=["shared","per-policy"],default="shared")
    p.add_argument("--unfreeze-cycle",type=int,default=0)
    p.add_argument("--paper-refresh",action="store_true")
    p.add_argument("--session-hours",type=float,default=0.)
    p.add_argument("--allow-descriptive-test",action="store_true",
                   help="Explicitly report failed validation gates; never relabel as confirmation")
    args=p.parse_args()
    if args.self_test:credit_test();action_test();return
    if len(set(args.seeds))!=len(args.seeds):p.error("duplicate seeds")
    if len(args.seeds)>8:p.error("at most 8 seeds for exact sign-flip")
    if args.stage=="test":
        if args.profile!="reviewer" or len(args.seeds)<5:p.error("test requires reviewer profile and at least 5 complete seeds")
        for seed in args.seeds:
            q=Path(args.out)/f"seed_{seed}"/"val_campaign.json"
            if not q.exists():p.error("missing validation record for "+str(seed))
            if not json.loads(q.read_text())["pass_gate"] and not args.allow_descriptive_test:p.error("validation gate failed; test stays closed")
    results=[]
    try:
        for seed in args.seeds:
            r=run_seed(args,seed)
            if r is not None:results.append(r)
    except SessionBudgetReached as exc:
        print(str(exc),flush=True)
    if results:aggregate(args,results)
if __name__=="__main__":main()
