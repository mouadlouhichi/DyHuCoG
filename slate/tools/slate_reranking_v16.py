"""V16 rank-aware utility pilot. All policy selection precedes outer assessment."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.adaptive_dyhucog import sha
from tools.reproduction_data_v4 import data_for
from tools.reproduction_campaign_v4 import model_from
from tools.reproduction_training_v4 import write
from tools.fusion_v4 import Bank,FusionScorer
from tools.slate_reranking_v13 import build_candidates,tune_metrics,feasible,objective,take,LockedRanker
from tools.slate_reranking_v15 import strict_probe,FUSION,boot_ci
from tools.slate_game_v10 import make_facets,relevance,static_credits,rank_static
from tools.slate_game_v11 import slate_ild
from tools.slate_game_v12 import repair,games as games12
from tools.slate_game_v13 import pair_preferences,games as games13,terms,signed_credit
from tools.slate_rank_game_v16 import RULES,STATIC,rank_credit,credits,crossfit,greedy,discounts,self_test
from tools.retrieval_v16 import ExpandedBank,search
from tools.slate_residual_v14 import per_user_ndcg

DOSES=(0.,.25,.5,1.,1.5,2.,3.)
GAMES=("dcg","learned")
def run(args):
    start=time.perf_counter();torch.set_num_threads(args.threads)
    dec=json.loads((args.run/"declaration.json").read_text());a=SimpleNamespace(**dec["config"])
    d,outer=data_for(a);device=torch.device(args.device)
    if d.fingerprint!=dec["split"] or outer.fingerprint!=dec["outer_split"]:raise ValueError("split mismatch")
    e=json.loads((args.run/"locked_candidates.json").read_text())["entries"]["graph_uniform"]
    m=model_from(a,d,device,e);bank=Bank(d);n=d.shape[0];k=20
    weights=FUSION.copy()
    if args.v9:
        v=json.loads((args.v9/"lock.json").read_text())
        if v["manifest"]["checkpoint"]!=e["sha256"] or v["manifest"]["split"]!=d.fingerprint or v["manifest"]["outer"]!=outer.fingerprint:raise ValueError("V9 mismatch")
        weights=v["fusion"]["accuracy"]["weights"]
    settings=dict(pool=args.pool,clusters=args.clusters,ild_budget=args.ild_budget,retrieval=args.retrieval)
    root=Path(__file__).resolve().parents[1]
    sources={str(p.relative_to(root)):sha(p) for p in [*root.joinpath("dyhucog").glob("*.py"),*root.joinpath("tools").glob("reproduction_*v4.py"),*root.joinpath("tools").glob("slate_*v*.py"),root/"tools/fusion_v4.py",root/"tools/retrieval_v16.py"]}
    policy=json.loads(args.policy.read_text()) if args.policy else None
    if policy is not None:
        if policy["split"]==d.fingerprint or policy["settings"]!=settings or policy["weights"]!=weights or policy["sources"]!=sources:raise ValueError("independent frozen policy mismatch")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    manifest=dict(seed=a.seed,split=d.fingerprint,outer=outer.fingerprint,checkpoint=e["sha256"],weights=weights,settings=settings,sources=sources,policy_sha=sha(args.policy) if args.policy else None)
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("manifest mismatch")
    write(mp,manifest)
    if (out/"result.json").is_file():
        lock=json.loads((out/"lock.json").read_text())
        if sha(out/"locked_slates.npz")!=lock["sha256"]:raise ValueError("lock mismatch")
        print("V16 already complete");return
    width=min(args.pool,int((d.shape[1]-np.diff(outer.train.indptr)).min()))
    if width<k:raise ValueError("insufficient candidate pool")
    cand,items=build_candidates(m,d,bank,weights,device,width)
    cand["probe"]=strict_probe(m,d,bank,weights,device,width)
    facets,pref,_=make_facets(items,d.item_meta,d.core,a.seed+1001,args.clusters)
    pairs=pair_preferences(facets,pref,d.item_meta.shape[1])
    anchors={};old_outer=None
    for i,(name,q) in enumerate(cand.items()):
        q["rel"]=relevance(q["base"]);q["base_ix"]=np.argsort(-q["rel"],1,kind="stable")[:,:k]
        q["base_ild"]=slate_ild(take(q["ids"],q["base_ix"]),d.item_meta)
        old,_,_,_,_=games13(q["ids"],q["rel"],facets,pref,a.seed+1101+i,pairs)
        if name=="outer":old_outer=old["complement25"]
        ix=np.argsort(-(q["rel"]+k*1.5*old["complement25"]["shapley"]),1,kind="stable")[:,:k]
        anchors[name]=repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)[0]
    quality=crossfit(cand,d,facets,pref,pairs,a.seed+1601,k)
    # Utility prediction quality is evaluated on the third, disjoint
    # user fold; no held-out user's probe labels fit its own predictor.
    direct_ok=all(x["direct_mse"]<x["constant_mse"] and x["item_brier"]<x["item_constant_brier"] for x in quality)
    learned_ok=direct_ok and all(x["learned_mse"]<x["direct_mse"] for x in quality)
    print(json.dumps(dict(stage="utility_quality",folds=quality,dcg=direct_ok,learned=learned_ok)),flush=True)
    for i,(name,q) in enumerate(cand.items()):
        q["matched"],q["raw"],q["dose"],q["efficiency"],q["match_error"]=credits(q,facets,pref,pairs,a.seed+1610+i,k)
    target={"probe":d.probe,"tune":d.val}
    def fix(q,ix):return repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)[0]
    def rank(name,rule,game,lam,matched=True):
        q=cand[name]
        if rule=="relevance":
            v=(1-lam)*q["rel"]+lam*relevance(q["p"]);ix=np.argsort(-v,1,kind="stable")[:,:k]
        elif rule in STATIC:
            v=q["matched" if matched else "raw"][game][rule]
            if not matched and rule=="random":
                v=v/np.maximum(v.std(1,keepdims=True),1e-12)*q["raw"][game]["shapley"].std(1,keepdims=True)
            ix=np.argsort(-(q["rel"]+k*lam*v),1,kind="stable")[:,:k]
        elif rule=="direct":ix=greedy(q,game,facets,pref,pairs,lam,k,direct=True)
        else:ix=greedy(q,game,facets,pref,pairs,lam,k)
        return fix(q,ix)
    def met(name,ix):return tune_metrics(take(cand[name]["ids"],ix),target[name],d.item_meta)
    base={name:met(name,cand[name]["base_ix"]) for name in target}
    am={name:met(name,anchors[name]) for name in target}
    valid={name:np.diff(y.indptr)>0 for name,y in target.items()}
    ar={name:per_user_ndcg(cand[name]["ids"],anchors[name],y) for name,y in target.items()}
    folds=np.array_split(np.random.default_rng(a.seed+1620).permutation(np.flatnonzero(valid["tune"])),2)
    grid={};chosen={};raw_chosen={};matched_chosen={}
    def row(rule,g,l,mt):
        pi=rank("probe",rule,g,l,mt);ti=rank("tune",rule,g,l,mt)
        pm=met("probe",pi);tm=met("tune",ti)
        p=per_user_ndcg(cand["probe"]["ids"],pi,d.probe)-ar["probe"]
        t=per_user_ndcg(cand["tune"]["ids"],ti,d.val)-ar["tune"]
        gains=[float(t[x].mean()) for x in folds]
        return dict(game=g,lam=l,matched=mt,probe_gain=float(p[valid["probe"]].mean()),tune_gains=gains,probe=pm,tune=tm,
            feasible=bool(feasible(pm,base["probe"]) and feasible(tm,base["tune"])),
            objective=objective(tm)-.25*abs(gains[0]-gains[1]))
    def best(rows):return max([x for x in rows if x["feasible"]],key=lambda x:(x["objective"],-x["lam"]))
    if policy is None:
        for rule in RULES:
            grid[rule]=[row(rule,g,l,mt) for g in GAMES for l in DOSES for mt in ((True,False) if rule in STATIC else (True,))]
            chosen[rule]=best(grid[rule]);matched_chosen[rule]=best([x for x in grid[rule] if x["matched"]])
            if rule in STATIC:raw_chosen[rule]=best([x for x in grid[rule] if not x["matched"]])
            print(json.dumps(dict(stage="calibration",rule=rule,chosen=chosen[rule])),flush=True)
        grid["relevance"]=[row("relevance","dcg",l,True) for l in (0.,.25,.5,.75,1.)]
        chosen["relevance"]=best(grid["relevance"])
        viable=[x for x in grid["shapley"] if x["matched"] and x["lam"]>0 and x["feasible"] and (learned_ok if x["game"]=="learned" else direct_ok) and x["probe_gain"]>0 and min(x["tune_gains"])>0 and x["tune"]["ndcg"]>am["tune"]["ndcg"]]
        primary=dict(best(viable),fallback=False) if viable else dict(game="anchor",lam=1.5,matched=True,fallback=True)
    else:
        primary=policy["primary"];chosen=policy["chosen"];raw_chosen=policy["raw_chosen"];matched_chosen=policy["matched_chosen"]
    print(json.dumps(dict(stage="primary",primary=primary)),flush=True)
    bw=weights;retrieval_grid=[];expanded=None
    if args.retrieval:
        expanded=ExpandedBank(bank);bw,retrieval_grid=search(m,expanded,d,weights,None if policy is None else policy["backbone"])
    q=cand["outer"];orders={"uniform":q["base_ix"],"v13_fixed":anchors["outer"]}
    for rule in RULES:
        p=chosen[rule];orders["tuned_"+rule]=rank("outer",rule,p["game"],p["lam"],p["matched"])
        pp=matched_chosen[rule];orders["matched_tuned_"+rule]=rank("outer",rule,pp["game"],pp["lam"],True)
        if rule in raw_chosen:
            pp=raw_chosen[rule];orders["raw_tuned_"+rule]=rank("outer",rule,pp["game"],pp["lam"],False)
        if not primary["fallback"]:orders[rule]=rank("outer",rule,primary["game"],primary["lam"],True)
        elif rule in old_outer:
            orders[rule]=fix(q,np.argsort(-(q["rel"]+k*1.5*old_outer[rule]),1,kind="stable")[:,:k])
        else:orders[rule]=orders["tuned_"+rule]
    if primary["fallback"]:orders["shapley"]=anchors["outer"]
    p=chosen["relevance"];orders["learned_relevance"]=rank("outer","relevance","dcg",p["lam"])
    orders["probability_only"]=rank("outer","relevance","dcg",1.)
    for g in GAMES:orders["direct_"+g]=rank("outer","direct",g,1.)
    for rule in ("shapley","banzhaf","fixed_size","singleton","loo","order2"):
        orders["v13_"+rule]=fix(q,np.argsort(-(q["rel"]+k*1.5*old_outer[rule]),1,kind="stable")[:,:k])
    orig,_=static_credits(q["ids"],q["rel"],facets,pref,a.seed+1103)
    for rule in ("shapley","banzhaf"):
        ix=rank_static(q["rel"],orig[rule],2.,k);orders["v10_"+rule]=ix;orders["v10_"+rule+"_repair"]=fix(q,ix)
    cap,_,_,_,_=games12(q["ids"],q["rel"],facets,pref,a.seed+1103)
    for rule in ("banzhaf","loo","fixed_size"):
        orders["v12_"+rule]=fix(q,np.argsort(-(q["rel"]+k*1.5*cap["capped"][rule]),1,kind="stable")[:,:k])
    # Preserve all of V15's strongest learned fixed-size competitors:
    # replay frozen robust50 raw/matched dose=3 (selected in V15).
    from tools.slate_history_v15 import history_model,credits as history_credits
    hist=history_model(d.core,items,facets,d.item_meta.shape[1],a.seed+1501,24)
    hc=history_credits(q["ids"],q["rel"],facets,pref,pairs,hist,a.seed+1504)
    for rule in ("fixed_size","banzhaf","shapley"):
        for mt in ("raw","matched"):
            v=hc[mt]["robust50"][rule]
            orders["v15_"+mt+"_"+rule]=fix(q,np.argsort(-(q["rel"]+k*3*v),1,kind="stable")[:,:k])
    top={key:take(q["ids"],ix) for key,ix in orders.items()}
    if any(np.asarray(outer.train[np.repeat(np.arange(n),k),v.ravel()]).ravel().any() or np.any(np.diff(np.sort(v,1),1)==0) for v in top.values()):raise ValueError("invalid locked slate")
    frozen=dict(split=d.fingerprint,settings=settings,weights=weights,sources=sources,primary=primary,chosen=chosen,raw_chosen=raw_chosen,matched_chosen=matched_chosen,backbone=bw)
    write(out/"policy.json",frozen);write(out/"calibration.json",dict(quality=quality,grid=grid,retrieval_grid=retrieval_grid,anchor=am,base=base))
    np.savez_compressed(out/"locked_slates.npz",**top);write(out/"lock.json",dict(manifest=manifest,sha256=sha(out/"locked_slates.npz"),policy=frozen))
    metrics={};pred={};users=None
    for key,v in top.items():
        mt,pr=evaluate(LockedRanker(m,v),outer,"val",20,cutoffs=(5,10,20))
        if users is None:users=pr["users"]
        if not np.array_equal(users,pr["users"]) or not np.array_equal(v[users],pr["top"]):raise ValueError("locked ranking mismatch")
        metrics[key]=mt;pred[key]=pr["ndcg"]
        print(json.dumps(dict(stage="outer",arm=key,ndcg=mt["ndcg"],recall=mt["recall"],coverage=mt["coverage"],ild=mt["ild"])),flush=True)
    exact,_=evaluate(FusionScorer(m,bank,weights,d.train),outer,"val",20)
    if abs(exact["ndcg"]-metrics["uniform"]["ndcg"])>1e-10:raise ValueError("protected fusion mismatch")
    # Independent retrieval results, not a contribution of Shapley.
    bm,bp=evaluate(FusionScorer(m,expanded if expanded is not None else bank,bw,d.train),outer,"val",20)
    if not np.array_equal(users,bp["users"]):raise ValueError("retrieval pairing")
    retrieval=dict(weights=bw,metrics=bm,comparison=paired(bp["ndcg"]-pred["uniform"]))
    names=[x for x in metrics if x not in ("shapley","v13_shapley","v10_shapley","v10_shapley_repair","v15_raw_shapley","v15_matched_shapley","tuned_shapley","matched_tuned_shapley","raw_tuned_shapley")]
    diffs={key:pred["shapley"]-pred[key] for key in names}
    stats=[paired(diffs[key]) for key in names]
    comp={key:dict(**v,t_p_holm=float(h)) for key,v,h in zip(names,stats,holm([v["t_p"] for v in stats]))}
    for key in ("uniform","banzhaf","fixed_size","v13_fixed","v15_raw_fixed_size","learned_relevance"):
        comp[key]["bootstrap_ci"]=boot_ci(diffs[key],a.seed+1660)
    s=metrics["shapley"];u=metrics["uniform"];controls=[x for x in names if x!="v13_fixed"]
    # Recompute exact Shapley of the selected slate's declared game.
    explanation=explain(q,orders["shapley"],primary,facets,pref,pairs,outer.val,a.seed+1661)
    checks=dict(active=bool(np.any(top["shapley"]!=top["uniform"])),efficiency=max(x["efficiency"] for x in cand.values())<1e-8 and explanation["efficiency"]<1e-8,
        matched_dose=max(x["match_error"] for x in cand.values())<1e-10,margin=s["ndcg"]-u["ndcg"]>=.002,beats_protected=s["ndcg"]>u["ndcg"],
        specificity=all(s["ndcg"]>metrics[x]["ndcg"] for x in controls),
        corrected_significance=all(comp[x]["mean"]>0 and comp[x]["t_p_holm"]<.05 for x in controls),
        recall=s["recall"]>=u["recall"]-.002,coverage=s["coverage"]>=u["coverage"]-.002,
        diversity=s["ild"] is not None and u["ild"] is not None and s["ild"]>=u["ild"]-.005,slate_deletion=explanation["high_vs_random"] and explanation["high_vs_low"])
    extra=dict(utility_predictive=bool(learned_ok if primary["game"]=="learned" else direct_ok),
        new_game_active=not primary["fallback"] and bool(np.any(top["shapley"]!=top["v13_fixed"])),
        incremental_vs_v13=comp["v13_fixed"]["mean"]>0 and comp["v13_fixed"]["t_p_holm"]<.05)
    np.savez_compressed(out/"paired_ndcg.npz",users=users,**pred)
    result=dict(scope="V16 rank-aware expected observed DCG game; reused split exploratory, not causal utility or original graph-credit",manifest=manifest,primary=primary,
        quality=quality,direct_quality=direct_ok,learned_quality=learned_ok,metrics=metrics,comparisons=comp,controls=controls,checks=checks,extra_checks=extra,
        pass_gate=all(checks.values()),enhancement_pass=all(checks.values()) and all(extra.values()),retrieval=retrieval,explanation=explanation,seconds=time.perf_counter()-start)
    write(out/"result.json",result)
    import pandas as pd
    pd.DataFrame(metrics).T.to_csv(out/"summary.csv")
    print(json.dumps(dict(checks=checks,extra_checks=extra,primary=primary,retrieval_ndcg=bm["ndcg"],seconds=result["seconds"]),indent=2),flush=True)

def explain(q,ix,primary,facets,pref,pairs,target,seed):
    # Fixed selected-slate game; learned game order is inherited from base
    # retrieval, not the final policy's changed order. This is utility
    # attribution, NOT an explanation of the complete repaired ranking.
    ix=np.sort(ix,1);ids=take(q["ids"],ix);r=take(q["rel"],ix);p=take(q["p"],ix);n,k=p.shape
    a,w=terms(ids,r,facets,pref,pairs,"complement25")
    c,e=signed_credit(a,w,k);rc,er=rank_credit(p,k)
    if primary["game"]=="anchor":th=np.broadcast_to([0.,0.,1.],(n,3));add=r;scale=k*1.5
    else:th=q["theta"] if primary["game"]=="learned" else np.broadcast_to([1.,0.,0.],(n,3));add=np.zeros_like(r);scale=1.
    score={key:add+scale*(th[:,0,None]*rc[key]+th[:,1,None]*p+th[:,2,None]*c[key]) for key in c}
    score["random"]=np.random.default_rng(seed).random(r.shape);score["low_shapley"]=-score["shapley"]
    dd=discounts(k,k)
    def val(mask):
        h=np.cumsum(mask,1)-mask
        dcg=np.sum(p*mask*dd[h.astype(int)],1)
        cov=np.einsum("bf,bf->b",1-np.prod(1-a*mask[:,:,None],1),w)
        return np.sum(add*mask,1)+scale*(th[:,0]*dcg+th[:,1]*np.sum(p*mask,1)+th[:,2]*cov)
    full=val(np.ones_like(p));valid=np.diff(target.indptr)>0;rows={}
    for key,z in score.items():
        drop=np.argsort(-z,1,kind="stable")[:,:5];keep=np.ones_like(p);keep[np.arange(n)[:,None],drop]=0
        rows[key]=dict(deletion=float((full-val(keep))[valid].mean()),insertion=float(val(1-keep)[valid].mean()))
    return dict(scope="selected-slate utility deletion/insertion, fixed inherited order; not complete policy faithfulness",metrics=rows,
        efficiency=max(float(e.max()),er),high_vs_random=rows["shapley"]["deletion"]>rows["random"]["deletion"],high_vs_low=rows["shapley"]["deletion"]>rows["low_shapley"]["deletion"])

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--out",type=Path);p.add_argument("--v9",type=Path);p.add_argument("--policy",type=Path)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--pool",type=int,default=60);p.add_argument("--clusters",type=int,default=8)
    p.add_argument("--ild-budget",type=float,default=.004);p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--no-retrieval",dest="retrieval",action="store_false")
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.run is None or a.out is None or a.pool<20 or a.clusters<2 or a.threads<1 or not 0<=a.ild_budget<=.005:p.error("invalid settings")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=a.threads):run(a)
if __name__=="__main__":main()
