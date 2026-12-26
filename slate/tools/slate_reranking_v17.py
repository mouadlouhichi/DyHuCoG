"""V17: fixed V16 expanded retrieval + V13 cooperative game.
All policy selection on inner data. Historical/reused split exploratory.
Candidate width changes the game; controls share primary width and receive
independent tuning with identical search budgets. No outer label selection.
"""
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
from tools.retrieval_v16 import ExpandedBank
from tools.slate_reranking_v13 import build_candidates,tune_metrics,feasible,objective,take,LockedRanker,explain_selected
from tools.slate_reranking_v15 import strict_probe,FUSION,boot_ci
from tools.slate_game_v10 import make_facets,relevance,static_credits,rank_static
from tools.slate_game_v11 import slate_ild,match
from tools.slate_game_v12 import repair,games as games12
from tools.slate_game_v13 import pair_preferences,games as games13,terms,signed_credit,dynamic,self_test
from tools.slate_history_v15 import history_model,credits as history_credits,product_beta
from tools.slate_residual_v14 import per_user_ndcg

GAMES=("full","complement25")
STATIC=("shapley","banzhaf","fixed_size","singleton","loo","order2","beta_small","beta_large","random","shuffle","inverse")
RULES=(*STATIC,"greedy","mmr")
DOSES=(0.,.5,1.,1.5,2.,3.)
def candidate_ceiling(ids,target,k=20):
    n,m=ids.shape;valid=np.diff(target.indptr)>0
    hits=np.asarray(target[np.repeat(np.arange(n),m),ids.ravel()]).reshape(n,m)>0
    counts=np.diff(target.indptr)[valid];found=hits.sum(1)[valid]
    disc=np.r_[0.,np.cumsum(1/np.log2(np.arange(2,k+2)))]
    return dict(candidate_recall=float((found/counts).mean()),oracle_recall20=float((np.minimum(found,k)/counts).mean()),
        oracle_ndcg20=float((disc[np.minimum(found,k)]/disc[np.minimum(counts,k)]).mean()),users=int(valid.sum()))

def credit_bank(q,facets,pref,pairs,seed):
    n,m=q["ids"].shape
    rng=np.random.default_rng(seed+41);perm=np.argsort(rng.random((n,m)),1);noise=rng.normal(size=(n,m))
    raw={g:{r:[] for r in STATIC} for g in GAMES};err=[]
    for lo in range(0,n,96):
        sl=slice(lo,lo+96)
        for g in GAMES:
            a,w=terms(q["ids"][sl],q["rel"][sl],facets,pref[sl],tuple(v[sl] for v in pairs),g)
            c,e=signed_credit(a,w);err.append(float(e.max()))
            c["beta_small"]=product_beta(a,w,1,4);c["beta_large"]=product_beta(a,w,4,1)
            c["random"]=noise[sl]*c["shapley"].std(1,keepdims=True)/np.maximum(noise[sl].std(1,keepdims=True),1e-12)
            c["shuffle"]=np.take_along_axis(c["shapley"],perm[sl],1);c["inverse"]=-c["shapley"]
            for r in STATIC:raw[g][r].append(c[r])
    raw={g:{r:np.concatenate(v) for r,v in x.items()} for g,x in raw.items()}
    matched={};dose={};errors=[]
    for g,x in raw.items():
        matched[g],dose[g],e=match(x,raw["full"]["shapley"]);errors.append(e)
    q.update(raw=raw,matched=matched,dose=dose,efficiency=max(err),match_error=max(errors))
    return q

def run(args):
    start=time.perf_counter();torch.set_num_threads(args.threads)
    decl=json.loads((args.run/"declaration.json").read_text());a=SimpleNamespace(**decl["config"])
    d,outer=data_for(a);device=torch.device(args.device)
    if d.fingerprint!=decl["split"] or outer.fingerprint!=decl["outer_split"]:raise ValueError("split mismatch")
    e=json.loads((args.run/"locked_candidates.json").read_text())["entries"]["graph_uniform"]
    m=model_from(a,d,device,e);bank=Bank(d);expanded=ExpandedBank(bank);n=d.shape[0];k=20
    weights=FUSION.copy()
    if args.v9:
        lock=json.loads((args.v9/"lock.json").read_text())
        if lock["manifest"]["checkpoint"]!=e["sha256"] or lock["manifest"]["split"]!=d.fingerprint or lock["manifest"]["outer"]!=outer.fingerprint:raise ValueError("V9 mismatch")
        weights=lock["fusion"]["accuracy"]["weights"]
    bw=dict(weights,rp6=.15)
    settings=dict(pools=args.pools,clusters=args.clusters,ild_budget=args.ild_budget)
    root=Path(__file__).resolve().parents[1]
    sources={str(p.relative_to(root)):sha(p) for p in [*root.joinpath("dyhucog").glob("*.py"),*root.joinpath("tools").glob("reproduction_*v4.py"),*root.joinpath("tools").glob("slate_*v*.py"),root/"tools/fusion_v4.py",root/"tools/retrieval_v16.py"]}
    policy=json.loads(args.policy.read_text()) if args.policy else None
    if policy and (policy["split"]==d.fingerprint or policy["settings"]!=settings or policy["weights"]!=weights or policy["backbone"]!=bw or policy["sources"]!=sources):raise ValueError("frozen policy mismatch")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    manifest=dict(seed=a.seed,split=d.fingerprint,outer=outer.fingerprint,checkpoint=e["sha256"],weights=weights,backbone=bw,settings=settings,sources=sources,policy_sha=sha(args.policy) if args.policy else None)
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("manifest mismatch")
    write(mp,manifest)
    if (out/"result.json").is_file():
        lock=json.loads((out/"lock.json").read_text())
        if sha(out/"locked_slates.npz")!=lock["sha256"]:raise ValueError("lock mismatch")
        print("V17 already completed");return
    maxwidth=int((d.shape[1]-np.diff(outer.train.indptr)).min())
    widths=sorted(set(min(x,maxwidth) for x in args.pools))
    if min(widths)<k:raise ValueError("insufficient candidates")
    oldwidth=min(60,maxwidth)
    original,items=build_candidates(m,d,bank,weights,device,oldwidth)
    candidate,_=build_candidates(m,d,expanded,bw,device,max(widths))
    candidate["probe"]=strict_probe(m,d,expanded,bw,device,max(widths))
    facets,pref,unititems=make_facets(items,d.item_meta,d.core,a.seed+1001,args.clusters)
    pairs=pair_preferences(facets,pref,d.item_meta.shape[1])
    target={"probe":d.probe,"tune":d.val}
    def view(name,width):
        v=candidate[name];q=dict(ids=v["ids"][:,:width],rel=relevance(v["base"][:,:width]))
        q["base"]=np.argsort(-q["rel"],1,kind="stable")[:,:k]
        q["ild"]=slate_ild(take(q["ids"],q["base"]),d.item_meta)
        return q
    def fix(q,ix):return repair(q["ids"],ix,q["base"],q["ild"],d.item_meta,q["rel"],args.ild_budget)[0]
    def rank(q,rule,p):
        g,l,mt=p["game"],p["lam"],p["matched"]
        if l==0:return q["base"].copy()
        if rule in STATIC:
            c=q["matched" if mt else "raw"][g][rule]
            ix=np.argsort(-(q["rel"]+k*l*c),1,kind="stable")[:,:k]
        else:ix=dynamic(q["ids"],q["rel"],facets,pref,unititems,pairs,q["dose"][g],l,k,rule,g,matched=mt)
        return fix(q,ix)
    def met(q,ix,name):return tune_metrics(take(q["ids"],ix),target[name],d.item_meta)
    def get(name,width):return credit_bank(view(name,width),facets,pref,pairs,a.seed+1700+("probe","tune","outer").index(name))
    ceilings={name:{str(w):candidate_ceiling(candidate[name]["ids"][:,:w],target[name],k) for w in widths} for name in target}
    grid={r:[] for r in RULES};quality=[];tune_base={};probe_base={}
    valid={name:np.diff(y.indptr)>0 for name,y in target.items()}
    folds=np.array_split(np.random.default_rng(a.seed+1710).permutation(np.flatnonzero(valid["tune"])),2)
    if policy is None:
        for width in widths:
            q=get("tune",width);quality.append((q["efficiency"],q["match_error"]))
            tb=met(q,q["base"],"tune");tune_base[str(width)]=tb
            base_rows=per_user_ndcg(q["ids"],q["base"],d.val)
            for r in RULES:
                for g in GAMES:
                    for l in DOSES:
                        for mt in (True,False):
                            p=dict(pool=width,game=g,lam=l,matched=mt)
                            if l==0:tm=tb;gains=[0.,0.]
                            else:
                                ix=rank(q,r,p);tm=met(q,ix,"tune")
                                delta=per_user_ndcg(q["ids"],ix,d.val)-base_rows
                                gains=[float(delta[z].mean()) for z in folds]
                            grid[r].append(dict(p,tune=tm,tune_gains=gains,feasible=bool(feasible(tm,tb)),
                                objective=objective(tm)-.25*abs(gains[0]-gains[1])))
                print(json.dumps(dict(stage="tune_rule",pool=width,rule=r,completed=len(grid[r]))),flush=True)
            print(json.dumps(dict(stage="tune_pool",pool=width,baseline=tb,ceiling=ceilings["tune"][str(width)])),flush=True)
            del q
        # Select strongest feasible independently tuned raw and matched
        # policy for every rule. Probe verifies Shapley shortlist only;
        # other methods retain their strongest tune-selected controls.
        def best(rows):return max([x for x in rows if x["feasible"]],key=lambda x:(x["objective"],-x["lam"],-x["pool"]))
        mc={r:best([x for x in rows if x["matched"]]) for r,rows in grid.items()}
        rc={r:best([x for x in rows if not x["matched"]]) for r,rows in grid.items()}
        shortlist=sorted([x for x in grid["shapley"] if x["matched"] and x["lam"]>0 and x["feasible"] and min(x["tune_gains"])>0],key=lambda x:-x["objective"])[:12]
        # Include fixed transfer at 60 candidates regardless of shortlisting.
        fixed_width=min(widths,key=lambda w:abs(w-60))
        fixed=next(x for x in grid["shapley"] if x["pool"]==fixed_width and x["game"]=="complement25" and x["lam"]==1.5 and x["matched"])
        if fixed not in shortlist:shortlist.append(fixed)
        approved=[]
        for width in sorted({p["pool"] for p in shortlist}):
            q=get("probe",width);quality.append((q["efficiency"],q["match_error"]))
            pb=met(q,q["base"],"probe");probe_base[str(width)]=pb
            for p in shortlist:
                if p["pool"]!=width:continue
                pm=met(q,rank(q,"shapley",p),"probe")
                p["probe"]=pm;p["probe_gain"]=pm["ndcg"]-pb["ndcg"]
                if p["feasible"] and min(p["tune_gains"])>0 and p["probe_gain"]>0 and feasible(pm,pb):approved.append(p)
            del q
        primary=dict(best(approved),fallback=False) if approved else dict(pool=fixed_width,game="complement25",lam=0.,matched=True,fallback=True)
    else:
        primary=policy["primary"];mc=policy["matched_chosen"];rc=policy["raw_chosen"];shortlist=[]
        if any(x["pool"] not in widths for x in [primary,*mc.values(),*rc.values()]):raise ValueError("frozen candidate pool unavailable")
    print(json.dumps(dict(stage="primary",primary=primary,matched_chosen=mc,raw_chosen=rc)),flush=True)
    orders={};q0=view("outer",max(widths))
    transfer_view=None
    orders["uniform"]=take(q0["ids"],q0["base"])
    fixed_width=min(widths,key=lambda w:abs(w-60))
    for width in sorted({primary["pool"],fixed_width,*[x["pool"] for x in mc.values()],*[x["pool"] for x in rc.values()]}):
        q=get("outer",width);quality.append((q["efficiency"],q["match_error"]))
        if width==primary["pool"]:
            for r in RULES:orders[r]=take(q["ids"],rank(q,r,primary))
            primary_ids=q["ids"].copy();primary_rel=q["rel"].copy()
        if width==fixed_width:
            transfer_view=dict(ids=q["ids"].copy(),rel=q["rel"].copy(),base=q["base"].copy(),ild=q["ild"])
            # Replay the exact V13 normalization family on the new retrieval.
            transferred,_,_,_,_=games13(q["ids"],q["rel"],facets,pref,a.seed+1103,pairs)
            for r in ("shapley","banzhaf","fixed_size"):
                ix=np.argsort(-(q["rel"]+k*1.5*transferred["complement25"][r]),1,kind="stable")[:,:k]
                orders["transfer_"+r]=take(q["ids"],fix(q,ix))
        for r in RULES:
            for prefix,chosen in (("matched_tuned_",mc),("raw_tuned_",rc)):
                if chosen[r]["pool"]==width:orders[prefix+r]=take(q["ids"],rank(q,r,chosen[r]))
        del q
    # Exact historic V13 matched family on original candidate retrieval,
    # plus original V10 and strongest V15 fixed-size competitors.
    o=original["outer"];o["rel"]=relevance(o["base"]);o["base"]=np.argsort(-o["rel"],1,kind="stable")[:,:k];o["ild"]=slate_ild(take(o["ids"],o["base"]),d.item_meta)
    orders["original_uniform"]=take(o["ids"],o["base"])
    old,_,_,_,_=games13(o["ids"],o["rel"],facets,pref,a.seed+1103,pairs)
    for r in ("shapley","banzhaf","fixed_size","singleton","loo","order2"):
        ix=np.argsort(-(o["rel"]+k*1.5*old["complement25"][r]),1,kind="stable")[:,:k]
        orders["v13_"+r]=take(o["ids"],fix(o,ix))
    orders["v13_fixed"]=orders["v13_shapley"].copy()
    orig,_=static_credits(o["ids"],o["rel"],facets,pref,a.seed+1103)
    for r in ("shapley","banzhaf"):
        ix=rank_static(o["rel"],orig[r],2.,k)
        orders["v10_"+r]=take(o["ids"],ix);orders["v10_"+r+"_repair"]=take(o["ids"],fix(o,ix))
    cap,_,_,_,_=games12(o["ids"],o["rel"],facets,pref,a.seed+1103)
    for r in ("banzhaf","loo","fixed_size"):
        ix=np.argsort(-(o["rel"]+k*1.5*cap["capped"][r]),1,kind="stable")[:,:k]
        orders["v12_"+r]=take(o["ids"],fix(o,ix))
    hist=history_model(d.core,items,facets,d.item_meta.shape[1],a.seed+1501,24)
    hc=history_credits(o["ids"],o["rel"],facets,pref,pairs,hist,a.seed+1504)
    # Preserve the strongest V15 raw comparator on both backbones.
    eh=history_credits(transfer_view["ids"],transfer_view["rel"],facets,pref,pairs,hist,a.seed+1504)
    for r in ("fixed_size","banzhaf","shapley"):
        for mt in ("raw","matched"):
            v=eh[mt]["robust50"][r];ix=np.argsort(-(transfer_view["rel"]+k*3*v),1,kind="stable")[:,:k]
            orders["expanded_v15_"+mt+"_"+r]=take(transfer_view["ids"],fix(transfer_view,ix))
    for r in ("fixed_size","banzhaf","shapley"):
        for mt in ("raw","matched"):
            v=hc[mt]["robust50"][r];ix=np.argsort(-(o["rel"]+k*3*v),1,kind="stable")[:,:k]
            orders["v15_"+mt+"_"+r]=take(o["ids"],fix(o,ix))
    # Reconstruct V15 independently tuned matched fixed-size competitor on
    # its original split protocol, without using any outer outcomes.
    # The frozen-policy mode reuses the pilot-selected configuration.
    if policy is None:
        original["probe"]=strict_probe(m,d,bank,weights,device,oldwidth)
        hviews={};arows={};bm={}
        for i,name in enumerate(("probe","tune")):
            v=original[name];qq=dict(ids=v["ids"],rel=relevance(v["base"]));qq["base"]=np.argsort(-qq["rel"],1,kind="stable")[:,:k]
            qq["ild"]=slate_ild(take(qq["ids"],qq["base"]),d.item_meta)
            qq.update(history_credits(qq["ids"],qq["rel"],facets,pref,pairs,hist,a.seed+1502+i));hviews[name]=qq
            av,_,_,_,_=games13(qq["ids"],qq["rel"],facets,pref,a.seed+1101+i,pairs)
            ai=fix(qq,np.argsort(-(qq["rel"]+k*1.5*av["complement25"]["shapley"]),1,kind="stable")[:,:k])
            arows[name]=per_user_ndcg(qq["ids"],ai,target[name]);bm[name]=met(qq,qq["base"],name)
        hf=np.zeros(n,int);hf[np.random.default_rng(a.seed+1511).permutation(n)[n//2:]]=1
        hgrid=[]
        for g in ("anchor","history50","history100","robust50"):
            for l in (0.,.5,1.,1.5,2.,3.):
                ms={};t=None
                for name in target:
                    qq=hviews[name];ix=fix(qq,np.argsort(-(qq["rel"]+k*l*qq["matched"][g]["fixed_size"]),1,kind="stable")[:,:k]);ms[name]=met(qq,ix,name)
                    if name=="tune":t=per_user_ndcg(qq["ids"],ix,d.val)-arows[name]
                gains=[float(t[(hf==f)&valid["tune"]].mean()) for f in (0,1)]
                hgrid.append(dict(game=g,lam=l,feasible=bool(all(feasible(ms[name],bm[name]) for name in target)),objective=objective(ms["tune"])-.25*abs(gains[0]-gains[1])))
        historical_fixed=max([x for x in hgrid if x["feasible"]],key=lambda x:(x["objective"],-x["lam"]))
        del hviews
    else:historical_fixed=policy["historical_fixed"]
    hg,hl=historical_fixed["game"],historical_fixed["lam"]
    for tag,qq,cc in (("v15_matched_tuned_fixed_size",o,hc),("expanded_v15_matched_tuned_fixed_size",transfer_view,eh)):
        ix=np.argsort(-(qq["rel"]+k*hl*cc["matched"][hg]["fixed_size"]),1,kind="stable")[:,:k]
        orders[tag]=take(qq["ids"],fix(qq,ix))
    if any(np.asarray(outer.train[np.repeat(np.arange(n),k),v.ravel()]).ravel().any() or np.any(np.diff(np.sort(v,1),1)==0) for v in orders.values()):raise ValueError("invalid locked slate")
    frozen=dict(split=d.fingerprint,settings=settings,weights=weights,backbone=bw,sources=sources,primary=primary,matched_chosen=mc,raw_chosen=rc,historical_fixed=historical_fixed)
    write(out/"policy.json",frozen);write(out/"calibration.json",dict(grid=grid,shortlist=shortlist,ceilings=ceilings,tune_base=tune_base,probe_base=probe_base))
    np.savez_compressed(out/"locked_slates.npz",**orders);write(out/"lock.json",dict(manifest=manifest,sha256=sha(out/"locked_slates.npz"),policy=frozen))
    # Only now read outer labels. Oracle candidate metrics are descriptive.
    ceilings["outer"]={str(w):candidate_ceiling(candidate["outer"]["ids"][:,:w],outer.val,k) for w in widths}
    ceilings["original_outer"]={str(oldwidth):candidate_ceiling(o["ids"],outer.val,k)}
    metrics={};pred={};users=None
    for key,v in orders.items():
        mt,pr=evaluate(LockedRanker(m,v),outer,"val",20,cutoffs=(5,10,20))
        if users is None:users=pr["users"]
        if not np.array_equal(users,pr["users"]) or not np.array_equal(v[users],pr["top"]):raise ValueError("locked ranking mismatch")
        metrics[key]=mt;pred[key]=pr["ndcg"]
        print(json.dumps(dict(stage="outer",arm=key,ndcg=mt["ndcg"],recall=mt["recall"],coverage=mt["coverage"],ild=mt["ild"])),flush=True)
    for key,b,w in (("original_uniform",bank,weights),("uniform",expanded,bw)):
        exact,_=evaluate(FusionScorer(m,b,w,d.train),outer,"val",20)
        if abs(exact["ndcg"]-metrics[key]["ndcg"])>1e-10:raise ValueError("fusion replay mismatch "+key)
    names=[x for x in metrics if x!="shapley" and not x.endswith("_shapley") and not x.endswith("_shapley_repair")]
    diffs={key:pred["shapley"]-pred[key] for key in names}
    pp=[paired(diffs[key]) for key in names]
    comp={key:dict(**v,t_p_holm=float(h)) for key,v,h in zip(names,pp,holm([v["t_p"] for v in pp]))}
    for key in ("uniform","banzhaf","fixed_size","v13_fixed","v15_raw_fixed_size","v10_banzhaf"):
        comp[key]["bootstrap_ci"]=boot_ci(diffs[key],a.seed+1750)
    controls=[x for x in names if x not in ("v13_fixed","original_uniform")]
    s=metrics["shapley"];u=metrics["uniform"];b=metrics["original_uniform"]
    # Convert repaired IDs back to candidate indices, never reorder slate.
    ix=(primary_ids[:,:,None]==orders["shapley"][:,None,:]).argmax(1)
    if not np.array_equal(take(primary_ids,ix),orders["shapley"]):raise ValueError("selected item not in pool")
    explanation=explain_selected(primary_ids,primary_rel,facets,pref,ix,np.full(n,primary["lam"]),primary["game"],outer.val,a.seed+1760,pairs)
    checks=dict(active=primary["lam"]>0 and bool(np.any(orders["shapley"]!=orders["uniform"])),
        efficiency=max(x[0] for x in quality)<1e-8 and explanation["efficiency_max"]<1e-8,
        matched_dose=primary["matched"] and max(x[1] for x in quality)<1e-10,
        margin=s["ndcg"]-u["ndcg"]>=.002,beats_protected=s["ndcg"]>max(u["ndcg"],b["ndcg"]),
        specificity=all(s["ndcg"]>metrics[x]["ndcg"] for x in controls),
        corrected_significance=all(comp[x]["mean"]>0 and comp[x]["t_p_holm"]<.05 for x in controls),
        recall=s["recall"]>=max(u["recall"],b["recall"])-.002,coverage=s["coverage"]>=max(u["coverage"],b["coverage"])-.002,
        diversity=s["ild"] is not None and u["ild"] is not None and s["ild"]>=max(u["ild"],b["ild"])-.005,
        slate_deletion=explanation["high_vs_random"] and explanation["high_vs_low"])
    retrieval=paired(pred["uniform"]-pred["original_uniform"])
    factorial=dict(retrieval_only=retrieval,shapley_original=paired(pred["v13_fixed"]-pred["original_uniform"]),
        shapley_expanded_fixed=paired(pred["transfer_shapley"]-pred["uniform"]),
        shapley_expanded_selected=paired(pred["shapley"]-pred["uniform"]),
        combined_vs_original=paired(pred["shapley"]-pred["original_uniform"]),
        interaction_fixed=paired((pred["transfer_shapley"]-pred["uniform"])-(pred["v13_fixed"]-pred["original_uniform"])))
    extra=dict(retrieval_gain=retrieval["mean"]>0,incremental_vs_v13=comp["v13_fixed"]["mean"]>0 and comp["v13_fixed"]["t_p_holm"]<.05)
    np.savez_compressed(out/"paired_ndcg.npz",users=users,**pred)
    result=dict(scope="V17 matched cooperative attribution on fixed expanded retrieval; reused split exploratory; no original graph-credit or paper parity",manifest=manifest,
        primary=primary,metrics=metrics,comparisons=comp,controls=controls,checks=checks,extra_checks=extra,pass_gate=all(checks.values()),
        enhancement_pass=all(checks.values()) and all(extra.values()),candidate_ceiling=ceilings,retrieval_comparison=retrieval,factorial=factorial,historical_fixed=historical_fixed,explanation=explanation,seconds=time.perf_counter()-start)
    write(out/"result.json",result)
    import pandas as pd
    pd.DataFrame(metrics).T.to_csv(out/"summary.csv")
    print(json.dumps(dict(checks=checks,extra_checks=extra,primary=primary,seconds=result["seconds"]),indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--out",type=Path);p.add_argument("--v9",type=Path);p.add_argument("--policy",type=Path)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--pools",type=int,nargs="+",default=[60,100,150]);p.add_argument("--clusters",type=int,default=8)
    p.add_argument("--ild-budget",type=float,default=.004);p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    if a.self_test:
        self_test()
        rng=np.random.default_rng(17)
        for width in (60,100,150):
            aa=rng.uniform(.001,.8,(4,width,5));ww=rng.random((4,5));ww/=ww.sum(1,keepdims=True)
            c,e=signed_credit(aa,ww);assert e.max()<1e-9
            for ab in ((1,4),(4,1)):assert np.isfinite(product_beta(aa,ww,*ab)).all()
        from scipy.sparse import csr_matrix
        y=csr_matrix([[1,0,1,0],[0,1,0,0]])
        z=candidate_ceiling(np.array([[0,2],[0,3]]),y,k=2)
        assert z["candidate_recall"]==.5 and z["oracle_ndcg20"]==.5
        print("V17 wide-pool efficiency and candidate oracle tests passed")
        return
    if a.run is None or a.out is None or min(a.pools)<20 or a.clusters<2 or a.threads<1 or not 0<=a.ild_budget<=.005:p.error("invalid settings")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=a.threads):run(a)
if __name__=="__main__":main()
