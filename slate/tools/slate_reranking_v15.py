"""V15 fixed reference, history-learned utility, separate backbone audit.

Primary learned game selected on inner probe/tune, never on outer. Freeze
the resulting rule/game/dose via --policy for independent seed evaluation.
No claim of original graph-level attribution or paper-protocol parity.
"""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.special import expit
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.adaptive_dyhucog import sha
from tools.reproduction_data_v4 import data_for
from tools.reproduction_campaign_v4 import model_from
from tools.reproduction_training_v4 import write
from tools.fusion_v4 import Bank,FusionScorer,normalize
from tools.slate_reranking_v13 import build_candidates,tune_metrics,feasible,objective,take,LockedRanker,fit_logistic,logits
from tools.slate_game_v10 import make_facets,relevance,rank_static,rank_dynamic,static_credits
from tools.slate_game_v11 import slate_ild,guard,games as games11
from tools.slate_game_v12 import repair,games as games12
from tools.slate_game_v13 import pair_preferences,terms,games as games13,signed_credit
from tools.slate_history_v15 import RULES,GAMES,history_model,facility_inputs,credits,threshold_credit,diagnostic_v14,self_test,MIX
from tools.slate_residual_v14 import per_user_ndcg

ALL=("anchor",*GAMES)
CONTROLS=(*RULES,"greedy","mmr")
DOSES=(0.,.5,1.,1.5,2.,3.)
FUSION=dict(neural=1.,knn=0.,ease=.35,genre=0.,tail=.15)

def boot_ci(x,seed,b=999):
    x=np.asarray(x,float);rng=np.random.default_rng(seed)
    if not len(x):return [None,None]
    v=[float(x[rng.integers(len(x),size=len(x))].mean()) for _ in range(b)]
    return np.quantile(v,[.025,.975]).tolist()

def greedy(q,game,lam,facets,pref,pairs,hist,unititems,k=20,rule="greedy",batch=128,matched=True):
    ids,r=q["ids"],q["rel"];result=[]
    for lo in range(0,len(ids),batch):
        sl=slice(lo,lo+batch);ii=ids[sl];rel=r[sl];n,m=rel.shape
        a,w=terms(ii,rel,facets,pref[sl],tuple(x[sl] for x in pairs),"complement25")
        af,wf=facility_inputs(ii,rel,hist,sl,game=="robust50")
        mix=MIX.get(game,0.);product=np.ones_like(w);covered=np.zeros_like(wf)
        mask=np.ones((n,m),bool);row=np.arange(n);selected=[]
        if rule=="mmr":sim=unititems[ii]@unititems[ii].transpose(0,2,1);red=np.zeros_like(rel)
        for _ in range(k):
            if rule=="greedy":
                g=(1-mix)*np.einsum("bnf,bf->bn",a,product*w)+mix*np.einsum("bnf,bf->bn",np.maximum(af-covered[:,None],0.),wf)
            else:g=-np.maximum(red,0.)
            if matched:
                num=mask.sum(1,keepdims=True);g=(g-(g*mask).sum(1,keepdims=True)/num)*mask
                g=g/np.maximum(np.sqrt((g*g).sum(1,keepdims=True)/num),1e-12)*q["dose"][game][sl,None]
            scale=k if rule=="greedy" or matched else 1
            j=np.argmax(np.where(mask,rel+scale*lam*g,-np.inf),1)
            selected.append(j);mask[row,j]=False
            if rule=="greedy":product*=1-a[row,j];covered=np.maximum(covered,af[row,j])
            else:red=np.maximum(red,sim[row,:,j])
        result.append(np.stack(selected,1))
    return np.concatenate(result)

def strict_probe(m,d,bank,weights,device,width):
    # New probe candidate normalization and exclusion use CORE only.
    # Keep original V14 probe separately for exact historical replay.
    out={"ids":[],"base":[],"features":[]};m.eval()
    with torch.no_grad():
        z,_=m(False)
        for lo in range(0,d.shape[0],128):
            users=np.arange(lo,min(lo+128,d.shape[0]))
            raw=m.score_all(z,torch.as_tensor(users,device=device)).cpu().numpy()
            p={"neural":normalize(raw,users,d.core)[0],**{k:normalize(v,users,d.core)[0] for k,v in bank.scores(users).items()}}
            offset=np.zeros_like(p["neural"])
            for key,w in weights.items():
                if key!="neural" and w:offset+=float(w)*p[key]
            score=float(weights.get("neural",1.))*p["neural"]+offset
            spread=np.std(np.stack([p[k] for k in ("neural","knn","ease")]),0)
            rr,cc=d.core[users].nonzero();score[rr,cc]=-np.inf
            ix=np.argsort(-score,1,kind="stable")[:,:width];v=np.take_along_axis(score,ix,1)
            if not np.isfinite(v).all():raise ValueError("insufficient probe candidates")
            cols=[np.take_along_axis(p[k],ix,1) for k in ("neural","knn","ease","genre","tail")]
            cols.extend([v,np.take_along_axis(spread,ix,1),np.broadcast_to(np.log1p(np.arange(width)),v.shape)])
            out["ids"].append(ix);out["base"].append(v);out["features"].append(np.stack(cols,-1).astype(np.float32))
    return {k:np.concatenate(v) for k,v in out.items()}

def calibration(cand,d,seed):
    # OOF probability calibration for observed positives inside candidate
    # pools only; missing feedback is not a verified negative preference.
    q=cand["probe"];n,m=q["ids"].shape;fold=np.zeros(n,int);fold[np.random.default_rng(seed).permutation(n)[n//2:]]=1
    y=np.asarray(d.probe[np.repeat(np.arange(n),m),q["ids"].ravel()]).reshape(n,m)>0
    valid=np.diff(d.probe.indptr)>0;out=[]
    for g in (0,1):
        tr=(fold!=g)&valid;te=(fold==g)&valid
        if not tr.any() or not te.any():continue
        yy=y[te].ravel();prior=float(y[tr].mean())
        for kind,cols in (("base",q["base"][:,:,None]),("history",np.concatenate([q["features"],q["raw"]["history50"]["shapley"][:,:,None],q["raw"]["history100"]["singleton"][:,:,None]],2))):
            fit=fit_logistic(cols[tr].reshape(-1,cols.shape[-1]),y[tr].ravel())
            p=expit(logits(fit,cols[te]).ravel())
            bins=np.minimum((p*10).astype(int),9);ece=0.
            for b in range(10):
                ix=bins==b
                if ix.any():ece+=float(ix.mean()*abs(p[ix].mean()-yy[ix].mean()))
            out.append(dict(fold=g,model=kind,brier=float(np.mean((p-yy)**2)),constant_brier=float(np.mean((prior-yy)**2)),ece=ece))
    return out

def run(args):
    start=time.perf_counter();torch.set_num_threads(args.threads)
    decl=json.loads((args.run/"declaration.json").read_text());a=SimpleNamespace(**decl["config"])
    d,outer=data_for(a);device=torch.device(args.device)
    if d.fingerprint!=decl["split"] or outer.fingerprint!=decl["outer_split"]:raise ValueError("split mismatch")
    e=json.loads((args.run/"locked_candidates.json").read_text())["entries"]["graph_uniform"]
    m=model_from(a,d,device,e);bank=Bank(d);n=d.shape[0];k=20
    weights=FUSION.copy()
    if args.v9:
        lock=json.loads((args.v9/"lock.json").read_text())
        if lock["manifest"]["checkpoint"]!=e["sha256"] or lock["manifest"]["split"]!=d.fingerprint or lock["manifest"]["outer"]!=outer.fingerprint:raise ValueError("V9 mismatch")
        weights=lock["fusion"]["accuracy"]["weights"]
    if bank.ease is None and weights.get("ease",0):raise ValueError("V15 ML1M requires EASE")
    policy=None if args.policy is None else json.loads(args.policy.read_text())
    if policy is not None:
        if policy["split"]==d.fingerprint:raise ValueError("confirmation requires independent split")
        if policy["settings"]!=dict(pool=args.pool,clusters=args.clusters,ild_budget=args.ild_budget,bootstrap=args.bootstrap,backbone_search=args.backbone_search):raise ValueError("frozen settings mismatch")
        if policy["weights"]!=weights:raise ValueError("frozen fusion mismatch")
        if not policy["primary"]["matched"]:raise ValueError("primary must use matched credit")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    sources={str(p.relative_to(root)):sha(p) for p in [*root.joinpath("dyhucog").glob("*.py"),*root.joinpath("tools").glob("reproduction_*v4.py"),*root.joinpath("tools").glob("slate_*v*.py"),root/"tools/fusion_v4.py"]}
    manifest=dict(seed=a.seed,split=d.fingerprint,outer_split=outer.fingerprint,checkpoint=e["sha256"],weights=weights,
        policy_sha=sha(args.policy) if args.policy else None,sources=sources,settings=dict(pool=args.pool,clusters=args.clusters,ild_budget=args.ild_budget,bootstrap=args.bootstrap,backbone_search=args.backbone_search),torch=str(torch.__version__))
    if policy is not None and policy.get("sources")!=sources:raise ValueError("frozen code digests mismatch")
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("manifest mismatch")
    write(mp,manifest)
    if (out/"result.json").exists():
        lock=json.loads((out/"lock.json").read_text())
        if sha(out/"locked_slates.npz")!=lock["sha256"]:raise ValueError("lock mismatch")
        print("V15 assessment already completed");return
    width=min(args.pool,int((d.shape[1]-np.diff(outer.train.indptr)).min()))
    if width<k:raise ValueError("insufficient candidates")
    cand,items=build_candidates(m,d,bank,weights,device,width)
    old_probe=cand["probe"];cand["probe"]=strict_probe(m,d,bank,weights,device,width)
    facets,pref,unititems=make_facets(items,d.item_meta,d.core,a.seed+1001,args.clusters)
    pairs=pair_preferences(facets,pref,d.item_meta.shape[1])
    hist=history_model(d.core,items,facets,d.item_meta.shape[1],a.seed+1501,args.bootstrap)
    for j,(name,q) in enumerate(cand.items()):
        r=relevance(q["base"]);q["rel"]=r
        q.update(credits(q["ids"],r,facets,pref,pairs,hist,a.seed+1502+j))
        q["base_ix"]=np.argsort(-r,1,kind="stable")[:,:k];q["base_ild"]=slate_ild(take(q["ids"],q["base_ix"]),d.item_meta)
        print(json.dumps(dict(stage="credits",view=name,efficiency=q["efficiency"],match_error=q["match_error"])),flush=True)
    # Reconstruct V14 original matching family without the new Beta controls.
    old_probe["rel"]=relevance(old_probe["base"]);old14,_,_,_,_=games13(old_probe["ids"],old_probe["rel"],facets,pref,a.seed+1101,pairs)
    v14=diagnostic_v14(dict(old_probe,matched={"anchor":old14["complement25"]}),d,a.seed+1427)
    p0=cand["probe"]
    # Random probe cohort, conditional size windows evaluated at matched
    # natural facility Shapley RMS. Descriptive only; not a tuning grid.
    cohort=np.sort(np.random.default_rng(a.seed+1515).choice(n,min(n,256),replace=False))
    aa,ww=facility_inputs(p0["ids"][cohort],p0["rel"][cohort],hist,cohort)
    cc,_,curve=threshold_credit(aa,ww,with_curve=True)
    r0=p0["rel"][cohort];ii=p0["ids"][cohort];yy=d.probe[cohort]
    valid0=np.diff(yy.indptr)>0;base0=per_user_ndcg(ii,np.argsort(-r0,1,kind="stable")[:,:k],yy)
    def cen(x):return x-x.mean(1,keepdims=True)
    ref0=cen(cc["shapley"]);sd=np.sqrt((ref0*ref0).mean(1,keepdims=True))
    size_transfer=[]
    windows=np.array_split(np.arange(width),3)
    for label,x in [("shapley",cc["shapley"]),("banzhaf",cc["banzhaf"]),("fixed_size",cc["fixed_size"])]+[(f"size_{g[0]}_{g[-1]}",curve[:,g].mean(1)) for g in windows]:
        q0=cen(x);q0=q0/np.maximum(np.sqrt((q0*q0).mean(1,keepdims=True)),1e-12)*sd
        ix=np.argsort(-(r0+k*1.5*q0),1,kind="stable")[:,:k]
        diff=(per_user_ndcg(ii,ix,yy)-base0)[valid0]
        size_transfer.append(dict(rule=label,mean=float(diff.mean()),ci=boot_ci(diff,a.seed+1516,b=399),users=len(diff)))
    direction={g:float(np.mean(np.sum(p0["matched"][g]["shapley"]*p0["matched"][g]["banzhaf"],1)/np.maximum(np.linalg.norm(p0["matched"][g]["shapley"],axis=1)*np.linalg.norm(p0["matched"][g]["banzhaf"],axis=1),1e-12))) for g in ALL}
    size_diagnostic=dict(scope="random inner probe cohort, facility only, fixed nominal dose; no selection",transfer=size_transfer,mean_abs_by_size=np.mean(np.abs(curve),axis=(0,2)).tolist(),direction_cosine=direction)

    cal=calibration(cand,d,a.seed+1510)
    print(json.dumps(dict(stage="history",diagnostics=hist["diagnostics"],calibration=cal,bootstrap_std=float(hist["std"].mean()),v14_shapley=v14["grid"]["shapley"])),flush=True)
    target={"probe":d.probe,"tune":d.val}
    def rank(name,rule,game,lam,matched=True,fix=True):
        q=cand[name]
        if rule in RULES:
            x=q["matched" if matched else "raw"][game][rule]
            ix=np.argsort(-(q["rel"]+k*lam*x),1,kind="stable")[:,:k]
        else:ix=greedy(q,game,lam,facets,pref,pairs,hist,unititems,k,rule,matched=matched)
        if fix:return repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)
        return ix,dict(swaps=0,reverted=0)
    def met(name,ix):return tune_metrics(take(cand[name]["ids"],ix),target[name],d.item_meta)
    # Fixed historical V13 anchor uses the original normalization family,
    # not the expanded Beta controls (which might introduce degeneracy).
    anchors={};old_outer=None
    for i,(name,q) in enumerate(cand.items()):
        old,old_raw,_,_,_=games13(q["ids"],q["rel"],facets,pref,a.seed+1101+i,pairs)
        if name=="outer":old_outer=old
        ix=np.argsort(-(q["rel"]+k*1.5*old["complement25"]["shapley"]),1,kind="stable")[:,:k]
        anchors[name]=repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)[0]
    base={name:met(name,cand[name]["base_ix"]) for name in target}
    am={name:met(name,anchors[name]) for name in target}
    fold=np.zeros(n,int);fold[np.random.default_rng(a.seed+1511).permutation(n)[n//2:]]=1
    valid={name:np.diff(y.indptr)>0 for name,y in target.items()}
    ar={name:per_user_ndcg(cand[name]["ids"],anchors[name],y) for name,y in target.items()}
    grid={};chosen={};raw_chosen={};matched_chosen={}
    if policy is None:
        for rule in CONTROLS:
            rows=[]
            for game in ALL:
                for lam in DOSES:
                    for matched in (True,False):
                        # Same games/dose/repair opportunity for every
                        # attribution rule, including strong semivalues.
                        pi,_=rank("probe",rule,game,lam,matched);ti,rep=rank("tune",rule,game,lam,matched)
                        pm=met("probe",pi);tm=met("tune",ti)
                        pg=per_user_ndcg(cand["probe"]["ids"],pi,d.probe)-ar["probe"]
                        tg=per_user_ndcg(cand["tune"]["ids"],ti,d.val)-ar["tune"]
                        gains=[float(tg[(fold==g)&valid["tune"]].mean()) for g in (0,1) if np.any((fold==g)&valid["tune"])]
                        ok=feasible(pm,base["probe"]) and feasible(tm,base["tune"])
                        score=objective(tm)-.25*(max(gains)-min(gains)) if gains else objective(tm)
                        rows.append(dict(game=game,lam=lam,matched=matched,feasible=bool(ok),objective=score,
                            probe_gain=float(pg[valid["probe"]].mean()),tune_gains=gains,probe=pm,tune=tm))
            grid[rule]=rows
            # For Shapley only select a new game if it beats the fixed
            # reference on probe and both tune folds. Equal opportunity
            # controls are ALSO given unconstrained best feasible rows.
            viable=[x for x in rows if x["feasible"]]
            chosen[rule]=max(viable,key=lambda x:(x["objective"],-x["lam"]))
            raw_chosen[rule]=max([x for x in viable if not x["matched"]],key=lambda x:(x["objective"],-x["lam"]))
            matched_chosen[rule]=max([x for x in viable if x["matched"]],key=lambda x:(x["objective"],-x["lam"]))
            print(json.dumps(dict(stage="calibration",rule=rule,chosen=chosen[rule])),flush=True)
        viable=[x for x in grid["shapley"] if x["game"] in GAMES and x["lam"]>0 and x["matched"] and x["feasible"] and x["probe_gain"]>0 and len(x["tune_gains"])==2 and min(x["tune_gains"])>0 and x["tune"]["ndcg"]>am["tune"]["ndcg"]]
        primary=max(viable,key=lambda x:(x["objective"],-x["lam"])) if viable else dict(game="anchor",lam=1.5,matched=True,fallback=True)
        primary=dict(primary,fallback=not bool(viable))
    else:
        primary=policy["primary"];chosen=policy["chosen"];raw_chosen=policy["raw_chosen"];matched_chosen=policy["matched_chosen"]
        print(json.dumps(dict(stage="frozen_policy",primary=primary)),flush=True)
    # Independently improve full-catalogue backbone on inner tuning;
    # never substitute it into the primary Shapley comparison.
    bgrid=[]
    if policy is None:
        bw=weights.copy()
        if args.backbone_search:
            opts=[weights]+[dict(weights,ease=e0,tail=t0) for e0 in (.25,.5,.8,1.2) for t0 in (.05,.15,.25)]+[dict(weights,knn=.15),dict(weights,genre=.1)]
            for w in opts:
                bm,_=evaluate(FusionScorer(m,bank,w,d.train),d,"val",20)
                bgrid.append(dict(weights=w,metrics=bm,feasible=feasible(bm,base["tune"])))
            viable=[x for x in bgrid if x["feasible"]]
            if viable:bw=max(viable,key=lambda x:x["metrics"]["ndcg"])["weights"]
    else:bw=policy["backbone"]
    q=cand["outer"];orders={"uniform":q["base_ix"],"v13_fixed":anchors["outer"]}
    repairs={}
    for rule in CONTROLS:
        orders[rule],repairs[rule]=rank("outer",rule,primary["game"],primary["lam"],primary["matched"])
        p=chosen[rule]
        orders["tuned_"+rule],repairs["tuned_"+rule]=rank("outer",rule,p["game"],p["lam"],p["matched"])
        for prefix,choices in (("raw_tuned_",raw_chosen),("matched_tuned_",matched_chosen)):
            pp=choices[rule];orders[prefix+rule],repairs[prefix+rule]=rank("outer",rule,pp["game"],pp["lam"],pp["matched"])
    if primary["fallback"]:orders["shapley"]=anchors["outer"]
    for rule in ("banzhaf","fixed_size","singleton","loo","order2"):
        ix=np.argsort(-(q["rel"]+k*1.5*old_outer["complement25"][rule]),1,kind="stable")[:,:k]
        orders["v13_"+rule],_=repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)
    # Retain V10 raw and V12 capacity historical competitors.
    orig,_=static_credits(q["ids"],q["rel"],facets,pref,a.seed+1103)
    for rule in ("shapley","banzhaf"):
        ix=rank_static(q["rel"],orig[rule],2.,k)
        orders["v10_"+rule]=ix
        orders["v10_"+rule+"_repair"],_=repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)
    cap,_,_,_,_=games12(q["ids"],q["rel"],facets,pref,a.seed+1103)
    for rule in ("banzhaf","loo","fixed_size"):
        ix=np.argsort(-(q["rel"]+k*1.5*cap["capped"][rule]),1,kind="stable")[:,:k]
        orders["v12_"+rule],_=repair(q["ids"],ix,q["base_ix"],q["base_ild"],d.item_meta,q["rel"],.004)
    top={key:take(q["ids"],ix) for key,ix in orders.items()}
    if any(np.asarray(outer.train[np.repeat(np.arange(n),k),v.ravel()]).ravel().any() or np.any(np.diff(np.sort(v,1),axis=1)==0) for v in top.values()):raise ValueError("invalid slate")
    frozen=dict(split=d.fingerprint,weights=weights,settings=manifest["settings"],primary=primary,chosen=chosen,raw_chosen=raw_chosen,matched_chosen=matched_chosen,backbone=bw,sources=sources)
    write(out/"policy.json",frozen)
    write(out/"calibration.json",dict(grid=grid,base=base,anchor=am,history=hist["diagnostics"],probability_calibration=cal,v14=v14,coalition_size=size_diagnostic,backbone_grid=bgrid))
    np.savez_compressed(out/"locked_slates.npz",**top)
    write(out/"lock.json",dict(manifest=manifest,sha256=sha(out/"locked_slates.npz"),policy=frozen))
    metrics={};pred={};users=None
    for key,v in top.items():
        mt,pr=evaluate(LockedRanker(m,v),outer,"val",20,cutoffs=(5,10,20))
        if users is None:users=pr["users"]
        if not np.array_equal(users,pr["users"]) or not np.array_equal(v[users],pr["top"]):raise ValueError("locked ranking mismatch")
        metrics[key]=mt;pred[key]=pr["ndcg"]
        print(json.dumps(dict(stage="outer",arm=key,ndcg=mt["ndcg"],recall=mt["recall"],coverage=mt["coverage"],ild=mt["ild"])),flush=True)
    exact,_=evaluate(FusionScorer(m,bank,weights,d.train),outer,"val",20)
    if abs(exact["ndcg"]-metrics["uniform"]["ndcg"])>1e-10:raise ValueError("fusion mismatch")
    bm,bp=evaluate(FusionScorer(m,bank,bw,d.train),outer,"val",20)
    if not np.array_equal(users,bp["users"]):raise ValueError("backbone pairing")
    backbone=dict(weights=bw,metrics=bm,comparison=paired(bp["ndcg"]-pred["uniform"]))
    names=[x for x in metrics if x not in ("shapley","tuned_shapley","raw_tuned_shapley","matched_tuned_shapley")]
    diffs={key:pred["shapley"]-pred[key] for key in names}
    pp=[paired(diffs[key]) for key in names]
    comparisons={key:dict(**v,t_p_holm=float(h)) for key,v,h in zip(names,pp,holm([v["t_p"] for v in pp]))}
    for key in ("uniform","banzhaf","fixed_size","beta_small","beta_large","v13_fixed","v10_banzhaf","v13_banzhaf"):
        comparisons[key]["bootstrap_ci"]=boot_ci(diffs[key],a.seed+1550)
    s=metrics["shapley"];u=metrics["uniform"]
    controls=("uniform",*[x for x in CONTROLS if x!="shapley"],*["tuned_"+x for x in CONTROLS if x!="shapley"],*["raw_tuned_"+x for x in CONTROLS if x!="shapley"],*["matched_tuned_"+x for x in CONTROLS if x!="shapley"],"v10_banzhaf","v10_banzhaf_repair","v12_banzhaf","v12_loo","v12_fixed_size","v13_banzhaf","v13_fixed_size","v13_singleton","v13_loo","v13_order2")
    changed=float(np.mean(np.any(top["shapley"]!=top["uniform"],axis=1)))
    # Fixed selected-slate utility deletion for the chosen mixture,
    # computed using exact unnormalized attribution, NOT policy faithfulness.
    explanation=explain(q,orders["shapley"],primary,facets,pref,pairs,hist,outer.val,a.seed+1560)
    checks=dict(active=changed>0,efficiency=max(v["efficiency"] for v in cand.values())<1e-8 and explanation["efficiency"]<1e-8,
        matched_dose=bool(primary["matched"]) and max(v["match_error"] for v in cand.values())<1e-10,
        margin=s["ndcg"]-u["ndcg"]>=.002,beats_protected=s["ndcg"]>u["ndcg"],
        specificity=all(s["ndcg"]>metrics[x]["ndcg"] for x in controls),
        corrected_significance=all(comparisons[x]["t_p_holm"]<.05 and comparisons[x]["mean"]>0 for x in controls),
        coverage=s["coverage"]>=u["coverage"]-.002,recall=s["recall"]>=u["recall"]-.002,
        diversity=s["ild"] is not None and u["ild"] is not None and s["ild"]>=u["ild"]-.005,
        slate_deletion=explanation["high_vs_random"] and explanation["high_vs_low"])
    extra=dict(new_game_active=not primary["fallback"] and bool(np.any(top["shapley"]!=top["v13_fixed"])),incremental_vs_v13=comparisons["v13_fixed"]["mean"]>0 and comparisons["v13_fixed"]["t_p_holm"]<.05)
    np.savez_compressed(out/"paired_ndcg.npz",users=users,**pred)
    write(out/"result.json",dict(scope="V15 history-learned slate utility; reused split exploratory unless frozen policy on independent split; no original graph-credit or paper-parity proof",
        manifest=manifest,primary=primary,changed=changed,metrics=metrics,comparisons=comparisons,checks=checks,extra_checks=extra,
        pass_gate=all(checks.values()),enhancement_pass=all(checks.values()) and all(extra.values()),controls=list(controls),
        history=hist["diagnostics"],bootstrap_weight_std=float(hist["std"].mean()),calibration=cal,v14=v14,
        coalition_size=size_diagnostic,backbone=backbone,explanation=explanation,seconds=time.perf_counter()-start))
    import pandas as pd
    pd.DataFrame(metrics).T.to_csv(out/"summary.csv")
    print(json.dumps(dict(checks=checks,extra_checks=extra,pass_gate=all(checks.values()),primary=primary,seconds=time.perf_counter()-start),indent=2),flush=True)

def explain(q,ix,primary,facets,pref,pairs,hist,target,seed):
    ids=take(q["ids"],ix);r=take(q["rel"],ix);n,k=ids.shape
    a,w=terms(ids,r,facets,pref,pairs,"complement25")
    af,wf=facility_inputs(ids,r,hist,slice(None),primary["game"]=="robust50")
    mix=MIX.get(primary["game"],0.);lam=primary["lam"]
    c,e=signed_credit(a,w);f,ef,_=threshold_credit(af,wf)
    scores={key:r+lam*k*((1-mix)*c[key]+mix*f[key]) for key in c}
    scores["random"]=np.random.default_rng(seed).random(r.shape);scores["low_shapley"]=-scores["shapley"]
    def val(mask):
        old=np.einsum("bf,bf->b",1-np.prod(1-a*mask[:,:,None],1),w)
        new=np.einsum("bf,bf->b",(af*mask[:,:,None]).max(1),wf)
        return (r*mask).sum(1)+lam*k*((1-mix)*old+mix*new)
    full=val(np.ones_like(r));rows={};valid=np.diff(target.indptr)>0
    for key,s in scores.items():
        drop=np.argsort(-s,1,kind="stable")[:,:5];keep=np.ones_like(r);keep[np.arange(n)[:,None],drop]=0
        rows[key]=dict(deletion=float((full-val(keep))[valid].mean()),insertion=float(val(1-keep)[valid].mean()))
    return dict(scope="fixed selected-slate declared utility, not original graph or complete reranking-policy faithfulness",metrics=rows,
        efficiency=max(float(e.max()),ef),high_vs_random=rows["shapley"]["deletion"]>rows["random"]["deletion"],high_vs_low=rows["shapley"]["deletion"]>rows["low_shapley"]["deletion"])

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--out",type=Path);p.add_argument("--v9",type=Path);p.add_argument("--policy",type=Path)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--pool",type=int,default=60);p.add_argument("--clusters",type=int,default=8)
    p.add_argument("--bootstrap",type=int,default=24);p.add_argument("--ild-budget",type=float,default=.004);p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--no-backbone-search",dest="backbone_search",action="store_false")
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.run is None or a.out is None or a.pool<20 or a.bootstrap<2 or a.clusters<2 or a.threads<1 or not 0<=a.ild_budget<=.005:p.error("invalid settings")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=a.threads):run(a)
if __name__=="__main__":main()
