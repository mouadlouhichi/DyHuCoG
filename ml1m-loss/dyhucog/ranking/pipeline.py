"""Cooperative coverage ranking with the native projection encoder.

This is a new integrated protocol: historical ranking gains do not transfer
automatically. Selection uses validation users only, never test outcomes.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from .coverage import make_facets, relevance
from .complementarity import pair_preferences
from .credit import GAMES, STATIC, DOSES, credit_bank
from .matching import slate_ild
from .repair import repair
from .retrieval import Bank, normalize
from .expanded import ExpandedBank
from .evaluate import tune_metrics, feasible, objective, take

FUSION=dict(neural=1.,knn=0.,ease=.35,genre=0.,tail=.15,rp6=.15)
RULES=("shapley","banzhaf","singleton","fixed_size","random","shuffle","beta_small","beta_large","loo","order2","inverse")

def candidates(model,bank,seen,width,normalization):
    ids=[]; scores=[]
    for lo in range(0,seen.shape[0],128):
        users=np.arange(lo,min(lo+128,seen.shape[0]))
        raw=model.users[users]@model.items.T
        base=normalize(raw,users,normalization)[0]
        experts=bank.scores(users)
        for key,w in FUSION.items():
            if key!="neural" and w:
                base+=w*normalize(experts[key],users,normalization)[0]
        rr,cc=seen[users].nonzero();base[rr,cc]=-np.inf
        top=np.argsort(-base,axis=1,kind="stable")[:,:width]
        values=take(base,top)
        if not np.isfinite(values).all(): raise ValueError("Not enough eligible candidates.")
        ids.append(top);scores.append(values)
    return dict(ids=np.concatenate(ids),score=np.concatenate(scores))

def prepare_view(cand,facets,pref,pairs,meta,seed,width):
    q=dict(ids=cand["ids"][:,:width],rel=relevance(cand["score"][:,:width]))
    q["base"]=np.argsort(-q["rel"],1,kind="stable")[:,:20]
    q["ild"]=slate_ild(take(q["ids"],q["base"]),meta)
    return credit_bank(q,facets,pref,pairs,seed)

def rank(q,rule,policy,meta):
    dose=policy["dose"]
    if rule=="uniform" or dose==0:
        return q["base"].copy()
    bank=q["matched" if policy["matched"] else "raw"]
    c=bank[policy["game"]][rule]
    ix=np.argsort(-(q["rel"]+20*dose*c),1,kind="stable")[:,:20]
    return repair(q["ids"],ix,q["base"],q["ild"],meta,q["rel"],.004)[0]

def select_policy(model,train,val,context,seed,pools=(60,100,150)):
    meta=sparse.csr_matrix(context)
    data=SimpleNamespace(core=train,item_meta=meta,shape=train.shape)
    bank=ExpandedBank(Bank(data))
    facets,pref,_=make_facets(model.items,meta,train,seed+1001,8)
    pairs=pair_preferences(facets,pref,meta.shape[1])
    available=int((train.shape[1]-train.getnnz(1)-val.getnnz(1)).min())
    widths=sorted(set(min(w,available) for w in pools))
    if min(widths)<20:raise ValueError("Too few unseen items")
    c=candidates(model,bank,train,max(widths),train)
    users=np.flatnonzero(val.getnnz(1)>0)
    if len(users)<4:raise ValueError("Need at least four validation users")
    tune_users,probe_users=np.array_split(np.random.default_rng(seed+1710).permutation(users),2)
    def subset(ids):
        mask=np.zeros(val.shape[0],bool);mask[ids]=True
        a=val.multiply(mask[:,None]).tocsr();a.eliminate_zeros()
        return a
    tune,probe=subset(tune_users),subset(probe_users)
    grid={r:[] for r in RULES}
    for w in widths:
        q=prepare_view(c,facets,pref,pairs,meta,seed+1700,w)
        base=take(q["ids"],q["base"])
        baseline=tune_metrics(base,tune,meta)
        probe_base=tune_metrics(base,probe,meta)
        for rule in RULES:
            for game in GAMES:
                for dose in DOSES:
                    for matched in (True,False):
                        p=dict(pool=w,game=game,dose=dose,matched=matched)
                        top=take(q["ids"],rank(q,rule,p,meta))
                        met=tune_metrics(top,tune,meta)
                        if feasible(met,baseline):
                            grid[rule].append(dict(p,validation=met,objective=objective(met),
                                tune_gain=met["ndcg"]-baseline["ndcg"]))
        # The primary must survive a disjoint user probe. Probe is not test.
        for p in grid["shapley"]:
            if p["pool"]==w and p["matched"]:
                pm=tune_metrics(take(q["ids"],rank(q,"shapley",p,meta)),probe,meta)
                p["probe_gain"]=pm["ndcg"]-probe_base["ndcg"]
                p["probe_feasible"]=bool(feasible(pm,probe_base))
    def best(options):
        return max(options,key=lambda p:(p["objective"],-p["dose"],-p["pool"]))
    chosen={r:best([p for p in grid[r] if p["matched"]]) for r in RULES}
    raw={r:best([p for p in grid[r] if not p["matched"]]) for r in RULES}
    approved=[p for p in grid["shapley"] if p["matched"] and p["dose"]>0 and p["tune_gain"]>0 and p.get("probe_gain",0)>0 and p.get("probe_feasible")]
    primary=dict(best(approved),fallback=False) if approved else dict(pool=widths[-1],game="full",dose=0.,matched=True,fallback=True)
    lock=dict(primary=primary,matched_tuned=chosen,raw_tuned=raw,fusion=FUSION,
              tune_users=len(tune_users),probe_users=len(probe_users),
              scope="New integration; validation selection and disjoint validation-user probe; no test-based selection")
    return lock,(bank,facets,pref,pairs,meta)

def apply_policy(model,train,val,lock,state,seed):
    bank,facets,pref,pairs,meta=state
    primary=lock["primary"]
    widths={primary["pool"],*[p["pool"] for p in lock["matched_tuned"].values()],*[p["pool"] for p in lock["raw_tuned"].values()]}
    seen=train.maximum(val)
    cand=candidates(model,bank,seen,max(widths),train)
    q=prepare_view(cand,facets,pref,pairs,meta,seed+1702,primary["pool"])
    orders={"uniform":take(q["ids"],q["base"])}
    for r in RULES:orders[r]=take(q["ids"],rank(q,r,primary,meta))
    for w in sorted(widths):
        z=q if w==primary["pool"] else prepare_view(cand,facets,pref,pairs,meta,seed+1702,w)
        for label,policies in (("matched_tuned",lock["matched_tuned"]),("raw_tuned",lock["raw_tuned"])):
            for r,p in policies.items():
                if p["pool"]==w:
                    orders[label+"_"+r]=take(z["ids"],rank(z,r,p,meta))
    for x in orders.values():
        if np.any(np.diff(np.sort(x,1),1)==0) or np.asarray(seen[np.repeat(np.arange(seen.shape[0]),20),x.ravel()]).any():
            raise ValueError("Invalid locked slate")
    return orders,q
