"""V14 residual intervention: separate exact credit from learned policy.

The residual is the part of Shapley not linearly explained by relevance,
Banzhaf and fixed-size marginal credit within the same candidate pool.
SVD projection is label-free. Never inflate small Shapley residuals to
full-credit magnitude. Other residual directions are dose matched to it.
"""
import numpy as np
from tools.slate_game_v13 import self_test as old_test
from tools.slate_game_v11 import centered
from tools.slate_game_v12 import repair

RULES=("shapley","loo","singleton","order2","banzhaf","fixed_size","random","shuffle","inverse")
GRID=(0.,.5,1.,2.)

def project(x,base):
    x=centered(x)
    a=np.stack([centered(v) for v in base],axis=2)
    u,s,_=np.linalg.svd(a,full_matrices=False)
    u=u*(s[:,None,:]>np.maximum(s[:,:1,None]*1e-8,1e-12).transpose(0,2,1))
    return x-np.einsum("bnf,bf->bn",u,np.einsum("bnf,bn->bf",u,x))

def residuals(q,game,seed):
    c=q["matched"][game];r=q["rel"]
    common=[r,c["banzhaf"],c["fixed_size"]]
    sh=project(c["shapley"],common)
    others={key:project(c[key],common) for key in ("loo","singleton","order2")}
    others["banzhaf"]=project(c["banzhaf"],[r,c["shapley"],c["fixed_size"]])
    others["fixed_size"]=project(c["fixed_size"],[r,c["shapley"],c["banzhaf"]])
    rng=np.random.default_rng(seed)
    others["random"]=project(rng.normal(size=sh.shape),common)
    others["shuffle"]=project(np.take_along_axis(sh,np.argsort(rng.random(sh.shape),axis=1),axis=1),common)
    others["inverse"]=-sh
    rms=lambda x:np.sqrt(np.mean(x*x,1))
    size=rms(sh);active=size>1e-12
    for v in others.values():active &= rms(v)>1e-12
    target=size*active
    out={"shapley":sh*active[:,None]}
    for key,v in others.items():out[key]=v*(target/np.maximum(rms(v),1e-12))[:,None]
    error=max(float(np.max(np.abs(rms(v)-target))) for v in out.values())
    if error>1e-10:raise ArithmeticError("residual RMS mismatch")
    base=rms(c["shapley"])
    return out,dict(eligible=int(active.sum()),relative_rms_mean=float(np.mean(target/np.maximum(base,1e-12))),
        residual_rms_mean=float(target.mean()),rms_error=error,
        shapley_banzhaf_cosine=float(np.mean(np.sum(c["shapley"]*c["banzhaf"],1)/np.maximum(np.linalg.norm(c["shapley"],axis=1)*np.linalg.norm(c["banzhaf"],axis=1),1e-12))))

def per_user_ndcg(ids,ix,target):
    n,k=ix.shape;top=np.take_along_axis(ids,ix,1)
    hits=np.asarray(target[np.repeat(np.arange(n),k),top.ravel()]).reshape(n,k)>0
    disc=1/np.log2(np.arange(2,k+2));count=np.diff(target.indptr)
    return (hits*disc).sum(1)/np.maximum(np.cumsum(disc)[np.maximum(np.minimum(k,count)-1,0)],1e-12)

def rank_residual(q,game,lam,direction,strength,k):
    c=q["matched"][game]["shapley"]
    score=q["rel"]+k*lam[:,None]*(c+strength[:,None]*direction)
    return np.argsort(-score,axis=1,kind="stable")[:,:k]

def learn_schedule(gains,groups,fold,eligible,min_users=80):
    """Two-fold user cross-fit. Fit each group on other-fold probe users.
    Conservative normal lower bound with Bonferroni across three nonzero
    doses and four groups (z=2.87). Screening only, not calibrated user
    uncertainty or independent confirmation. Zero fallback when no signal.
    """
    n=len(groups);schedule=np.zeros(n);records=[]
    for f in (0,1):
        for g in range(4):
            train=(fold!=f)&(groups==g)&eligible
            hold=(fold==f)&(groups==g)
            rows=[]
            for j,t in enumerate(GRID):
                x=gains[j,train];mean=float(x.mean()) if len(x) else 0.
                se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.
                lower=mean-2.87*se
                rows.append(dict(strength=t,n=len(x),mean=mean,lower=lower))
            viable=[r for r in rows[1:] if r["n"]>=min_users and r["lower"]>0]
            pick=max(viable,key=lambda r:(r["lower"],-r["strength"]))["strength"] if viable else 0.
            schedule[hold]=pick
            records.append(dict(fold=f,group=g,selected=pick,grid=rows))
    return schedule,records

def calibrate(cached,game,lam,groups,d,seed,k,ild_budget,measure,feasible,objective):
    n=len(groups);fold=np.zeros(n,int);fold[np.random.default_rng(seed).permutation(n)[n//2:]]=1
    data={};diag={};pure={}
    for i,name in enumerate(("probe","tune","outer")):
        q=cached[name];directions,stats=residuals(q,game,seed+10+i)
        data[name]=directions;diag[name]=stats
        pure[name]=rank_residual(q,game,lam,directions["shapley"],np.zeros(n),k)
    probe=cached["probe"];valid=np.diff(d.probe.indptr)>0
    baseline=per_user_ndcg(probe["ids"],pure["probe"],d.probe)
    tune=cached["tune"];valid_t=np.diff(d.val.indptr)>0
    def repaired(name,rule,strength):
        q=cached[name];ix=rank_residual(q,game,lam,data[name][rule],strength,k)
        return repair(q["ids"],ix,q["base"],q["base_ild"],d.item_meta,q["rel"],ild_budget)
    tbase,_=repaired("tune","shapley",np.zeros(n))
    tm=measure("tune",tbase);ub=measure("tune",tune["base"])
    trows=per_user_ndcg(tune["ids"],tbase,d.val)
    # Same training grid, screening and independent tune selection for
    # all residual methods. Only nonzero policies with positive OOF probe
    # transfer and positive gain in BOTH inner tune folds can be deployed.
    plans={};cal={}
    for rule in RULES:
        gains=np.stack([per_user_ndcg(probe["ids"],rank_residual(probe,game,lam,data["probe"][rule],np.full(n,t),k),d.probe)-baseline for t in GRID])
        schedule,records=learn_schedule(gains,groups,fold,valid)
        ix=rank_residual(probe,game,lam,data["probe"][rule],schedule,k)
        oof=per_user_ndcg(probe["ids"],ix,d.probe)-baseline
        probe_gain=float(oof[valid].mean()) if valid.any() else 0.
        grid=[]
        for mult in (0.,.5,1.):
            dose=schedule*mult
            ti,rep=repaired("tune",rule,dose)
            met=measure("tune",ti);delta=per_user_ndcg(tune["ids"],ti,d.val)-trows
            fgs=[float(delta[(fold==f)&valid_t].mean()) for f in (0,1) if np.any((fold==f)&valid_t)]
            enabled=mult>0 and np.any(dose>0)
            ok=(not enabled) or (probe_gain>0 and len(fgs)==2 and min(fgs)>0 and feasible(met,ub) and feasible(met,tm) and met["ndcg"]>tm["ndcg"])
            score=objective(met)-.25*(max(fgs)-min(fgs)) if fgs else objective(met)
            grid.append(dict(mult=mult,feasible=bool(ok),objective=score,metrics=met,fold_gains=fgs,repair=rep))
        best=max([x for x in grid if x["feasible"]],key=lambda x:(x["objective"],-x["mult"]))
        plans[rule]=schedule*best["mult"]
        cal[rule]=dict(probe_oof_gain=probe_gain,probe_screen=records,grid=grid,selected=best,
            active_users=int(np.count_nonzero(plans[rule])))
    common=plans["shapley"];orders={};repairs={}
    for rule in RULES:
        orders["residual_"+rule],repairs["residual_"+rule]=repaired("outer",rule,common)
        orders["residual_tuned_"+rule],repairs["residual_tuned_"+rule]=repaired("outer",rule,plans[rule])
    # Diagnostic dose sweep is evaluated on probe only. Do not expose an
    # outer grid or choose a replacement after inspecting outer labels.
    return orders,repairs,dict(scope="cross-fitted group transfer screening; not calibrated epistemic uncertainty",
        diagnostics=diag,calibration=cal,active_users=int(np.count_nonzero(common)),mean_strength=float(common.mean()),
        primary="residual_shapley",fallback=bool(not np.any(common)),base="pure exact-credit V13 policy")

def self_test():
    old_test()
    rng=np.random.default_rng(14);n,m=12,24
    a,b,c,e=[rng.normal(size=(n,m)) for _ in range(4)]
    v=project(a+b+c,[a,b])
    assert np.max(np.abs(np.sum(v*centered(a),1)))<1e-10
    assert np.max(np.abs(np.sum(v*centered(b),1)))<1e-10
    assert np.allclose(project(a,[a,b]),0,atol=1e-10)
    q={"rel":a,"matched":{"full":{k:rng.normal(size=(n,m)) for k in ("shapley","banzhaf","fixed_size","loo","singleton","order2")}}}
    out,diag=residuals(q,"full",14)
    assert diag["rms_error"]<1e-10 and np.allclose(out["shapley"],-out["inverse"])
    gains=np.zeros((len(GRID),400));groups=np.zeros(400,int);fold=np.arange(400)%2
    schedule,_=learn_schedule(gains,groups,fold,np.ones(400,bool))
    assert not schedule.any()
    gains[2]=.01
    schedule,_=learn_schedule(gains,groups,fold,np.ones(400,bool))
    assert np.all(schedule==1.)
    print("V14 residual projection, equal RMS and conservative screen tests passed")
if __name__=="__main__":self_test()
