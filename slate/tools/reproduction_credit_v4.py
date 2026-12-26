"""Graph interaction credit with a precisely specified conditional game.
Exact masks for LOO/Banzhaf and audits; MC50 for the historical Shapley arm.
Training-only queries, matched rotating player selection, uncertainty controls.
"""
import math
import numpy as np
import torch
from dyhucog.game import game_for, utility, estimate, normalized_weights
from tools.shapley_action_pilot import exact_shapley

CREDITS=("uniform","shapley","shapley_exact","shapley_no_uncertainty","singleton","loo",
         "banzhaf","gradient","popularity","random","shuffle","inverse","attention","owen")

def masks_utility(messages,weights,background,diff,target,players,context,diversity,local_scale):
    n=len(players);masks=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.float64)
    outside=np.ones(len(weights),bool);outside[players]=False
    unit=messages/np.maximum(np.linalg.norm(messages,axis=1,keepdims=True),1e-9)
    w=weights.astype(np.float64);wm=messages*w[:,None];wd=unit*w[:,None]
    num=wm[outside].sum(0)+masks@wm[players]
    mass=w[outside].sum()+masks@w[players]
    div=wd[outside].sum(0)+masks@wd[players]
    return np.asarray(utility(num,mass,background,diff,target,div,context,diversity,local_scale),np.float64)

def self_test():
    rng=np.random.default_rng(5);x=rng.normal(size=(8,4));w=rng.uniform(.5,1.5,8)
    bg=rng.normal(size=4);df=rng.normal(size=(3,4));t=rng.normal(size=4);t/=np.linalg.norm(t)
    players=np.arange(4);v=masks_utility(x,w,bg,df,t,players,.02,.02,.12)
    fn=game_for(x,w,bg,df,t,players,.02,.02,.12)
    p,_,r=estimate(fn,4,rng,exact=True)
    assert np.allclose(p,exact_shapley(v),atol=1e-10)
    assert abs(r)<1e-10
    print("V4 conditional graph masks vs exact permutations passed")

def refresh(model,data,source,seed,epoch,permutations=50,max_players=8,kappa=.4,ema=.5,users=None):
    if source not in CREDITS:raise ValueError(source)
    if not 1<=max_players<=8:raise ValueError("exact audit limit is 8")
    old=model.weight.detach().cpu().numpy().copy()
    if source=="uniform":
        model.set_weights(np.ones_like(old))
        return dict(source=source,visited=0,coverage=0.,efficiency_max=0.,exact_audit=[],weight_std=0.,weight_min=1.,weight_max=1.),np.full(len(old),np.nan),np.full(len(old),np.nan)
    model.eval()
    with torch.no_grad():
        z,aux=model(False);items=z[model.nu:];bg=aux["background"].cpu().numpy()
        msg=model.messages(items).cpu().numpy();item=items.cpu().numpy()
        effective=aux["effective_weight"].cpu().numpy()
    core=data.core;pop=np.asarray(core.sum(0)).ravel()
    w=old.copy();all_phi=np.full(len(w),np.nan);all_se=np.full(len(w),np.nan)
    residual=[];audits=[];visited=0
    user_ids=np.arange(model.nu) if users is None else np.unique(users)
    for u in user_ids:
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,int(u),91]))
        prng=np.random.default_rng(np.random.SeedSequence([seed,epoch,int(u),92]))
        a,b=core.indptr[u:u+2];ids=core.indices[a:b];n=len(ids);p=data.probe[u].indices
        if n<2 or not len(p):continue
        chosen=np.sort(rng.choice(n,min(n,max_players),replace=False))
        p=rng.choice(p,min(len(p),4),replace=False)
        seen=set(data.train[u].indices)
        if len(seen)>=model.ni:continue
        negatives=[]
        while len(negatives)<len(p):
            j=int(rng.integers(model.ni))
            if j not in seen:negatives.append(j)
        diff=item[p]-item[negatives];target=item[p].mean(0);target/=max(np.linalg.norm(target),1e-8)
        ctx=0. if model.ablation=="no_context" else .02
        div=0. if model.ablation=="no_diversity" else .02
        local=effective[a:b].copy();m=len(chosen)
        fn=game_for(msg[ids],local,bg[u],diff,target,chosen,ctx,div,model.local_scale)
        need_exact=source in ("shapley_exact","loo","banzhaf") or len(audits)<8 and source in ("shapley","shapley_no_uncertainty")
        v=masks_utility(msg[ids],local,bg[u],diff,target,chosen,ctx,div,model.local_scale) if need_exact else None
        se=np.zeros(m)
        if source in ("shapley","shapley_no_uncertainty","shuffle","inverse","owen"):
            groups=None
            if source=="owen":
                meta=data.item_meta[ids[chosen]]
                groups=np.array([meta.indices[meta.indptr[i]] if meta.indptr[i+1]>meta.indptr[i] else -1 for i in range(m)])
            phi,se,r=estimate(fn,m,rng,permutations,groups)
            residual.append(abs(r))
            if v is not None:
                exact=exact_shapley(v)
                audits.append(dict(user=int(u),players=m,mae=float(np.abs(phi-exact).mean()),
                                   mc_coverage=float(np.mean(np.abs(phi-exact)<=1.96*se+1e-12))))
        elif source=="shapley_exact":
            phi=exact_shapley(v);residual.append(abs(phi.sum()-(v[-1]-v[0])))
        elif source=="loo":phi=v[-1]-v[(len(v)-1)^(1<<np.arange(m))]
        elif source=="banzhaf":
            phi=np.array([np.mean([v[s|(1<<i)]-v[s] for s in range(1<<m) if not s&(1<<i)]) for i in range(m)])
        elif source=="singleton":
            vals=fn(np.arange(m)[:,None]);phi=vals[:,1]-vals[:,0]
        elif source=="gradient":
            pool=np.average(msg[ids],axis=0,weights=local)
            margin=(bg[u]+model.local_scale*pool)@diff.T
            g=(1/(1+np.exp(np.clip(margin,-60,60))))@diff/len(diff)
            phi=model.local_scale*(msg[ids[chosen]]-pool)@g*local[chosen]/local.sum()
        elif source=="attention":
            query=bg[u]/max(np.linalg.norm(bg[u]),1e-8)
            phi=(msg[ids[chosen]]@query)/(np.linalg.norm(msg[ids[chosen]],axis=1)+1e-8)
        elif source=="popularity":phi=np.log1p(pop[ids[chosen]])
        elif source=="random":phi=prng.normal(size=m)
        else:raise ValueError(source)
        if source=="shuffle":
            ix=prng.permutation(m);phi=phi[ix];se=se[ix]
        elif source=="inverse":phi=-phi
        all_phi[a+chosen]=phi;all_se[a+chosen]=se;visited+=m
        used_se=np.zeros_like(se) if source=="shapley_no_uncertainty" else se
        new=normalized_weights(phi,used_se,kappa,"centered")
        w[a+chosen]=ema*old[a+chosen]+(1-ema)*new
        w[a:b]/=w[a:b].mean()
    model.set_weights(w)
    return dict(source=source,query_scope="disjoint inner-training probe",visited=visited,coverage=visited/max(len(w),1),
                users_requested=len(user_ids),efficiency_max=max(residual,default=None),exact_audit=audits,
                weight_std=float(w.std()),weight_min=float(w.min()),weight_max=float(w.max())),all_phi,all_se
if __name__=="__main__":self_test()
