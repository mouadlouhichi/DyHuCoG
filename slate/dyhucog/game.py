"""Conditional local-history game. Global encoder and non-player history remain fixed.
Attribution is not a claim about retraining or exact whole-graph counterfactuals.
"""
import itertools
import math
import numpy as np
import torch

CREDITS=("uniform","shapley","owen","singleton","gradient","popularity","random","shuffle","inverse","attention")
def utility(numer,mass,background,diff,target,div_numer,context=.02,diversity=.02,local_scale=.2):
    pool=numer/np.maximum(mass[...,None],1e-9)
    divpool=div_numer/np.maximum(mass[...,None],1e-9)
    margin=(background+local_scale*pool)@diff.T
    rank=-np.logaddexp(0,-margin).mean(-1)
    coherence=(pool@target)/(np.linalg.norm(pool,axis=-1)+1e-8)
    diversity_score=np.maximum(0,1-(divpool**2).sum(-1))
    return rank+context*coherence+diversity*diversity_score*(mass>0)

def estimate(value,n,rng,permutations=50,groups=None,exact=False):
    if n==0:raise ValueError("empty game")
    if exact and n>8:raise ValueError("exact game capped at 8 players")
    if exact: orders=np.array(list(itertools.permutations(range(n))))
    elif groups is None:orders=np.array([rng.permutation(n) for _ in range(permutations)])
    else:
        labels=np.unique(groups)
        orders=np.array([np.concatenate([rng.permutation(np.flatnonzero(groups==g)) for g in rng.permutation(labels)]) for _ in range(permutations)])
    vals=value(orders)
    marginal=np.diff(vals,axis=1)
    contrib=np.zeros_like(marginal)
    np.put_along_axis(contrib,orders,marginal,axis=1)
    phi=contrib.mean(0); se=contrib.std(0,ddof=1)/np.sqrt(len(orders)) if len(orders)>1 else np.zeros(n)
    residual=float(phi.sum()-(vals[0,-1]-vals[0,0]))
    return phi,se,residual

def game_for(messages,weights,background,diff,target,players,context=.02,diversity=.02,local_scale=.2):
    unit=messages/np.maximum(np.linalg.norm(messages,axis=1,keepdims=True),1e-9)
    weighted=messages*weights[:,None]; dw=unit*weights[:,None]
    outside=np.ones(len(weights),bool);outside[players]=False
    bn=weighted[outside].sum(0); bm=weights[outside].sum();bd=dw[outside].sum(0)
    def values(orders):
        chosen=players[orders]
        sh=orders.shape[:-1]+(1,weighted.shape[-1])
        numer=np.concatenate((np.broadcast_to(bn,sh),bn+np.cumsum(weighted[chosen],axis=-2)),axis=-2)
        mass=np.concatenate((np.full(orders.shape[:-1]+(1,),bm),bm+np.cumsum(weights[chosen],axis=-1)),axis=-1)
        divnum=np.concatenate((np.broadcast_to(bd,sh),bd+np.cumsum(dw[chosen],axis=-2)),axis=-2)
        return utility(numer,mass,background,diff,target,divnum,context,diversity,local_scale)
    return values

def normalized_weights(credit,uncertainty,kappa=.4,transform="v1"):
    scale=max(float(np.std(credit)),1e-8)
    signal=credit-np.mean(credit) if transform=="centered" else credit
    reliability=np.abs(signal)/(np.abs(signal)+uncertainty+1e-8)
    w=np.exp(kappa*reliability*np.tanh((credit-np.mean(credit))/scale))
    return w/w.mean()

def refresh(model,data,source,seed,epoch,permutations=50,max_players=12,kappa=.4,ema=.5,training_query=False):
    model.eval()
    with torch.no_grad():
        z,aux=model(False); items=z[model.nu:]; bg=aux["background"].cpu().numpy()
        msg=model.messages(items).cpu().numpy()
        item=items.cpu().numpy();effective=aux["effective_weight"].cpu().numpy()
    
    core=data.core; old=model.weight.detach().cpu().numpy().copy()
    w=old.copy(); all_phi=np.full(len(w),np.nan); all_se=np.full(len(w),np.nan);visited=0;res=[]; audits=[]
    pop=np.asarray(core.sum(0)).ravel()
    for u in range(model.nu):
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,u,91])); policy_rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,u,92]))
        a,b=core.indptr[u:u+2]; ids=core.indices[a:b]; n=len(ids)
        p=data.probe.indices[data.probe.indptr[u]:data.probe.indptr[u+1]]
        local_weights=effective[a:b].copy()
        available=np.arange(n)
        if training_query:
            # Full-training benchmark: rotating in-sample query, removed from the
            # conditional local pool. The fixed global encoder has seen the query.
            # This is NOT disjoint-probe attribution or whole-graph leave-out.
            if n<3:continue
            query=np.sort(rng.choice(n,min(4,max(1,n//5),n-2),replace=False))
            p=ids[query]
            local_weights[query]=0.
            available=np.setdiff1d(available,query,assume_unique=True)
        if len(p)==0 or len(available)<2:continue
        # Rotate coverage without looking at validation or test.
        chosen=np.sort(rng.choice(available,min(len(available),max_players),replace=False))
        p=rng.choice(p,min(len(p),4),replace=False)
        seen=set(data.train.indices[data.train.indptr[u]:data.train.indptr[u+1]])
        negatives=[]
        while len(negatives)<len(p):
            j=int(rng.integers(model.ni))
            if j not in seen:negatives.append(j)
        diff=item[p]-item[negatives];target=item[p].mean(0);target/=max(np.linalg.norm(target),1e-8)
        values=game_for(msg[ids],local_weights,bg[u],diff,target,chosen,
                        context=0 if training_query or model.ablation=="no_context" else .02,diversity=0 if training_query or model.ablation=="no_diversity" else .02,local_scale=model.local_scale)
        groups=None
        if source=="owen":
            meta=data.item_meta[ids[chosen]]
            groups=np.array([meta.indices[meta.indptr[i]] if meta.indptr[i+1]>meta.indptr[i] else -1 for i in range(len(chosen))])
            if not data.item_meta.shape[1]:groups=np.floor(np.log2(1+pop[ids[chosen]])).astype(int)
        if source in ("shapley","owen","shuffle","inverse"):
            phi,se,r=estimate(values,len(chosen),rng,permutations,groups)
            res.append(abs(r))
        elif source=="singleton":
            y=values(np.arange(len(chosen))[:,None]);phi=y[:,1]-y[:,0];se=np.zeros_like(phi)
        elif source=="gradient":
            # Derivative of ranking-only utility w.r.t. each log edge weight at the full coalition.
            pool=np.average(msg[ids],axis=0,weights=local_weights)
            margin=(bg[u]+model.local_scale*pool)@diff.T
            grad=(1/(1+np.exp(np.clip(margin,-60,60))))@diff/len(diff)
            phi=model.local_scale*(msg[ids[chosen]]-pool)@grad*local_weights[chosen]/local_weights.sum()
            se=np.zeros_like(phi)
        elif source=="attention":
            # Query-key compatibility from the current encoder, no coalition marginal.
            query=bg[u]/max(np.linalg.norm(bg[u]),1e-8)
            phi=(msg[ids[chosen]]@query)/(np.linalg.norm(msg[ids[chosen]],axis=1)+1e-8);se=np.zeros_like(phi)
        elif source=="popularity":phi=np.log1p(pop[ids[chosen]]);se=np.zeros_like(phi)
        elif source=="uniform":phi=np.zeros(len(chosen));se=np.zeros_like(phi)
        elif source=="random":phi=policy_rng.normal(size=len(chosen));se=np.zeros_like(phi)
        else:raise ValueError(source)
        if source=="shuffle":
            ix=policy_rng.permutation(len(phi));phi=phi[ix];se=se[ix]
        elif source=="inverse":phi=-phi
        all_phi[a+chosen]=phi;all_se[a+chosen]=se;visited+=len(chosen)
        new=normalized_weights(phi,se,kappa,model.credit_transform)
        w[a+chosen]=ema*old[a+chosen]+(1-ema)*new
        w[a:b]/=w[a:b].mean()
        if source=="shapley" and len(audits)<8 and len(chosen)<=6:
            exact,_,_=estimate(values,len(chosen),rng,exact=True)
            audits.append({"user":u,"players":len(chosen),"mae":float(np.abs(phi-exact).mean()),"mse":float(((phi-exact)**2).mean())})
    model.set_weights(w if source!="uniform" else np.ones_like(w))
    return {"query_scope":"training-in-sample-local-exclusion" if training_query else "disjoint-training-probe","visited":visited,"coverage":visited/max(len(w),1),"efficiency_max":max(res,default=None),"exact_audit":audits,
            "weight_std":float(w.std()),"weight_min":float(w.min()),"weight_max":float(w.max()),
            "mean_abs_credit":float(np.nanmean(np.abs(all_phi))) if visited else None},all_phi,all_se
