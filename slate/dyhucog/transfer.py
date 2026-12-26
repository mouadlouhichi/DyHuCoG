"""Exact paired-transfer game on disjoint training probes.

Players are disjoint, directed transfers of mass between two history edges.
The conditional local scorer is evaluated with the global encoder fixed.
No validation or test labels are used. Control policies share pairs and utility.
"""
import math
import numpy as np
import torch

def exact_shapley(values,n):
    values=np.asarray(values,dtype=np.float64)
    if values.shape!=(1<<n,) or n<1:raise ValueError("invalid coalition table")
    phi=np.zeros(n)
    for j in range(n):
        bit=1<<j
        for s in range(1<<n):
            if not s&bit:
                k=s.bit_count()
                phi[j]+=(values[s|bit]-values[s])/(n*math.comb(n-1,k))
    return phi

def transfer_table(messages,raw,gate,background,diff,pairs,amount,scale):
    """Raw mass-conserving transfer; attention interpolation exactly as pool()."""
    messages=np.asarray(messages,dtype=np.float64);raw=np.asarray(raw,dtype=np.float64)
    gate=np.asarray(gate,dtype=np.float64);pairs=np.asarray(pairs);amount=np.asarray(amount)
    effective=1+gate*(raw-1)
    baseline=effective@messages;mass=effective.sum()
    a,b=pairs.T
    delta=amount[:,None]*(gate[a,None]*messages[a]-gate[b,None]*messages[b])
    dm=amount*(gate[a]-gate[b])
    n=len(pairs)
    bits=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.float64)
    pool=(baseline+bits@delta)/(mass+bits@dm)[:,None]
    margins=(background+scale*pool)@diff.T
    values=-np.logaddexp(0,-margins).mean(1)
    grad=(1/(1+np.exp(np.clip(margins[0],-60,60))))@diff/len(diff)
    derivative=scale*((delta-dm[:,None]*pool[0])/mass)@grad
    return values,derivative

def refresh_transfer(model,data,source,seed,epoch,max_players=12,kappa=.8,ema=.35):
    if source not in ("uniform","shapley","singleton","gradient","random","shuffle","inverse","popularity","attention"):
        raise ValueError("Unsupported paired transfer control")
    if data.probe.nnz==0:raise ValueError("Paired transfer needs disjoint training probes")
    model.eval()
    with torch.no_grad():
        z,aux=model(False);items=z[model.nu:].cpu().numpy()
        msg=model.messages(z[model.nu:]).cpu().numpy()
        bg=aux["background"].cpu().numpy();gate=aux["edge_gate"].cpu().numpy()
    core=data.core;old=model.weight.detach().cpu().numpy().copy()
    new=old.copy();phi=np.full(len(old),np.nan);se=np.full(len(old),np.nan)
    pop=np.asarray(core.sum(0)).ravel();res=[];deltas=[];interactions=[];pair_count=0
    for u in range(model.nu):
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,u,701]))
        control=np.random.default_rng(np.random.SeedSequence([seed,epoch,u,702]))
        a,b=core.indptr[u:u+2];ids=core.indices[a:b];n=len(ids)
        probes=data.probe[u].indices
        if n<2 or len(probes)==0:continue
        count=min(6,max_players//2,n//2)
        if count<1:continue
        chosen=rng.choice(n,2*count,replace=False)
        chosen=chosen[np.argsort(pop[ids[chosen]],kind="stable")]
        pairs=chosen.reshape(-1,2)
        reverse=rng.random(count)<.5;pairs[reverse]=pairs[reverse,::-1]
        p=rng.choice(probes,min(4,len(probes)),replace=False)
        seen=data.train[u].indices
        pool=np.setdiff1d(np.arange(model.ni),seen,assume_unique=True)
        # Shared, training-unseen hard candidates from the frozen conditional score.
        candidates=rng.choice(pool,(len(p),16),replace=True)
        user=z[u].detach().cpu().numpy()
        negatives=candidates[np.arange(len(p)),(items[candidates]@user).argmax(1)]
        diff=items[p]-items[negatives]
        raw=old[a:b].astype(np.float64)
        # Retain a floor and ceiling on raw weights, and preserve mass exactly.
        aa,bb=pairs.T
        amount=.25*np.minimum.reduce([raw[aa]-.25,raw[bb]-.25,2.5-raw[aa],2.5-raw[bb]]).clip(min=0)
        values,gradient=transfer_table(msg[ids],raw,gate[a:b],bg[u],diff,pairs,amount,model.local_scale)
        exact=exact_shapley(values,count)
        res.append(abs(exact.sum()-(values[-1]-values[0])))
        singleton=values[1<<np.arange(count)]-values[0]
        interactions.append(float(np.abs(exact-singleton).sum()/max(np.abs(exact).sum(),1e-12)))
        if source=="shapley":credit=exact
        elif source=="singleton":credit=values[1<<np.arange(count)]-values[0]
        elif source=="gradient":credit=gradient
        elif source=="inverse":credit=-exact
        elif source=="shuffle":credit=control.permutation(exact)
        elif source=="popularity":credit=np.log1p(pop[ids[aa]])-np.log1p(pop[ids[bb]])
        elif source=="attention":credit=(msg[ids[aa]]-msg[ids[bb]])@bg[u]
        elif source=="random":credit=control.normal(size=count)
        else:credit=np.zeros(count)
        # Credit magnitude is normalized within the sampled game, not by test performance.
        norm=np.sqrt(np.mean(credit**2))
        strength=np.tanh(credit/max(norm,1e-10))*min(kappa,1.)*(1-ema)
        change=amount*strength
        proposed=raw.copy();proposed[aa]+=change;proposed[bb]-=change
        if not np.isclose(proposed.sum(),raw.sum(),atol=1e-6):raise AssertionError("mass not preserved")
        new[a:b]=proposed
        phi[a+aa]=credit;phi[a+bb]=-credit;se[a+chosen]=0.
        pair_count+=count;deltas.append(float(np.abs(change).mean()))
    model.set_weights(new if source!="uniform" else np.ones_like(new))
    actual=model.weight.detach().cpu().numpy()
    return dict(query_scope="disjoint-training-probe",game="exact-paired-transfer",visited=int(np.isfinite(phi).sum()),
                coverage=float(np.isfinite(phi).mean()),pairs=pair_count,efficiency_max=max(res,default=None),
                weight_std=float(actual.std()),weight_min=float(actual.min()),weight_max=float(actual.max()),
                mean_abs_transfer=float(np.mean(deltas)) if deltas else 0.,mean_interaction_share=float(np.mean(interactions)) if interactions else 0.),phi,se
