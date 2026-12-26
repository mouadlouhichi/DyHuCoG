"""V15 history-learned facility coverage and exact coalition-size semivalues.

Inspired by intent diversification, facility-location coverage and Beta
Shapley. Independent implementation, not a reproduction of those papers.
All learned preference parameters use core histories only.
"""
import math
import numpy as np
from tools.slate_game_v10 import unit
from tools.slate_game_v11 import match,centered
from tools.slate_game_v13 import terms,signed_credit,pair_preferences
from tools.slate_residual_v14 import residuals,rank_residual,per_user_ndcg,GRID

RULES=("shapley","singleton","loo","banzhaf","fixed_size","beta_small","beta_large","order2","random","shuffle","inverse")
GAMES=("history50","history100","robust50")
MIX={"history50":.5,"history100":1.,"robust50":.5}

def history_model(core,items,facets,meta_dim,seed,boot=24):
    """User-specific soft intent centroids; cross-user predictive
    shrinkage estimated from random halves of other users' core history.
    Bootstrap history-weight variability is not neural epistemic uncertainty.
    """
    x=unit(items.astype(float));f=facets[:,meta_dim:].astype(float)
    f=f/np.maximum(f.sum(1,keepdims=True),1e-12)
    n,h=core.shape[0],f.shape[1];dim=x.shape[1]
    rng=np.random.default_rng(seed)
    fold=np.zeros(n,int);fold[rng.permutation(n)[n//2:]]=1
    first=np.zeros((n,h));second=np.zeros_like(first)
    cnt=np.zeros_like(first);cent=np.zeros((n,h,dim));draw=np.zeros((n,boot,h))
    for u in range(n):
        ids=core[u].indices
        if not len(ids):
            first[u]=second[u]=cnt[u]=1/h
            draw[u]=1/h
            continue
        p=rng.permutation(ids);cut=max(1,len(p)//2)
        first[u]=f[p[:cut]].mean(0);second[u]=f[p[cut:]].mean(0) if len(p)>cut else first[u]
        cnt[u]=f[ids].sum(0);cent[u]=unit(f[ids].T@x[ids])
        # Bootstrap observed interactions, not fabricated ratings.
        for b in range(boot):
            draw[u,b]=f[rng.choice(ids,size=len(ids),replace=True)].sum(0)
    weights=np.zeros_like(cnt);std=np.zeros_like(cnt);diagnostics=[]
    for g in (0,1):
        tr=fold!=g;te=~tr
        # Positive ridge-regularized co-occurrence transition, learned
        # on disjoint users. Predict second-half intent from first half.
        co=first[tr].T@second[tr]+.5
        transition=co/co.sum(1,keepdims=True)
        pred=first[te]@transition
        baseline=first[te]
        diagnostics.append(dict(fold=g,history_brier=float(np.mean((pred-second[te])**2)),
            empirical_brier=float(np.mean((baseline-second[te])**2))))
        total=cnt[te].sum(1,keepdims=True)
        emp=cnt[te]/np.maximum(total,1e-12)
        prior=emp@transition
        weights[te]=(cnt[te]+4*prior)/(total+4)
        bd=draw[te];empb=bd/np.maximum(bd.sum(2,keepdims=True),1e-12)
        post=(bd+4*(empb@transition))/(bd.sum(2,keepdims=True)+4)
        std[te]=post.std(1,ddof=1)
    globalcent=unit(f.T@x)
    zero=np.linalg.norm(cent,axis=2)<1e-12
    cent=np.where(zero[:,:,None],globalcent[None],cent)
    robust=np.maximum(weights-std,1e-8);robust/=robust.sum(1,keepdims=True)
    return dict(cent=cent,weights=weights,robust=robust,std=std,items=x,
        diagnostics=diagnostics,bootstrap=boot)

def facility_inputs(ids,r,hist,sl,robust=False):
    # Positive cosine, relevance scaling; user prototypes from actual core.
    sim=np.maximum(0,np.einsum("bmd,bfd->bmf",hist["items"][ids],hist["cent"][sl]))
    a=np.clip(sim*r[:,:,None],0,1)
    return a,hist["robust" if robust else "weights"][sl]

def threshold_credit(a,w,k=20,with_curve=False):
    """Max coverage = weighted threshold OR games. Sorted increments
    d_j times OR of top j+1 items. Exact Shapley distributes d_j/(j+1);
    Banzhaf gives d_j/2**j. Fixed-size probabilities are hypergeometric.
    Beta densities are on Bernoulli predecessor inclusion probability t.
    """
    n=a.shape[1];order=np.argsort(-a,axis=1,kind="stable")
    v=np.take_along_axis(a,order,axis=1)
    inc=v-np.concatenate([v[:,1:],np.zeros_like(v[:,:1])],1)
    j=np.arange(n,dtype=float)
    def fixed(s):
        s=min(int(s),n-1);p=np.ones(n)
        for t in range(1,n):
            p[t]=p[t-1]*(n-t-s)/(n-t) if n-t>=s else 0.
        return p
    kernels={"shapley":1/(j+1),"banzhaf":2.**(-j),"singleton":np.ones(n),
        "loo":fixed(n-1),"fixed_size":fixed(k-1),"beta_small":4/(j+4),
        "beta_large":24/((j+1)*(j+2)*(j+3)*(j+4)),"order2":1-.5*j}
    inverse=np.argsort(order,axis=1)
    def allocate(kernel):
        c=np.cumsum((inc*kernel[None,:,None])[:,::-1],axis=1)[:,::-1]
        return np.einsum("bnf,bf->bn",np.take_along_axis(c,inverse,axis=1),w)
    out={key:allocate(v) for key,v in kernels.items()}
    full=np.einsum("bf,bf->b",a.max(1),w)
    err=float(np.max(np.abs(out["shapley"].sum(1)-full)))
    if err>1e-9:raise ArithmeticError("facility efficiency")
    curve=np.stack([allocate(fixed(s)) for s in range(n)],1) if with_curve else None
    return out,err,curve

def product_beta(a,w,alpha,beta):
    # Integer beta density; degree n-1+alpha+beta-2. Exact quadrature.
    from numpy.polynomial.legendre import leggauss
    from scipy.special import beta as bfun
    x,q=leggauss((a.shape[1]+alpha+beta-2+1)//2)
    out=np.zeros(a.shape[:2])
    for t,z in zip((x+1)/2,q/2):
        b=1-t*a;out+=z*t**(alpha-1)*(1-t)**(beta-1)/bfun(alpha,beta)*np.einsum("bnf,bf->bn",a/b,np.prod(b,1)*w)
    return out

def credits(ids,r,facets,pref,pairs,hist,seed,batch=128):
    n,m=ids.shape;rng=np.random.default_rng(seed)
    perm=np.argsort(rng.random((n,m)),1);noise=rng.normal(size=(n,m))
    raw={g:{key:[] for key in RULES} for g in ("anchor",*GAMES)};ref=[];errors=[]
    curves=[]
    for lo in range(0,n,batch):
        sl=slice(lo,min(lo+batch,n));rr=r[sl];pp=tuple(v[sl] for v in pairs)
        aa,ww=terms(ids[sl],rr,facets,pref[sl],pp,"full")
        q0,e0=signed_credit(aa,ww);ref.append(q0["shapley"]);errors.append(float(e0.max()))
        aa,ww=terms(ids[sl],rr,facets,pref[sl],pp,"complement25")
        anchor,er=signed_credit(aa,ww);errors.append(float(er.max()))
        anchor["beta_small"]=product_beta(aa,ww,1,4);anchor["beta_large"]=product_beta(aa,ww,4,1)
        a,w=facility_inputs(ids[sl],rr,hist,sl)
        q,e,curve=threshold_credit(a,w,with_curve=lo==0)
        if curve is not None:
            curves.append(dict(users=len(a),mean_abs_by_size=np.mean(np.abs(curve),axis=(0,2)).tolist(),
                mean_shapley_banzhaf_difference=float(np.mean(np.abs(q["shapley"]-q["banzhaf"])))))
        ar,wr=facility_inputs(ids[sl],rr,hist,sl,True)
        qr,er2,_=threshold_credit(ar,wr)
        errors.extend([e,er2])
        for g in raw:
            if g=="anchor":c=anchor.copy()
            else:
                h=MIX[g];other=qr if g=="robust50" else q
                c={key:(1-h)*anchor[key]+h*other[key] for key in anchor}
            c["random"]=noise[sl]*np.std(c["shapley"],axis=1,keepdims=True)/np.maximum(np.std(noise[sl],axis=1,keepdims=True),1e-12)
            c["shuffle"]=np.take_along_axis(c["shapley"],perm[sl],1);c["inverse"]=-c["shapley"]
            for key in RULES:raw[g][key].append(c[key])
    raw={g:{key:np.concatenate(v) for key,v in q.items()} for g,q in raw.items()}
    ref=np.concatenate(ref);matched={};dose={};me=[]
    for g,q in raw.items():
        matched[g],dose[g],e=match(q,ref);me.append(e)
    return dict(raw=raw,matched=matched,dose=dose,efficiency=max(errors),match_error=max(me),curves=curves)

def diagnostic_v14(q,d,seed,k=20):
    # Replay actual unscreened V14 global probe doses. Not a new outer grid.
    direction,info=residuals(q,"anchor",seed);n=len(q["ids"]);lam=np.full(n,1.5)
    b=rank_residual(q,"anchor",lam,direction["shapley"],np.zeros(n),k)
    y=per_user_ndcg(q["ids"],b,d.probe);valid=np.diff(d.probe.indptr)>0
    result={}
    for key,v in direction.items():
        rows=[]
        for t in GRID:
            ix=rank_residual(q,"anchor",lam,v,np.full(n,t),k)
            diff=(per_user_ndcg(q["ids"],ix,d.probe)-y)[valid]
            rows.append(dict(dose=t,mean=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else 0.,
                changed=float(np.mean(np.any(ix!=b,1)))))
        result[key]=rows
    return dict(stats=info,grid=result,scope="unscreened inner probe only; reconstructed V14 direction")

def self_test():
    from tools.shapley_pruning_v8 import mask_game
    rng=np.random.default_rng(15);a=rng.uniform(0,1,(3,6,4));w=rng.random((3,4));w/=w.sum(1,keepdims=True)
    masks,c,bz=mask_game(6)
    q,e,curve=threshold_credit(a,w,3,True)
    for b in range(len(a)):
        v=np.array([np.max(a[b,np.flatnonzero(s)],axis=0)@w[b] if np.any(s) else 0. for s in masks])
        assert np.allclose(q["shapley"][b],c@v,atol=1e-12)
        assert np.allclose(q["banzhaf"][b],bz@v,atol=1e-12)
        assert np.allclose(q["shapley"][b],curve[b].mean(0),atol=1e-12)
        assert np.allclose(q["fixed_size"][b],curve[b,2],atol=1e-12)
    assert e<1e-12
    print("V15 facility exact Shapley/Banzhaf and coalition-size tests passed")
if __name__=="__main__":self_test()
