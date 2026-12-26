"""V10: exact personalized cooperative slate games (no neural updates).

v(S)=sum relevance + lambda*K*sum_f w_f*(1-prod_{i in S}(1-a_if)).
Shapley coverage term integrates a_if prod_{j!=i}(1-t*a_jf) over t in [0,1].
Gauss-Legendre with ceil(n/2) nodes integrates the polynomial exactly in
real arithmetic. Numerical error is checked. A_i are relevance-scaled
facet memberships, NOT calibrated probabilities of real user satisfaction.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from functools import lru_cache

RULES=("shapley","singleton","loo","banzhaf","shuffle","random","inverse","greedy","mmr","order2")
STATIC=("shapley","singleton","loo","banzhaf","shuffle","random","inverse","order2")

@lru_cache(None)
def nodes(n):
    x,w=leggauss((n+1)//2)
    return (x+1)/2,w/2

def value(a,w,subset=None):
    if subset is not None:a=a[subset]
    return float((1-np.prod(1-a,axis=0))@w)

def credit(a,w):
    """Batched exact Shapley for product coverage, a: (B,N,F)."""
    a=np.asarray(a,np.float64);w=np.asarray(w,np.float64)
    if a.ndim!=3 or w.shape!=(a.shape[0],a.shape[2]):raise ValueError("game dimensions")
    if not np.all((a>=0)&(a<1)) or not np.all(w>=0):raise ValueError("invalid coverage game")
    n=a.shape[1];phi=np.zeros(a.shape[:2],np.float64)
    for t,q in zip(*nodes(n)):
        terms=1-t*a;total=np.prod(terms,axis=1)
        phi+=q*np.einsum("bnf,bf->bn",a/terms,total*w)
    single=np.einsum("bnf,bf->bn",a,w)
    def marginal(t):
        terms=1-t*a
        return np.einsum("bnf,bf->bn",a/terms,np.prod(terms,axis=1)*w)
    # Harsanyi truncation at order 2. Higher orders are not artificially
    # removed from the actual utility or the other policy objectives.
    second=-.5*np.einsum("bnf,bf->bn",a*(a.sum(1,keepdims=True)-a),w)
    full=np.einsum("bf,bf->b",1-np.prod(1-a,axis=1),w)
    err=np.abs(phi.sum(1)-full)
    if np.max(err,initial=0)>1e-9:raise ArithmeticError("Shapley efficiency")
    return dict(shapley=phi,singleton=single,loo=marginal(1.),banzhaf=marginal(.5),order2=single+second),err

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def make_facets(items,meta,core,seed,clusters=8):
    # Deterministic global latent intents from CORE-trained representations;
    # genre metadata is optional and never derived from held relevance.
    x=unit(items.astype(np.float64));k=min(clusters,len(x))
    rng=np.random.default_rng(seed);c=x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(12):
        ix=np.argmax(x@c.T,axis=1)
        for j in range(k):
            if np.any(ix==j):c[j]=unit(x[ix==j].mean(0))
    sim=x@c.T;soft=np.exp(6*(sim-sim.max(1,keepdims=True)));soft/=soft.sum(1,keepdims=True)
    m=meta.toarray().astype(float)
    if m.shape[1]:
        m=np.maximum(m,0)
        m/=np.maximum(m.sum(1,keepdims=True),1)
        f=np.column_stack([m,soft])
    else:f=soft
    # Each family receives a bounded prior mass; user preferences come
    # exclusively from the actual core interactions.
    pref=np.asarray(core@f)+.5
    if m.shape[1]:
        g=m.shape[1]
        pref[:,:g]=.5*pref[:,:g]/pref[:,:g].sum(1,keepdims=True)
        pref[:,g:]=.5*pref[:,g:]/pref[:,g:].sum(1,keepdims=True)
    else:pref/=pref.sum(1,keepdims=True)
    return f,pref,x

def relevance(score):
    lo=score.min(1,keepdims=True);hi=score.max(1,keepdims=True)
    return (score-lo)/np.maximum(hi-lo,1e-8)

def game_inputs(ids,rel,facets,pref):
    # Preserve an item with several facets as several possible coverage
    # contributions. Relevance bounds the saturation rate.
    return np.clip(.85*rel[:,:,None]*facets[ids],0,.85),pref

def static_credits(ids,rel,facets,pref,seed,batch=128):
    output={k:[] for k in STATIC};errs=[]
    rng=np.random.default_rng(seed)
    for i in range(0,len(ids),batch):
        sl=slice(i,i+batch)
        a,w=game_inputs(ids[sl],rel[sl],facets,pref[sl])
        c,e=credit(a,w)
        # Negative controls preserve the exact score distribution per user.
        perm=np.argsort(rng.random(c["shapley"].shape),axis=1)
        c["shuffle"]=np.take_along_axis(c["shapley"],perm,axis=1)
        noise=rng.normal(size=perm.shape);noise-=noise.mean(1,keepdims=True)
        c["random"]=c["shapley"].mean(1,keepdims=True)+noise/np.maximum(noise.std(1,keepdims=True),1e-12)*c["shapley"].std(1,keepdims=True)
        c["inverse"]=2*c["shapley"].mean(1,keepdims=True)-c["shapley"]
        for k in STATIC:output[k].append(c[k])
        errs.extend(e.tolist())
    return {k:np.concatenate(v) for k,v in output.items()},max(errs)

def interaction_audit(ids,rel,facets,pref,seed,limit=256):
    """Absolute Harsanyi mass by order on a fixed sampled cohort.
    Product coverage has same-sign dividends within each order. The
    elementary symmetric sums compute their total mass without 2**N masks.
    This describes the coverage game, not realized predictive improvement.
    """
    rng=np.random.default_rng(seed);u=rng.choice(len(ids),min(limit,len(ids)),replace=False)
    a,w=game_inputs(ids[u],rel[u],facets,pref[u])
    n=a.shape[1];coef=np.zeros((len(u),n+1,a.shape[2]),float);coef[:,0]=1
    for j in range(n):
        coef[:,1:j+2]+=coef[:,:j+1]*a[:,j:j+1]
    mass=np.einsum("bnf,bf->bn",coef[:,1:],w)
    frac=mass/np.maximum(mass.sum(1,keepdims=True),1e-15)
    return dict(users=len(u),mean_order_fraction=frac.mean(0).tolist(),
        mean_first=float(frac[:,0].mean()),mean_second=float(frac[:,1].mean()),
        mean_higher=float(frac[:,2:].sum(1).mean()),
        note="absolute dividends can cancel; coverage term only")

def rank_static(rel,c,lam,k):
    return np.argsort(-(rel+lam*k*c),axis=1,kind="stable")[:,:k]

def rank_dynamic(ids,rel,facets,pref,items,lam,k,kind,batch=128):
    result=[]
    for i in range(0,len(ids),batch):
        sl=slice(i,i+batch);r=rel[sl];ii=ids[sl]
        a,w=game_inputs(ii,r,facets,pref[sl])
        remaining=np.ones(r.shape,bool);product=np.ones(w.shape);redund=np.zeros(r.shape)
        selected=[];rows=np.arange(len(r))
        if kind=="mmr":sim=items[ii]@items[ii].transpose(0,2,1)
        for _ in range(k):
            if kind=="greedy":score=r+lam*k*np.einsum("bnf,bf->bn",a,product*w)
            elif kind=="mmr":score=r-lam*np.maximum(redund,0)
            else:raise ValueError(kind)
            j=np.argmax(np.where(remaining,score,-np.inf),axis=1)
            selected.append(j);remaining[rows,j]=False
            if kind=="greedy":product*=1-a[rows,j]
            else:redund=np.maximum(redund,sim[rows,:,j])
        result.append(np.stack(selected,1))
    return np.concatenate(result)

def self_test():
    from tools.shapley_pruning_v8 import mask_game
    rng=np.random.default_rng(10);a=rng.uniform(0,.8,size=(6,4));w=rng.random(4);w/=w.sum()
    m,c,bz=mask_game(len(a))
    v=np.array([value(a,w,np.flatnonzero(s)) for s in m])
    out,e=credit(a[None],w[None])
    assert np.allclose(out["shapley"][0],c@v,atol=1e-12)
    assert np.allclose(out["banzhaf"][0],bz@v,atol=1e-12)
    assert e[0]<1e-12
    assert np.allclose(out["singleton"][0],v[1<<np.arange(len(a))])
    assert np.allclose(out["loo"][0],v[-1]-v[(len(v)-1)^(1<<np.arange(len(a)))])
    a=np.zeros((2,40,8));a[:,:,0]=.5;w=np.ones((2,8))/8
    q,e=credit(a,w)
    assert np.allclose(q["shapley"],q["shapley"][:,:1]) and np.max(e)<1e-12
    print("V10 exact polynomial Shapley, brute-force Banzhaf, symmetry and efficiency tests passed")
if __name__=="__main__":self_test()
