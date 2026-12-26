"""Overlapping-interest coalition scorer. No test labels or training side effects."""
import math
import numpy as np

POLICIES=("backbone","uniform","shapley","singleton","gradient","random","shuffle","inverse")
def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def communities(history,groups=4):
    """Deterministic farthest-first seeds, soft overlapping cosine membership."""
    x=normalize(np.asarray(history,dtype=np.float64))
    if len(x)<groups:raise ValueError("Too little history")
    seeds=[int(np.argmax(np.linalg.norm(x-x.mean(0),axis=1)))]
    while len(seeds)<groups:
        distance=1-(x@x[seeds].T).max(1);distance[seeds]=-np.inf
        seeds.append(int(np.argmax(distance)))
    sim=x@x[seeds].T
    # All groups share history via soft membership, not duplicated binary edges.
    logits=(sim-sim.max(1,keepdims=True))/.15
    membership=np.exp(logits);membership/=membership.sum(1,keepdims=True)
    centers=normalize(membership.T@x)
    return centers,membership

def evidence(history,items,base,groups=4):
    centers,membership=communities(history,groups)
    affinities=(centers@normalize(items).T)/.25
    # Relative candidate-specific interest evidence, centered per community.
    affinities-=np.median(affinities,axis=1,keepdims=True)
    affinities=np.clip(affinities,-6,6)
    scale=max(float(np.std(base)),1e-8)
    return affinities,scale,membership

def score(base,affinities,weights,scale,cap=.25):
    """Anchor + normalized weighted log-mean-exp; same scorer for game and ranking."""
    w=np.asarray(weights,dtype=np.float64)
    if np.any(w<0):raise ValueError("Negative interest weights")
    logmean=np.log((1+w@np.exp(affinities))/(1+w.sum()))
    return base+cap*scale*np.tanh(logmean)

def soft_ndcg(scores,positive_count,scale,k=20):
    """Smooth rank against a fixed candidate set; positives first."""
    p=scores[:positive_count];n=scores[positive_count:]
    if not len(p) or not len(n):raise ValueError("Need positives and negatives")
    # Estimate rank against both negatives and other positives, subtract self.
    pair=(scores[None,:]-p[:,None])/max(.15*scale,1e-8)
    rank=.5+(1/(1+np.exp(-np.clip(pair,-60,60)))).sum(1)
    discount=1/np.log2(1+rank)
    cutoff=1/(1+np.exp(np.clip((rank-k-.5)/2,-60,60)))
    ideal=(1/np.log2(np.arange(2,min(k,len(p))+2))).sum()
    return float((discount*cutoff).sum()/ideal)

def game(base,aff,scale,candidates,npositive):
    b=base[candidates];a=aff[:,candidates];g=len(a)
    def value(w):return soft_ndcg(score(b,a,w,scale),npositive,scale)
    values=np.array([value(((s>>np.arange(g))&1).astype(float)) for s in range(1<<g)])
    phi=np.zeros(g)
    for j in range(g):
        for s in range(1<<g):
            if not s&(1<<j):
                phi[j]+=(values[s|(1<<j)]-values[s])/(g*math.comb(g-1,s.bit_count()))
    singleton=values[1<<np.arange(g)]-values[0]
    gradient=np.empty(g);w=np.ones(g);eps=1e-4
    for j in range(g):
        delta=np.eye(g)[j]*eps
        gradient[j]=(value(w+delta)-value(w-delta))/(2*eps)
    return values,phi,singleton,gradient

def policy_weights(credit):
    """Same centered rank-based bounded action for every credit policy.
    Ties retain equal weight; exact or numerical zero signal stays uniform.
    """
    c=np.asarray(credit,dtype=float)
    if np.ptp(c)<1e-10:return np.ones(len(c))
    from scipy.stats import rankdata
    r=rankdata(c,method="average")
    return 1+.75*(2*r-len(c)-1)/max(1,len(c)-1)

def policies(base,aff,scale,positive,negative,rng):
    c=np.r_[positive,negative]
    v,phi,single,grad=game(base,aff,scale,c,len(positive))
    w={"backbone":np.zeros(len(phi)),"uniform":np.ones(len(phi))}
    for name,credit in (("shapley",phi),("singleton",single),("gradient",grad),
                        ("random",rng.normal(size=len(phi))),("shuffle",rng.permutation(phi)),("inverse",-phi)):
        w[name]=policy_weights(credit)
    # Exact Mobius decomposition: all orders, not just Shapley-singleton difference.
    mob=v.copy()
    for j in range(len(phi)):
        for s in range(len(v)):
            if s&(1<<j):mob[s]-=mob[s^(1<<j)]
    interaction=sum(abs(mob[s]) for s in range(1,len(v)) if s.bit_count()>=2)
    total=np.abs(mob[1:]).sum()
    return w,dict(efficiency=float(abs(phi.sum()-(v[-1]-v[0]))),
                  interaction_share=float(interaction/max(total,1e-12)),
                  shapley_gradient_action=float(np.abs(w["shapley"]-w["gradient"]).mean()),
                  shapley_singleton_action=float(np.abs(w["shapley"]-w["singleton"]).mean()))

def top_metrics(scores,seen,positive,meta,degree,k=20):
    s=scores.copy();s[seen]=-np.inf
    top=np.argsort(-s,kind="stable")[:k];top=top[np.isfinite(s[top])]
    hit=np.isin(top,positive);disc=1/np.log2(np.arange(2,k+2))
    ndcg=float((hit*disc[:len(top)]).sum()/disc[:min(k,len(positive))].sum())
    cold=np.asarray(degree[positive]<=5)
    coldrec=float((hit&(degree[top]<=5)).sum()/cold.sum()) if cold.any() else None
    if meta.shape[1] and len(top)>1:
        x=normalize(meta[top].toarray().astype(float));ild=float((1-x@x.T)[np.triu_indices(len(top),1)].mean())
    else:ild=None
    return dict(ndcg=ndcg,recall=float(hit.sum()/len(positive)),ild=ild,cold_item_recall=coldrec,top=top)
