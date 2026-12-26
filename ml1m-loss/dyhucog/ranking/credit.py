import numpy as np
from .complementarity import terms,signed_credit
from .history import product_beta
from .matching import match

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
