"""Matched-dose slate policies, rank-prefix games, label-free ILD guard.

A prefix game is a convex combination of fixed base-ranking prefix
coverage games. Prefix membership is fixed before attribution; this is
not an exact Shapley game of dynamic positional NDCG.
"""
import numpy as np
from .coverage import credit,game_inputs,static_credits,rank_dynamic,self_test as coverage_self_test

STATIC=("shapley","singleton","loo","banzhaf","order2","shuffle","random","inverse")
RULES=(*STATIC,"greedy","mmr")
GAMES=("full","prefix")

def centered(x):
    return x-x.mean(1,keepdims=True)

def match(c,anchor):
    """Match per-user RMS of the additive correction to full-game Shapley.
    Common fallback if any credit vector is degenerate, including anchor.
    No use of relevance labels; normalization is not a new Shapley value.
    """
    ref=np.sqrt(np.mean(centered(anchor)**2,axis=1,keepdims=True))
    raw={k:centered(v) for k,v in c.items()}
    norms={k:np.sqrt(np.mean(v*v,axis=1,keepdims=True)) for k,v in raw.items()}
    active=ref[:,0]>1e-12
    for v in norms.values():active &= v[:,0]>1e-12
    target=ref*active[:,None]
    q={k:v/np.maximum(norms[k],1e-12)*target for k,v in raw.items()}
    err=max(float(np.max(np.abs(np.sqrt(np.mean(v*v,axis=1,keepdims=True))-target))) for v in q.values())
    if err>1e-10:raise ArithmeticError("unmatched additive credit dose")
    return q,target[:,0],err

def games(ids,r,facets,pref,seed,batch=128):
    full,err=static_credits(ids,r,facets,pref,seed,batch)
    n,m=ids.shape;prefix={k:[] for k in STATIC};errs=[err]
    # Equal predeclared prefix weights. Full game retains half the mass.
    # Prefix membership comes from base retrieval order (not outcomes).
    for lo in range(0,n,batch):
        sl=slice(lo,lo+batch);a,w=game_inputs(ids[sl],r[sl],facets,pref[sl])
        q={k:np.zeros((len(a),m)) for k in ("shapley","singleton","loo","banzhaf","order2")}
        for cut,weight in ((min(20,m),.25),(min(40,m),.25),(m,.5)):
            x,e=credit(a[:,:cut],w);errs.append(float(e.max()))
            for k in q:q[k][:,:cut]+=weight*x[k]
        # Common randomization (same within-user permutation across games).
        for k in q:prefix[k].append(q[k])
    prefix={k:np.concatenate(v) for k,v in prefix.items() if v}
    rng=np.random.default_rng(seed+41);perm=np.argsort(rng.random((n,m)),axis=1)
    noise=centered(rng.normal(size=(n,m)))
    for x in (full,prefix):
        x["shuffle"]=np.take_along_axis(x["shapley"],perm,axis=1)
        x["random"]=noise.copy()
        x["inverse"]=-x["shapley"]
    # All static controls share one exact RMS target across both games.
    both={g+"_"+k:v for g,x in (("full",full),("prefix",prefix)) for k,v in x.items()}
    norm,dose,me=match(both,full["shapley"])
    return {g:{k:norm[g+"_"+k] for k in STATIC} for g in GAMES},full,dose,max(errs),me

def group_ids(d,pref):
    # Four train-only strata: history length and normalized facet entropy.
    h=np.diff(d.core.indptr)
    entropy=-(pref*np.log(np.maximum(pref,1e-12))).sum(1)
    return (2*(h>np.median(h))+(entropy>np.median(entropy))).astype(int)

def dynamic(ids,r,facets,pref,items,dose,lam,k,rule,game,batch=128):
    """Greedy exact marginal for the SAME game, or MMR.
    At each step its available-item correction is centered and RMS matched
    to the static full-game target. Independently tuned raw coverage controls
    remain reported as a separate family.
    """
    result=[]
    for lo in range(0,len(ids),batch):
        sl=slice(lo,lo+batch);ii=ids[sl];rel=r[sl];a,w=game_inputs(ii,rel,facets,pref[sl])
        n,m=rel.shape;row=np.arange(n);mask=np.ones((n,m),bool)
        weights=(1.,) if game=="full" else (.25,.25,.5)
        cuts=(m,) if game=="full" else (min(k,m),min(2*k,m),m)
        prod=[np.ones_like(w) for _ in cuts]
        if rule=="mmr":sim=(items[ii]@items[ii].transpose(0,2,1));red=np.zeros_like(rel)
        selected=[]
        for _ in range(k):
            if rule=="greedy":
                c=np.zeros_like(rel)
                for cut,weight,p in zip(cuts,weights,prod):
                    c[:,:cut]+=weight*np.einsum("bnf,bf->bn",a[:,:cut],p*w)
            elif rule=="mmr":c=-np.maximum(red,0.)
            else:raise ValueError(rule)
            num=mask.sum(1,keepdims=True);mu=(c*mask).sum(1,keepdims=True)/num
            c=(c-mu)*mask
            sd=np.sqrt((c*c).sum(1,keepdims=True)/num)
            correction=c/np.maximum(sd,1e-12)*dose[sl,None]
            strength=np.broadcast_to(lam,(len(ids),))[sl,None]
            j=np.argmax(np.where(mask,rel+k*strength*correction,-np.inf),axis=1)
            selected.append(j);mask[row,j]=False
            if rule=="greedy":
                for cut,p in zip(cuts,prod):p*=1-a[row,j]*(j<cut)[:,None]
            else:red=np.maximum(red,sim[row,:,j])
        result.append(np.stack(selected,1))
    return np.concatenate(result)

def rank(ids,r,facets,pref,items,credits,dose,lam,k,rule,game):
    if rule in STATIC:
        return np.argsort(-(r+k*np.broadcast_to(lam,(len(r),))[:,None]*credits[game][rule]),axis=1,kind="stable")[:,:k]
    return dynamic(ids,r,facets,pref,items,dose,lam,k,rule,game)

def slate_ild(ids,meta,batch=512):
    if not meta.shape[1]:return None
    n,k=ids.shape;tr=np.triu_indices(k,1);out=[]
    for lo in range(0,n,batch):
        a=ids[lo:lo+batch]
        f=meta[a.ravel()].toarray().astype(np.float64).reshape(len(a),k,-1)
        f/=np.maximum(np.linalg.norm(f,axis=-1,keepdims=True),1e-8)
        sim=f@f.transpose(0,2,1)
        out.extend(np.mean(1-sim[:,tr[0],tr[1]],axis=1))
    return np.array(out)

def guard(ids,ix,base_ix,base_ild,meta,tolerance=.004):
    """Common cohort-level ILD budget. Revert a minimal number of users
    ordered by largest recoverable ILD loss. All users, not target users;
    no held-out labels used. Same rule for each attribution/control.
    """
    if base_ild is None:return ix.copy(),0
    top=np.take_along_axis(ids,ix,axis=1)
    ild=slate_ild(top,meta);loss=base_ild-ild
    deficit=loss.sum()-tolerance*len(loss)
    q=ix.copy()
    if deficit<=1e-12:return q,0
    order=np.argsort(-loss,kind="stable")
    pos=order[loss[order]>0]
    count=int(np.searchsorted(np.cumsum(loss[pos]),deficit,side="left")+1)
    revert=pos[:count];q[revert]=base_ix[revert]
    if (loss.sum()-loss[revert].sum())/len(loss)>tolerance+1e-10:raise ArithmeticError("diversity guard")
    return q,len(revert)

def self_test():
    coverage_self_test()
    rng=np.random.default_rng(11);x=rng.normal(size=(4,8))
    q,d,e=match({"shapley":x,"banzhaf":.02*x,"inverse":-x},x)
    assert np.allclose(q["shapley"],q["banzhaf"]) and np.allclose(q["shapley"],-q["inverse"])
    assert e<1e-12
    from scipy.sparse import csr_matrix
    ids=np.tile(np.arange(6),(3,1));meta=csr_matrix(np.eye(6)[[0,0,0,3,4,5]])
    base=np.tile([3,4,5],(3,1));ix=np.tile([0,1,2],(3,1))
    b=slate_ild(np.take_along_axis(ids,base,axis=1),meta)
    r,n=guard(ids,ix,base,b,meta,.004)
    assert n==3 and np.array_equal(r,base)
    print("Matched-dose and label-free diversity guard tests passed")
if __name__=="__main__":self_test()
