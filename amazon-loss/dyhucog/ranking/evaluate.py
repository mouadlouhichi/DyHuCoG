import numpy as np
from .complementarity import terms,signed_credit

def tune_metrics(top,target,meta):
    n,k=top.shape;users=np.flatnonzero(np.diff(target.indptr)>0)
    t=top[users];hits=np.asarray(target[np.repeat(users,k),t.ravel()]).reshape(t.shape)>0
    counts=np.diff(target.indptr)[users];discount=1/np.log2(np.arange(2,k+2))
    nd=(hits*discount).sum(1)/np.cumsum(discount)[np.minimum(k,counts)-1]
    rec=hits.sum(1)/counts
    ild=None
    if meta.shape[1]:
        feat=meta[t.ravel()].toarray().reshape(len(t),k,-1).astype(np.float32)
        feat/=np.maximum(np.linalg.norm(feat,axis=-1,keepdims=True),1e-8)
        sim=feat@feat.transpose(0,2,1);tr=np.triu_indices(k,1)
        ild=float(np.mean(1-sim[:,tr[0],tr[1]]))
    return dict(ndcg=float(nd.mean()),recall=float(rec.mean()),coverage=float(len(np.unique(t))/target.shape[1]),ild=ild)

def feasible(m,b):
    return m["recall"]>=b["recall"]-.002 and m["coverage"]>=b["coverage"]-.002 and (b["ild"] is None or m["ild"] is not None and m["ild"]>=b["ild"]-.005)
def objective(m):return m["ndcg"]+.025*m["coverage"]+.01*(m["ild"] or 0.)
def take(ids,ix):return np.take_along_axis(ids,ix,axis=1)

def explain_selected(ids,rel,facets,pref,rank,lam,game,target,seed,pairs):
    n,k=rank.shape;m=ids.shape[1];r=take(rel,rank);sel=take(ids,rank)
    a,w=terms(sel,r,facets,pref,pairs,game)
    cs,e=signed_credit(a,w);err=float(e.max())
    L=k*lam[:,None]
    scores={key:r+L*v for key,v in cs.items()}
    scores["relevance"]=r;scores["random"]=np.random.default_rng(seed).random(r.shape);scores["low_shapley"]=-scores["shapley"]
    users=np.flatnonzero(np.diff(target.indptr)>0)
    hits=np.asarray(target[np.repeat(np.arange(n),k),sel.ravel()]).reshape(sel.shape)>0
    disc=1/np.log2(np.arange(2,k+2))
    def v(mask):
        cov=np.einsum("bf,bf->b",1-np.prod(1-a*mask[:,:,None],axis=1),w)
        return (r*mask).sum(1)+L[:,0]*cov
    full=v(np.ones_like(r));rows={};rr=np.arange(n)[:,None]
    for key,sc in scores.items():
        ix=np.argsort(-sc,axis=1,kind="stable")[:,:max(1,k//4)]
        keep=np.ones_like(r);keep[rr,ix]=0.
        rows[key]=dict(deletion=float((full-v(keep))[users].mean()),
            insertion=float(v(1-keep)[users].mean()),
            observed_discounted_hit_loss=float((hits*disc*(1-keep)).sum(1)[users].mean()))
    return dict(scope="fixed selected-slate attribution for the chosen signed coverage game; not full reranking-policy or neural graph faithfulness",
        efficiency_max=err,metrics=rows,high_vs_random=rows["shapley"]["deletion"]>rows["random"]["deletion"],
        high_vs_low=rows["shapley"]["deletion"]>rows["low_shapley"]["deletion"])
