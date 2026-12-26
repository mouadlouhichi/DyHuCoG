"""V16 supervised rank-aware coalition utility, exact attribution.
The order of coalition members is inherited from the frozen retrieval
ranking. This is expected DCG@K, not exact expected NDCG or causal feedback.
"""
import numpy as np
from functools import lru_cache
from scipy.stats import binom,betabinom,hypergeom
from scipy.special import expit
from tools.slate_game_v13 import signed_credit,terms
from tools.slate_game_v11 import match
from tools.slate_reranking_v13 import fit_logistic,logits

STATIC=("shapley","banzhaf","fixed_size","singleton","loo","beta_small","beta_large","order2","random","shuffle","inverse")
RULES=(*STATIC,"greedy")
def discounts(n,k):
    d=np.zeros(n+1);d[:min(n,k)]=1/np.log2(np.arange(2,min(n,k)+2));return d

@lru_cache(None)
def kernels(n,k,rule):
    d=discounts(n,k);own=np.zeros(n);later=np.zeros(n)
    for j in range(n):
        h=np.arange(j+1)
        if rule=="fixed_size":
            s=min(k-1,n-1);a=hypergeom.pmf(h,n-1,j,s)
        elif rule=="loo":a=(h==j).astype(float)
        elif rule=="singleton":a=(h==0).astype(float)
        elif rule=="banzhaf":a=binom.pmf(h,j,.5)
        else:
            al,be={"shapley":(1,1),"beta_small":(1,4),"beta_large":(4,1)}[rule]
            a=betabinom.pmf(h,j,al,be)
        own[j]=a@d[h]
        if j==0:continue
        h=np.arange(j)
        if rule=="fixed_size":
            b=s/(n-1)*hypergeom.pmf(h,n-2,j-1,s-1) if s else np.zeros(j)
        elif rule=="loo":b=(h==j-1).astype(float)
        elif rule=="singleton":b=np.zeros(j)
        elif rule=="banzhaf":b=.5*binom.pmf(h,j-1,.5)
        else:b=al/(al+be)*betabinom.pmf(h,j-1,al+1,be)
        later[j]=b@(d[h+1]-d[h])
    return own,later

def rank_credit(p,k=20):
    n=p.shape[1];d=discounts(n,k);out={}
    for rule in ("shapley","banzhaf","fixed_size","singleton","loo","beta_small","beta_large"):
        a,b=kernels(n,k,rule)
        z=p*b;tail=np.cumsum(z[:,::-1],1)[:,::-1]-z
        out[rule]=p*a+tail
    out["order2"]=p+.5*(d[1]-d[0])*(p*np.arange(n)+np.cumsum(p[:,::-1],1)[:,::-1]-p)
    err=float(np.max(np.abs(out["shapley"].sum(1)-p@d[:n])))
    if err>1e-9:raise ArithmeticError("rank game efficiency")
    return out,err

def features(q):
    x=q["features"].astype(float);z=np.clip(x,-6,6)
    return np.concatenate([x,z*z,z[:,:,:1]*z[:,:,2:3],z[:,:,:1]*z[:,:,1:2]],2)

def slate_samples(p,y,a,w,seed,draws=12,k=20):
    # Variable size and mixed top-prefix/random slates; target is observed DCG.
    rng=np.random.default_rng(seed);n,m=p.shape;dd=discounts(m,k)
    xs=[];ys=[]
    for b in range(draws):
        size=min(m,[5,10,20,30,60][b%5]);ix=np.argsort(rng.random((n,m))+.15*np.arange(m)[None,:]/m,1)[:,:size]
        if b%4==0:ix=np.broadcast_to(np.arange(size),(n,size))
        ix=np.sort(ix,1);rr=np.arange(n)[:,None]
        pp=p[rr,ix];aa=a[rr,ix]
        dcg=pp@dd[:size];cov=np.einsum("bf,bf->b",1-np.prod(1-aa,1),w)
        xs.append(np.column_stack([dcg,pp.sum(1),cov]));ys.append(y[rr,ix]@dd[:size])
    return np.stack(xs,1),np.stack(ys,1)

def fit_utility(x,y):
    # Ridge toward the probabilistic expected-DCG baseline; no intercept.
    # All coefficients, including signed interaction weight, estimated
    # exclusively on disjoint users' observed probe DCG.
    x=x.reshape(-1,3);y=y.ravel();scale=np.maximum(np.sqrt((x*x).mean(0)),1e-6)
    z=x/scale;prior=np.array([1.,0.,0.])*scale
    reg=.03*len(z)
    b=np.linalg.solve(z.T@z+reg*np.eye(3),z.T@y+reg*prior)/scale
    return b

def crossfit(cand,d,facets,pref,pairs,seed,k=20):
    n,m=cand["probe"]["ids"].shape
    rng=np.random.default_rng(seed);fold=np.empty(n,int)
    for g,ix in enumerate(np.array_split(rng.permutation(n),3)):fold[ix]=g
    valid=np.diff(d.probe.indptr)>0
    y=np.asarray(d.probe[np.repeat(np.arange(n),m),cand["probe"]["ids"].ravel()]).reshape(n,m)>0
    xs={name:features(q) for name,q in cand.items()}
    for name,q in cand.items():
        q["p"]=np.zeros((n,m));q["theta"]=np.zeros((n,3))
    reports=[]
    for g in range(3):
        train=(fold==(g+1)%3)&valid;cal=(fold==(g+2)%3)&valid;test=fold==g
        if not train.any() or not cal.any() or not (test&valid).any():raise ValueError("empty utility fold")
        fit=fit_logistic(xs["probe"][train].reshape(-1,xs["probe"].shape[-1]),y[train].ravel())
        cp=expit(logits(fit,xs["probe"][cal]))
        q=cand["probe"];a,w=terms(q["ids"][cal],q["rel"][cal],facets,pref[cal],tuple(v[cal] for v in pairs),"complement25")
        sx,sy=slate_samples(cp,y[cal],a,w,seed+10+g,k=k)
        theta=fit_utility(sx,sy)
        for name,q in cand.items():
            q["p"][test]=expit(logits(fit,xs[name][test]));q["theta"][test]=theta
        q=cand["probe"];hold=test&valid
        a,w=terms(q["ids"][hold],q["rel"][hold],facets,pref[hold],tuple(v[hold] for v in pairs),"complement25")
        xx,yy=slate_samples(q["p"][hold],y[hold],a,w,seed+20+g,k=k)
        pred=xx@theta;direct=xx[:,:,0]
        prior=float(y[train].mean())
        reports.append(dict(fold=g,users=int(hold.sum()),theta=theta.tolist(),
            learned_mse=float(np.mean((pred-yy)**2)),direct_mse=float(np.mean((direct-yy)**2)),
            constant_mse=float(np.mean((prior*np.array([discounts(m,k)[:min(m,[5,10,20,30,60][b%5])].sum() for b in range(yy.shape[1])])[None,:]-yy)**2)),
            item_brier=float(np.mean((q["p"][hold]-y[hold])**2)),item_constant_brier=float(np.mean((prior-y[hold])**2))))
    return reports

def credits(q,facets,pref,pairs,seed,k=20):
    p=q["p"];n,m=p.shape;theta=q["theta"];raw={g:{} for g in ("dcg","learned")}
    rc,e=rank_credit(p,k);out={key:[] for key in rc};errs=[e]
    for lo in range(0,n,128):
        sl=slice(lo,lo+128);a,w=terms(q["ids"][sl],q["rel"][sl],facets,pref[sl],tuple(v[sl] for v in pairs),"complement25")
        cc,er=signed_credit(a,w,k);errs.append(float(er.max()))
        from tools.slate_history_v15 import product_beta
        cc["beta_small"]=product_beta(a,w,1,4);cc["beta_large"]=product_beta(a,w,4,1)
        for key in rc:out[key].append(cc[key])
    for key in rc:
        raw["dcg"][key]=rc[key]
        raw["learned"][key]=theta[:,0,None]*rc[key]+theta[:,1,None]*p+theta[:,2,None]*np.concatenate(out[key])
    rng=np.random.default_rng(seed);perm=np.argsort(rng.random(p.shape),1);noise=rng.normal(size=p.shape)
    # Common dose based on DCG credit, not a vanishing residual.
    matched={};dose={};me=[]
    for game,c in raw.items():
        c["random"]=noise.copy();c["shuffle"]=np.take_along_axis(c["shapley"],perm,1);c["inverse"]=-c["shapley"]
        matched[game],dose[game],err=match(c,raw["dcg"]["shapley"]);me.append(err)
    return matched,raw,dose,max(errs),max(me)

def greedy(q,game,facets,pref,pairs,lam,k=20,direct=False):
    result=[];m=q["ids"].shape[1];dd=discounts(m,k)
    for lo in range(0,len(q["ids"]),128):
        sl=slice(lo,lo+128);p=q["p"][sl];r=q["rel"][sl];n=len(p)
        a,w=terms(q["ids"][sl],r,facets,pref[sl],tuple(v[sl] for v in pairs),"complement25")
        th=q["theta"][sl] if game=="learned" else np.broadcast_to([1.,0.,0.],(n,3))
        selected=np.zeros((n,m),bool);prod=np.ones_like(w);rows=np.arange(n);order=[]
        for _ in range(k):
            h=np.cumsum(selected,1)-selected
            v=selected*p*(dd[h+1]-dd[h]);tail=np.cumsum(v[:,::-1],1)[:,::-1]-v
            delta=th[:,0,None]*(p*dd[h]+tail)+th[:,1,None]*p+th[:,2,None]*np.einsum("bnf,bf->bn",a,prod*w)
            mask=~selected;num=mask.sum(1,keepdims=True)
            if not direct:
                delta=(delta-(delta*mask).sum(1,keepdims=True)/num)*mask
                delta=delta/np.maximum(np.sqrt((delta*delta).sum(1,keepdims=True)/num),1e-12)*q["dose"][game][sl,None]
            j=np.argmax(np.where(mask,delta if direct else r+k*lam*delta,-np.inf),1);selected[rows,j]=True;prod*=1-a[rows,j];order.append(j)
        ix=np.stack(order,1);result.append(np.sort(ix,1) if direct else ix)
    return np.concatenate(result)

def self_test():
    from tools.shapley_pruning_v8 import mask_game
    rng=np.random.default_rng(16);p=rng.random((2,6));m,c,bz=mask_game(6);d=discounts(6,3)
    q,e=rank_credit(p,3)
    for u in range(len(p)):
        v=np.array([p[u,np.flatnonzero(s)]@d[:int(s.sum())] for s in m])
        assert np.allclose(q["shapley"][u],c@v,atol=1e-12)
        assert np.allclose(q["banzhaf"][u],bz@v,atol=1e-12)
        for i in range(6):
            masks=[j for j in range(64) if not j&(1<<i) and j.bit_count()==2]
            assert np.isclose(q["fixed_size"][u,i],np.mean([v[j|(1<<i)]-v[j] for j in masks]))
    assert e<1e-12
    p=rng.random((8,60));assert rank_credit(p)[1]<1e-10
    print("V16 exact rank DCG Shapley/Banzhaf/fixed-size and efficiency checks passed")
if __name__=="__main__":self_test()
