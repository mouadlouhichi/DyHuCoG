"""V12 exact capacity-aware coverage game and relevance-cost diversity repair.

For |S|>K, v(S)=expected coverage of a uniformly drawn K-subset of S.
Relevance remains additive outside the coverage game. Exact Shapley and
Banzhaf use conditional elementary-symmetric means, not permutation samples.
"""
import math
import numpy as np
from tools.slate_game_v10 import credit,game_inputs
from tools.slate_game_v11 import games as old_games,match,centered,STATIC,guard,slate_ild,self_test as old_test

GAMES=("full","prefix","capped")
RULES=(*STATIC,"greedy","mmr","fixed_size")

def capped_credit(a,w,k):
    a=np.asarray(a,dtype=np.float64);w=np.asarray(w,dtype=np.float64)
    b,n,f=a.shape;k=min(k,n)
    if k<1 or np.any(a<0) or np.any(a>=1):raise ValueError("invalid game")
    if k==n:
        q,e=credit(a,w);q["fixed_size"]=q["loo"].copy();return q,e
    q=1-a
    # E_j[s]: mean product over s-subsets of first j players.
    e=np.zeros((b,k+1,f));e[:,0]=1.
    for j in range(1,n+1):
        z=np.arange(1,min(j,k)+1,dtype=float)/j
        e[:,1:len(z)+1]=(1-z[None,:,None])*e[:,1:len(z)+1]+z[None,:,None]*q[:,j-1:j]*e[:,:len(z)]
    # E_excluding_i[s] computed from E_n[s]. Stable for K<=N/2
    # (for narrower pools use direct exclusion recurrence below).
    if k>n//2:
        excl=np.zeros((b,n,k+1,f));excl[:,:,0]=1.
        for j in range(n):
            mask=np.arange(n)!=j
            count=j-(np.arange(n)<j).astype(int)
            maxs=min(j+1,k)
            for s in range(maxs,0,-1):
                valid=mask&(count+1>=s)&(count>=0)
                den=np.maximum(count+1,1)
                z=(s/den)[None,:,None]
                excl[:,valid,s]=(1-z[:,valid])*excl[:,valid,s]+z[:,valid]*q[:,j:j+1]*excl[:,valid,s-1]
        es=[excl[:,:,s] for s in range(k+1)]
    else:
        es=[np.ones_like(a)]
        for s in range(1,k+1):
            es.append((n*e[:,s:s+1]-s*q*es[-1])/(n-s))
    phi=np.zeros((b,n));bz=np.zeros_like(phi);fixed=None;loo=None
    for s in range(n):
        if s<k:delta=a*es[s]
        else:delta=(k/(s+1))*(es[k]-q*es[k-1])
        v=np.einsum("bnf,bf->bn",delta,w)
        phi+=v/n;bz+=math.comb(n-1,s)/2**(n-1)*v
        if s==k-1:fixed=v.copy()
        if s==n-1:loo=v.copy()
    single=np.einsum("bnf,bf->bn",a,w)
    if k>=2:second=-.5*np.einsum("bnf,bf->bn",a*(a.sum(1,keepdims=True)-a),w)
    else:second=-.25*np.einsum("bnf,bf->bn",(a*(n-1)+(a.sum(1,keepdims=True)-a)),w)
    full=np.einsum("bf,bf->b",1-e[:,k],w)
    err=np.abs(phi.sum(1)-full)
    if np.max(err,initial=0)>1e-8:raise ArithmeticError("capacity game efficiency")
    return dict(shapley=phi,banzhaf=bz,singleton=single,loo=loo,order2=single+second,fixed_size=fixed),err

def games(ids,r,facets,pref,seed,batch=64,k=20):
    old,raw,_,err,_=old_games(ids,r,facets,pref,seed,batch)
    n,m=ids.shape;out={key:[] for key in (*STATIC,"fixed_size")};errs=[err]
    full_fixed=[];prefix_fixed=[]
    for i in range(0,n,batch):
        sl=slice(i,i+batch);a,w=game_inputs(ids[sl],r[sl],facets,pref[sl])
        q,e=capped_credit(a,w,k);errs.append(float(e.max()))
        for key in q:out[key].append(q[key])
        full_fixed.append(q["fixed_size"])
        # A fixed predecessor-size semivalue for full/prefix comparisons.
        # For each prefix use its own min(K-1, prefix size-1).
        f0=np.zeros((len(a),m))
        for cut,wt in ((min(20,m),.25),(min(40,m),.25),(m,.5)):
            x,_=capped_credit(a[:,:cut],w,min(k,cut))
            f0[:,:cut]+=wt*x["fixed_size"]
        prefix_fixed.append(f0)
    cap={key:np.concatenate(v) for key,v in out.items() if v}
    rng=np.random.default_rng(seed+41);perm=np.argsort(rng.random((n,m)),axis=1);noise=centered(rng.normal(size=(n,m)))
    cap["shuffle"]=np.take_along_axis(cap["shapley"],perm,axis=1);cap["random"]=noise;cap["inverse"]=-cap["shapley"]
    # Old games already centered/RMS matched; re-match all including cap.
    old["full"]["fixed_size"]=np.concatenate(full_fixed)
    old["prefix"]["fixed_size"]=np.concatenate(prefix_fixed)
    allgames={**old,"capped":cap}
    both={g+"_"+key:v for g,x in allgames.items() for key,v in x.items()}
    norm,dose,me=match(both,raw["shapley"])
    raw["random"]=raw["random"]*np.std(raw["shapley"],axis=1,keepdims=True)/np.maximum(np.std(raw["random"],axis=1,keepdims=True),1e-12)
    raw["fixed_size"]=np.concatenate(full_fixed)
    return {g:{key:norm[g+"_"+key] for key in (*STATIC,"fixed_size")} for g in GAMES},raw,dose,max(errs),me

def repair(ids,ix,base,base_ild,meta,rel,tolerance=.004,rounds=2):
    """Choose one best predicted-cost/ILD-gain swap per eligible user per
    round, then globally allocate repairs until cohort ILD budget is met.
    Only base-top-K omitted items may enter. Preserve original positions.
    Fallback to V11 reversion if no feasible swaps. No held-out labels.
    """
    if base_ild is None:return ix.copy(),dict(swaps=0,reverted=0)
    q=ix.copy();n,k=q.shape;m=ids.shape[1]
    f=meta.toarray().astype(np.float64);f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-8)
    current=slate_ild(np.take_along_axis(ids,q,axis=1),meta)
    discount=1/np.log2(np.arange(2,k+2));swaps=0
    for _ in range(rounds):
        loss=base_ild-current;deficit=float(loss.sum()-tolerance*n)
        if deficit<=1e-10:break
        active=np.flatnonzero(loss>0);options=[]
        for lo in range(0,len(active),256):
            u=active[lo:lo+256];selected=q[u];base0=base[u]
            feat=f[ids[u]];sf=feat[np.arange(len(u))[:,None],selected]
            sim=feat@sf.transpose(0,2,1)
            old=sim[np.arange(len(u))[:,None],selected,:].sum(2)-(sf*sf).sum(2)
            new=sim.sum(2)[:,:,None]-sim
            gain=(old[:,None,:]-new)/(k*(k-1)/2)
            allow=np.zeros((len(u),m),bool);allow[np.arange(len(u))[:,None],base0]=True
            allow[np.arange(len(u))[:,None],selected]=False
            oldrel=rel[u[:,None],selected]
            cost=np.maximum(oldrel[:,None,:]-rel[u,:,None],0)*discount[None,None,:]+.002
            ratio=np.where(allow[:,:,None]&(gain>1e-10),cost/np.maximum(gain,1e-10),np.inf)
            j=ratio.reshape(len(u),-1).argmin(1);p=j%k;item=j//k
            for z,user in enumerate(u):
                score=ratio[z,item[z],p[z]]
                if np.isfinite(score):options.append((float(score),int(user),int(p[z]),int(item[z]),float(gain[z,item[z],p[z]])))
        for score,user,p,item,g in sorted(options):
            if deficit<=1e-10:break
            q[user,p]=item;current[user]+=g;deficit-=g;swaps+=1
    q,rev=guard(ids,q,base,base_ild,meta,tolerance)
    return q,dict(swaps=swaps,reverted=int(rev))

def self_test():
    old_test()
    from itertools import combinations
    from tools.shapley_pruning_v8 import mask_game
    rng=np.random.default_rng(12);a=rng.uniform(.01,.8,(1,6,3));w=np.array([[.2,.3,.5]])
    masks,c,bz=mask_game(6)
    for k in (2,3,4,6):
        v=[]
        for mask in masks:
            ids=np.flatnonzero(mask);sub=list(combinations(ids,min(k,len(ids))))
            v.append(np.mean([(1-np.prod(1-a[0,list(x)],axis=0))@w[0] for x in sub]))
        q,e=capped_credit(a,w,k)
        assert np.allclose(q["shapley"][0],c@v,atol=1e-10),(k,q["shapley"],c@v)
        assert np.allclose(q["banzhaf"][0],bz@v,atol=1e-10)
    from scipy.sparse import csr_matrix
    ids=np.tile(np.arange(6),(3,1));meta=csr_matrix(np.eye(6)[[0,0,0,3,4,5]])
    base=np.tile([3,4,5],(3,1));ix=np.tile([0,1,2],(3,1));r=np.tile(np.linspace(1,0,6),(3,1))
    b=slate_ild(np.take_along_axis(ids,base,axis=1),meta)
    z,stats=repair(ids,ix,base,b,meta,r,.004)
    assert np.mean(b-slate_ild(np.take_along_axis(ids,z,axis=1),meta))<=.004+1e-10
    assert all(len(set(row))==3 for row in z)
    print("V12 capacity Shapley/Banzhaf brute-force and item swap tests passed")
if __name__=="__main__":self_test()
