"""Exact slate-Shapley functions, copied unchanged from the frozen V17/R80 recipe.

Source: luigi-saas/dyhucog-new at 98904b62bc8265a9e9b38530f2d7e4e7e80268d6 (tools/).
Each function body is byte-identical to that revision; do not edit here.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss


# --- tools/slate_game_v10.py ---
@lru_cache(None)
def nodes(n):
    x,w=leggauss((n+1)//2)
    return (x+1)/2,w/2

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


# --- tools/slate_game_v11.py ---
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


# --- tools/slate_game_v12.py ---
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


# --- tools/slate_game_v13.py ---
ETA={"full":0.,"complement25":.25,"complement50":.5}

def pair_preferences(facets,pref,meta_dim,pairs=3):
    # Distinct latent intent pairs; weakly overlapping intents are preferred.
    # Preference masses and latent memberships are CORE-derived.
    f=facets.shape[1];start=meta_dim if f-meta_dim>=2 else 0
    x=facets[:,start:]
    i,j=np.triu_indices(x.shape[1],1)
    if not len(i):return np.zeros((len(pref),0),int),np.zeros((len(pref),0),int),np.zeros((len(pref),0))
    x=x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-12)
    overlap=np.clip((x[:,i]*x[:,j]).sum(0),0,1)
    weight=pref[:,start+i]*pref[:,start+j]*(1-.75*overlap)
    ix=np.argsort(-weight,axis=1,kind="stable")[:,:pairs]
    h=np.take_along_axis(weight,ix,axis=1);h/=np.maximum(h.sum(1,keepdims=True),1e-12)
    return start+i[ix],start+j[ix],h

def terms(ids,r,facets,pref,pairs,game):
    a,w=game_inputs(ids,r,facets,pref);eta=ETA[game]
    left,right,h=pairs
    if eta==0 or h.shape[1]==0:return a,w
    aa=np.take_along_axis(a,np.broadcast_to(left[:,None,:],(len(a),a.shape[1],left.shape[1])),2)
    bb=np.take_along_axis(a,np.broadcast_to(right[:,None,:],(len(a),a.shape[1],right.shape[1])),2)
    union=1-(1-aa)*(1-bb)
    return np.concatenate([a,aa,bb,union],2),np.concatenate([(1-eta)*w,eta*h,eta*h,-eta*h],1)

def signed_credit(a,w,k=20):
    # Each term is a product-coverage game. Signed combination is exact by
    # linearity; w may contain negative coefficients, not negative utility.
    n=a.shape[1];p=np.zeros(a.shape[:2],np.float64)
    for t,q in zip(*nodes(n)):
        z=1-t*a
        p+=q*np.einsum("bnf,bf->bn",a/z,np.prod(z,1)*w)
    def marg(t):
        z=1-t*a
        return np.einsum("bnf,bf->bn",a/z,np.prod(z,1)*w)
    single=np.einsum("bnf,bf->bn",a,w)
    second=-.5*np.einsum("bnf,bf->bn",a*(a.sum(1,keepdims=True)-a),w)
    # Fixed predecessor size K-1 is a competing semivalue, not Shapley.
    # At s=K-1 capped and uncapped coverage marginal coincide.
    # Compute elementary subset means directly via stable exclusion recurrence.
    k=min(k,n);s=k-1
    if s==n-1:fixed=marg(1.)
    else:
        q=1-a
        e=np.zeros((len(a),s+1,a.shape[2]));e[:,0]=1.
        for j in range(1,n+1):
            z=np.arange(1,min(j,s)+1,dtype=float)/j
            e[:,1:len(z)+1]=(1-z[None,:,None])*e[:,1:len(z)+1]+z[None,:,None]*q[:,j-1:j]*e[:,:len(z)]
        ex=np.ones_like(a)
        for j in range(1,s+1):ex=(n*e[:,j:j+1]-j*q*ex)/(n-j)
        fixed=np.einsum("bnf,bf->bn",a*ex,w)
    full=np.einsum("bf,bf->b",1-np.prod(1-a,1),w)
    err=np.abs(p.sum(1)-full)
    if err.max(initial=0)>1e-9:raise ArithmeticError("signed game efficiency")
    return dict(shapley=p,singleton=single,loo=marg(1.),banzhaf=marg(.5),order2=single+second,fixed_size=fixed),err

def dynamic(ids,r,facets,pref,items,pairs,dose,lam,k,rule,game,matched=True,batch=128):
    result=[]
    for lo in range(0,len(ids),batch):
        sl=slice(lo,lo+batch);ii=ids[sl];rel=r[sl]
        a,w=terms(ii,rel,facets,pref[sl],tuple(v[sl] for v in pairs),game)
        n,m=rel.shape;row=np.arange(n);mask=np.ones((n,m),bool);product=np.ones_like(w)
        if rule=="mmr":sim=items[ii]@items[ii].transpose(0,2,1);red=np.zeros_like(rel)
        selected=[]
        for _ in range(k):
            c=np.einsum("bnf,bf->bn",a,product*w) if rule=="greedy" else -np.maximum(red,0.)
            if matched:
                num=mask.sum(1,keepdims=True)
                c=(c-(c*mask).sum(1,keepdims=True)/num)*mask
                sd=np.sqrt((c*c).sum(1,keepdims=True)/num)
                c=c/np.maximum(sd,1e-12)*dose[sl,None]
            strength=np.broadcast_to(lam,(len(ids),))[sl,None]
            scale=k if matched or rule=="greedy" else 1
            j=np.argmax(np.where(mask,rel+scale*strength*c,-np.inf),axis=1)
            selected.append(j);mask[row,j]=False
            if rule=="greedy":product*=1-a[row,j]
            else:red=np.maximum(red,sim[row,:,j])
        result.append(np.stack(selected,1))
    return np.concatenate(result)


# --- tools/slate_history_v15.py ---
def product_beta(a,w,alpha,beta):
    # Integer beta density; degree n-1+alpha+beta-2. Exact quadrature.
    from numpy.polynomial.legendre import leggauss
    from scipy.special import beta as bfun
    x,q=leggauss((a.shape[1]+alpha+beta-2+1)//2)
    out=np.zeros(a.shape[:2])
    for t,z in zip((x+1)/2,q/2):
        b=1-t*a;out+=z*t**(alpha-1)*(1-t)**(beta-1)/bfun(alpha,beta)*np.einsum("bnf,bf->bn",a/b,np.prod(b,1)*w)
    return out


# --- tools/slate_reranking_v13.py ---
def feasible(m,b):
    return m["recall"]>=b["recall"]-.002 and m["coverage"]>=b["coverage"]-.002 and (b["ild"] is None or m["ild"] is not None and m["ild"]>=b["ild"]-.005)

def objective(m):return m["ndcg"]+.025*m["coverage"]+.01*(m["ild"] or 0.)

def take(ids,ix):return np.take_along_axis(ids,ix,axis=1)


# --- tools/slate_residual_v14.py ---
def per_user_ndcg(ids,ix,target):
    n,k=ix.shape;top=np.take_along_axis(ids,ix,1)
    hits=np.asarray(target[np.repeat(np.arange(n),k),top.ravel()]).reshape(n,k)>0
    disc=1/np.log2(np.arange(2,k+2));count=np.diff(target.indptr)
    return (hits*disc).sum(1)/np.maximum(np.cumsum(disc)[np.maximum(np.minimum(k,count)-1,0)],1e-12)
