"""V13: exact complementary-interest coverage games, shared controls.

C_f(S)=1-prod_{i in S}(1-a_if).
G(S)=(1-eta)*sum_f w_f C_f(S)+eta*sum_(f,g) h_fg C_f(S) C_g(S).
The pair product is C_f+C_g-C_union. Hence exact signed linearity of
product-coverage Shapley, not a pairwise approximation. All preference
weights/pairs are constructed from core history without evaluation labels.
"""
import numpy as np
from tools.slate_game_v10 import credit,game_inputs,nodes,static_credits
from tools.slate_game_v11 import match,centered,STATIC as BASE_STATIC
from tools.slate_game_v12 import capped_credit,repair,self_test as old_test

STATIC=(*BASE_STATIC,"fixed_size")
RULES=(*STATIC,"greedy","mmr")
GAMES=("full","complement25","complement50")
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

def games(ids,r,facets,pref,seed,pairs,batch=128):
    n,m=ids.shape;outputs={g:{k:[] for k in STATIC} for g in GAMES};errs=[]
    rng=np.random.default_rng(seed+41);perm=np.argsort(rng.random((n,m)),axis=1);noise=centered(rng.normal(size=(n,m)))
    for i in range(0,n,batch):
        sl=slice(i,i+batch)
        for g in GAMES:
            a,w=terms(ids[sl],r[sl],facets,pref[sl],tuple(v[sl] for v in pairs),g)
            c,e=signed_credit(a,w);errs.append(float(e.max()))
            c["shuffle"]=np.take_along_axis(c["shapley"],perm[sl],axis=1)
            c["random"]=noise[sl].copy();c["inverse"]=-c["shapley"]
            for key in STATIC:outputs[g][key].append(c[key])
    raw={g:{k:np.concatenate(v) for k,v in x.items()} for g,x in outputs.items()}
    for x in raw.values():
        x["random"]=x["random"]*np.std(x["shapley"],axis=1,keepdims=True)/np.maximum(np.std(x["random"],axis=1,keepdims=True),1e-12)
    # One per-user target based on the original full-game Shapley spread.
    # Matching is per game, so a degenerate new game cannot disable V10.
    matched={};errors=[];doses={}
    for g,x in raw.items():
        matched[g],doses[g],me=match(x,raw["full"]["shapley"]);errors.append(me)
    return matched,raw,doses,max(errs),max(errors)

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

def self_test():
    old_test()
    from tools.shapley_pruning_v8 import mask_game
    rng=np.random.default_rng(13);n=6
    x=rng.uniform(.01,.7,(1,n,2));a=np.concatenate([x,1-(1-x[:,:,:1])*(1-x[:,:,1:])],2)
    w=np.array([[1.,1.,-1.]])
    masks,c,bz=mask_game(n)
    v=[]
    for m in masks:
        z=1-np.prod(1-x[0,np.flatnonzero(m)],axis=0)
        v.append(z[0]*z[1])
    q,e=signed_credit(a,w,3)
    assert np.allclose(q["shapley"][0],c@v,atol=1e-12)
    assert np.allclose(q["banzhaf"][0],bz@v,atol=1e-12)
    pred=[]
    for i in range(n):
        s=[j for j in range(1<<n) if not j&(1<<i) and j.bit_count()==2]
        pred.append(np.mean([v[j|(1<<i)]-v[j] for j in s]))
    assert np.allclose(q["fixed_size"][0],pred,atol=1e-12)
    assert e.max()<1e-12
    print("V13 complementary-interest Shapley, Banzhaf and fixed-size exact enumeration checks passed")
if __name__=="__main__":self_test()
