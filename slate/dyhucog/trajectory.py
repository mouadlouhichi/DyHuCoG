"""DV2: multi-step Adam coalition games and a learned Harsanyi utility model.

Every coalition starts from identical parameters and fresh Adam state.
All trainable recommender parameters may change; frozen graph topology and
graph weights are shared inside each episode. No evaluation labels enter updates.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data_valuation import allocations, action, interaction_share

CONTROLS=("off","uniform","shapley","gradient","singleton","banzhaf","loo","loss","random","shuffle","inverse")
PRUNE_CONTROLS=("prune_shapley","prune_random","prune_loss")
MASKS=torch.tensor([[(s>>j)&1 for j in range(4)] for s in range(16)],dtype=torch.float32)

def snapshot(model):
    return {k:p.detach().clone() for k,p in model.named_parameters() if p.requires_grad}

@torch.no_grad()
def restore(model,state):
    for k,p in model.named_parameters():
        if k in state:p.copy_(state[k]);p.grad=None

def ranking(z,nu,reward):
    u,p,n=reward
    positive=(z[u]*z[nu+p]).sum(-1)
    negative=(z[u,None]*z[nu+n]).sum(-1)
    scale=.2*negative.std(-1,unbiased=False).clamp_min(.05)
    rank=1+torch.sigmoid((negative-positive[:,None])/scale[:,None]).sum(-1)
    return torch.sigmoid((20.5-rank)/2)/torch.log2(rank+1)

def batch_loss(model,z,batch):
    u,p,n=batch
    return F.softplus(-(model.score(z,u,p)-model.score(z,u,n)))

def optimize(model,state,groups,weights,steps=3,lr=.0005):
    """Real Adam steps on all existing trainable parameters; no inference changes.

    Fixed grand-group denominator avoids changing the update scale by subset size.
    Rank-only inner objective, not the outer auxiliary losses.
    """
    restore(model,state)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=lr)
    model.eval() # no dropout, but gradients enabled
    for _ in range(steps):
        opt.zero_grad(set_to_none=True);z,_=model(False)
        loss=sum(w*batch_loss(model,z,b).mean() for w,b in zip(weights,groups))/4
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite trajectory loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    with torch.no_grad():return model(False)[0].detach()

def make_episode(model,d,users,rng,negative_by_edge=None,holdout=True):
    device=model.emb.device
    def T(x):return torch.as_tensor(np.asarray(x),device=device,dtype=torch.long)
    width=min(4,int(np.diff(d.core.indptr)[users].min())//4)
    es=[];ns=[];cp=[];hp=[];rn=[]
    with torch.no_grad():
        # Frozen collaborative scores for DyHuCoG; current MF for positive control.
        ref=model.cf() if getattr(model,"protected",False) else model(False)[0]
        ref_scores=(ref[T(users)]@ref[model.nu:].T).cpu().numpy()
    nreward=min(64,min(model.ni-d.train[u].nnz for u in users))
    for row,u in enumerate(users):
        a,b=d.core.indptr[u:u+2];e=rng.choice(np.arange(a,b),4*width,replace=False)
        seen=d.train[u].indices;unseen=np.setdiff1d(np.arange(model.ni),seen,assume_unique=True)
        if not len(unseen):raise ValueError("No unseen items")
        n=rng.choice(unseen,len(e),replace=len(unseen)<len(e)) if negative_by_edge is None else negative_by_edge[e]
        q=rng.permutation(d.probe[u].indices)
        es.append(e);ns.append(n);cp.append(q[0]);hp.append(q[1] if holdout else q[0])
        # Fixed reference-hard and random candidate mixture; no held-out labels.
        order=unseen[np.argsort(-ref_scores[row,unseen],kind="stable")]
        hard=order[:nreward//2]
        other=np.setdiff1d(unseen,hard,assume_unique=True)
        rn.append(np.r_[hard,rng.choice(other,nreward-len(hard),replace=False)])
    e=np.array(es);n=np.array(ns);u=T(np.repeat(users,width))
    groups=[(u,T(d.core.indices[e[:,j*width:(j+1)*width]].ravel()),T(n[:,j*width:(j+1)*width].ravel())) for j in range(4)]
    return groups,(T(users),T(cp),T(rn)),(T(users),T(hp),T(rn)),e

@torch.no_grad()
def features(model,z,groups,reward):
    """Permutation-equivariant group descriptors from current scores, not labels outside reward."""
    u,p,n=reward
    r=ranking(z,model.nu,reward).mean()
    out=[]
    for b in groups:
        uu,pp,nn=b
        a=model.score(z,uu,pp);c=model.score(z,uu,nn);m=a-c
        out.append(torch.stack((a.mean(),c.mean(),m.mean(),m.std(unbiased=False),
                                F.softplus(-m).mean(),(m<0).float().mean(),
                                z[uu].norm(dim=-1).mean(),z[model.nu+pp].norm(dim=-1).mean(),r)))
    return torch.stack(out)

def exact_game(model,groups,reward,steps=3,lr=.0005):
    state=snapshot(model);mode=model.training
    try:
        model.eval()
        with torch.no_grad():
            z,_=model(False);before=ranking(z,model.nu,reward);x=features(model,z,groups,reward)
            losses=torch.stack([batch_loss(model,z,b).mean() for b in groups])
        # First-order gradient alignment on same ranking reward, at starting point.
        params=[p for p in model.parameters() if p.requires_grad]
        z,_=model(False);rg=torch.autograd.grad(ranking(z,model.nu,reward).mean(),params,allow_unused=True)
        g=[]
        for b in groups:
            z,_=model(False)
            gg=torch.autograd.grad(batch_loss(model,z,b).mean(),params,allow_unused=True)
            terms=[(a*c).sum() for a,c in zip(rg,gg) if a is not None and c is not None]
            g.append(-sum(terms,z.new_zeros(())))
        values=[torch.zeros_like(before)]
        for mask in MASKS[1:]:
            z=optimize(model,state,groups,mask.to(model.emb.device),steps,lr)
            values.append(ranking(z,model.nu,reward)-before)
        rows=torch.stack(values,-1).detach();v=rows.mean(0)
        c=allocations(v);c["gradient"]=torch.stack(g).detach();c["loss"]=losses
        return x.detach(),v,c,rows
    finally:
        restore(model,state);model.train(mode)

class HarsanyiValuator(nn.Module):
    """Shared subset functions: coefficient for each nonempty subset.
    v(S)=sum_{T subset S} h(T). Shapley is exactly sum h(T)/|T| for this surrogate.
    Permutation-equivariant through sum pooling and shared MLP by subset size.
    """
    def __init__(self,dim=9,hidden=32):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden))
        self.head=nn.ModuleList([nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1)) for _ in range(4)])
        self.register_buffer("masks",MASKS[1:].clone())
        contain=((MASKS[:,None,:]>=MASKS[None,1:,:]).all(-1)).float()
        self.register_buffer("contain",contain)
        self.register_buffer("center",torch.zeros(dim))
        self.register_buffer("scale",torch.ones(dim))
        self.register_buffer("utility_scale",torch.ones(()))
    def forward(self,x):
        h=self.enc((x-self.center)/self.scale)
        pooled=torch.einsum("sg,bgd->bsd",self.masks,h)/self.masks.sum(-1)[None,:,None]
        coeff=torch.stack([self.head[int(m.sum())-1](pooled[:,i]).squeeze(-1) for i,m in enumerate(self.masks)],-1)
        return (coeff@self.contain.T)*self.utility_scale

def fit_valuator(x,v,seed=1,epochs=200):
    # Training episodes only; independent evaluation episodes never passed here.
    x=torch.stack(x).detach();v=torch.stack(v).detach()
    # Initialize on CPU with a local RNG context, preserve outer training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        m=HarsanyiValuator(x.shape[-1]).to(x.device)
    with torch.no_grad():
        m.center.copy_(x.reshape(-1,x.shape[-1]).mean(0))
        m.scale.copy_(x.reshape(-1,x.shape[-1]).std(0,unbiased=False).clamp_min(1e-4))
        m.utility_scale.copy_(v.abs().mean().clamp_min(1e-6))
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        pred=m(x);loss=((pred-v)/m.utility_scale).square().mean()
        loss.backward();opt.step()
    return m.eval()

class ValuatorEnsemble(nn.Module):
    def __init__(self,members):
        super().__init__();self.members=nn.ModuleList(members)
    def forward(self,x):
        return torch.stack([m(x) for m in self.members]).mean(0)
    @torch.no_grad()
    def estimate(self,x):
        values=torch.stack([m(x[None])[0] for m in self.members])
        credits=allocations(values)
        # Bootstrap disagreement: epistemic proxy, not calibrated CI.
        return values.mean(0),{k:v.std(0,unbiased=False) for k,v in credits.items()}

def fit_ensemble(x,v,seed=1,epochs=200,members=3):
    rng=np.random.default_rng(seed)
    models=[]
    for j in range(members):
        ix=rng.integers(len(x),size=len(x))
        models.append(fit_valuator([x[i] for i in ix],[v[i] for i in ix],seed+j+1,epochs))
    return ValuatorEnsemble(models).eval()

def weights_for(c,source,rng,beta=.5,prune=False,uncertainty=None):
    sh=c["shapley"]
    if source.startswith("prune_"):source=source[6:];prune=True
    if source in ("off","uniform"):return torch.ones_like(sh)
    if source=="random":value=sh.new_tensor(rng.normal(size=4))
    elif source=="shuffle":
        perm=torch.as_tensor(rng.permutation(4),device=sh.device);value=sh[perm]
    elif source=="inverse":value=-sh
    else:value=c[source]
    uncertainty=uncertainty or {}
    se=uncertainty.get(source)
    if source=="shuffle":se=uncertainty.get("shapley")
    if source=="inverse":se=uncertainty.get("shapley")
    # Shuffle both values and their uncertainty together.
    if source=="shuffle" and se is not None:se=se[perm]
    w=action(value,beta,se)
    if prune:
        # No pruning when all estimates are uninformative: retain matched action
        # counts for explicitly declared pruning controls by stable tie order.
        pruned=torch.full_like(sh,4/3);pruned[torch.argmin(w)]=0;return pruned
    if source=="random":
        delta=w-1;target=(action(sh,beta,uncertainty.get("shapley"))-1).norm()
        delta=delta*target/delta.norm().clamp_min(1e-12)
        w=1+delta*(beta/delta.abs().max().clamp_min(beta))
    return w

def refresh_trajectory(model,data,source,seed,epoch,episodes=16,steps=3,lr=.0005,beta=.5,negative_by_edge=None,prune=False):
    """Train a separate metric-valuator on actual coalition trajectories, then
    apply on disjoint user groups; no persistent state or inference overhead."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,842]))
    eligible=rng.permutation(np.flatnonzero((np.diff(data.core.indptr)>=4)&(np.diff(data.probe.indptr)>=1)))
    # Fit on at most 16 episodes, predict on remaining users. Synthetic has 32 users.
    nfit=min(episodes,max(1,len(eligible)//16))
    xs=[];vs=[]
    for j in range(nfit):
        ids=eligible[j*8:(j+1)*8]
        if len(ids)!=8:break
        groups,reward,_,_=make_episode(model,data,ids,rng,negative_by_edge,False)
        x,v,_,_=exact_game(model,groups,reward,steps,lr);xs.append(x);vs.append(v)
    if not xs:raise ValueError("Not enough trajectory teacher episodes")
    valuator=fit_ensemble(xs,vs,seed*1000+epoch)
    # Fresh calibration games are never passed into the fitted ensemble.
    n_audit=min(4,max(0,(len(eligible)-len(xs)*8)//16))
    audit=[]
    for j in range(n_audit):
        start=(len(xs)+j)*8;ids=eligible[start:start+8]
        groups,reward,_,_=make_episode(model,data,ids,rng,negative_by_edge,False)
        x,v,c,_=exact_game(model,groups,reward,steps,lr)
        with torch.no_grad():
            pred,se=valuator.estimate(x);pc=allocations(pred)["shapley"];ec=c["shapley"]
            cos=F.cosine_similarity((pc-pc.mean())[None],(ec-ec.mean())[None],eps=1e-8)
            audit.append((float((pred-v).square().mean()),float(v.square().mean()),float(cos)))
    rel_mse=sum(a[0] for a in audit)/max(sum(a[1] for a in audit),1e-20) if audit else None
    cos=float(np.mean([a[2] for a in audit])) if audit else None
    reliable=bool(audit and rel_mse<1. and cos>.5)
    model.eval()
    with torch.no_grad():z,_=model(False)
    w=np.ones(data.core.nnz,np.float32);vis=0;shares=[];gaps=[]
    for start in range((len(xs)+n_audit)*8,len(eligible)-7,8):
        ids=eligible[start:start+8];groups,reward,_,edges=make_episode(model,data,ids,rng,negative_by_edge,False)
        with torch.no_grad():
            x=features(model,z,groups,reward)
            v,se=valuator.estimate(x);c=allocations(v)
            c["loss"]=torch.stack([batch_loss(model,z,b).mean() for b in groups])
        # Gradient control is a true first-order derivative, not surrogate singleton.
        if source=="gradient":
            params=[p for p in model.parameters() if p.requires_grad]
            zz,_=model(False);rg=torch.autograd.grad(ranking(zz,model.nu,reward).mean(),params,allow_unused=True)
            gg=[]
            for b in groups:
                zz,_=model(False);g=torch.autograd.grad(batch_loss(model,zz,b).mean(),params,allow_unused=True)
                gg.append(-sum([(a*c).sum() for a,c in zip(rg,g) if a is not None and c is not None],zz.new_zeros(())))
            c["gradient"]=torch.stack(gg).detach()
        a=weights_for(c,source,rng,beta,prune,se).cpu().numpy() if reliable else np.ones(4,np.float32)
        w[edges]=np.broadcast_to(np.repeat(a,edges.shape[1]//4),edges.shape)
        vis+=edges.size;shares.append(interaction_share(v)[0])
    model.train()
    return w,dict(teacher_episodes=len(xs),visited=vis,coverage=vis/max(1,data.core.nnz),weight_std=float(w.std()),
                  audit_episodes=n_audit,surrogate_relative_mse=rel_mse,mean_credit_cosine=cos,activation=reliable,
                  active_edges=int((np.abs(w-1)>1e-8).sum()),mean_predicted_interaction_share=float(np.mean(shares)) if shares else 0.,
                  scope="learned Harsanyi surrogate of multi-step rank-only Adam trajectories; disjoint fit/application user groups")
