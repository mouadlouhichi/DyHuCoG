"""Optimization-aligned data valuation for the existing preference projection.

Exact 16-coalition virtual SGD game conditional on frozen graph features.
No mutation of the live model, optimizer, graph or inference function.
The full-model Adam update is NOT claimed to equal this conditional game.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from .protected import bounded

CONTROLS=("off","uniform","shapley","gradient","singleton","banzhaf","loo","loss","random","shuffle","inverse")

def allocations(values):
    if values.shape[-1]!=16:raise ValueError("Four players required")
    phi=[];banzhaf=[]
    for j in range(4):
        b=1<<j
        terms=[values[...,s|b]-values[...,s] for s in range(16) if not s&b]
        phi.append(sum(t/(4*math.comb(3,s.bit_count())) for t,s in zip(terms,[s for s in range(16) if not s&b])))
        banzhaf.append(sum(terms)/8)
    return dict(shapley=torch.stack(phi,-1),banzhaf=torch.stack(banzhaf,-1),
                singleton=values[..., [1,2,4,8]]-values[...,0:1],
                loo=values[...,15:16]-values[..., [14,13,11,7]])

def action(credit,beta=.5,uncertainty=None):
    """Centered bounded mean-one weights. All policies have same maximum range."""
    c=credit-credit.mean()
    rms=c.square().mean().sqrt()
    if float(rms)<1e-12:return torch.ones_like(c)
    d=c/rms
    if uncertainty is not None:
        reliability=c.abs()/(c.abs()+2*uncertainty+.1*rms)
        d=d*reliability;d=d-d.mean()
    return 1+d*(beta/d.abs().max().clamp_min(1.))

def conditional_pool(model,z,aux,users):
    """Capture full local histories for selected users, frozen other components."""
    ids=[];owners=[];edge=[]
    for j,u in enumerate(users):
        a,b=model.data.core.indptr[u:u+2]
        ids.extend(model.data.core.indices[a:b]);owners.extend([j]*(b-a));edge.extend(range(a,b))
    dev=z.device
    idx=torch.as_tensor(ids,device=dev,dtype=torch.long)
    owner=torch.as_tensor(owners,device=dev,dtype=torch.long)
    w=aux["effective_weight"][torch.as_tensor(edge,device=dev,dtype=torch.long)].detach()
    item=z[model.nu:].detach()
    # Match ProtectedModel.messages' global norm floor exactly, not a selected subset floor.
    floor=item.norm(dim=-1,keepdim=True).mean()*.15
    limit=item[idx].norm(dim=-1,keepdim=True).clamp_min(floor.clamp_min(1e-6))
    bg=aux["background"][torch.as_tensor(users,device=dev)].detach()
    mass=w.new_zeros(len(users)).index_add(0,owner,w).clamp_min(1e-8)
    return item.double(),bg.double(),item[idx].double(),owner,w.double(),mass.double(),limit.double()

def user_vectors(theta,context,local_scale):
    item,bg,h,owner,w,mass,limit=context
    msg=F.linear(h,theta)
    msg=msg*(limit/msg.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    pool=msg.new_zeros(bg.shape).index_add(0,owner,msg*w[:,None])/mass[:,None]
    return bg+local_scale*pool

def loss_rows(theta,context,local_scale,owner,pos,neg):
    user=user_vectors(theta,context,local_scale)
    item=context[0]
    return F.softplus(-(user[owner]*(item[pos]-item[neg])).sum(-1))

def game(theta,context,local_scale,groups,reward,radius=.02):
    """Group gradients at theta; fixed-denominator virtual update, exact reward."""
    with torch.enable_grad():
        x=theta.detach().requires_grad_(True)
        gradients=[];losses=[]
        denom=torch.cat([w for _,_,_,w in groups]).mean()
        for u,p,n,importance in groups:
            l=(loss_rows(x,context,local_scale,u,p,n)*importance).mean()/denom
            gradients.append(torch.autograd.grad(l,x)[0].detach());losses.append(l.detach())
        g=torch.stack(gradients)
        ru,rp,rn=reward
        before_rows=loss_rows(x,context,local_scale,ru,rp,rn)
        before=before_rows.mean()
        # Trust radius declared without looking at reward or evaluation outcomes.
        step=min(10.,radius*max(float(x.detach().norm()),.1)/max(float(g.mean(0).norm()),1e-12))
    with torch.no_grad():
        values=[]
        for mask in range(16):
            w=x.new_tensor([(mask>>j)&1 for j in range(4)])
            candidate=x-step*torch.einsum("g,gij->ij",w,g)/4
            values.append(before_rows.detach()-loss_rows(candidate,context,local_scale,ru,rp,rn))
        rows=torch.stack(values,dim=-1);v=rows.mean(0);per=allocations(rows)
        # Per-reward-user directional derivative at the empty coalition.
        eps=1e-3;directions=[]
        for j in range(4):
            offset=eps*step*g[j]/4
            directions.append((loss_rows(x+offset,context,local_scale,ru,rp,rn)-loss_rows(x-offset,context,local_scale,ru,rp,rn))/(2*eps))
        per["gradient"]=torch.stack(directions,dim=-1)
        credits={k:t.mean(0) for k,t in per.items()}
        se={k:t.std(0,unbiased=True)/math.sqrt(len(t)) for k,t in per.items()}
        credits["loss"]=torch.stack(losses);se["loss"]=torch.zeros_like(credits["loss"])
    return v,credits,se,g,step

def policy_actions(credits,se,rng,beta=.5):
    sh=credits["shapley"]
    perm=torch.as_tensor(rng.permutation(4),device=sh.device)
    c=dict(credits,random=sh.new_tensor(rng.normal(size=4)),shuffle=sh[perm],inverse=-sh)
    unc=dict(se,shuffle=se["shapley"][perm],inverse=se["shapley"])
    weights={k:action(v,beta,unc.get(k)) for k,v in c.items() if k!="random"}
    # Random action uses the same realized norm as Shapley, when feasible.
    direction=action(c["random"],beta)-1
    target=(weights["shapley"]-1).norm()
    delta=direction*target/direction.norm().clamp_min(1e-12)
    weights["random"]=1+delta*(beta/delta.abs().max().clamp_min(beta))
    return {**weights,"uniform":torch.ones_like(sh),"off":torch.ones_like(sh)}

def episode(model,z,aux,users,rng,radius=.02,beta=.5,probe_holdout=True,negative_by_edge=None):
    """Four equally sized groups; one sampled core interaction per user per group.
    Independent probe positives split between attribution and evaluation if requested.
    """
    d=model.data;device=z.device
    ctx=conditional_pool(model,z,aux,users);theta=model.pref.weight.detach().double()
    def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.long)
    width=min(4,int(np.diff(d.core.indptr)[users].min())//4)
    own=tensor(np.repeat(np.arange(len(users)),width))
    edge_rows=[];neg_rows=[];credit_pos=[];eval_pos=[];credit_neg=[];eval_neg=[]
    for u in users:
        a,b=d.core.indptr[u:u+2]
        edge_rows.append(rng.choice(np.arange(a,b),4*width,replace=False))
        q=d.probe.indices[d.probe.indptr[u]:d.probe.indptr[u+1]]
        q=rng.permutation(q);credit_pos.append(q[0]);eval_pos.append(q[1] if probe_holdout else q[0])
        seen=d.train.indices[d.train.indptr[u]:d.train.indptr[u+1]]
        unseen=np.setdiff1d(np.arange(model.ni),seen,assume_unique=True)
        draws=rng.choice(unseen,4*width+2,replace=len(unseen)<4*width+2)
        neg_rows.append(draws[:-2] if negative_by_edge is None else negative_by_edge[edge_rows[-1]])
        credit_neg.append(draws[-2]);eval_neg.append(draws[-1])
    edges=np.array(edge_rows);ns=np.array(neg_rows)
    groups=[]
    reference=aux["cf"].detach().double()
    global_users=tensor(np.repeat(users,width))
    for j in range(4):
        p=tensor(d.core.indices[edges[:,j*width:(j+1)*width]].ravel())
        n=tensor(ns[:,j*width:(j+1)*width].ravel())
        margin=(reference[global_users]*(reference[model.nu+p]-reference[model.nu+n])).sum(-1)
        importance=1+torch.exp(-margin.abs())
        groups.append((own,p,n,importance))
    reward=(tensor(np.arange(len(users))),tensor(credit_pos),tensor(credit_neg))
    holdout=(tensor(np.arange(len(users))),tensor(eval_pos),tensor(eval_neg))
    v,c,se,g,step=game(theta,ctx,model.local_scale,groups,reward,radius)
    w=policy_actions(c,se,rng,beta)
    return ctx,theta,edges,holdout,v,c,g,w,step

def interaction_share(v):
    m=v.clone()
    for j in range(4):
        for s in range(16):
            if s&(1<<j):m[s]-=m[s^(1<<j)]
    absolute=m[[s for s in range(1,16) if s.bit_count()>=2]].abs().sum()
    return float(absolute/m[1:].abs().sum().clamp_min(1e-12)),float(absolute)

def refresh(model,data,source,seed,epoch,episodes=512,radius=.02,beta=.5,negative_by_edge=None):
    """Sparse rotating coverage; only valued core edges receive non-unit weights."""
    model.eval()
    with torch.no_grad():z,aux=model(False)
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,726]))
    eligible=np.flatnonzero((np.diff(data.core.indptr)>=4)&(np.diff(data.probe.indptr)>=1))
    eligible=rng.permutation(eligible)[:episodes*8]
    weights=np.ones(data.core.nnz,np.float32);stats=[];visited=0
    for start in range(0,len(eligible)-7,8):
        users=eligible[start:start+8]
        ctx,theta,edges,holdout,v,c,g,w,step=episode(model,z,aux,users,rng,radius,beta,False,negative_by_edge)
        chosen=w[source].detach().cpu().numpy()
        weights[edges]=np.broadcast_to(np.repeat(chosen,edges.shape[1]//4),edges.shape)
        visited+=edges.size
        share,mass=interaction_share(v)
        stats.append((share,mass,float((c["shapley"].sum()-v[-1]+v[0]).abs()),float((w["shapley"]-w["gradient"]).abs().mean())))
    model.train()
    return weights,dict(episodes=len(stats),visited=visited,coverage=visited/max(1,data.core.nnz),
                         weight_std=float(weights.std()),weight_min=float(weights.min()),weight_max=float(weights.max()),
                         mean_interaction_share=float(np.mean([x[0] for x in stats])) if stats else 0.,
                         mean_absolute_interaction=float(np.mean([x[1] for x in stats])) if stats else 0.,
                         efficiency_max=max([x[2] for x in stats],default=0.),
                         mean_shapley_gradient_action=float(np.mean([x[3] for x in stats])) if stats else 0.,
                         scope="conditional preference-projection virtual SGD; actual full-model Adam uses detached edge weights")
