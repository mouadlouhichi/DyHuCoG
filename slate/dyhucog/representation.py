"""Trainable interest representations and exact coalition supervision.

The protected encoder remains the anchor. Coalition players are four
trainable history-derived interest vectors, not independent training edges.
The same nonlinear fusion is used in the teacher and the deployed scorer.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .protected import ProtectedModel
from .interest import communities

CONTROLS=("uniform","shapley","gradient","singleton","random","shuffle","inverse")

def coalition_users(base,vectors,attention,masks,cap=.20):
    """[users, coalitions, dim]; empty coalition exactly equals the anchor."""
    w=attention[:,None,:]*masks[None,:,:]
    pool=torch.einsum("umg,ugd->umd",w,vectors)/(.25+w.sum(-1,keepdim=True))
    pool=torch.tanh(pool)
    limit=base.norm(dim=-1,keepdim=True).clamp_min(1e-6)[:,None,:]
    pool=pool*(limit/pool.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    return base[:,None,:]+cap*pool

class CooperativeRepresentation(ProtectedModel):
    def __init__(self,*args,interest_cap=.20,**kwargs):
        super().__init__(*args,**kwargs)
        dim=self.emb.shape[1]
        self.interest_cap=interest_cap
        self.interest_projection=nn.Linear(dim,dim,bias=False)
        self.interest_context=nn.Linear(dim,dim,bias=False)
        self.interest_key=nn.Linear(dim,dim,bias=False)
        self.interest_gate=nn.Linear(dim,4)
        nn.init.zeros_(self.interest_projection.weight)
        nn.init.zeros_(self.interest_context.weight)
        nn.init.eye_(self.interest_key.weight)
        nn.init.zeros_(self.interest_gate.weight);nn.init.zeros_(self.interest_gate.bias)
        self._prototype_cache=None

    def set_weights(self,w):
        super().set_weights(w)
        self._prototype_cache=None

    def prototypes(self,cf):
        if self._prototype_cache is None:
            with torch.no_grad():
                item=cf[self.nu:].detach().cpu().numpy()
                x=np.zeros((self.nu,4,item.shape[1]),np.float32)
                for u in range(self.nu):
                    ids=self.data.core.indices[self.data.core.indptr[u]:self.data.core.indptr[u+1]]
                    hist=item[ids]
                    if len(hist)>=4:
                        _,membership=communities(hist,4)
                        x[u]=(membership.T@hist)/membership.sum(0)[:,None].clip(min=1e-8)
                    elif len(hist):
                        x[u]=hist[np.arange(4)%len(hist)]
                self._prototype_cache=torch.as_tensor(x,device=cf.device,dtype=cf.dtype)
        return self._prototype_cache

    def forward(self,train_views=True):
        z,aux=super().forward(train_views)
        base=z[:self.nu];proto=self.prototypes(aux["cf"])
        # Contextual trainable representations, initialized at zero residual.
        vectors=self.interest_projection(proto)+self.interest_context(base)[:,None,:]*torch.tanh(proto)
        logits=self.interest_gate(base)+(F.normalize(self.interest_key(proto),dim=-1)*F.normalize(base,dim=-1)[:,None,:]).sum(-1)
        attention=torch.softmax(logits,dim=-1)
        full=coalition_users(base,vectors,attention,base.new_ones((1,4)),self.interest_cap)[:,0]
        aux.update(interest_base=base,interest_vectors=vectors,interest_attention=attention,interest_logits=logits)
        return torch.cat((full,z[self.nu:])),aux

def exact_credit(values):
    """values [...,16], exact Shapley and singleton for four players."""
    if values.shape[-1]!=16:raise ValueError("Expected 16 coalitions")
    phi=[]
    for j in range(4):
        bit=1<<j
        phi.append(sum((values[...,s|bit]-values[...,s])/(4*math.comb(3,s.bit_count())) for s in range(16) if not s&bit))
    return torch.stack(phi,-1),values[..., [1,2,4,8]]-values[...,0:1]

def top_utility(users,positive,negative,scale,negative_valid=None):
    """Per-positive smooth discounted rank vs shared 64 training-unseen negatives.

    Inputs users [U,M,D], positive [U,P,D], negative [U,N,D].
    Returns [U,P,M]. A per-positive top-20 proxy, not exact multi-label NDCG.
    """
    p=torch.einsum("umd,upd->ump",users,positive)
    n=torch.einsum("umd,und->umn",users,negative)
    pair=torch.sigmoid((n[:,:,:,None]-p[:,:,None,:])/scale[:,None,None,None])
    if negative_valid is not None:pair=pair*negative_valid[:,None,:,None]
    rank=1+pair.sum(2)
    value=torch.sigmoid((20.5-rank)/2)/torch.log2(rank+1)
    return value.transpose(1,2)

def target_distribution(credits,valid):
    """Centered mean shrunk by positive-level SE with a common utility floor."""
    c=credits-credits.mean(-1,keepdim=True)
    m=valid[:,:,None].to(c.dtype);count=m.sum(1).clamp_min(1)
    mean=(c*m).sum(1)/count
    variance=((c-mean[:,None])**2*m).sum(1)/(count-1).clamp_min(1)
    se=(variance/count).sqrt()
    rms=((c.square()*m).sum((1,2))/(count[:,0]*4)).sqrt().clamp_min(1e-7)[:,None]
    reliability=mean.abs()/(mean.abs()+2*se+.1*rms)
    reliability=reliability*torch.where(count>1,1.,.5)
    adjusted=mean*reliability
    adjusted=adjusted-adjusted.mean(-1,keepdim=True)
    logits=(adjusted/rms).clamp(-2,2)
    return torch.softmax(logits,-1),reliability.mean(-1)

@torch.no_grad()
def fixed_candidates(model,data,cf):
    # The collaborative parameters are frozen. Cache the same training-unseen
    # reference-ranked candidates across epochs, independently of graph refresh.
    version=model.emb._version
    cached=getattr(model,"_teacher_candidates",None)
    if cached is not None and cached[0]==version:return cached[1],cached[2]
    result=np.zeros((model.nu,64),np.int64);counts=np.zeros(model.nu,np.int64)
    for start in range(0,model.nu,128):
        stop=min(start+128,model.nu)
        score=cf[start:stop]@cf[model.nu:].T
        rr,cc=data.train[start:stop].nonzero()
        score[rr,cc]=-torch.inf
        top=torch.argsort(score,dim=-1,descending=True,stable=True)[:,:64]
        ok=score.gather(1,top).isfinite().cpu().numpy()
        top=top.cpu().numpy()
        for row,u in enumerate(range(start,stop)):
            ids=top[row,ok[row]]
            if not len(ids):raise ValueError("No training-unseen candidates")
            result[u]=np.resize(ids,64);counts[u]=len(ids)
    model._teacher_candidates=(version,result,counts)
    return result,counts

@torch.no_grad()
def teacher(model,data,source,seed,epoch,warm=False):
    if source not in CONTROLS:raise ValueError("Unsupported representation credit")
    model.eval();z,aux=model(False);items=z[model.nu:];device=z.device
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,884]))
    control_rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,885]))
    # All policies draw identical probes and negatives using frozen CF scores.
    negatives,negative_counts=fixed_candidates(model,data,aux["cf"])
    probes=np.zeros((model.nu,4),np.int64);valid=np.zeros_like(probes,dtype=bool)
    training_negative=np.zeros(model.nu,np.int64)
    eligible=[]
    for u in range(model.nu):
        p=data.probe.indices[data.probe.indptr[u]:data.probe.indptr[u+1]]
        if not len(p):continue
        p=rng.choice(p,min(4,len(p)),replace=False);probes[u,:len(p)]=p;probes[u,len(p):]=p[0];valid[u,:len(p)]=True
        training_negative[u]=rng.choice(negatives[u,:negative_counts[u]])
        eligible.append(u)
    if not eligible:raise ValueError("Representation learning needs disjoint probe positives")
    targets=torch.full((model.nu,4),.25,device=device)
    masks=((torch.arange(16,device=device)[:,None]>>torch.arange(4,device=device))&1).to(z.dtype)
    eye=torch.eye(4,device=device,dtype=z.dtype);eps=.01
    masks=torch.cat((masks,1+eps*eye,1-eps*eye))
    metrics={k:[] for k in ("efficiency","interaction_share","reliability","shapley_gradient_target_gap","shapley_singleton_target_gap","target_std")}
    for start in range(0,len(eligible),64):
        us=np.asarray(eligible[start:start+64]);u=torch.as_tensor(us,device=device)
        p=torch.as_tensor(probes[us],device=device);n=torch.as_tensor(negatives[us],device=device)
        m=torch.as_tensor(valid[us],device=device)
        base=aux["interest_base"][u];vec=aux["interest_vectors"][u];att=aux["interest_attention"][u]
        coalition=coalition_users(base,vec,att,masks,model.interest_cap)
        # Fixed scale per user from reference scores on training-unseen candidates.
        ref_items=aux["cf"][model.nu+n];ref_users=aux["cf"][u]
        scale=.15*(ref_items*ref_users[:,None]).sum(-1).std(-1,unbiased=False).clamp_min(.05)
        neg_valid=torch.as_tensor(np.arange(64)[None,:]<negative_counts[us,None],device=device)
        values=top_utility(coalition,items[p],items[n],scale,neg_valid)
        exact,single=exact_credit(values[...,:16])
        grad=(values[...,16:20]-values[...,20:24])/(2*eps)
        sh,rel=target_distribution(exact,m);gr,_=target_distribution(grad,m);si,_=target_distribution(single,m)
        if source=="shapley":target=sh
        elif source=="gradient":target=gr
        elif source=="singleton":target=si
        elif source in ("shuffle","inverse","random"):
            if source=="inverse":c=-exact
            elif source=="shuffle":
                perm=torch.as_tensor(np.stack([control_rng.permutation(4) for _ in us]),device=device)
                c=exact.gather(-1,perm[:,None,:].expand_as(exact))
            else:
                random=torch.as_tensor(control_rng.normal(size=(len(us),1,4)),dtype=z.dtype,device=device)
                random=random-random.mean(-1,keepdim=True)
                centered=exact-exact.mean(-1,keepdim=True)
                c=random/random.norm(dim=-1,keepdim=True).clamp_min(1e-8)*centered.norm(dim=-1,keepdim=True)
            target,_=target_distribution(c,m)
        else:target=torch.full_like(sh,.25)
        if warm:target=torch.full_like(target,.25)
        targets[u]=target
        mob=values[...,:16].clone()
        for j in range(4):
            for s in range(16):
                if s&(1<<j):mob[...,s]-=mob[...,s^(1<<j)]
        high=[s for s in range(1,16) if s.bit_count()>=2]
        mass=mob[...,high].abs().sum(-1)
        share=mass/mob[...,1:].abs().sum(-1).clamp_min(1e-8)
        metrics["interaction_share"].extend(share[m].cpu().tolist())
        metrics["efficiency"].extend((exact.sum(-1)-(values[...,15]-values[...,0])).abs()[m].cpu().tolist())
        metrics["reliability"].extend(rel.cpu().tolist())
        metrics["shapley_gradient_target_gap"].extend((sh-gr).abs().mean(-1).cpu().tolist())
        metrics["shapley_singleton_target_gap"].extend((sh-si).abs().mean(-1).cpu().tolist())
        metrics["target_std"].extend(target.std(-1,unbiased=False).cpu().tolist())
    stats={k:float(np.mean(v)) for k,v in metrics.items()}
    stats.update(eligible_users=len(eligible),probe_count=int(valid.sum()),efficiency_max=max(metrics["efficiency"]),source=source,warm=warm,
                 scope="training-only positive-level exact coalition supervision; no validation/test targets")
    return dict(target=targets,eligible=torch.as_tensor(valid.any(1),device=device),positive=torch.as_tensor(probes[:,0],device=device),
                negative=torch.as_tensor(training_negative,device=device)),stats

def cooperative_loss(model,z,aux,users,teacher_state,guide=True):
    """Common probe BPR; weighted singleton BPR and attention KL provide guidance."""
    u=torch.unique(users)
    u=u[teacher_state["eligible"][u]]
    zero=z.new_zeros(())
    if not len(u):return zero,zero,zero
    p=teacher_state["positive"][u];n=teacher_state["negative"][u]
    diff=z[model.nu+p]-z[model.nu+n]
    rank=F.softplus(-(z[u]*diff).sum(-1)).mean()
    if not guide:return rank,zero,zero
    target=teacher_state["target"][u]
    one=coalition_users(aux["interest_base"][u],aux["interest_vectors"][u],aux["interest_attention"][u],torch.eye(4,device=z.device,dtype=z.dtype),model.interest_cap)
    single=(F.softplus(-torch.einsum("ugd,ud->ug",one,diff))*target).sum(-1).mean()
    kl=F.kl_div(F.log_softmax(aux["interest_logits"][u],dim=-1),target,reduction="batchmean")
    return rank,single,kl
