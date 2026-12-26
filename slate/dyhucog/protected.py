"""Protected IHGCL-style backbone with trainable DyHuCoG residuals.
Reference selected on validation only. Local game matches the conditional score.
"""
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .models import Model
from .graph import hyper

def checkpoint_info(a,d):
    p=Path(a.backbone_checkpoint).resolve()
    if p.name!="selected.pt":raise ValueError("Use reference selected.pt")
    root=p.parent
    if not (root/"complete.json").is_file():raise ValueError("Backbone reference not complete")
    m=json.loads((root/"manifest.json").read_text());cfg=m["config"]
    if m["split_sha"]!=d.fingerprint:raise ValueError("Backbone split mismatch")
    fixed=getattr(a,"aligned_fixed",False) or (a.model=="ihgcl_rebuilt" and (a.protocol=="released-fixed" or a.fixed_epoch))
    expected="fixed-final-epoch" if fixed else "validation-ndcg"
    if m.get("selection")!=expected:raise ValueError("Reference selection mismatch: "+expected)
    if cfg["model"]!="ihgcl_rebuilt" or cfg["credit"]!="uniform":raise ValueError("Reference must be rebuilt IHGCL")
    for key in ("seed","dim","layers","dataset","protocol","view_mode"):
        if cfg[key]!=getattr(a,key):raise ValueError("Backbone config mismatch: "+key)
    s=json.loads((root/("complete.json" if fixed else "validation.json")).read_text())
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    complete=json.loads((root/"complete.json").read_text())
    if complete.get("checkpoint_sha256",sha)!=sha:raise ValueError("Reference checkpoint digest mismatch")
    actual={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(Path(__file__).parent.glob("*.py"))}
    if m["source"]!=actual:raise ValueError("Reference source differs; train a matched reference with current source")
    return dict(sha256=sha,epoch=s["selected_epoch"] if fixed else s["epoch"],ndcg=None if fixed else s["metrics"]["ndcg"],split_sha=m["split_sha"],selection=expected)

def load_reference(model,a,d):
    info=checkpoint_info(a,d)
    ck=torch.load(a.backbone_checkpoint,map_location="cpu",weights_only=False)
    if ck["epoch"]!=info["epoch"]:raise ValueError("Reference checkpoint/validation epoch mismatch")
    params=ck["parameters"]
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name=="emb" or name.startswith("intent_encoder."):
                if name not in params or p.shape!=params[name].shape:raise ValueError("Reference parameter mismatch: "+name)
                p.copy_(params[name].to(p.device))
    return info

def bounded(x,ref):
    floor=ref.norm(dim=-1,keepdim=True).mean().detach()*.15
    cap=ref.norm(dim=-1,keepdim=True).clamp_min(floor.clamp_min(1e-6))
    return x*(cap/x.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)

class ProtectedModel(Model):
    def __init__(self,data,device,dim=64,layers=2,ablation="none",view_mode="topk",
                 local_scale=.12,metadata=True,residual_cap=.20,repair=False,transfer="both",paired=False,cold_prior=False):
        super().__init__(data,device,"dyhucog",dim,layers,ablation,version="v2",
                         fusion="residual",local_scale=local_scale,metadata=metadata,
                         intent_mode="metapath",view_mode=view_mode)
        if not 0<residual_cap<=.5:raise ValueError("residual cap must be in (0,.5]")
        self.protected=True;self.residual_cap=residual_cap;self.transfer=transfer
        self.repair=repair;self.paired=paired;self.cold_prior=cold_prior
        if paired:self.edge_att.requires_grad_(False)
        self._cold_cache=None
        for view in self.intent_encoder.views:view.denoise=False
        self.intent_projection=nn.Linear(dim,dim,bias=False)
        self.dynamic_projection=nn.Linear(dim,dim,bias=False)
        nn.init.eye_(self.intent_projection.weight);nn.init.eye_(self.dynamic_projection.weight)
        nn.init.eye_(self.pref.weight)
        self.denoise_gate=nn.Linear(dim,1)
        nn.init.zeros_(self.denoise_gate.weight);nn.init.zeros_(self.denoise_gate.bias)
        self.meta_projection=nn.Linear(dim,dim,bias=False) if repair else nn.Identity()
        if repair:
            for layer in (self.intent_projection,self.dynamic_projection,self.pref,self.meta_projection):
                nn.init.zeros_(layer.weight)
        self._base_cache=None;self._dyn_cache=None
        self.emb.requires_grad_(False)
        self.intent_encoder.requires_grad_(False)
        self.att.requires_grad_(False);self.scale_raw.requires_grad_(False)

    def set_weights(self,w):
        super().set_weights(w)
        self._base_cache=None;self._dyn_cache=None;self._cold_cache=None

    def cf(self,adj=None,noise=False):
        a=self.adj if adj is None else adj
        x=self.emb;layers=[]
        for _ in range(self.layers):
            x=torch.sparse.mm(a,x);layers.append(x)
        return torch.stack(layers).mean(0)

    def reference_features(self):
        if self._base_cache is None:
            with torch.no_grad():
                e=self.cf()
                a,b,_=self.intent_encoder(self.emb,False)
                self._base_cache=(e.detach(),a.detach(),b.detach())
        return self._base_cache

    def messages(self,item):
        return bounded(super().messages(item),item)

    def query_margin(self,z,aux,u,p,n,edge_index):
        # Remove the supervised positive from the local history during training.
        # Global features remain fixed and may contain this training interaction.
        w=aux["effective_weight"]
        mass=w.new_zeros(self.nu).index_add(0,self.eu,w)
        wp=w[edge_index]
        message=self.messages(z[self.nu:])[p]
        left=mass[u]-wp
        pool=(aux["local"][u]*mass[u,None]-message*wp[:,None])/left.clamp_min(1e-8)[:,None]
        pool=torch.where(left[:,None]>1e-8,pool,torch.zeros_like(pool))
        query=aux["background"][u]+self.local_scale*pool
        return (query*(z[self.nu+p]-z[self.nu+n])).sum(-1)

    def forward(self,train_views=True):
        e,a,b=self.reference_features()
        zero=e.new_zeros(())
        if self.ablation=="no_context":b=torch.zeros_like(b)
        if self.ablation=="no_hyper":a=torch.zeros_like(a);b=torch.zeros_like(b)
        za,ba,ra=self.auto(a,0,self.training and train_views)
        zb,bb,rb=self.auto(b,1,self.training and train_views)
        if self.ablation=="no_context":zb=torch.zeros_like(zb);bb=torch.zeros_like(bb);rb=zero
        if self.ablation=="no_hyper":
            za=torch.zeros_like(za);zb=torch.zeros_like(zb);ba=torch.zeros_like(ba);bb=torch.zeros_like(bb);ra=rb=zero
        if self._dyn_cache is None:
            with torch.no_grad():
                h=self.h1 if self.ablation=="no_dynamic" or self.transfer=="local" else self.dyn
                d=hyper(h,e)
                if self.ablation not in ("no_hierarchy","no_hyper"):
                    d=.5*(d+hyper(h,d))
                self._dyn_cache=d
        d=self._dyn_cache
        if self.ablation=="no_hyper":d=torch.zeros_like(d)
        ctx=self.context(zb) if self.ablation not in ("no_context","no_hyper") else torch.zeros_like(e)
        intent=bounded(self.intent_projection(za+ctx),e)
        denoise=.5+.5*torch.sigmoid(self.denoise_gate(d))
        dyn=bounded(self.dynamic_projection(d),e)*denoise
        gates=.10+.90*torch.sigmoid(self.residual_gate(e)) if self.ablation!="no_attention" else torch.full((len(e),2),.55,device=e.device)
        gates=gates*(self.residual_cap/2)
        if self.ablation=="no_hyper":gates=gates*0
        z=e+gates[:,0:1]*intent+gates[:,1:2]*dyn
        if self.metadata and self.features.shape[1] and self.ablation!="no_context":
            meta=bounded(self.meta_projection(torch.sparse.mm(self.features,self.meta_emb)),e)
            z=z+self.residual_cap*.25*self.cold_mix[:,None]*meta
        if self.cold_prior and self.ablation!="no_context" and self.data.item_meta.shape[1]:
            # Fit metadata prototypes on warm training items only. Never read held-out labels.
            if self._cold_cache is None:
                with torch.no_grad():
                    import numpy as np
                    x=torch.as_tensor(self.data.item_meta.toarray(),device=e.device,dtype=e.dtype)
                    x=F.normalize(x,dim=-1)
                    degree=torch.as_tensor(np.asarray(self.data.core.sum(0)).ravel(),device=e.device)
                    warm=degree>=5
                    cold=(degree==0)&(x.norm(dim=-1)>0)
                    if warm.any():
                        xx=x[warm];yy=e[self.nu:][warm]
                        coef=torch.linalg.solve(xx.T@xx+torch.eye(x.shape[1],device=e.device)*1.,xx.T@yy)
                        prior=x@coef
                        cap=yy.norm(dim=-1).median()
                        prior=prior*(cap/prior.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
                        self._cold_cache=prior*cold[:,None]
                    else:self._cold_cache=torch.zeros_like(e[self.nu:])
            z=torch.cat((z[:self.nu],z[self.nu:]+.25*self._cold_cache))
        item=z[self.nu:];bg=z[:self.nu]
        local,effective,edge_gate=self.pool(item,bg,weighted=self.ablation!="no_dynamic" and self.transfer!="global")
        z=torch.cat((bg+self.local_scale*local,item))
        kl=zero
        if self.ablation not in ("no_autoencoder","no_hyper"):
            for h in (ba,bb) if self.ablation!="no_context" else (ba,):
                mu,raw=h.chunk(2,dim=-1)
                std=F.softplus(raw).clamp_min(1e-6)
                kl=kl+.5*(mu.square()+std.square()-1-2*std.log()).sum(-1).mean()
        return z,{"views":(za,zb),"cf":e,"hyper":intent+dyn,"rec":ra+rb,"ib":kl,
                  "background":bg,"local":local,"effective_weight":effective,"edge_gate":edge_gate,
                  "fusion":torch.cat((torch.ones_like(gates[:,:1]),gates),1)}
