import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from .graph import adjacency,semantic,hyper,edge_dropout

MODELS=("mf","ncf","hccf","genremf","lightgcn","sgl","simgcl","lightgcl","recdcl","hpcf","ihgcl","ihgcl_rebuilt","dyhucog")
ABLATIONS=("none","no_hyper","no_attention","no_context","no_diversity","no_autoencoder","no_contrast","no_dynamic","no_hierarchy","no_preference","no_ib","no_iicl","no_icl","no_cold_prior","no_cooperative")

def nce(a,b,temp=.2):
    a=F.normalize(a,dim=-1); b=F.normalize(b,dim=-1)
    logits=a@b.T/temp
    labels=torch.arange(len(a),device=a.device)
    return (F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))*.5

class Model(nn.Module):
    def __init__(self,data,device,name="dyhucog",dim=64,layers=2,ablation="none",bottleneck=8,version="v2",fusion="residual",local_scale=.3,metadata=True,separate_cl=True,intent_mode="legacy",view_mode="factorized"):
        super().__init__(); self.name=name;self.ablation=ablation;self.layers=layers;self.nu,self.ni=data.shape
        self.device_=device;self.data=data;self.mask_policy="none";self.version=version;self.fusion=fusion;self.local_scale=.2 if version=="v1" else local_scale;self.separate_cl=separate_cl and version=="v2";self.metadata=metadata and version=="v2";self.credit_transform="v1" if version=="v1" else "centered"
        if name=="ncf": self.mlp=nn.Sequential(nn.Linear(2*dim,dim),nn.ReLU(),nn.Linear(dim,1))
        if name=="hccf": self.assign=nn.Linear(dim,32,bias=False)
        self.intent_mode="metapath" if name=="ihgcl_rebuilt" else intent_mode
        self.emb=nn.Parameter(torch.empty(self.nu+self.ni,dim));nn.init.normal_(self.emb,std=.1)
        if name=="ihgcl_rebuilt":
            with torch.no_grad():
                nn.init.xavier_uniform_(self.emb[:self.nu]);nn.init.xavier_uniform_(self.emb[self.nu:])
        if name in ("ihgcl_rebuilt","dyhucog") and self.intent_mode=="metapath":
            from .metapath import IntentEncoder
            self.intent_encoder=IntentEncoder(data,dim,device,view_mode,denoise=name=="dyhucog",bottleneck=bottleneck)
        self.enc=nn.ModuleList([nn.Linear(dim,bottleneck) for _ in range(2)])
        self.dec=nn.ModuleList([nn.Linear(bottleneck,dim) for _ in range(2)])
        self.edge_att=nn.Linear(2*dim,1);nn.init.zeros_(self.edge_att.weight);nn.init.zeros_(self.edge_att.bias)
        self.att=nn.Linear(dim,3);nn.init.zeros_(self.att.weight);nn.init.zeros_(self.att.bias)
        self.context=nn.Linear(dim,dim,bias=False)
        self.pref=nn.Linear(dim,dim,bias=False)
        self.register_buffer("adj",adjacency(data.core,device))
        h1,h2=semantic(data,device)
        self.register_buffer("h1",h1);self.register_buffer("h2",h2)
        self.register_buffer("dyn",h1.clone())
        self.register_buffer("eu",torch.as_tensor(np.repeat(np.arange(self.nu),np.diff(data.core.indptr)),device=device))
        self.register_buffer("ei",torch.as_tensor(data.core.indices.astype(np.int64),device=device))
        self.register_buffer("weight",torch.ones(data.core.nnz,device=device))
        if name=="dyhucog" and version=="v2":
            from .graph import sparse
            import scipy.sparse as sp
            im=data.item_meta.tocsr().astype(np.float32)
            profile=data.core@im
            def rownorm(a):
                s=np.sqrt(np.asarray(a.power(2).sum(1)).ravel())
                return sp.diags(1/np.maximum(s,1e-8))@a
            self.register_buffer("features",sparse(sp.vstack((rownorm(profile),rownorm(im))),device))
            self.meta_emb=nn.Parameter(torch.empty(im.shape[1],dim))
            nn.init.normal_(self.meta_emb,std=.1)
            deg=np.asarray(data.core.sum(0)).ravel()
            self.register_buffer("cold_mix",torch.tensor(np.r_[np.full(self.nu,.15),.15+.45/(1+deg/5)],dtype=torch.float32,device=device))
            self.scale_raw=nn.Parameter(torch.tensor(0.))
            self.residual_gate=nn.Linear(dim,2)
            nn.init.zeros_(self.residual_gate.weight);nn.init.zeros_(self.residual_gate.bias)
        if name=="lightgcl":
            import scipy.sparse.linalg as sla
            u,s,v=sla.svds(data.core.astype(np.float64),k=min(32,min(data.shape)-1),random_state=0)
            self.register_buffer("svu",torch.tensor(u.copy(),dtype=torch.float32,device=device))
            self.register_buffer("svv",torch.tensor(v.T.copy(),dtype=torch.float32,device=device))
            self.register_buffer("svs",torch.tensor(s.copy(),dtype=torch.float32,device=device))
    @torch.no_grad()
    def set_weights(self,w):
        w=np.asarray(w,np.float32)
        if w.shape!=(len(self.weight),) or not np.all(np.isfinite(w)&(w>0)):raise ValueError("invalid weight")
        self.weight.copy_(torch.as_tensor(w,device=self.weight.device))
        self.dyn=semantic(self.data,self.weight.device,w)[0]
    def messages(self,item):
        return item if self.ablation=="no_preference" else self.pref(item)
    def cf(self,adj=None,noise=False):
        a=self.adj if adj is None else adj
        xs=[self.emb];x=self.emb
        for _ in range(self.layers):
            x=torch.sparse.mm(a,x)
            if noise:
                x=x+.1*F.normalize(torch.rand_like(x),dim=-1)*torch.sign(x)
            xs.append(x)
        return torch.stack(xs[1:] if self.name=="ihgcl_rebuilt" else xs).mean(0)
    def auto(self,x,j,mask):
        if self.ablation=="no_autoencoder":return x,x,x.new_zeros(())
        masked=F.dropout(x,p=.3,training=mask)
        z=self.enc[j](masked); rec=self.dec[j](F.dropout(z,p=.6,training=mask))
        return rec,z,F.mse_loss(rec,x.detach())
    def pool(self,item,background,weighted=True):
        w=self.weight if weighted else torch.ones_like(self.weight)
        # Interaction-level attention interpolates uniform and cooperative transfer.
        if self.ablation!="no_attention":
            if self.version=="v2":
                d=item.shape[1];wgt=self.edge_att.weight
                ul=F.linear(background,wgt[:,:d]).squeeze(-1)
                il=F.linear(item,wgt[:,d:]).squeeze(-1)
                gate=.35+.65*torch.sigmoid(ul[self.eu]+il[self.ei]+self.edge_att.bias)
            else:
                gate=torch.sigmoid(self.edge_att(torch.cat((background[self.eu],item[self.ei]),-1))).squeeze(-1)
            w=1+gate*(w-1)
        else:gate=torch.ones_like(w)
        effective=w
        msg=self.messages(item)[self.ei]
        w=w.to(msg.dtype)
        if self.training and self.mask_policy!="none":
            if self.mask_policy=="credit":
                # Per-user normalized weight gives a conservative, bounded masking probability.
                delta=1-self.weight.detach()
                p=.3+.2*delta/delta.abs().max().clamp_min(1.)
            else:p=torch.full_like(w,.3)
            w=w*torch.where(torch.rand_like(w)<p,.5,1.)
        numer=msg.new_zeros((self.nu,msg.shape[-1])).index_add(0,self.eu,msg*w[:,None])
        denom=w.new_zeros(self.nu).index_add(0,self.eu,w).clamp_min(1e-8)
        return numer/denom[:,None],effective,gate
    def forward(self,train_views=True):
        e=self.emb if self.name in ("mf","ncf","genremf") else self.cf()
        zero=e.new_zeros(())
        if self.name=="genremf":
            e=e+.25*hyper(self.h2,e)
            return e,{"rec":zero,"ib":zero}
        if self.name in ("mf","ncf","lightgcn","sgl","simgcl","lightgcl","recdcl"):
            return e,{"rec":zero,"ib":zero}
        if self.name=="ihgcl_rebuilt" and not self.training:
            # Official inference uses collaborative layer embeddings only.
            return e,{"rec":zero,"ib":zero}
        if self.name=="ihgcl_rebuilt":
            za,zb,kl=self.intent_encoder(self.emb,self.training and train_views)
            return e,{"views":(za,zb),"cf":e,"rec":zero,"ib":kl}
        ha=hyper(self.h1,e); hb=hyper(self.h2,e)
        if self.name=="hccf":
            a=torch.softmax(self.assign(e),dim=-1); glob=a@((a.T@e)/a.sum(0).clamp_min(1e-8)[:,None]);return e+.5*ha+.5*glob,{"views":(ha,glob),"cf":e,"rec":zero,"ib":zero}
        if self.name=="hpcf":
            return e+.5*(ha+hyper(self.h1,ha)),{"rec":zero,"ib":zero}
        metakl=None
        if self.name=="dyhucog" and self.intent_mode=="metapath":
            za,zb,metakl=self.intent_encoder(self.emb,self.training and train_views,
                                             auto=self.ablation!="no_autoencoder",context=self.ablation!="no_context")
            ba=za;bb=zb
            ra=F.mse_loss(za,self.emb.detach()) if self.ablation!="no_autoencoder" else zero
            rb=F.mse_loss(zb,self.emb.detach()) if self.ablation!="no_autoencoder" else zero
        else:
            za,ba,ra=self.auto(ha,0,self.training and train_views)
            zb,bb,rb=self.auto(hb,1,self.training and train_views)
        if self.ablation=="no_context":zb=torch.zeros_like(zb);rb=zero;bb=torch.zeros_like(bb)
        if self.ablation=="no_hyper":za=torch.zeros_like(za);zb=torch.zeros_like(zb);ra=rb=zero;ba=bb=torch.zeros_like(ba);metakl=zero
        if self.name=="ihgcl":
            return e+.5*(za+zb),{"views":(za,zb),"cf":e,"rec":ra+rb,"ib":zero if self.ablation=="no_autoencoder" else ba.square().mean()+bb.square().mean()}
        d=hyper(self.h1 if self.ablation=="no_dynamic" else self.dyn,e)
        if self.ablation not in ("no_hierarchy","no_hyper"):d=.5*(d+hyper(self.dyn if self.ablation!="no_dynamic" else self.h1,d))
        if self.ablation=="no_hyper":d=torch.zeros_like(d)
        ctx=self.context(zb) if self.ablation not in ("no_context","no_hyper") else torch.zeros_like(e)
        if self.version=="v2" and self.fusion=="residual":
            # Preserve collaborative norm information, with bounded hypergraph residuals.
            rms=e.square().mean().sqrt().detach().clamp_min(.03)
            def calibrate(x):
                return x*(rms/x.square().mean().sqrt().detach().clamp_min(.03))
            base=e
            intent=calibrate(za+ctx);dyn=calibrate(d)
            residual=.10+.50*torch.sigmoid(self.residual_gate(e)) if self.ablation!="no_attention" else torch.full((len(e),2),.35,device=e.device)
            if self.ablation=="no_hyper":residual=residual*0
            z=base+residual[:,0:1]*intent+residual[:,1:2]*dyn
            weights=torch.cat((torch.ones_like(residual[:,:1]),residual),1)
            if self.metadata and self.features.shape[1] and self.ablation!="no_context":
                meta=calibrate(torch.sparse.mm(self.features,self.meta_emb))
                z=z+self.cold_mix[:,None]*meta
            z=z*(.5+1.5*torch.sigmoid(self.scale_raw))
        else:
            base=F.normalize(e,dim=-1)*self.emb.shape[1]**.25
            intent=F.normalize(za+ctx,dim=-1)*self.emb.shape[1]**.25
            dyn=F.normalize(d,dim=-1)*self.emb.shape[1]**.25
            weights=torch.softmax(self.att(e),-1) if self.ablation!="no_attention" else torch.full((len(e),3),1/3,device=e.device)
            branches=torch.stack((base,intent,dyn),dim=1)
            z=(branches*weights[:,:,None]).sum(1)+.5*base
        # This local history channel enters actual ranking scores; its coalition game is exact conditional on the background.
        item=z[self.nu:]
        user_background=z[:self.nu]
        local,effective,edge_gate=self.pool(item,user_background,weighted=self.ablation!="no_dynamic")
        z=torch.cat((user_background+self.local_scale*local,item),0)
        return z,{"views":(za,zb),"cf":e,"hyper":torch.cat((intent[:self.nu]+dyn[:self.nu],intent[self.nu:]+dyn[self.nu:]),0),
                  "rec":ra+rb,"ib":zero if self.ablation=="no_autoencoder" else metakl if metakl is not None else ba.square().mean()+bb.square().mean(),"background":user_background,"local":local,"effective_weight":effective,"edge_gate":edge_gate,"fusion":weights}
    def score(self,z,u,i):
        a,b=z[u],z[self.nu+i]
        if self.name=="ncf":return (a*b).sum(-1)+self.mlp(torch.cat((a,b),-1)).squeeze(-1)
        return (a*b).sum(-1)
    def score_all(self,z,users):
        if self.name!="ncf":return z[users]@z[self.nu:].T
        chunks=[]
        for start in range(0,self.ni,256):
            items=torch.arange(start,min(start+256,self.ni),device=z.device)
            u=users[:,None].expand(-1,len(items));i=items[None,:].expand(len(users),-1)
            chunks.append(self.score(z,u,i))
        return torch.cat(chunks,dim=1)
    def contrast_pairs(self,u,p,z,aux,temp=.2,intra=.01,inter=.05):
        # Official-style one-way contrast on same-type sampled batch entities.
        # Stable cross entropy replaces exp/log arithmetic.
        a,b=aux["views"];e=aux["cf"]
        def one(x,y,ix):
            x=F.normalize(x[ix],dim=-1);y=F.normalize(y[ix],dim=-1)
            return F.cross_entropy(x@y.T/temp,torch.arange(len(ix),device=x.device))
        ids=(u,self.nu+p)
        return intra*sum(one(a,b,g) for g in ids)+inter*sum(one(e+a,e+b,g) for g in ids)
    def contrast(self,ids,z,aux,temp=.2):
        ids=torch.unique(ids)
        if self.name=="sgl":return nce(self.cf(edge_dropout(self.adj,.1))[ids],self.cf(edge_dropout(self.adj,.1))[ids],temp)
        if self.name=="simgcl":return nce(self.cf(noise=True)[ids],self.cf(noise=True)[ids],temp)
        if self.name=="lightgcl":
            u=self.svu@(self.svs[:,None]*(self.svv.T@self.emb[self.nu:]))
            i=self.svv@(self.svs[:,None]*(self.svu.T@self.emb[:self.nu]))
            return nce(z[ids],torch.cat((u,i))[ids],temp)
        if self.name=="recdcl":
            a=F.normalize(z[ids],dim=0); c=a.T@a
            return (c-torch.eye(c.shape[0],device=c.device)).square().mean()+nce(z[ids],self.cf(noise=True)[ids],temp)
        if "views" in aux and self.ablation not in ("no_contrast","no_hyper"):
            a,b=aux["views"];e=aux["cf"]
            def compare(x,y):
                if not self.separate_cl:return nce(x[ids],y[ids],temp)
                groups=[ids[ids<self.nu],ids[ids>=self.nu]]
                vals=[nce(x[g],y[g],temp) for g in groups if len(g)>1]
                return torch.stack(vals).mean() if vals else z.new_zeros(())
            return ((.01*compare(a,b) if self.ablation!="no_icl" else z.new_zeros(()))+
                    (.05*compare(e+a,e+b) if self.ablation!="no_iicl" else z.new_zeros(())))
        return z.new_zeros(())
