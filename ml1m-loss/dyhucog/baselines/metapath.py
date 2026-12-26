"""Independent four-meta-path implementation, informed by the IHGCL paper and
pinned public source. No upstream model code copied. Factorized incidence
operators are not identical to released binary DGL adjacency.
"""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from .graph import incidence,sparse

PATHS=("UMU","UOU","MUM","MGM")
def factors(data):
    return (data.core,data.user_meta,data.core.T.tocsr(),data.item_meta)

def directed_graphconv(a):
    """A[src,dst] -> D_in^-1/2 A.T D_out^-1/2 (DGL GraphConv norm=both).
    Unweighted topology, including directed pruned paths.
    """
    a=a.tocsr().astype(np.float32);a.eliminate_zeros();a.data[:]=1.
    out=np.asarray(a.sum(1)).ravel();inc=np.asarray(a.sum(0)).ravel()
    iv=np.zeros_like(inc);ov=np.zeros_like(out)
    np.divide(1,np.sqrt(inc),out=iv,where=inc>0)
    np.divide(1,np.sqrt(out),out=ov,where=out>0)
    return (sp.diags(iv)@a.T@sp.diags(ov)).tocsr()

def pruned_paths(h,k=200,chunk=64):
    """Train-only cosine co-occurrence, bounded outgoing support.
    Deterministic ties by index; not a reconstruction of upstream pruning policy.
    """
    h=h.tocsr().astype(np.float32)
    norm=np.sqrt(np.asarray(h.power(2).sum(1)).ravel()).clip(1e-8)
    indices=[];indptr=[0]
    ht=h.T.tocsr()
    for start in range(0,h.shape[0],chunk):
        a=(h[start:start+chunk]@ht).tocsr();a.eliminate_zeros()
        for row in range(a.shape[0]):
            s,e=a.indptr[row:row+2];j=a.indices[s:e];v=a.data[s:e]
            score=v/(norm[start+row]*norm[j])
            chosen=np.lexsort((j,-score))[:k]
            indices.extend(sorted(j[chosen].tolist()));indptr.append(len(indices))
    return sp.csr_matrix((np.ones(len(indices),np.float32),np.asarray(indices,np.int32),np.asarray(indptr,np.int64)),shape=(h.shape[0],h.shape[0]))

class MetaPathView(nn.Module):
    def __init__(self,h,dim,device,mode="factorized",denoise=True):
        super().__init__()
        self.mode=mode;self.denoise=denoise;self.empty=h.shape[1]==0 or h.nnz==0
        if mode=="factorized":
            op=incidence(h,device)
            self.register_buffer("op",op)
            self.register_buffer("op_t",op.transpose(0,1).coalesce())
        elif mode in ("binary","released","topk"):
            a=pruned_paths(h) if mode=="topk" else (h@h.T).tocsr() if mode=="binary" else h.tocsr(copy=True)
            a.eliminate_zeros();a.data[:]=1
            self.register_buffer("op",sparse(directed_graphconv(a),device))
        else:raise ValueError(mode)
        self.enc_token=nn.Parameter(torch.zeros(dim))
        self.dec_token=nn.Parameter(torch.zeros(dim))
        self.bridge=nn.Linear(dim,dim,bias=False)
        self.output=nn.Linear(dim,dim,bias=False)
        self.node_gate=nn.Linear(dim,1)
        nn.init.zeros_(self.node_gate.weight);nn.init.zeros_(self.node_gate.bias)
        nn.init.xavier_uniform_(self.bridge.weight)
        nn.init.xavier_uniform_(self.output.weight)
    def propagate(self,x):
        if self.empty:return torch.zeros_like(x)
        if self.mode=="factorized":return torch.sparse.mm(self.op,torch.sparse.mm(self.op_t,x))
        return torch.sparse.mm(self.op,x)
    def mask(self,x,token,rate,active):
        if not active:return x
        # Exact number of masked nodes, as in the upstream autoencoder.
        masked=torch.randperm(len(x),device=x.device)[:int(rate*len(x))]
        out=x.clone();out[masked]=token
        return out
    def forward(self,x,active,auto=True):
        if not auto:return self.propagate(x)
        gate=.5+torch.sigmoid(self.node_gate(x)) if self.denoise else 1.
        z=self.propagate(self.mask(x,self.enc_token,.3,active)*gate)
        z=self.bridge(z)
        z=self.propagate(self.mask(z,self.dec_token,.6,active)*gate)
        return self.output(z)

class IntentEncoder(nn.Module):
    def __init__(self,data,dim,device,mode="factorized",denoise=True,bottleneck=8):
        super().__init__()
        if bottleneck%2 or bottleneck<2:raise ValueError("even positive bottleneck required")
        self.nu=data.shape[0]
        views=factors(data)
        if mode=="released":
            if data.protocol!="ihgcl-released-fixed-budget" or not getattr(data,"released_views",None):
                raise ValueError("Released graph topology requires the audited fixed-budget release; not allowed on an inner validation split")
            views=data.released_views
        self.views=nn.ModuleList(MetaPathView(h,dim,device,mode,denoise) for h in views)
        self.compress=nn.ModuleList([nn.Linear(dim,bottleneck),nn.Linear(dim,bottleneck)])
    def forward(self,x,active=True,auto=True,context=True):
        u,i=x[:self.nu],x[self.nu:]
        a=self.views[0](u,active,auto);b=self.views[1](u,active,auto) if context else torch.zeros_like(a)
        c=self.views[2](i,active,auto);d=self.views[3](i,active,auto) if context else torch.zeros_like(c)
        if auto:
            kl=x.new_zeros(())
            for j,h in enumerate(((a+b)*.5,(c+d)*.5)):
                mu,raw=self.compress[j](h).chunk(2,dim=-1)
                sigma=F.softplus(raw-raw.shape[-1]).clamp_min(1e-6)
                kl+=.5*(mu.square()+sigma.square()-1-2*sigma.log()).sum(-1).mean()/np.log(2.)
        else:kl=x.new_zeros(())
        return torch.cat((a,c)),torch.cat((b,d)),kl
