import numpy as np
import scipy.sparse as sp
import torch

def sparse(a,device):
    a=a.tocoo()
    return torch.sparse_coo_tensor(np.vstack([a.row,a.col]),a.data.astype(np.float32),a.shape,device=device,check_invariants=True).coalesce()

def normalized(a):
    a=a.tocsr(); d=np.asarray(a.sum(1)).ravel()
    inv=np.zeros_like(d,dtype=np.float32); np.divide(1,np.sqrt(d),out=inv,where=d>0)
    return sp.diags(inv)@a@sp.diags(inv)

def adjacency(core,device,weight=None):
    a=core.copy()
    if weight is not None: a.data=np.asarray(weight,np.float32)
    return sparse(normalized(sp.bmat([[None,a],[a.T,None]],format="csr")),device)

def incidence(h,device):
    # Dv^-1/2 H De^-1/2, followed by its transpose: symmetric hypergraph propagation.
    h=h.tocsr().astype(np.float32)
    dv=np.asarray(h.sum(1)).ravel(); de=np.asarray(h.sum(0)).ravel()
    iv=np.zeros_like(dv); ie=np.zeros_like(de)
    np.divide(1,np.sqrt(dv),out=iv,where=dv>0);np.divide(1,np.sqrt(de),out=ie,where=de>0)
    return sparse(sp.diags(iv)@h@sp.diags(ie),device)

def hyper(h,x): return torch.sparse.mm(h,torch.sparse.mm(h.transpose(0,1).coalesce(),x))

def semantic(data,device,weight=None):
    a=data.core.copy()
    if weight is not None: a.data=np.asarray(weight,np.float32)
    # Higher-order user groups by item and item groups by user, plus genuine metadata.
    h1=sp.block_diag((a,a.T),format="csr")
    h2=sp.block_diag((data.user_meta,data.item_meta),format="csr")
    if not h2.shape[1]:
        # Explicit degree-bin proxy, not real semantic metadata.
        def bins(d):
            c=np.floor(np.log2(1+np.asarray(d).ravel())).astype(int)
            return sp.csr_matrix((np.ones(len(c),np.float32),(np.arange(len(c)),c)),shape=(len(c),int(c.max())+1))
        h2=sp.block_diag((bins(a.sum(1)),bins(a.sum(0))),format="csr")
    return incidence(h1,device),incidence(h2,device)

def edge_dropout(a,p,training=True):
    if not training or p<=0:return a
    a=a.coalesce(); keep=torch.rand(a.values().shape,device=a.device)>=p
    return torch.sparse_coo_tensor(a.indices()[:,keep],a.values()[keep]/(1-p),a.shape,device=a.device,check_invariants=True).coalesce()
