"""Full-catalogue stable ranking; batched metrics and device transfers."""
import numpy as np
import torch
from torch.nn import functional as F

@torch.no_grad()
def evaluate(model,data,split="val",k=20,batch=128,cutoffs=()):
    model.eval();z,_=model(False)
    target=getattr(data,split);seen=data.train if split=="val" else data.train+data.val
    users=np.flatnonzero(np.diff(target.indptr)>0)
    if not len(users):raise ValueError("No evaluation users for "+split)
    all_top=[];rec=[];nd=[];ild=[];latent=[];cold=[]
    width=min(k,data.shape[1]);discount=1/np.log2(np.arange(2,k+2));meta=data.item_meta
    degree=np.asarray(data.core.sum(0)).ravel()
    cold_degree=degree<=5
    cold_counts=np.asarray(target[:,cold_degree].sum(1)).ravel()
    tri=torch.triu(torch.ones((width,width),dtype=torch.bool,device=z.device),diagonal=1)
    tri_np=np.triu(np.ones((width,width),bool),1)
    items=F.normalize(z[model.nu:],dim=-1)
    for start in range(0,len(users),batch):
        ids=users[start:start+batch];t=torch.as_tensor(ids,device=z.device)
        scores=model.score_all(z,t)
        r,c=seen[ids].nonzero()
        scores[r,c]=-torch.inf
        top=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:width]
        valid=torch.gather(scores,1,top).isfinite()
        pair=valid[:,:,None]&valid[:,None,:]&tri[None,:,:]
        em=items[top]
        sim=em@em.transpose(1,2)
        n=pair.sum((1,2))
        vals=torch.where(n>0,((1-sim)*pair).sum((1,2))/n.clamp_min(1),torch.full_like(n,float("nan"),dtype=z.dtype))
        latent.extend(vals.cpu().numpy().astype(float))
        raw=top.cpu().numpy();keep=valid.cpu().numpy()
        all_top.extend(np.where(keep,raw,-1))
        hits=(np.asarray(target[np.repeat(ids,width),raw.ravel()]).reshape(raw.shape)>0)&keep
        counts=np.diff(target.indptr)[ids]
        rec.extend((hits.sum(1)/counts).tolist())
        ideal=np.r_[0.,np.cumsum(discount)][np.minimum(k,counts)]
        nd.extend(((hits*discount[:width]).sum(1)/ideal).tolist())
        cr=cold_counts[ids]
        cold.extend(np.divide((hits&cold_degree[raw]).sum(1),cr,out=np.full(len(ids),np.nan),where=cr>0))
        if meta.shape[1]:
            feat=meta[raw.ravel()].toarray().astype(np.float64).reshape(len(ids),width,-1)
            norm=np.linalg.norm(feat,axis=-1)
            dot=(feat@feat.transpose(0,2,1))/np.maximum(norm[:,:,None]*norm[:,None,:],1e-8)
            pair_np=keep[:,:,None]&keep[:,None,:]&tri_np[None,:,:]
            num=pair_np.sum((1,2))
            ild.extend(np.divide(((1-dot)*pair_np).sum((1,2)),num,out=np.full(len(ids),np.nan),where=num>0))
        else:ild.extend([np.nan]*len(ids))
    top=np.asarray(all_top);counts=np.bincount(top[top>=0],minlength=data.shape[1])
    def mean(x):return float(np.nanmean(x)) if np.any(np.isfinite(x)) else None
    cold_users=np.diff(data.core.indptr)[users]<=5
    c=np.sort(counts);gini=float((2*np.arange(1,len(c)+1)-len(c)-1)@c/(len(c)*c.sum())) if c.sum() else None
    metrics={"ndcg":mean(nd),"recall":mean(rec),"coverage":float((counts>0).mean()),"ild":mean(ild),
             "latent_ild":mean(latent),"gini":gini,"cold_user_ndcg":mean(np.array(nd)[cold_users]),
             "cold_item_recall":mean(cold),"users":len(users),"cold_users":int(cold_users.sum()),
             "cold_item_users":int(np.isfinite(cold).sum())}
    rows=dict(users=users,ndcg=np.asarray(nd),recall=np.asarray(rec),ild=np.asarray(ild),top=top,cold_item_recall=np.asarray(cold))
    if cutoffs:
        raw=np.maximum(top,0)
        hits=(np.asarray(target[np.repeat(users,width),raw.ravel()]).reshape(raw.shape)>0)&(top>=0)
        truth=np.diff(target.indptr)[users]
        for kk in cutoffs:
            if not 1<=kk<=k:raise ValueError("cutoff exceeds ranked width")
            w=min(kk,width);h=hits[:,:w];r=h.sum(1)
            ideal=np.r_[0.,np.cumsum(discount)][np.minimum(kk,truth)]
            for name,vals in (("ndcg",(h*discount[:w]).sum(1)/ideal),("recall",r/truth),("precision",r/kk),("hit",(r>0).astype(float))):
                key=f"{name}@{kk}";metrics[key]=mean(vals);rows[key]=vals
    return metrics,rows
