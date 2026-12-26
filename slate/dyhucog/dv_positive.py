"""Independent SVV/DVR-inspired noisy-interaction positive control.

Uses the authors' public CDs ratings file, not their test-dependent pruning code.
A small MF recommender and exact multi-step data valuation; NOT an exact SVV reproduction.
All evaluation labels held out of the training/valuation actions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy import sparse
from .data import Data,csr
from .trajectory import exact_game,make_episode,weights_for,snapshot,restore

URL="https://raw.githubusercontent.com/Forrest-Stone/SVV/43a55de35519937367e6c7f1e6b517726d10c742/CDs/datasets/CDs/CDs_ratings.txt"

class MF(nn.Module):
    def __init__(self,data,dim=32):
        super().__init__();self.data=data;self.nu,self.ni=data.shape
        self.emb=nn.Parameter(torch.randn(self.nu+self.ni,dim)*.1)
    def forward(self,train_views=False):return self.emb,{}
    def score(self,z,u,i):return (z[u]*z[self.nu+i]).sum(-1)

def fixture(users,seed):
    rng=np.random.default_rng(seed)
    histories=[]
    for u in range(users):
        pool=np.arange((u%4)*40,(u%4+1)*40)
        histories.append(rng.choice(pool,24,replace=False).tolist())
    return histories,160

def load_cds(path,users,seed):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".partial");urllib.request.urlretrieve(URL,tmp);tmp.rename(path)
    f=pd.read_csv(path,sep="@",names=["user","item","rating","time"])
    f=f[f.rating>=4].sort_values("time",kind="stable").drop_duplicates(["user","item"],keep="last")
    g=f.groupby("user").item.agg(list);g=g[g.str.len()>=24]
    if len(g)<users:raise ValueError("Too few eligible CDs users")
    ids=np.random.default_rng(seed).choice(len(g),users,replace=False)
    histories=g.iloc[ids].tolist()
    items=sorted({i for h in histories for i in h})
    mapping={x:j for j,x in enumerate(items)}
    return [[mapping[i] for i in h] for h in histories],len(items)

def noisy_data(histories,ni,seed):
    rng=np.random.default_rng(seed);rr=[];cc=[];pr=[];pc=[];vr=[];vc=[];noise=[]
    nu=len(histories);shape=(nu,ni)
    for u,h in enumerate(histories):
        # Last four clean observations held out for valuation and assessment.
        h=np.asarray(h);core=h[:-4];probe=h[-4:-2];val=h[-2:]
        # In this controlled simulation we know the full clean history. Never
        # inject a labeled clean item as a corruption; not a natural-noise claim.
        unseen=np.setdiff1d(np.arange(ni),h)
        corrupted=rng.choice(unseen,max(1,len(core)//4),replace=False)
        rr.extend([u]*(len(core)+len(corrupted)));cc.extend(np.r_[core,corrupted])
        pr.extend([u]*len(probe));pc.extend(probe);vr.extend([u]*len(val));vc.extend(val)
        noise.extend((u,int(i)) for i in corrupted)
    core=csr(rr,cc,shape);probe=csr(pr,pc,shape);val=csr(vr,vc,shape)
    d=Data(core,probe,val,sparse.csr_matrix(shape),sparse.csr_matrix((ni,0)),sparse.csr_matrix((nu,0)),np.arange(nu),np.arange(ni),"controlled-noise").validate()
    eu=np.repeat(np.arange(nu),np.diff(core.indptr))
    known=set(noise);is_noise=np.array([(int(u),int(i)) in known for u,i in zip(eu,core.indices)])
    return d,is_noise

def training(model,d,weights,epochs,seed,lr=.01):
    # Every arm same edges, negatives, minibatches, fixed epoch count.
    from .data import triples
    rng=np.random.default_rng(seed);opt=torch.optim.Adam(model.parameters(),lr=lr)
    keys=np.repeat(np.arange(model.nu),np.diff(d.core.indptr))*model.ni+d.core.indices
    for _ in range(epochs):
        u,p,n=triples(d,rng);ix=np.searchsorted(keys,u*model.ni+p);w=weights[ix]
        for start in range(0,len(u),512):
            sl=slice(start,start+512);uu,pp,nnn=[torch.as_tensor(v[sl]) for v in (u,p,n)]
            ww=torch.as_tensor(w[sl],dtype=model.emb.dtype)
            z,_=model();l=torch.nn.functional.softplus(-(model.score(z,uu,pp)-model.score(z,uu,nnn)))
            opt.zero_grad();loss=(ww*l).sum()/ww.sum().clamp_min(1);loss.backward();opt.step()

@torch.no_grad()
def metrics(model,d):
    z,_=model();scores=(z[:model.nu]@z[model.nu:].T).numpy();out=[]
    disc=1/np.log2(np.arange(2,22))
    for u in range(model.nu):
        scores[u,d.train[u].indices]=-np.inf
        ids=np.argsort(-scores[u],kind="stable")[:20];pos=d.val[u].indices
        hit=np.isin(ids,pos)
        out.append((float((hit*disc[:len(ids)]).sum()/disc[:min(20,len(pos))].sum()),float(hit.sum()/len(pos))))
    return np.asarray(out)

def run(a):
    if a.users<16 or a.users%8 or a.epochs<1:raise ValueError("Use >=16 users divisible by 8")
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    histories,ni=fixture(a.users,a.seed) if a.dataset=="fixture" else load_cds(a.data,a.users,a.seed)
    d,noise=noisy_data(histories,ni,a.seed+1);m=MF(d)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    source=hashlib.sha256((Path(__file__).parent/"trajectory.py").read_bytes()).hexdigest()
    declaration=dict(dataset=a.dataset,users=a.users,seed=a.seed,epochs=a.epochs,split=d.fingerprint,trajectory_sha256=source,
                     source_data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest() if a.dataset=="cds" else None)
    lock=out/"declaration.json"
    if lock.exists() and json.loads(lock.read_text())!=declaration:raise ValueError("Changed positive control")
    lock.write_text(json.dumps(declaration,indent=2))
    ones=np.ones(d.core.nnz,np.float32);training(m,d,ones,a.epochs,a.seed+2)
    state=snapshot(m);arms=("unpruned","shapley","random","loss","gradient","singleton","banzhaf","loo")
    weights={k:ones.copy() for k in arms};rng=np.random.default_rng(a.seed+3)
    users=rng.permutation(m.nu)
    for start in range(0,m.nu,8):
        groups,reward,_,edges=make_episode(m,d,users[start:start+8],rng,holdout=False)
        _,v,c,_=exact_game(m,groups,reward,steps=3,lr=.01)
        for arm in arms[1:]:
            w=weights_for(c,arm,rng,prune=True).numpy()
            weights[arm][edges]=np.broadcast_to(np.repeat(w,edges.shape[1]//4),edges.shape)
        if (start//8+1)%16==0:print(f"CDs valuation episodes {start//8+1}/{m.nu//8}",flush=True)
    summary={};rows=[]
    for arm,w in weights.items():
        restore(m,state);training(m,d,w,a.epochs,a.seed+4)
        result=metrics(m,d);removed=w==0
        summary[arm]=dict(ndcg=float(result[:,0].mean()),recall=float(result[:,1].mean()),removed=int(removed.sum()),
                          noise_precision=float(noise[removed].mean()) if removed.any() else None)
        rows.extend(dict(user=u,arm=arm,ndcg=float(row[0]),recall=float(row[1])) for u,row in enumerate(result))
    assert len({summary[k]["removed"] for k in arms[1:]})==1
    s=summary["shapley"];checks={f"ndcg_vs_{k}":s["ndcg"]>summary[k]["ndcg"] for k in ("random","loss","gradient","unpruned")}
    checks["noise_precision_vs_random"]=s["noise_precision"]>summary["random"]["noise_precision"]
    report=dict(**declaration,items=ni,noise_fraction=float(noise.mean()),summary=summary,checks=checks,pass_gate=all(checks.values()),
                scope="Independent controlled-noise MF experiment on fixed user cohort; no SVV published result reproduction; no test evaluation")
    pd.DataFrame(rows).to_csv(out/"users.csv",index=False)
    (out/"positive_control.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=["fixture","cds"],default="cds")
    p.add_argument("--data",default="data/cds-ratings.txt");p.add_argument("--out",default="runs/dv2-positive")
    p.add_argument("--users",type=int,default=512);p.add_argument("--seed",type=int,default=6202)
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--threads",type=int,default=4)
    run(p.parse_args())
if __name__=="__main__":main()
