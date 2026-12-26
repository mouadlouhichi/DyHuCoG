"""Independent DVR-inspired online Harsanyi selection with BPR.

Uses the full connected CDs split, four equal triplet groups, actual sampled
selection, metric reward before/after an optimizer step. Not the upstream
HarsanyiNet or a reproduction of reported DVR numbers.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .svv_control import load,split
from .data import triples
from .trajectory import HarsanyiValuator,allocations

ARMS=("unpruned","random","loss","gradient","shapley","banzhaf","singleton")

class BPR(nn.Module):
    def __init__(self,nu,ni,dim=64):
        super().__init__()
        self.user=nn.Embedding(nu,dim,sparse=True);self.item=nn.Embedding(ni,dim,sparse=True)
        nn.init.normal_(self.user.weight,std=.1);nn.init.normal_(self.item.weight,std=.1)
    def margin(self,u,p,n):
        return (self.user(u)*(self.item(p)-self.item(n))).sum(-1)

def rewards(model,q):
    u,p,n=q
    v=model.user(u)
    sp=(v*model.item(p)).sum(-1)
    sn=(v[:,None]*model.item(n)).sum(-1)
    scale=.2*sn.detach().std(-1,unbiased=False).clamp_min(.05)
    rank=1+torch.sigmoid((sn-sp[:,None])/scale[:,None]).sum(-1)
    return (torch.sigmoid((20.5-rank)/2)/torch.log2(rank+1)).mean()

def sparse_dot(a,b):
    a=a.coalesce();b=b.coalesce()
    ai=a.indices()[0];bi=b.indices()[0]
    if not len(ai) or not len(bi):return a.values().new_zeros(())
    ix=torch.searchsorted(bi,ai);safe=ix.clamp_max(len(bi)-1)
    mask=(ix<len(bi))&(bi[safe]==ai)
    return (a.values()[mask]*b.values()[safe[mask]]).sum()

def gradient_credits(model,batches,q):
    params=tuple(model.parameters())
    rg=torch.autograd.grad(rewards(model,q),params)
    out=[]
    for u,p,n in batches:
        g=torch.autograd.grad(F.softplus(-model.margin(u,p,n)).mean(),params)
        out.append(-sum(sparse_dot(a,b) for a,b in zip(rg,g)))
    return torch.stack(out).detach()

def query(d,users,rng,device):
    ids=rng.choice(np.unique(users),min(32,len(np.unique(users))),replace=False)
    p=[];ns=[]
    # Draw unique negatives per user, common reward size across the batch.
    width=min(64,min(d.shape[1]-d.train[u].nnz for u in ids))
    for u in ids:
        p.append(rng.choice(d.probe[u].indices))
        unseen=np.setdiff1d(np.arange(d.shape[1]),d.train[u].indices,assume_unique=True)
        ns.append(rng.choice(unseen,width,replace=False))
    return tuple(torch.as_tensor(np.asarray(x),device=device,dtype=torch.long) for x in (ids,p,ns))

@torch.no_grad()
def features(m,batches,q):
    r=rewards(m,q)
    rows=[]
    for u,p,n in batches:
        a=m.user(u);b=m.item(p);c=m.item(n)
        pos=(a*b).sum(-1);neg=(a*c).sum(-1);margin=pos-neg
        rows.append(torch.stack((pos.mean(),neg.mean(),margin.mean(),margin.std(unbiased=False),
                    F.softplus(-margin).mean(),(margin<0).float().mean(),a.norm(dim=-1).mean(),b.norm(dim=-1).mean(),r)))
    return torch.stack(rows)

def train(m,d,arm,epochs,batch,seed,device,lr=.005):
    rng=np.random.default_rng(seed);qrng=np.random.default_rng(seed+1);policy_rng=np.random.default_rng(seed+2)
    opt=torch.optim.SparseAdam(m.parameters(),lr=lr)
    learned=arm in ("shapley","banzhaf","singleton")
    if learned:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+3);val=HarsanyiValuator().to(device)
        vopt=torch.optim.Adam(val.parameters(),lr=.001)
    reward_avg=0.;steps=0;selected=0
    for ep in range(epochs):
        u,p,n=triples(d,rng);total=0.;count=0;delta_total=0.
        for st in range(0,len(u),batch):
            stop=min(st+batch,len(u));width=(stop-st)//4
            if width<1:continue
            b=tuple(torch.as_tensor(x[st:st+4*width],device=device,dtype=torch.long) for x in (u,p,n))
            groups=[tuple(x[j*width:(j+1)*width] for x in b) for j in range(4)]
            if arm=="unpruned":keep=[0,1,2,3]
            elif arm=="warm":keep=[0,1,2,3]
            else:
                q=query(d,u[st:st+4*width],qrng,device)
                with torch.no_grad():before=float(rewards(m,q));x=features(m,groups,q)
                if learned:
                    values=val(x[None])[0];credit=allocations(values)[arm]
                    c=credit-credit.mean()
                    logits=-c/(c.square().mean().sqrt().detach().clamp_min(.01))
                    probs=logits.softmax(0)
                    drop=int(policy_rng.choice(4,p=probs.detach().cpu().numpy().astype(float)/float(probs.detach().cpu().numpy().astype(float).sum())))
                elif arm=="random":drop=int(policy_rng.integers(4))
                elif arm=="loss":drop=int(torch.argmax(x[:,4]))
                else:drop=int(torch.argmin(gradient_credits(m,groups,q)))
                keep=[j for j in range(4) if j!=drop]
            uu,pp,nnn=(torch.cat([groups[j][k] for j in keep]) for k in range(3))
            loss=F.softplus(-m.margin(uu,pp,nnn)).mean()
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach());count+=1;selected+=len(uu)
            if arm not in ("warm","unpruned"):
                with torch.no_grad():gain=float(rewards(m,q))-before
                delta_total+=gain
                if learned:
                    # Reward regression for the actually selected coalition plus
                    # REINFORCE using improvement over an exponential baseline.
                    mask=15^(1<<drop);target=values.new_tensor(100*gain)
                    advantage=values.new_tensor(100*(gain-reward_avg))
                    entropy=-(probs*probs.clamp_min(1e-8).log()).sum()
                    objective=(values[mask]-target).square()-advantage*probs[drop].clamp_min(1e-8).log()-.01*entropy
                    vopt.zero_grad();objective.backward();torch.nn.utils.clip_grad_norm_(val.parameters(),5.);vopt.step()
                reward_avg=.95*reward_avg+.05*gain
            steps+=1
        print(json.dumps(dict(arm=arm,epoch=ep+1,epochs=epochs,loss=total/max(1,count),mean_reward_gain=delta_total/max(1,count),selected=selected)),flush=True)
    return selected

@torch.no_grad()
def evaluate(m,d,labels,batch=256,seen=None):
    seen=d.train if seen is None else seen
    disc=1/np.log2(np.arange(2,22));rows=[];device=m.user.weight.device
    for st in range(0,d.shape[0],batch):
        stop=min(st+batch,d.shape[0]);score=(m.user.weight[st:stop]@m.item.weight.T).cpu().numpy()
        rr,cc=seen[st:stop].nonzero();score[rr,cc]=-np.inf
        for j,u in enumerate(range(st,stop)):
            rel=labels[u].indices;top=np.argsort(-score[j],kind="stable")[:20];top=top[np.isfinite(score[j,top])]
            hit=np.isin(top,rel);rows.append((u,float((hit*disc[:len(top)]).sum()/disc[:min(20,len(rel))].sum()),float(hit.sum()/len(rel))))
    return np.asarray(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["fixture","cds"],default="cds");p.add_argument("--data",default="data/cds-ratings.txt");p.add_argument("--out",default="runs/dvr-independent")
    p.add_argument("--warm",type=int,default=30);p.add_argument("--epochs",type=int,default=10);p.add_argument("--batch",type=int,default=4096);p.add_argument("--threads",type=int,default=4);p.add_argument("--seed",type=int,default=6302);p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args()
    if min(a.warm,a.epochs,a.threads)<1 or a.batch<4:raise ValueError("Invalid budget")
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    f,nu,ni=load(a.data,a.dataset,a.seed);d,noise=split(f,nu,ni,a.seed)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    decl=dict(config={k:v for k,v in vars(a).items() if k!="out"},split=d.fingerprint,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    lp=out/"declaration.json"
    if lp.exists() and json.loads(lp.read_text())!=decl:raise ValueError("Changed DVR control")
    lp.write_text(json.dumps(decl,indent=2))
    m=BPR(nu,ni).to(device);train(m,d,"warm",a.warm,a.batch,a.seed+1,device)
    state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    probe=evaluate(m,d,d.probe,seen=d.core)
    anchor=float(probe[:,1].mean())
    print(json.dumps(dict(warm_probe_ndcg=anchor,required=.02)),flush=True)
    if anchor<.02 and a.dataset!="fixture":
        (out/"baseline_result.json").write_text(json.dumps(dict(warm_probe_ndcg=anchor,pass_gate=False),indent=2))
        print("STOP: BPR competence gate failed.",flush=True);return
    summary={};rows=[]
    for arm in ARMS:
        m.load_state_dict(state);selected=train(m,d,arm,a.epochs,a.batch,a.seed+2,device)
        r=evaluate(m,d,d.val)
        summary[arm]=dict(ndcg=float(r[:,1].mean()),recall=float(r[:,2].mean()),selected=selected)
        rows.extend(dict(user=int(u),arm=arm,ndcg=n,recall=rec) for u,n,rec in r)
    assert len({summary[k]["selected"] for k in ARMS if k!="unpruned"})==1
    checks={k:summary["shapley"]["ndcg"]>summary[k]["ndcg"] for k in ARMS if k!="shapley"}
    result=dict(declaration=decl,users=nu,items=ni,summary=summary,checks=checks,pass_gate=all(checks.values()),
                scope="DVR-inspired four-group online policy; independent development probes; no test; not exact published reproduction")
    pd.DataFrame(rows).to_csv(out/"users.csv",index=False)
    (out/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
