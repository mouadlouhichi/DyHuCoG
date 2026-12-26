"""Full-CDs SVV-inspired DAE control, independent training-only valuation.

Based on released SVV architecture and masked weighted MSE, without copying
the test-dependent pruning/selection protocol. Two utilities are reported:
published mean observed reconstruction score and a separate ranking-probe game.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.linalg import cho_factor,cho_solve
from scipy import sparse
from scipy.special import expit
from .data import Data,csr
from .dv_positive import URL,fixture
import urllib.request

ARMS=("unpruned","shapley","svv_shapley","random","loss","gradient","singleton","banzhaf","loo","shuffle","inverse")
REQUIRED={"baseline_skill","baseline_floor","ndcg_vs_random","ndcg_vs_loss","ndcg_vs_gradient","ndcg_vs_unpruned","noise_precision_vs_random"}

def connected(frame,min_user=12,min_item=20):
    """Iterative bipartite degree filter; retain entire largest connected component."""
    f=frame.drop_duplicates(["user","item"]).copy()
    while True:
        n=len(f)
        f=f[f.user.map(f.user.value_counts())>=min_user]
        f=f[f.item.map(f.item.value_counts())>=min_item]
        if len(f)==n:break
        if not len(f):raise ValueError("Empty iterative k-core")
    u,us=pd.factorize(f.user,sort=True);i,it=pd.factorize(f.item,sort=True)
    a=csr(u,i,(len(us),len(it)))
    adj=sparse.bmat([[None,a],[a.T,None]],format="csr")
    _,labels=sparse.csgraph.connected_components(adj,directed=False)
    component=np.bincount(labels[:len(us)]).argmax()
    f=f.loc[labels[u]==component].copy()
    u,us=pd.factorize(f.user,sort=True);i,it=pd.factorize(f.item,sort=True)
    f["u"]=u;f["i"]=i
    return f,len(us),len(it)

def load(path,dataset,seed):
    if dataset=="fixture":
        hist,ni=fixture(32,seed)
        f=pd.DataFrame([(u,i,5,j) for u,h in enumerate(hist) for j,i in enumerate(h)],columns=["user","item","rating","time"])
        return connected(f,12,2)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".partial");urllib.request.urlretrieve(URL,tmp);tmp.rename(path)
    f=pd.read_csv(path,sep="@",names=["user","item","rating","time"])
    # Released SVV preprocessing includes all ratings; do not silently filter >=4.
    return connected(f.sort_values("time",kind="stable"),12,20)

def split(f,nu,ni,seed):
    rng=np.random.default_rng(seed);parts=[([],[]) for _ in range(4)];noise=[]
    shape=(nu,ni)
    for u,h in f.groupby("u",sort=True):
        ids=rng.permutation(h.i.to_numpy());n=len(ids)
        nt=max(1,math.ceil(.2*n));nv=max(1,math.ceil(.3*n)-nt)
        tr=ids[:n-nt-nv];npb=max(1,len(tr)//10)
        core=tr[:-npb];probe=tr[-npb:];val=ids[n-nt-nv:n-nt];test=ids[n-nt:]
        # Match approximately 20% of original history as synthetic noise, without
        # deriving the budget from a held-out label list. Known clean items excluded
        # only for simulation; no corruption flags are used to train/value/prune.
        unseen=np.setdiff1d(np.arange(ni),ids)
        added=rng.choice(unseen,min(len(unseen),max(1,int(.2*n))),replace=False)
        for (r,c),ss in zip(parts,(np.r_[core,added],probe,val,test)):
            r.extend([u]*len(ss));c.extend(ss)
        noise.extend((int(u),int(i)) for i in added)
    mats=[csr(r,c,shape) for r,c in parts]
    d=Data(*mats,sparse.csr_matrix((ni,0)),sparse.csr_matrix((nu,0)),np.arange(nu),np.arange(ni),"cds-core12-item20-random70/10/20-inner-probe").validate()
    ns=csr(*zip(*noise),shape) if noise else sparse.csr_matrix(shape)
    flags=np.asarray(ns[np.repeat(np.arange(nu),np.diff(d.core.indptr)),d.core.indices]).ravel()>0
    return d,flags

class DAE(nn.Module):
    def __init__(self,ni,hidden=50,objective="legacy"):
        super().__init__()
        if objective not in ("legacy","balanced","multdae"):raise ValueError(objective)
        self.objective=objective
        self.encoder=nn.Linear(ni,hidden);self.decoder=nn.Linear(hidden,ni)
    def hidden(self,x):
        h=self.encoder(x)
        return torch.relu(h) if self.objective=="legacy" else torch.tanh(h)
    def logits(self,x):return self.decoder(self.hidden(x))
    def forward(self,x):
        logits=self.logits(x)
        return torch.sigmoid(logits) if self.objective=="legacy" else logits

def reconstruction(model,masked,target):
    if model.objective=="legacy":
        return ((1+24*target)*(model(masked)-target).square()).mean()
    logits=model.logits(masked)
    if model.objective=="multdae":
        # Per-user multinomial negative log likelihood; positive mass normalized.
        return -(target*F.log_softmax(logits,dim=-1)).sum(-1).div(target.sum(-1).clamp_min(1)).mean()
    # Positive and negative classes contribute equal mass, regardless of density.
    pos=target;neg=1-target
    return .5*((F.softplus(-logits)*pos).sum(-1)/pos.sum(-1).clamp_min(1)
               +(F.softplus(logits)*neg).sum(-1)/neg.sum(-1).clamp_min(1)).mean()

@torch.no_grad()
def collapse_diagnostics(model,matrix,batch,device):
    hs=[];logits=[]
    for st in range(0,matrix.shape[0],batch):
        x=torch.as_tensor(matrix[st:st+batch].toarray(),device=device,dtype=torch.float32)
        h=model.hidden(x);hs.append(h.cpu())
        # Center across users, not items; use a fixed item subset to bound memory.
        logits.append(model.decoder(h)[:,:min(512,matrix.shape[1])].cpu())
    h=torch.cat(hs);l=torch.cat(logits)
    std=h.std(0,unbiased=False)
    bias=model.decoder.bias.detach().cpu()[:l.shape[1]]
    residual=l-bias
    return dict(hidden_units=h.shape[1],constant_units=int((std<1e-5).sum()),
                dead_relu_units=int((h.abs().amax(0)<1e-7).sum()) if model.objective=="legacy" else None,
                mean_hidden_user_std=float(std.mean()),mean_logit_user_std=float(l.std(0,unbiased=False).mean()),
                decoder_bias_rms=float(bias.square().mean().sqrt()),
                decoder_feature_rms=float(residual.square().mean().sqrt()),
                diagnostic_items=l.shape[1])

def item_weights(matrix,method,topk=100,ridge=500.):
    """Fit on core only. Dense EASE solve is appropriate for 4675 items."""
    gram=(matrix.T@matrix).toarray().astype(np.float64)
    if method=="ease":
        gram.flat[::len(gram)+1]+=ridge
        p=cho_solve(cho_factor(gram,lower=True,check_finite=False),np.eye(len(gram)),check_finite=False)
        w=-p/np.diag(p)[None,:]
        np.fill_diagonal(w,0.)
        return w.astype(np.float32)
    if method!="itemknn":raise ValueError(method)
    norm=np.sqrt(np.diag(gram)).clip(min=1e-12)
    sim=gram/norm[:,None]/norm[None,:]
    np.fill_diagonal(sim,0.)
    k=min(topk,len(sim)-1)
    if k<1:return sparse.csr_matrix(sim.astype(np.float32))
    ids=np.argsort(-sim,axis=0,kind="stable")[:k]
    cols=np.broadcast_to(np.arange(len(sim)),ids.shape)
    return sparse.csr_matrix((sim[ids,cols].ravel().astype(np.float32),(ids.ravel(),cols.ravel())),shape=sim.shape)

@torch.no_grad()
def score_numpy(model,h,dec,db):
    hidden=np.maximum(h,0) if model.objective=="legacy" else np.tanh(h)
    logits=hidden@dec.T+db
    return expit(logits) if model.objective=="legacy" else logits

def atomic_save(obj,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+".partial")
    torch.save(obj,tmp);tmp.replace(path)

def train(model,matrix,epochs,batch,seed,device,lr=.001,checkpoint=None,monitor=None):
    rng=np.random.default_rng(seed)
    gen=torch.Generator(device=device).manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=.001 if model.objective=="legacy" else 1e-6)
    times=[];first=0
    if checkpoint is not None and checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state=saved["rng"];gen.set_state(saved["generator"].cpu())
        first=saved["epoch"];times=saved["times"]
        if first>epochs:raise ValueError("Checkpoint exceeds declared budget")
        print(f"Resume DAE at {first}/{epochs}",flush=True)
    for ep in range(first,epochs):
        st=time.perf_counter();tot=0.;order=rng.permutation(matrix.shape[0]);model.train()
        for start in range(0,len(order),batch):
            x=torch.as_tensor(matrix[order[start:start+batch]].toarray(),device=device,dtype=torch.float32)
            mask=torch.rand(x.shape,generator=gen,device=device)<.5
            loss=reconstruction(model,x*mask,x)
            opt.zero_grad();loss.backward();opt.step();tot+=float(loss.detach())*len(x)
        times.append(time.perf_counter()-st)
        if checkpoint is not None and ((ep+1)%5==0 or ep+1==epochs):
            atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,
                             generator=gen.get_state(),epoch=ep+1,times=times),checkpoint)
        if (ep+1)%5==0 or ep==0:print(json.dumps(dict(epoch=ep+1,epochs=epochs,loss=tot/len(order),seconds=times[-1])),flush=True)
        if monitor is not None and ((ep+1)%10==0 or ep==0 or ep+1==epochs):monitor(ep+1,model)
    return sum(times)

@torch.no_grad()
def evaluate(model,matrix,seen,labels,batch,device,popularity=None,weights=None):
    if model is not None:model.eval()
    disc=1/np.log2(np.arange(2,22));rows=[];topall=set()
    for start in range(0,matrix.shape[0],batch):
        stop=min(start+batch,matrix.shape[0])
        if weights is not None:
            product=matrix[start:stop]@weights
            scores=product.toarray() if sparse.issparse(product) else np.asarray(product)
        elif popularity is None:
            x=torch.as_tensor(matrix[start:stop].toarray(),device=device,dtype=torch.float32)
            scores=model(x).cpu().numpy()
        else:scores=np.broadcast_to(popularity,(stop-start,matrix.shape[1])).copy().astype(float)
        rr,cc=seen[start:stop].nonzero();scores[rr,cc]=-np.inf
        for j,u in enumerate(range(start,stop)):
            rel=labels[u].indices
            if not len(rel):continue
            top=np.argsort(-scores[j],kind="stable")[:20];top=top[np.isfinite(scores[j,top])]
            hits=np.isin(top,rel)
            rows.append((u,float((hits*disc[:len(top)]).sum()/disc[:min(20,len(rel))].sum()),float(hits.sum()/len(rel))))
            topall.update(top.tolist())
    a=np.asarray(rows)
    return dict(ndcg=float(a[:,1].mean()),recall=float(a[:,2].mean()),coverage=len(topall)/matrix.shape[1],users=len(a)),a

def value_functions(contrib,bias,dec,db,positive_count,objective="legacy",temperature=.05):
    """Pure function of included observed inputs; compute only reward dimensions."""
    def scores(h):
        logits=(np.maximum(h,0) if objective=="legacy" else np.tanh(h))@dec.T+db
        return expit(logits) if objective=="legacy" else logits
    def utility(h):
        s=scores(h);p=s[...,:positive_count];n=s[...,positive_count:]
        rank=1+expit((n[...,None,:]-p[..., :,None])/temperature).sum(-1)
        return (expit((20.5-rank)/2)/np.log2(rank+1)).mean(-1)
    return utility

def credits(contrib,bias,utility,rng,permutations=16,banzhaf_draws=4):
    """Each observed interaction is a player. Antithetic permutation MC.
    Each sampled path telescopes exactly, independent of MC estimation error."""
    n=len(contrib);full=bias+contrib.sum(0);empty=float(utility(bias[None])[0]);end=float(utility(full[None])[0])
    phi=np.zeros(n);sq=np.zeros(n);bz=np.zeros(n)
    for k in range(permutations//2):
        perm=rng.permutation(n)
        for p in (perm,perm[::-1]):
            h=np.vstack([bias,bias+np.cumsum(contrib[p],axis=0)])
            marg=np.diff(utility(h));phi[p]+=marg;sq[p]+=marg*marg
    phi/=permutations
    se=np.sqrt(np.maximum(sq/permutations-phi**2,0)/max(1,permutations-1))
    singleton=utility(bias+contrib)-empty
    loo=end-utility(full-contrib)
    eps=.01
    gradient=(utility(full+eps*contrib)-utility(full-eps*contrib))/(2*eps)
    for _ in range(banzhaf_draws):
        mask=rng.integers(0,2,n);h=bias+mask@contrib
        without=h-mask[:,None]*contrib
        bz+=utility(without+contrib)-utility(without)
    return dict(shapley=phi,gradient=gradient,singleton=singleton,loo=loo,banzhaf=bz/banzhaf_draws),dict(efficiency=abs(phi.sum()-(end-empty)),mean_mc_se=float(se.mean()),delta=end-empty)

@torch.no_grad()
def valuation(model,d,seed,permutations,fraction):
    rng=np.random.default_rng(seed);enc=model.encoder.weight.detach().cpu().numpy().T.copy()
    bias=model.encoder.bias.detach().cpu().numpy();dec=model.decoder.weight.detach().cpu().numpy();db=model.decoder.bias.detach().cpu().numpy()
    matrices={k:d.core.copy() for k in ARMS};diagnostics=[]
    for u in range(d.shape[0]):
        start,stop=d.core.indptr[u:u+2];ids=d.core.indices[start:stop]
        h=enc[ids];full=bias+h.sum(0);score=score_numpy(model,full,dec,db)
        unseen=np.setdiff1d(np.arange(d.shape[1]),d.train[u].indices)
        hard=unseen[np.argsort(-score[unseen],kind="stable")[:min(32,len(unseen))]]
        other=np.setdiff1d(unseen,hard,assume_unique=True)
        neg=np.r_[hard,rng.choice(other,min(32,len(other)),replace=False)]
        pos=d.probe[u].indices
        if len(pos)>8:pos=rng.choice(pos,8,replace=False)
        idx=np.r_[pos,neg]
        temp=.05 if model.objective=="legacy" else max(.05,.15*float(score[neg].std()))
        util=value_functions(h,bias,dec[idx],db[idx],len(pos),model.objective,temp)
        c,diag=credits(h,bias,util,rng,permutations)
        # Published SVV utility: mean reconstructed score on observed items.
        # Evaluate in chunks to bound memory for long histories.
        def svv(x):
            x=np.atleast_2d(x)
            # For logit-trained models this is an SVV-style sigmoid-score
            # diagnostic, not their normalized multinomial probability utility.
            result=[]
            for k in range(0,len(x),128):
                z=score_numpy(model,x[k:k+128],dec[ids],db[ids])
                result.append((z if model.objective=="legacy" else expit(z)).mean(-1))
            return np.concatenate(result)
        sv,svdiag=credits(h,bias,svv,rng,permutations,banzhaf_draws=1)
        c.update(svv_shapley=sv["shapley"],random=rng.normal(size=len(ids)),loss=-(1-(score[ids] if model.objective=="legacy" else expit(score[ids])))**2,
                 shuffle=rng.permutation(c["shapley"]),inverse=-c["shapley"])
        count=min(len(ids)-1,max(1,int(fraction*len(ids))))
        for k,v in c.items():
            ix=np.argsort(v,kind="stable")[:count]
            matrices[k].data[start+ix]=0
        diagnostics.append(dict(user=u,**diag,svv_efficiency=svdiag["efficiency"],players=len(ids),removed=count))
        if (u+1)%1000==0:print(f"Interaction valuation {u+1}/{d.shape[0]}",flush=True)
    flags={k:m.data==0 for k,m in matrices.items()}
    for m in matrices.values():m.eliminate_zeros()
    return matrices,flags,pd.DataFrame(diagnostics)

def run(a):
    if a.permutations<2 or a.permutations%2 or not 0<a.prune_fraction<.5 or min(a.epochs,a.batch,a.threads,a.hidden)<1:raise ValueError("Invalid declaration")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed);device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    f,nu,ni=load(a.data,a.dataset,a.seed);d,noise=split(f,nu,ni,a.seed)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__)
    dependency_sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,source.with_name("data.py"),source.with_name("dv_positive.py"))}
    lock=dict(dependency_sha=dependency_sha,config={k:v for k,v in vars(a).items() if k not in ("out","baseline_only")},split=d.fingerprint,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              source_data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest() if a.dataset=="cds" else None)
    lp=out/"declaration.json"
    if lp.exists() and json.loads(lp.read_text())!=lock:raise ValueError("Changed declaration; use a new root")
    lp.write_text(json.dumps(lock,indent=2))
    print(json.dumps(dict(users=nu,items=ni,core=d.core.nnz,probe=d.probe.nnz,validation=d.val.nnz,noise_fraction=float(noise.mean()),device=str(device))),flush=True)
    model=DAE(ni,a.hidden,a.objective).to(device);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    def monitor(epoch,m):
        metrics,_=evaluate(m,d.core,d.core,d.probe,a.batch,device)
        print(json.dumps(dict(probe_epoch=epoch,**metrics)),flush=True)
    # Reuse baseline only on identical locked declaration.
    basepath=out/"baseline.pt"
    if basepath.exists():
        saved=torch.load(basepath,map_location=device,weights_only=True)
        model.load_state_dict(saved["model"]);seconds=saved["seconds"]
    else:
        seconds=train(model,d.core,a.epochs,a.batch,a.seed+1,device,checkpoint=out/"baseline_progress.pt",monitor=monitor if a.objective!="legacy" else None)
        atomic_save(dict(model=model.state_dict(),seconds=seconds),basepath)
    baseline,_=evaluate(model,d.core,d.core,d.probe,a.batch,device)
    pop,_=evaluate(model,d.core,d.core,d.probe,a.batch,device,popularity=np.asarray(d.core.sum(0)).ravel())
    checks=dict(baseline_skill=baseline["ndcg"]>pop["ndcg"],baseline_floor=baseline["ndcg"]>=.02)
    audit=collapse_diagnostics(model,d.core,a.batch,device)
    comparisons={}
    if a.objective!="legacy":
        # Same split and noisy core for both independent non-neural baselines.
        for name in ("itemknn","ease"):
            st=time.perf_counter();w=item_weights(d.core,name)
            met,_=evaluate(None,d.core,d.core,d.probe,a.batch,device,weights=w)
            comparisons[name]=dict(**met,seconds=time.perf_counter()-st);del w
        # Diagnose the previous model on the exact same split if its checkpoint exists.
        if a.legacy_run:
            old=Path(a.legacy_run);decl=json.loads((old/"declaration.json").read_text())
            if decl["split"]!=d.fingerprint or decl["source_data_sha256"]!=lock["source_data_sha256"]:raise ValueError("Legacy audit split/data mismatch")
            legacy=DAE(ni).to(device);legacy.load_state_dict(torch.load(old/"baseline.pt",map_location=device,weights_only=True)["model"])
            comparisons["legacy"]=dict(metrics=evaluate(legacy,d.core,d.core,d.probe,a.batch,device)[0],diagnostics=collapse_diagnostics(legacy,d.core,a.batch,device))
        # Oracle clean training is a diagnostic only; never used for attribution or selection.
        clean=d.core.copy();clean.data[noise]=0;clean.eliminate_zeros()
        oracle=DAE(ni,a.hidden,a.objective).to(device);oracle.load_state_dict(initial)
        elapsed=train(oracle,clean,a.epochs,a.batch,a.seed+1,device,checkpoint=out/"clean_diagnostic_progress.pt")
        met,_=evaluate(oracle,clean,d.core,d.probe,a.batch,device)
        comparisons["clean_oracle"]=dict(**met,seconds=elapsed)
        del oracle
        # Alternative objective, predeclared diagnostic, not selected post hoc.
        alt=DAE(ni,a.hidden,"balanced" if a.objective=="multdae" else "multdae").to(device);alt.load_state_dict(initial)
        elapsed=train(alt,d.core,a.epochs,a.batch,a.seed+1,device,checkpoint=out/"alternative_progress.pt")
        met,_=evaluate(alt,d.core,d.core,d.probe,a.batch,device)
        comparisons["alternative_"+alt.objective]=dict(**met,seconds=elapsed,diagnostics=collapse_diagnostics(alt,d.core,a.batch,device));del alt
    report=dict(dataset=a.dataset,method="full-cds-dae-svv" if a.objective=="legacy" else "full-cds-dae-repaired",objective=a.objective,collapse=audit,comparisons=comparisons,source_sha256=lock["source_sha256"],declaration=lock,users=nu,items=ni,baseline_probe=baseline,popularity_probe=pop,baseline_seconds=seconds,noise_fraction=float(noise.mean()),checks=checks,pass_gate=False,
                scope="Development-only independent DAE control; untouched test; no reproduction claim")
    (out/"baseline_result.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
    if not all(checks.values()) and a.dataset!="fixture":
        print("STOP: baseline competence gate failed before valuation.",flush=True);return report
    if a.baseline_only:
        print("Baseline-only stage complete; no pruning evaluated.",flush=True);return report
    flags_path=out/"prune_flags.npz";diag_path=out/"credit_diagnostics.csv"
    if flags_path.exists() and diag_path.exists():
        with np.load(flags_path) as cache:removed={k:cache[k] for k in ARMS}
        diagnostics=pd.read_csv(diag_path);matrices={}
        for k,mask in removed.items():
            if mask.shape!=(d.core.nnz,):raise ValueError("Invalid saved pruning flags")
            m=d.core.copy();m.data[mask]=0;m.eliminate_zeros();matrices[k]=m
    else:
        matrices,removed,diagnostics=valuation(model,d,a.seed+2,a.permutations,a.prune_fraction)
        diagnostics.to_csv(diag_path,index=False)
        tmp=out/"prune_flags.partial.npz";np.savez_compressed(tmp,**removed);tmp.replace(flags_path)
    summary={};rows=[]
    # Matched fresh initialization, same training epochs, seed and original seen mask.
    # Baseline is reused; removed inputs stay excluded from recommendations.
    for arm in ARMS:
        evidence=out/f"{arm}_complete.pt"
        if evidence.exists():
            saved=torch.load(evidence,map_location="cpu",weights_only=True)
            summary[arm]=saved["metrics"];a_user=saved["users"].numpy()
        else:
            if arm!="unpruned":
                model.load_state_dict(initial)
                elapsed=train(model,matrices[arm],a.epochs,a.batch,a.seed+1,device,checkpoint=out/f"{arm}_progress.pt")
            else:elapsed=seconds
            metric,a_user=evaluate(model,matrices[arm],d.train,d.val,a.batch,device)
            r=removed[arm];summary[arm]=dict(**metric,removed=int(r.sum()),noise_precision=float(noise[r].mean()) if r.any() else None,seconds=elapsed)
            atomic_save(dict(metrics=summary[arm],users=torch.as_tensor(a_user)),evidence)
        rows.extend(dict(user=int(u),arm=arm,ndcg=n,recall=rec) for u,n,rec in a_user)
        print(json.dumps(dict(arm=arm,**summary[arm])),flush=True)
    assert len({summary[k]["removed"] for k in ARMS if k!="unpruned"})==1
    sh=summary["shapley"]
    checks.update({f"ndcg_vs_{k}":sh["ndcg"]>summary[k]["ndcg"] for k in ("random","loss","gradient","unpruned")})
    checks["noise_precision_vs_random"]=sh["noise_precision"]>summary["random"]["noise_precision"]
    from .report import paired
    frame=pd.DataFrame(rows);frame.to_csv(out/"users.csv",index=False)
    p=frame.pivot(index="user",columns="arm",values="ndcg")
    report.update(summary=summary,checks=checks,pass_gate=all(checks.values()),
                  paired_user={k:paired(p.shapley-p[k]) for k in p if k!="shapley"},
                  diagnostics=dict(efficiency_max=float(diagnostics.efficiency.max()),svv_efficiency_max=float(diagnostics.svv_efficiency.max()),mean_mc_se=float(diagnostics.mean_mc_se.mean())),
                  additional_controls={k:sh["ndcg"]-summary[k]["ndcg"] for k in ("singleton","banzhaf","loo","shuffle","inverse","svv_shapley")})
    (out/"positive_control.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=["cds","fixture"],default="cds");p.add_argument("--data",default="data/cds-ratings.txt");p.add_argument("--out",default="runs/dv2-svv-full")
    p.add_argument("--baseline-only",action="store_true")
    p.add_argument("--objective",choices=["legacy","balanced","multdae"],default="legacy")
    p.add_argument("--hidden",type=int,default=50)
    p.add_argument("--legacy-run")
    p.add_argument("--epochs",type=int,default=100);p.add_argument("--batch",type=int,default=256);p.add_argument("--threads",type=int,default=4);p.add_argument("--seed",type=int,default=6301)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");p.add_argument("--permutations",type=int,default=16);p.add_argument("--prune-fraction",type=float,default=.20)
    run(p.parse_args())
if __name__=="__main__":main()
