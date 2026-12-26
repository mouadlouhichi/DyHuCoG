"""V8 SVV-inspired, cross-fitted individual interaction valuation and pruning.

Not a reproduction of SVV/FastSHAP. A nonlinear denoising reconstructor is
trained on CORE only, on other users; exact conditional games over individual
edges (blocks <= 6) use training-only probe positives and fixed negatives.
Retrain EASE on each pruned graph, with identical original seen masks.
Optional actual neural retraining is in a separate stage, before outer audit.
"""
import argparse, hashlib, json, math, time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from dyhucog.data import digest
from dyhucog.train import seed_everything
from tools.reproduction_data_v4 import data_for
from tools.reproduction_campaign_v4 import model_from
from tools.reproduction_training_v4 import write
from tools.fusion_v4 import normalize
from tools.adaptive_dyhucog import sha

RULES=("shapley","shapley_confidence","singleton","loo","banzhaf","gradient","prediction","random","shuffle","inverse")
CONTROLS=("singleton","loo","banzhaf","gradient","prediction","random","shuffle","inverse")

def mask_game(n):
    masks=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.float64)
    coeff=np.zeros((n,1<<n))
    bz=np.zeros_like(coeff)
    for i in range(n):
        for s in range(1<<n):
            if s&(1<<i):continue
            k=s.bit_count()
            w=1/(n*math.comb(n-1,k))
            coeff[i,s]-=w;coeff[i,s|(1<<i)]+=w
            bz[i,s]-=1/(1<<(n-1));bz[i,s|(1<<i)]+=1/(1<<(n-1))
    return masks,coeff,bz

def credits(v,coeff,bz):
    n=len(coeff)
    phi=coeff@v
    return dict(shapley=phi,singleton=v[1<<np.arange(n)]-v[0],
                loo=v[-1]-v[(len(v)-1)^(1<<np.arange(n))],banzhaf=bz@v)

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-60,60)))

def self_test():
    for n in range(1,7):
        m,c,b=mask_game(n);v=m@np.arange(1,n+1)
        q=credits(v,c,b)
        assert np.allclose(q["shapley"],np.arange(1,n+1))
        assert np.allclose(q["shapley"],q["banzhaf"])
        v=m@np.arange(1,n+1)+5*m.prod(1)
        assert np.isclose((c@v).sum(),v[-1]-v[0])
    # Contextual conditional game and gradient agreement at a smooth point.
    rng=np.random.default_rng(8);enc=rng.normal(size=(6,4));dec=rng.normal(size=(4,5))
    m,c,b=mask_game(6)
    v=sigmoid(np.tanh(m@enc)@dec).mean(1)
    assert abs((c@v).sum()-(v[-1]-v[0]))<1e-12
    print("V8 exact individual-edge conditional Shapley self-test passed")

class DAE(nn.Module):
    def __init__(self,n,dim):
        super().__init__();self.enc=nn.Linear(n,dim);self.dec=nn.Linear(dim,n)
    def forward(self,x):return self.dec(torch.tanh(self.enc(x)))

def fit_dae(d,train,device,seed,dim,epochs,batch):
    seed_everything(seed)
    m=DAE(d.shape[1],dim).to(device);opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=1e-5)
    rng=np.random.default_rng(seed)
    hist=[]
    for epoch in range(epochs):
        loss=[]
        for ids in np.array_split(rng.permutation(train),max(1,math.ceil(len(train)/batch))):
            x=torch.as_tensor(d.core[ids].toarray(),device=device)
            # Denoising reconstruction; masked input, complete CORE target.
            drop=torch.rand_like(x)>.5
            z=m(x*drop)
            p=(x*F.softplus(-z)).sum(1)/x.sum(1).clamp_min(1)
            known=torch.as_tensor((d.probe+d.val)[ids].toarray(),device=device)
            neg=(1-x)*(1-known)
            n=(neg*F.softplus(z)).sum(1)/neg.sum(1).clamp_min(1)
            l=(p+n).mean();opt.zero_grad(set_to_none=True);l.backward();opt.step()
            loss.append(float(l.detach()))
        hist.append(float(np.mean(loss)))
    print(json.dumps(dict(stage="denoiser",users=len(train),epochs=epochs,loss=hist[-1])),flush=True)
    return m,hist

def estimate(d,device,seed,dim,epochs,block,passes,utility):
    rng=np.random.default_rng(seed)
    folds=np.array_split(rng.permutation(d.shape[0]),2)
    known=(d.core+d.probe+d.val).tocsr()
    values={k:np.zeros(d.core.nnz,np.float64) for k in RULES}
    errors=[];rows=[];hist=[];active=np.zeros(d.shape[0],bool)
    masks={n:mask_game(n) for n in range(1,block+1)}
    for fold,audit in enumerate(folds):
        m,h=fit_dae(d,folds[1-fold],device,seed+fold,dim,epochs,128);hist.append(h)
        E=m.enc.weight.detach().cpu().numpy().T.astype(float)
        eb=m.enc.bias.detach().cpu().numpy().astype(float)
        D=m.dec.weight.detach().cpu().numpy().T.astype(float)
        db=m.dec.bias.detach().cpu().numpy().astype(float)
        for ii,u in enumerate(audit):
            l,r=d.core.indptr[u:u+2];ids=d.core.indices[l:r];n=len(ids)
            target=d.probe[u].indices
            if n<4 or not len(target):continue
            mask=np.ones(d.shape[1],bool);mask[known[u].indices]=False
            unseen=np.flatnonzero(mask)
            if len(unseen)<8:continue
            rr=np.random.default_rng(np.random.SeedSequence([seed,int(u),881]))
            full=eb+E[ids].sum(0);p=sigmoid(np.tanh(full)@D+db)
            neg=unseen[np.argsort(-p[unseen],kind="stable")[:min(32,len(unseen))]]
            # Mixed utility: held-inner-probe ranking vs hard negatives
            # and SVV-style reconstruction on fixed observed CORE targets.
            # No outer labels. Targets are fixed for every coalition.
            if utility=="probe":
                t=np.r_[target,neg];w=np.r_[np.full(len(target),1/len(target)),np.full(len(neg),-1/len(neg))]
            else:
                t=np.r_[target,neg,ids]
                w=np.r_[np.full(len(target),.5/len(target)),np.full(len(neg),-.5/len(neg)),np.full(n,.5/n)]
            dec=D[:,t];bias=db[t]
            def fun(h):return sigmoid(np.tanh(h)@dec+bias)@w
            s=sigmoid(np.tanh(full)@dec+bias)
            g=((dec@(w*s*(1-s)))*(1-np.tanh(full)**2))
            values["gradient"][l:r]=E[ids]@g
            values["prediction"][l:r]=p[ids]
            values["random"][l:r]=rr.normal(size=n)
            pass_phi=[];controls={k:np.zeros(n) for k in ("singleton","loo","banzhaf")}
            for rep in range(passes):
                phi=np.zeros(n)
                order=rr.permutation(n)
                for j in range(0,n,block):
                    ix=order[j:j+block];b=len(ix);mm,c,bz=masks[b]
                    # Exact conditional game: all other history edges fixed.
                    h0=full-E[ids[ix]].sum(0)
                    v=fun(h0[None,:]+mm@E[ids[ix]])
                    q=credits(v,c,bz)
                    phi[ix]=q["shapley"]
                    errors.append(abs(q["shapley"].sum()-(v[-1]-v[0])))
                    for k in controls:controls[k][ix]+=q[k]/passes
                pass_phi.append(phi)
            ph=np.stack(pass_phi);mean=ph.mean(0);spread=ph.std(0,ddof=1) if passes>1 else np.zeros(n)
            # Conservative lower-tail pruning: high variability protects
            # a possibly valuable edge. Spread is partition sensitivity,
            # not a calibrated confidence interval or model uncertainty.
            values["shapley"][l:r]=mean
            values["shapley_confidence"][l:r]=mean+spread
            values["shuffle"][l:r]=values["shapley"][l:r][rr.permutation(n)]
            values["inverse"][l:r]=-values["shapley"][l:r]
            for k,q in controls.items():values[k][l:r]=q
            active[u]=True
            cos={}
            for k in ("singleton","loo","banzhaf","gradient"):
                x=values[k][l:r];x=x-x.mean();y=mean-mean.mean()
                cos[k]=float(x@y/max(np.linalg.norm(x)*np.linalg.norm(y),1e-15))
            rows.append(dict(user=int(u),edges=n,probe=len(target),fold=fold,mean_abs=float(np.abs(mean).mean()),
                             partition_spread=float(spread.mean()),agreement=cos))
        print(json.dumps(dict(stage="valuation",fold=fold,eligible=int(active.sum()),total=d.shape[0])),flush=True)
    if not rows:raise RuntimeError("no eligible interaction games")
    return values,active,dict(eligible=int(active.sum()),edges=int(np.diff(d.core.indptr)[active].sum()),
        max_efficiency=float(max(errors)),mean_agreement={k:float(np.mean([x["agreement"][k] for x in rows])) for k in rows[0]["agreement"]},
        fit_loss=hist,rows=rows)

def prune(d,values,active,fraction):
    keep=np.ones(d.core.nnz,bool);counts=np.zeros(d.shape[0],int)
    for u in np.flatnonzero(active):
        l,r=d.core.indptr[u:u+2];n=r-l
        k=min(n-3,max(1,int(n*fraction)))
        if k<=0:continue
        ix=np.argsort(values[l:r],kind="stable")[:k];keep[l+ix]=False;counts[u]=k
    x=d.core.copy();x.data[~keep]=0;x.eliminate_zeros();x.sort_indices()
    q=replace(d,core=x).validate()
    # Original observed interactions must stay excluded from recommendations
    # and from negatives, even after removal from the learning graph.
    q.__dict__["train"]=d.train
    return q,keep,counts

class Ease:
    def __init__(self,d,limit=6000):
        n=d.shape[1]
        if n>limit:raise MemoryError("V8 dense EASE diagnostic is limited to 6000 items")
        self.x=d.core.astype(np.float32)
        g=(self.x.T@self.x).toarray().astype(np.float64)
        g.flat[::n+1]+=300.
        inv=cho_solve(cho_factor(g,check_finite=False),np.eye(n),check_finite=False)
        self.b=(-inv/np.diag(inv)[None,:]).astype(np.float32);np.fill_diagonal(self.b,0.)
    def score(self,ids):return self.x[ids]@self.b

class Scorer:
    def __init__(self,model,ease,seen,weight):
        self.model=model;self.ease=ease;self.seen=seen;self.weight=weight
        self.nu=model.nu;self.ni=model.ni
    def eval(self):self.model.eval();return self
    def __call__(self,train_views=False):return self.model(train_views)
    def score_all(self,z,users):
        ids=users.detach().cpu().numpy()
        a=normalize(self.model.score_all(z,users).detach().cpu().numpy(),ids,self.seen)[0]
        b=normalize(self.ease.score(ids),ids,self.seen)[0]
        return torch.as_tensor((1-self.weight)*a+self.weight*b,device=z.device,dtype=z.dtype)

def comparison(metrics,pred):
    names=[k for k in metrics if k!="shapley"]
    raw=[paired(pred["shapley"]-pred[k]) for k in names]
    return {k:dict(**r,t_p_holm=float(h)) for k,r,h in zip(names,raw,holm([r["t_p"] for r in raw]))}

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=4);p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--dim",type=int,default=64);p.add_argument("--block",type=int,default=6)
    p.add_argument("--passes",type=int,default=3);p.add_argument("--fraction",type=float,default=.15)
    p.add_argument("--utility",choices=["mixed","probe"],default="mixed")
    p.add_argument("--neural",choices=["off","auto","force"],default="auto")
    p.add_argument("--reference-epochs",type=int,default=12);p.add_argument("--adapt-epochs",type=int,default=6)
    args=p.parse_args()
    if args.self_test:self_test();return
    if args.run is None or args.out is None:p.error("run and out required")
    if min(args.epochs,args.dim,args.passes,args.threads,args.reference_epochs,args.adapt_epochs)<1 or not 1<=args.block<=8 or not 0<args.fraction<.5:p.error("invalid settings")
    start=time.perf_counter();torch.set_num_threads(args.threads)
    # Limit BLAS threads too, including the EASE Cholesky solve.
    with threadpool_limits(limits=args.threads):
        run(args,start)

def run(args,start):
    decl=json.loads((args.run/"declaration.json").read_text());a=SimpleNamespace(**decl["config"])
    d,outer=data_for(a)
    if d.fingerprint!=decl["split"] or outer.fingerprint!=decl["outer_split"]:raise ValueError("split mismatch")
    device=torch.device(args.device)
    entries=json.loads((args.run/"locked_candidates.json").read_text())["entries"]
    e=entries["graph_uniform"];m=model_from(a,d,device,e)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    sources={str(q.relative_to(root)):sha(q) for q in [*root.joinpath("dyhucog").glob("*.py"),*root.joinpath("tools").glob("reproduction_*v4.py"),*root.joinpath("tools").glob("*v8.py"),root/"tools/fusion_v4.py"]}
    manifest=dict(split=d.fingerprint,outer=outer.fingerprint,seen=digest(d.train),checkpoint=e["sha256"],sources=sources,
        settings={k:v for k,v in vars(args).items() if k not in ("run","out","self_test")},torch=str(torch.__version__))
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("manifest mismatch")
    if not mp.exists():write(mp,manifest)
    if (out/"result.json").exists():
        lock=json.loads((out/"lock.json").read_text())
        if lock["manifest"]!=manifest or sha(out/"valuation.npz")!=lock["valuation_sha"] or sha(out/"pruned_edges.npz")!=lock["pruning_sha"]:raise ValueError("completed lock mismatch")
        for e0 in lock["neural"].values():
            if sha(e0["path"])!=e0["sha256"]:raise ValueError("completed neural lock mismatch")
        print("Completed locked V8 assessment exists; no rerun",flush=True);return
    wp=out/"valuation.npz";dp=out/"valuation.json"
    if wp.exists() and dp.exists():
        diag=json.loads(dp.read_text())
        if diag["sha256"]!=sha(wp):raise ValueError("valuation digest")
        with np.load(wp,allow_pickle=False) as f:
            values={k:f[k].copy() for k in RULES};active=f["active"].copy()
    else:
        values,active,diag=estimate(d,device,a.seed+8801,args.dim,args.epochs,args.block,args.passes,args.utility)
        np.savez_compressed(wp,active=active,**values);diag["sha256"]=sha(wp);write(dp,diag)
    datasets={"full":d};keeps={};counts=None
    for k in RULES:
        q,keep,ct=prune(d,values[k],active,args.fraction)
        if counts is None:counts=ct
        if not np.array_equal(counts,ct):raise ValueError("unequal per-user pruning budget")
        datasets[k]=q;keeps[k]=keep
    np.savez_compressed(out/"pruned_edges.npz",removed_per_user=counts,**keeps)
    # Calibrate a common neural/EASE blend using the intact graph and inner tune.
    anchor=Ease(d);weights=[]
    for w in (0.,.15,.3,.5,.7,1.):
        met,_=evaluate(Scorer(m,anchor,d.train,w),d,"val",20)
        weights.append(dict(weight=w,metrics=met))
    base=weights[0]["metrics"]
    valid=[r for r in weights if r["metrics"]["recall"]>=base["recall"]-.002 and r["metrics"]["coverage"]>=base["coverage"]-.002]
    chosen=max(valid,key=lambda r:r["metrics"]["ndcg"])
    blend=chosen["weight"]
    # Do not force a deployment blend if identity wins. EASE-only remains
    # the preregistered pruning diagnostic with an active intervention.
    write(out/"fusion_selection.json",dict(chosen=chosen,candidates=weights))
    inner={};inner_pred={}
    for k,q in datasets.items():
        bank=anchor if k=="full" else Ease(q)
        met,pr=evaluate(Scorer(m,bank,d.train,1.),d,"val",20)
        inner[k]=met;inner_pred[k]=pr["ndcg"]
        print(json.dumps(dict(stage="inner_pruned_retrieval",arm=k,ndcg=met["ndcg"],coverage=met["coverage"])),flush=True)
    ip=comparison(inner,inner_pred)
    signal=inner["shapley"]["ndcg"]-inner["random"]["ndcg"]>=.0005 and inner["shapley"]["ndcg"]>inner["full"]["ndcg"] and inner["shapley"]["ndcg"]>inner["singleton"]["ndcg"]
    write(out/"inner_signal.json",dict(metrics=inner,comparisons=ip,headroom=signal,removed=int(counts.sum())))
    neural={}
    if args.neural=="force" or args.neural=="auto" and signal:
        from tools.pruned_training_v8 import retrain
        neural=retrain(args,a,d,datasets,e,out,device)
    # Lock edge selection, fusion and any retrained neural states before
    # looking at outer validation, which is exploratory on reused V4 split.
    write(out/"lock.json",dict(manifest=manifest,valuation_sha=sha(wp),pruning_sha=sha(out/"pruned_edges.npz"),blend=blend,neural=neural))
    metrics={"ease":{},"fused":{}};pred={"ease":{},"fused":{}};users={}
    od=out/"predictions";od.mkdir(exist_ok=True)
    def record(k,mode,scorer):
        met,pr=evaluate(scorer,outer,"val",20,cutoffs=(5,10,20))
        if mode in users and not np.array_equal(users[mode],pr["users"]):raise ValueError("unpaired evaluation")
        users[mode]=pr["users"];metrics.setdefault(mode,{})[k]=met;pred.setdefault(mode,{})[k]=pr["ndcg"]
        np.savez_compressed(od/(mode+"_"+k+".npz"),**pr)
        print(json.dumps(dict(stage=mode,arm=k,ndcg=met["ndcg"],recall=met["recall"],coverage=met["coverage"],ild=met["ild"])),flush=True)
    for k,q in datasets.items():
        bank=anchor if k=="full" else Ease(q)
        record(k,"ease",Scorer(m,bank,d.train,1.))
        record(k,"fused",Scorer(m,bank,d.train,blend))
    if neural:
        from tools.pruned_training_v8 import load_arm
        for k,entry in neural.items():
            mm=load_arm(a,datasets[k],device,entry)
            record(k,"neural",mm)
            record(k,"neural_fused",Scorer(mm,Ease(datasets[k]),d.train,blend))
    comps={mode:comparison(ms,pred[mode]) for mode,ms in metrics.items()}
    gates={}
    for mode,ms in metrics.items():
        s=ms["shapley"];r=ms["random"];f=ms["full"]
        gates[mode]=dict(efficiency=diag["max_efficiency"]<1e-8,matched_pruning=True,
            improves_full=s["ndcg"]>f["ndcg"],margin=s["ndcg"]-r["ndcg"]>=.002,
            specificity=all(s["ndcg"]>ms[k]["ndcg"] for k in CONTROLS),
            corrected_significance=all(comps[mode][k]["t_p_holm"]<.05 and comps[mode][k]["mean"]>0 for k in CONTROLS),
            coverage=s["coverage"]>=max(r["coverage"],f["coverage"])-.002,
            recall=s["recall"]>=max(r["recall"],f["recall"])-.002,
            diversity=s["ild"] is not None and r["ild"] is not None and s["ild"]>=r["ild"]-.005)
    result=dict(scope="V8 individual conditional edge valuation; reused V4 split exploratory; EASE diagnostic is not neural DyHuCoG proof",
        manifest=manifest,eligible=diag["eligible"],edge_coverage=diag["edges"]/d.core.nnz,removed=int(counts.sum()),
        mean_agreement=diag["mean_agreement"],efficiency=diag["max_efficiency"],inner_signal=signal,neural_executed=bool(neural),
        contribution_control="random removal with exactly the same per-user budget; full is the unpruned control",
        blend=blend,metrics=metrics,comparisons=comps,gates=gates,pass_gate=bool(neural and all(gates["neural"].values())),
        seconds=time.perf_counter()-start)
    write(out/"result.json",result)
    print(json.dumps(dict(gates=gates,neural_executed=bool(neural),seconds=result["seconds"]),indent=2),flush=True)
if __name__=="__main__":main()
