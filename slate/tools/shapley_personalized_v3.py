"""V3: exact user-local learning game, continuous allocation, Shapley-Taylor
pair interaction, top-K-aware calibration, equal residual budget.
No audit labels are used to fit weights, select scale, or choose groups.
The checkpoint's training exposure must be reported separately.
"""
import argparse, json, math, time, hashlib
from pathlib import Path
import numpy as np
from tools.shapley_action_pilot import exact_shapley, mobius
from tools.shapley_interaction_selection import trajectory, MASKS

PAIRS=[(i,j) for i in range(4) for j in range(i+1,4)]
METHODS=("no_adaptation","uniform","shapley","shapley_pair","singleton","loo",
         "directional","random","shuffle","inverse","pair_shuffle","pair_inverse","pair_additive")

def taylor2(v):
    """Order-two Shapley-Taylor: singleton dividends and each higher-order
    dividend allocated equally to its contained pairs."""
    h=mobius(v);single=h[1<<np.arange(4)]
    pair=np.array([sum(h[s]/math.comb(s.bit_count(),2) for s in range(1,16)
                       if s&(1<<i) and s&(1<<j)) for i,j in PAIRS])
    if not np.isclose(single.sum()+pair.sum(),v[-1]-v[0],atol=1e-10):
        raise ArithmeticError("Shapley-Taylor efficiency")
    return single,pair

def softmax(x):
    x=np.asarray(x,dtype=np.float64);y=np.exp(x-x.max());return y/y.sum()

def allocate(folds, strength=.8):
    """Continuous group weights; shrink toward uniform when fold credit
    disagreement is high. Confidence is a stability heuristic, not a CI."""
    x=np.asarray(folds,dtype=np.float64)
    x=x-x.mean(axis=1,keepdims=True)
    mu=x.mean(0);noise=np.sqrt(np.mean((x-mu)**2))
    signal=np.sqrt(np.mean(mu**2))
    reliability=signal/(signal+noise+1e-10)
    p=softmax(mu/max(signal,1e-9))
    return (1-strength*reliability)+strength*reliability*len(mu)*p,float(reliability)

def pair_allocate(single,pair,strength=.8):
    # Smooth mixture of two-group coalitions; an additive-pair control
    # receives the same parameterization with zero interactions.
    q=np.array([[s[i]+s[j]+p[k] for k,(i,j) in enumerate(PAIRS)]
                for s,p in zip(single,pair)])
    w,rel=allocate(q,strength)
    inclusion=np.zeros(4)
    for k,(i,j) in enumerate(PAIRS):inclusion[[i,j]]+=w[k]/6
    return 2*inclusion,rel

def semantic_groups(items,ids):
    """Balanced deterministic farthest-first grouping; no probe labels."""
    x=items[ids];x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    sim=x@x.T
    centers=[int(np.argmin(ids))]
    for _ in range(3):
        score=sim[:,centers].max(1);score[centers]=np.inf
        centers.append(int(np.argmin(score)))
    groups=[[i] for i in centers]
    left=set(range(len(ids)))-set(centers)
    for _ in range(7):
        for k,c in enumerate(centers):
            j=max(left,key=lambda i:(sim[c,i],-int(ids[i])))
            groups[k].append(j);left.remove(j)
    return ids[np.array(groups).ravel()]

def smooth_topk(delta,items,base,pos,neg,temp,k=20):
    """Smooth sampled-slate NDCG surrogate; not exact full-catalog NDCG."""
    ps=base[pos][None,:]+delta@items[pos].T
    ns=base[neg][None,:]+delta@items[neg].T
    p_vs_n=(ns[:,None,:]-ps[:,:,None])/temp
    p_vs_p=(ps[:,None,:]-ps[:,:,None])/temp
    ranks=.5+np.sum(1/(1+np.exp(-np.clip(p_vs_n,-50,50))),axis=2)+np.sum(1/(1+np.exp(-np.clip(p_vs_p,-50,50))),axis=2)
    gain=(1/(1+np.exp(np.clip((ranks-k-.5)/2,-50,50))))/np.log2(1+ranks)
    ideal=(1/np.log2(np.arange(2,2+min(k,len(pos))))).sum()
    return gain.sum(1)/ideal

def test():
    rng=np.random.default_rng(0)
    v=np.array([sum(i+1 for i in range(4) if s&(1<<i))+(8 if s&7==7 else 0) for s in range(16)],float)
    a,b=taylor2(v)
    assert np.allclose(a,[1,2,3,4])
    assert np.allclose(b,[8/3,8/3,0,8/3,0,0])
    assert np.isclose(exact_shapley(v).sum(),14+4)
    w,_=allocate(np.zeros((2,4)));assert np.allclose(w,1)
    w,_=pair_allocate(np.zeros((2,4)),np.zeros((2,6)));assert np.allclose(w,1)
    w,_=pair_allocate(np.stack([a,a]),np.stack([b,b]));assert np.isclose(w.sum(),4) and min(w)>0
    items=rng.normal(size=(50,8));ids=np.arange(32);g=semantic_groups(items,ids);assert sorted(g)==list(ids)
    z=np.zeros((2,8));u=smooth_topk(z,items,rng.normal(size=50),np.array([0,1]),np.arange(2,50),.2)
    assert np.isfinite(u).all() and np.isclose(u[0],u[1])
    print("V3 interaction, allocation and ranking self-tests passed")

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true");p.add_argument("--run",type=Path)
    p.add_argument("--data",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--device",default="cpu");p.add_argument("--users",type=int,default=768)
    p.add_argument("--steps",type=int,default=8);p.add_argument("--scales",nargs="+",type=float,default=[.05,.10,.20])
    args=p.parse_args()
    if args.self_test:test();return
    if args.run is None or args.data is None or args.out is None:p.error("run,data,out required")
    if args.steps<2 or args.users<2 or not args.scales or any(not 0<s<=.3 for s in args.scales):p.error("invalid settings")
    import torch
    import pandas as pd
    from types import SimpleNamespace
    from tools.adaptive_dyhucog import data_for,sha
    from tools.adaptive_training import make_model,restore,write
    start=time.perf_counter()
    decl=json.loads((args.run/"declaration.json").read_text())
    a=SimpleNamespace(**decl["config"]);a.data=str(args.data);torch.set_num_threads(a.threads)
    d,_=data_for(a);dev=torch.device(args.device)
    e=json.loads((args.run/"locked_candidates.json").read_text())["entries"]["adaptive_confidence"]
    ckpath=args.run/"adaptive_confidence"/Path(e["path"]).name/"selected.pt"
    if sha(ckpath)!=e["sha256"]:raise ValueError("checkpoint digest")
    if json.loads((ckpath.parent/"config.json").read_text())["split"]!=d.fingerprint:raise ValueError("split fingerprint")
    ck=torch.load(ckpath,map_location="cpu",weights_only=False)
    m=make_model(d,dev,a.dim,e["cfg"],a.seed,"adaptive",None);restore(m,ck["parameters"],ck["weights"])
    m.live_emb=False;m.live_intent=False;m.clear_cache();m.eval()
    elig=np.flatnonzero((np.diff(d.core.indptr)>=32)&(np.diff(d.probe.indptr)>=4)&(np.diff(d.train.indptr)<=d.shape[1]-80))
    if len(elig)<2:raise ValueError("need users with >=32 core and >=4 probe items")
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,883]))
    users=rng.choice(elig,min(args.users,len(elig)),replace=False)
    # Fixed reporting cohorts; not used for post-hoc hyperparameter selection.
    with torch.no_grad():
        z,_=m(False);items=z[m.nu:].cpu().numpy().astype(np.float64)
        user=z[users].cpu().numpy().astype(np.float64)
        raw=m.score_all(z,torch.as_tensor(users,device=dev)).cpu().numpy().astype(np.float64)
    manifest=dict(checkpoint=e["sha256"],split=d.fingerprint,users=users.tolist(),
                  steps=args.steps,scales=args.scales,device=args.device,torch=str(torch.__version__),
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    rows=[]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        prior=json.loads(args.out.read_text())
        if prior.get("manifest")!=manifest:raise ValueError("Resume manifest mismatch")
        rows=prior["rows"]
    def save():
        write(args.out,dict(manifest=manifest,rows=rows,scope="personalized probe audit; checkpoint exposure: "+str(decl.get("scope","previous adaptive checkpoint")),seconds=time.perf_counter()-start))
    for j in range(len(rows),len(users)):
        u=int(users[j]);rng=np.random.default_rng(np.random.SeedSequence([a.seed,884,u]))
        core=d.core[u].indices;pr=rng.permutation(d.probe[u].indices)
        ncal=max(2,len(pr)//2);cal=pr[:ncal];audit=pr[ncal:]
        folds=[cal[::2],cal[1::2]]
        if not len(audit) or not all(len(f) for f in folds):raise ValueError("invalid probe split")
        s=raw[j];seen=np.zeros(d.shape[1],bool);seen[d.train[u].indices]=True
        negatives=np.argsort(-np.where(seen,-np.inf,s),kind="stable")[:80]
        # At most 64 fixed near-top negatives, independent of audit relevance.
        hard=negatives[:64]
        temp=max(.05,float(np.std(s[hard]))*.25)
        pos=semantic_groups(items,rng.choice(core,32,replace=False))
        neg=rng.choice(negatives,32,replace=True)
        diffs=items[pos]-items[neg];margins=s[pos]-s[neg]
        base_norm=max(np.linalg.norm(user[j]),1e-8)
        grad0=(1/(1+np.exp(np.clip(margins,-60,60))))@diffs/32
        gnorm=np.linalg.norm(grad0)
        def fit(weights,scale):
            cap=scale*base_norm
            lr=cap/(args.steps*max(gnorm,1e-10))
            return trajectory(diffs,margins,np.repeat(np.asarray(weights),8,axis=1),args.steps,lr,cap)
        def values(delta):
            return np.array([smooth_topk(delta,items,s,f,hard,temp) for f in folds])
        # Common per-user trust region selected from uniform intervention only.
        # Uses calibration positives exclusively; zero is an explicit fallback.
        candidates=np.array([0.,*args.scales])
        uniform_delta=np.concatenate([fit(np.ones((1,4)),x) for x in candidates])
        util=values(uniform_delta)
        improvement=util-util[:,:1]
        robust=improvement.mean(0)-.5*np.abs(improvement[0]-improvement[1])
        idx=int(np.argmax(robust));scale=float(candidates[idx]);target=float(np.linalg.norm(uniform_delta[idx]))
        if target<1e-12:scale=0.;target=0.
        # Normalize nonempty coalition residuals to the matched final budget.
        # Empty coalition is the unchanged model.
        coal=fit(MASKS,scale)
        norms=np.linalg.norm(coal,axis=1,keepdims=True)
        coal[1:]*=target/np.maximum(norms[1:],1e-15)
        vv=values(coal)
        phi=np.stack([exact_shapley(v) for v in vv])
        single=vv[:,1<<np.arange(4)]-vv[:,[0]]
        loo=vv[:,[-1]]-vv[:,15^(1<<np.arange(4))]
        st=[taylor2(v) for v in vv]
        singles=np.stack([x[0] for x in st]);pairs=np.stack([x[1] for x in st])
        # Tiny unnormalized directional intervention (first-order proxy).
        tiny=fit(np.eye(4),scale*.01)
        fd=(values(tiny)-vv[:,[0]])/.01
        perm=rng.permutation(4);pair_perm=rng.permutation(6)
        noise=rng.normal(size=4)
        scores=dict(shapley=phi,singleton=single,loo=loo,directional=fd,
                    random=np.stack([noise,noise]),shuffle=phi[:,perm],inverse=-phi)
        weights={"uniform":np.ones(4)};reliability={"uniform":0.}
        for k,x in scores.items():weights[k],reliability[k]=allocate(x)
        # Match random contrast to Shapley's stability to avoid stronger random
        # interventions simply because the random vector has zero fold variance.
        random_w,_=allocate(np.stack([noise,noise]))
        weights["random"]=1+(random_w-1)*reliability["shapley"]
        reliability["random"]=reliability["shapley"]
        for k,pp in (("shapley_pair",pairs),("pair_shuffle",pairs[:,pair_perm]),
                     ("pair_inverse",-pairs),("pair_additive",np.zeros_like(pairs))):
            weights[k],reliability[k]=pair_allocate(singles,pp)
        names=list(weights)
        w=np.stack([weights[k] for k in names])
        assert np.allclose(w.sum(1),4) and np.all(w>0)
        dd=fit(w,scale);nn=np.linalg.norm(dd,axis=1,keepdims=True)
        # All arms fall back together in degenerate cases, never only Shapley.
        degenerate=bool(target>0 and (nn<1e-12).any())
        if degenerate:target=0.;dd[:]=0
        else:dd*=target/np.maximum(nn,1e-15)
        if not np.allclose(np.linalg.norm(dd,axis=1),target,atol=1e-10):raise ValueError("residual mismatch")
        all_delta=np.concatenate([np.zeros((1,items.shape[1])),dd])
        score=s[None,:]+all_delta@items.T
        mask=np.zeros(d.shape[1],bool);mask[core]=True;mask[cal]=True
        score[:,mask]=-np.inf
        top=np.argsort(-score,axis=1,kind="stable")[:,:20]
        hits=np.isin(top,audit);discount=1/np.log2(np.arange(2,22))
        ideal=discount[:min(20,len(audit))].sum()
        metrics={}
        for i,k in enumerate(["no_adaptation",*names]):
            f=d.item_meta[top[i]].toarray()
            norm=np.linalg.norm(f,axis=1)
            ok=np.triu(np.ones((20,20),bool),1)&(norm[:,None]>0)&(norm[None,:]>0)
            sim=(f@f.T)/np.maximum(norm[:,None]*norm[None,:],1e-9)
            metrics[k]=dict(ndcg=float((hits[i]*discount).sum()/ideal),recall=float(hits[i].sum()/len(audit)),
                            norm=float(np.linalg.norm(all_delta[i])),ild=float((1-sim)[ok].mean()) if ok.any() else None,
                            top=top[i].tolist())
        row=dict(user=u,cohort="A" if j<len(users)//2 else "B",scale=scale,
                 fallback=bool(target==0),degenerate=degenerate,phi=phi.tolist(),pair=pairs.tolist(),
                 efficiency=max(abs(p.sum()-(v[-1]-v[0])) for p,v in zip(phi,vv)),
                 interaction_fraction=float(np.mean([np.abs(p).sum()/max(np.abs(mobius(v)[1:]).sum(),1e-15) for p,v in zip(pairs,vv)])),
                 interaction_abs=float(np.mean(np.abs(pairs).sum(1))),weights={k:x.tolist() for k,x in weights.items()},
                 reliability=reliability,metrics=metrics)
        rows.append(row)
        if (j+1)%64==0 or j+1==len(users):
            save();print(json.dumps(dict(progress=j+1,total=len(users),seconds=time.perf_counter()-start)),flush=True)
    means={k:{metric:float(np.mean([r["metrics"][k][metric] for r in rows])) for metric in ("ndcg","recall","norm")} for k in METHODS}
    for k in METHODS:
        ild=[r["metrics"][k]["ild"] for r in rows if r["metrics"][k]["ild"] is not None]
        means[k]["ild"]=float(np.mean(ild)) if ild else None
        means[k]["coverage"]=len({i for r in rows for i in r["metrics"][k]["top"]})/d.shape[1]
    rng=np.random.default_rng(88417)
    # Paired user bootstrap descriptive intervals, not independent model seeds.
    idx=rng.integers(0,len(rows),size=(1000,len(rows)))
    comparisons={}
    for primary in ("shapley","shapley_pair"):
        comparisons[primary]={}
        for k in METHODS:
            if k==primary:continue
            gap=np.array([r["metrics"][primary]["ndcg"]-r["metrics"][k]["ndcg"] for r in rows])
            q=np.quantile(gap[idx].mean(1),[.025,.975])
            comparisons[primary][k]=dict(mean=float(gap.mean()),ci=q.tolist(),wins=int((gap>0).sum()),ties=int((gap==0).sum()))
    cohort={c:{k:float(np.mean([r["metrics"][k]["ndcg"] for r in rows if r["cohort"]==c])) for k in METHODS} for c in ("A","B")}
    summary=dict(means=means,comparisons=comparisons,cohorts=cohort,
                 users=len(rows),fallback=sum(r["fallback"] for r in rows),scale_counts={str(s):sum(r["scale"]==s for r in rows) for s in [0.,*args.scales]},
                 efficiency=max(r["efficiency"] for r in rows),mean_interaction_abs=float(np.mean([r["interaction_abs"] for r in rows])),
                 mean_interaction_fraction=float(np.mean([r["interaction_fraction"] for r in rows])))
    write(args.out,dict(manifest=manifest,rows=rows,summary=summary,scope="personalized probe audit; checkpoint exposure: "+str(decl.get("scope","previous adaptive checkpoint")),seconds=time.perf_counter()-start))
    pd.DataFrame(means).T.to_csv(args.out.with_suffix(".csv"))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
