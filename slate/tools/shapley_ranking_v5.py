"""V5 direct ranking-utility game over balanced semantic history groups.

Fixed trained DyHuCoG and train-only linear retrieval experts. Learn a global
fusion on inner probe slates; choose a common blend on inner tuning only.
Exact four-player conditional games redistribute the retrieval contribution.
Outer validation is exploratory if the V4 checkpoint/split is reused.
No test, no full-graph counterfactual claim, no outer label selection.
"""
import argparse, hashlib, json, math, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.reproduction_data_v4 import data_for
from tools.reproduction_training_v4 import write
from tools.reproduction_campaign_v4 import model_from
from tools.fusion_v4 import Bank, normalize
from tools.shapley_action_pilot import exact_shapley,mobius
from tools.shapley_personalized_v3 import taylor2

MASKS=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.float64)
PAIRS=[(i,j) for i in range(4) for j in range(i+1,4)]
RULES=("shapley","singleton","loo","banzhaf","directional","random","shuffle","inverse",
       "shapley_pair","pair_additive","pair_shuffle","pair_inverse")
EXPERTS=("neural","knn","ease","genre","tail")

def grouping(ids,items):
    """Balanced farthest-first semantic clusters, all history included."""
    x=items[ids].astype(np.float64)
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    centers=[0]
    best=x@x[0]
    for _ in range(3):
        best[centers]=np.inf
        j=int(np.argmin(best));centers.append(j);best=np.maximum(best,x@x[j])
    sim=x@x[centers].T
    groups=[[c] for c in centers]
    remaining=np.ones(len(ids),bool);remaining[centers]=False
    for j in range(len(ids)-4):
        g=j%4
        i=int(np.argmax(np.where(remaining,sim[:,g],-np.inf)))
        groups[g].append(i);remaining[i]=False
    return [ids[np.asarray(g)] for g in groups]

def utility(scores,positives,negatives,temp):
    # Sampled smooth NDCG of a positive against a fixed hard-negative slate.
    # Averaged over positive queries, not claimed to be exact full NDCG.
    margin=(scores[:,negatives][:,None,:]-scores[:,positives][:,:,None])/temp
    rank=1+np.sum(1/(1+np.exp(-np.clip(margin,-50,50))),axis=2)
    gain=(1/(1+np.exp(np.clip((rank-20.5)/2,-50,50))))/np.log2(1+rank)
    return gain.mean(1)

def direction(x):
    x=np.asarray(x,dtype=np.float64);x=x-x.mean()
    n=np.linalg.norm(x)
    return x/n if n>1e-10 else np.zeros_like(x)

def pair_direction(s,p):
    vals=np.array([s[i]+s[j]+p[k] for k,(i,j) in enumerate(PAIRS)])
    # Linear inclusion mapping, same for pair-additive and pair-shuffle.
    inc=np.zeros(4)
    for k,(i,j) in enumerate(PAIRS):inc[[i,j]]+=vals[k]
    return direction(inc)

def credit(folds,fd,rng):
    v=np.asarray(folds,dtype=np.float64)
    phi=np.stack([exact_shapley(q) for q in v])
    singleton=v[:,1<<np.arange(4)]-v[:,[0]]
    loo=v[:,[-1]]-v[:,15^(1<<np.arange(4))]
    bz=np.array([[np.mean([q[s|(1<<i)]-q[s] for s in range(16) if not s&(1<<i)])
                  for i in range(4)] for q in v])
    st=[taylor2(q) for q in v]
    single=np.mean([s for s,p in st],axis=0);pair=np.mean([p for s,p in st],axis=0)
    mean=phi.mean(0);perm=rng.permutation(4);perm_pair=rng.permutation(6)
    scores={"shapley":mean,"singleton":singleton.mean(0),"loo":loo.mean(0),
            "banzhaf":bz.mean(0),"directional":np.mean(fd,axis=0),
            "random":rng.normal(size=4),"shuffle":mean[perm],"inverse":-mean}
    dirs={k:direction(x) for k,x in scores.items()}
    dirs.update(shapley_pair=pair_direction(single,pair),
                pair_additive=pair_direction(single,np.zeros_like(pair)),
                pair_shuffle=pair_direction(single,pair[perm_pair]),
                pair_inverse=pair_direction(single,-pair))
    centered=phi-phi.mean(1,keepdims=True)
    signal=np.linalg.norm(centered.mean(0))
    noise=np.sqrt(np.mean(np.sum((centered-centered.mean(0))**2,axis=1)))
    reliability=float(signal/(signal+noise+1e-9))
    interaction=np.mean([sum(abs(mobius(q)[s]) for s in range(1,16) if s.bit_count()>=2) for q in v])
    efficiency=max(abs(p.sum()-(q[-1]-q[0])) for p,q in zip(phi,v))
    return dirs,dict(reliability=reliability,interaction=float(interaction),efficiency=float(efficiency),
                     phi=mean.tolist(),pair=pair.tolist(),utility_range=float(np.mean(np.ptp(v,axis=1))))

def weights_for(dirs,budget):
    # All nonzero rules receive equal centered coefficient L2 norm.
    # Uniform is the no-redistribution control. Any degenerate rule makes
    # every rule fall back for this user (do not selectively drop users).
    active=budget>1e-10 and all(np.linalg.norm(x)>.99 for x in dirs.values())
    w={k:1+(budget*x if active else np.zeros(4)) for k,x in dirs.items()}
    for x in w.values():
        assert np.isclose(x.sum(),4) and np.min(x)>0
        assert np.isclose(np.linalg.norm(x-1),budget if active else 0.)
    return w,active

def self_test():
    rng=np.random.default_rng(7)
    v=np.array([sum(i+1 for i in range(4) if m&(1<<i))+(8 if m&7==7 else 0) for m in range(16)],float)
    dirs,diag=credit(np.stack([v,v]),np.stack([np.arange(4),np.arange(4)]),rng)
    assert diag["efficiency"]<1e-10
    assert np.allclose(dirs["inverse"],-dirs["shapley"])
    w,active=weights_for(dirs,.5);assert active
    groups=grouping(np.arange(19),rng.normal(size=(19,8)))
    assert sorted(np.concatenate(groups))==list(range(19))
    assert max(map(len,groups))-min(map(len,groups))<=1
    s=np.zeros((2,40));s[1,0]=10
    assert utility(s,np.array([0]),np.arange(1,40),.2)[1]>utility(s,np.array([0]),np.arange(1,40),.2)[0]
    print("V5 ranking game and equal coefficient budget self-tests passed")

def fit_fusion(samples,available):
    # Small full-batch listwise logistic model on probe slates. The anchor
    # retains at least 40% of total mass; optional experts share the rest.
    X=torch.as_tensor(np.concatenate(samples),dtype=torch.float32)
    active=torch.as_tensor(available,dtype=torch.bool)
    logits=torch.zeros(len(EXPERTS),requires_grad=True)
    opt=torch.optim.Adam([logits],lr=.05)
    rng=torch.Generator().manual_seed(5561)
    for step in range(160):
        batch=X[torch.randint(len(X),(min(1024,len(X)),),generator=rng)]
        opt.zero_grad()
        w=torch.softmax(logits.masked_fill(~active,-torch.inf),0)*.6
        w=w+torch.tensor([.4,0.,0.,0.,0.])
        score=batch@w
        # Listwise softmax plus a smooth sampled top-20 utility. This is
        # a custom surrogate inspired by top-K ranking losses, not SL@K.
        rank=1+torch.sigmoid((score[:,1:]-score[:,:1])/.2).sum(1)
        gain=(torch.sigmoid((20.5-rank)/2)/torch.log2(1+rank)).mean()
        loss=F.cross_entropy(score,torch.zeros(len(score),dtype=torch.long))-.25*gain+.01*logits.square().mean()
        loss.backward();opt.step()
    with torch.no_grad():
        w=torch.softmax(logits.masked_fill(~active,-torch.inf),0)*.6+torch.tensor([.4,0.,0.,0.,0.])
    return w.numpy().astype(np.float64)

class CachedScorer:
    def __init__(self,model,neural,experts,group,coeff,base_weights,kind):
        self.model=model;self.nu=model.nu;self.ni=model.ni
        self.neural=neural;self.experts=experts;self.group=group
        self.coeff=coeff;self.base_weights=np.asarray(base_weights);self.kind=kind
    def eval(self):self.model.eval();return self
    def __call__(self,train_views=False):return self.model(train_views)
    def score_all(self,z,users):
        ids=users.cpu().numpy();w=self.base_weights
        if self.kind=="neural":s=self.neural[ids]
        elif self.kind in ("knn_only","ease_only","genre_only"):
            s=self.experts[EXPERTS.index(self.kind.replace("_only",""))-1,ids]
        else:
            s=w[0]*self.neural[ids]+np.einsum("e,eui->ui",w[1:],self.experts[:,ids])
            if self.kind in self.coeff:
                s=s+np.einsum("ug,gui->ui",self.coeff[self.kind][ids]-1,self.group[:,ids])
        return torch.as_tensor(np.asarray(s,dtype=np.float32),device=z.device)

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--budget",type=float,default=.65)
    p.add_argument("--max-cache-gb",type=float,default=4.)
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.run is None or a.out is None:p.error("run and out required")
    if not 0<a.budget<1:p.error("coefficient norm budget must be in (0,1)")
    start=time.perf_counter();torch.set_num_threads(a.threads)
    decl=json.loads((a.run/"declaration.json").read_text())
    cfg=SimpleNamespace(**decl["config"])
    d,assessment=data_for(cfg)
    if d.fingerprint!=decl["split"] or assessment.fingerprint!=decl["outer_split"]:raise ValueError("split mismatch")
    e=json.loads((a.run/"locked_candidates.json").read_text())["entries"]["adaptive_confidence"]
    device=torch.device(a.device)
    model=model_from(cfg,d,device,e);model.eval()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    manifest=dict(checkpoint=e["sha256"],split=d.fingerprint,outer=assessment.fingerprint,
                  budget=a.budget,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  seed=cfg.seed,device=a.device,torch=str(torch.__version__))
    if (out/"result.json").exists():
        done=json.loads((out/"result.json").read_text())
        if done["manifest"]!=manifest:raise ValueError("completed run settings mismatch")
        print(json.dumps(done["summary"],indent=2));return
    nu,ni=d.shape;need=9*nu*ni*4
    if need>a.max_cache_gb*1e9:raise MemoryError(f"Ranking cache requires {need/1e9:.2f} GB; choose explicit larger limit or use ML1M pilot")
    bank=Bank(d);available=[True,True,bank.ease is not None,bool(d.item_meta.shape[1]),True]
    known=(d.core+d.probe+d.val).tocsr()
    normal_seen=d.train
    with torch.no_grad():
        z,_=model(False);items=z[model.nu:].cpu().numpy()
    # On-disk cache avoids materializing all arm scores. Temporary only;
    # results are committed separately, and old runs are not overwritten.
    cache=out/"scratch";cache.mkdir(exist_ok=True)
    neural=np.lib.format.open_memmap(cache/"neural.npy",mode="w+",dtype=np.float32,shape=(nu,ni))
    experts=np.lib.format.open_memmap(cache/"experts.npy",mode="w+",dtype=np.float32,shape=(4,nu,ni))
    group=np.lib.format.open_memmap(cache/"groups.npy",mode="w+",dtype=np.float32,shape=(4,nu,ni))
    samples=[]
    for lo in range(0,nu,128):
        ids=np.arange(lo,min(lo+128,nu))
        with torch.no_grad():
            raw=model.score_all(z,torch.as_tensor(ids,device=device)).cpu().numpy()
        neural[ids]=normalize(raw,ids,normal_seen)[0]
        b=bank.scores(ids)
        for k,name in enumerate(EXPERTS[1:]):experts[k,ids]=normalize(b[name],ids,normal_seen)[0]
        for u in ids:
            positives=d.probe[u].indices
            if not len(positives):continue
            x=np.column_stack([neural[u],experts[:,u].T])
            mask=np.ones(ni,bool);mask[known[u].indices]=False
            eligible=np.flatnonzero(mask)
            if len(eligible)<48:continue
            rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,int(u),555]))
            # Fixed candidates from neural and available retrieval experts,
            # plus uniform unseen negatives. Positives enter training only.
            pool=[]
            for k in (0,1,2):
                if available[k]:
                    order=np.argsort(-x[eligible,k],kind="stable")[:64]
                    pool.extend(eligible[order].tolist())
            pool=np.unique(pool)
            if len(pool)<48:continue
            for pos in rng.choice(positives,min(2,len(positives)),replace=False):
                neg=rng.choice(pool,48,replace=False)
                samples.append(x[np.r_[pos,neg]][None].astype(np.float32))
        if lo%1024==0:print(f"Cache users {lo}/{nu}",flush=True)
    if not samples:raise ValueError("no training slates")
    w=fit_fusion(samples,available);del samples
    # Fixed common blend calibrated on inner tune, not outer validation.
    choices=[]
    for mix in (0.,.25,.5,.75,1.):
        ww=mix*w+(1-mix)*np.array([1.,0,0,0,0])
        scorer=CachedScorer(model,neural,experts,group,{},ww,"fusion")
        met,_=evaluate(scorer,d,"val",20)
        objective=met["ndcg"]+.025*met["coverage"]+.01*(met["ild"] or 0.)
        choices.append(dict(mix=mix,weights=ww.tolist(),metrics=met,objective=objective))
    # Identity may legitimately win. In that case the separate scientific
    # game uses a declared nonzero 50% blend, clearly labeled forced.
    chosen=max(choices,key=lambda x:(x["objective"],-x["mix"]))
    forced=chosen["mix"]==0. or sum(chosen["weights"][1:3])<1e-8
    ww=np.asarray(chosen["weights"] if not forced else (.5*w+.5*np.array([1.,0,0,0,0])).tolist(),float)
    if sum(ww[1:3])<=1e-8:raise RuntimeError("no retrieval contribution to test")
    write(out/"fusion_fit.json",dict(learned=w.tolist(),available=available,choices=choices,chosen=chosen,
                                     experimental_weights=ww.tolist(),forced_nonzero=forced))
    coeff={k:np.ones((nu,4),np.float32) for k in RULES}
    rows=[];max_recon=0.
    for u in range(nu):
        ids=d.core[u].indices
        pos=d.probe[u].indices
        group[:,u]=0
        if len(ids)<4:
            continue
        gs=grouping(ids,items)
        mask=np.ones(ni,bool);mask[normal_seen[u].indices]=False
        if not mask.any():continue
        # Group contribution is exactly additive in KNN and EASE. Center
        # each group with the SAME full-expert scale. The sum reconstructs
        # the normalized weighted full retrieval score.
        for expert,matrix in ((1,bank.knn),(2,bank.ease)):
            if matrix is None or ww[expert]==0:continue
            full=np.asarray(matrix[ids].sum(axis=0)).ravel().astype(np.float64)
            sd=max(float(full[mask].std()),1e-6)
            for k,g in enumerate(gs):
                part=np.asarray(matrix[g].sum(axis=0)).ravel().astype(np.float64)
                group[k,u]+=np.asarray(ww[expert]*(part-part[mask].mean())/sd,np.float32)
        retrieval=ww[1]*experts[0,u]+ww[2]*experts[1,u]
        err=float(np.max(np.abs(group[:,u].sum(0)-retrieval)));max_recon=max(max_recon,err)
        if err>5e-3:raise ValueError("group reconstruction mismatch "+str(err))
        if len(pos)<2:continue
        base=ww[0]*neural[u]+ww[3]*experts[2,u]+ww[4]*experts[3,u]
        contributions=np.asarray(group[:,u],dtype=np.float64)
        full=base+contributions.sum(0)
        mask=np.ones(ni,bool);mask[known[u].indices]=False
        eligible=np.flatnonzero(mask)
        if len(eligible)<32:continue
        neg=eligible[np.argsort(-full[eligible],kind="stable")[:96]]
        rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,int(u),556]))
        pos=rng.permutation(pos)[:8];folds=[pos[::2],pos[1::2]]
        temp=max(.08,float(full[neg].std())*.3)
        vals=base[None,:]+MASKS@contributions
        vf=np.stack([utility(vals,f,neg,temp) for f in folds])
        small=full[None,:]+.01*contributions
        fd=np.stack([(utility(small,f,neg,temp)-utility(full[None,:],f,neg,temp)[0])/.01 for f in folds])
        dirs,diag=credit(vf,fd,rng)
        # Common confidence from probe count and credit stability; no
        # per-method advantage from a larger intervention norm.
        budget=a.budget*len(pos)/(len(pos)+3)*diag["reliability"]
        ww_u,active=weights_for(dirs,budget)
        for k,x in ww_u.items():coeff[k][u]=x
        rows.append(dict(user=u,history=len(ids),probe=len(pos),active=active,budget=budget if active else 0.,
                         reconstruction=err,**diag))
        if (u+1)%1024==0:print(f"Exact games {u+1}/{nu}",flush=True)
    for x in (neural,experts,group):x.flush()
    if not rows or not any(r["active"] for r in rows):raise RuntimeError("no active cooperative ranking users")
    # Lock every weight vector before any outer validation metric is read.
    np.savez_compressed(out/"locked_weights.npz",**coeff,global_weights=ww)
    write(out/"lock.json",dict(manifest=manifest,weights_sha256=hashlib.sha256((out/"locked_weights.npz").read_bytes()).hexdigest(),
                                diagnostics=rows,group_reconstruction_max=max_recon))
    arms=["neural","knn_only"]+(["ease_only"] if available[2] else [])+(["genre_only"] if available[3] else [])+["fusion",*RULES]
    metrics={};pred={};users=None
    for k in arms:
        s=CachedScorer(model,neural,experts,group,coeff,ww,k)
        met,pr=evaluate(s,assessment,"val",20,cutoffs=(5,10,20))
        if users is None:users=pr["users"]
        if not np.array_equal(users,pr["users"]):raise ValueError("unmatched audit users")
        metrics[k]=met;pred[k]=pr["ndcg"]
        np.savez_compressed(out/(k+"_users.npz"),**pr)
        print(json.dumps(dict(arm=k,ndcg=met["ndcg"],coverage=met["coverage"],recall=met["recall"],ild=met["ild"])),flush=True)
    compare={}
    for primary in ("shapley","shapley_pair"):
        names=[k for k in arms if k!=primary]
        raw=[paired(pred[primary]-pred[k]) for k in names]
        compare[primary]={k:dict(**r,t_p_holm=float(h)) for k,r,h in zip(names,raw,holm([r["t_p"] for r in raw]))}
    # The fusion-only control is the uniform group allocation, not a
    # separately tuned model. Nonzero methods retain the same weight budget.
    primary=metrics["shapley"];uniform=metrics["fusion"]
    checks=dict(active=True,efficiency=max(r["efficiency"] for r in rows)<1e-8,
                reconstruction=max_recon<5e-3,
                margin=primary["ndcg"]-uniform["ndcg"]>=.002,
                specificity=all(primary["ndcg"]>metrics[k]["ndcg"] for k in ("singleton","loo","banzhaf","directional","random","shuffle","inverse")),
                corrected_significance=all(compare["shapley"][k]["t_p_holm"]<.05 and compare["shapley"][k]["mean"]>0 for k in ("fusion","singleton","loo","banzhaf","directional","random","shuffle","inverse")),
                coverage=primary["coverage"]>=uniform["coverage"]-.002,
                recall=primary["recall"]>=uniform["recall"]-.002,
                diversity=primary["ild"] is not None and uniform["ild"] is not None and primary["ild"]>=uniform["ild"]-.005,
                pair_information=metrics["shapley_pair"]["ndcg"]>max(metrics[k]["ndcg"] for k in ("pair_additive","pair_shuffle")))
    summary=dict(scope="conditional ranking contribution; reused validation is exploratory; not graph retraining",
                 users=nu,eligible=len(rows),active=sum(r["active"] for r in rows),forced_nonzero=forced,
                 max_efficiency=max(r["efficiency"] for r in rows),max_reconstruction=max_recon,
                 mean_interaction=float(np.mean([r["interaction"] for r in rows])),
                 metrics=metrics,comparisons=compare,checks=checks,pass_gate=all(checks.values()),
                 seconds=time.perf_counter()-start)
    write(out/"result.json",dict(manifest=manifest,summary=summary))
    print(json.dumps(dict(checks=checks,active=summary["active"],seconds=summary["seconds"]),indent=2))
    # Cache is reproducible, not required to interpret the saved metrics.
    del neural,experts,group
    import shutil
    shutil.rmtree(cache)
if __name__=="__main__":main()
