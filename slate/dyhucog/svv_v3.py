"""SVV V3: matched reconstruction games and reliability-aware soft denoising.

No test ranking. Selection and attribution probes are disjoint. Every arm
uses the same model, initial state, minibatch/mask stream and selection rule.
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
from scipy import sparse
from scipy.special import expit
from scipy.stats import rankdata
from torch.nn import functional as F
from .data import Data,csr,digest
from .svv_control import DAE,load,evaluate,item_weights,atomic_save,collapse_diagnostics
from .report import paired,holm

CREDITS=("shapley","gradient","singleton","banzhaf","loo","random","shuffle","inverse","loss")
SCREEN=6401
CONFIRM=(6402,6403,6404,6405,6406)
PRIMARY="svv_shapley"
ARMS=("unpruned","uniform","knn","ease")+tuple(f"{g}_{c}" for g in ("svv","collab") for c in CREDITS)+tuple(f"hard_{c}" for c in CREDITS)
REQUIRED={"baseline_skill","baseline_floor","noise_precision_vs_random","margin_vs_uniform","ndcg_vs_unpruned","recall_guard","coverage_guard","efficiency"}|{f"ndcg_vs_{c}" for c in CREDITS if c!="shapley"}|{"ndcg_vs_knn","ndcg_vs_ease"}

def split_v3(frame,nu,ni,seed):
    rng=np.random.default_rng(seed);parts=[([],[]) for _ in range(5)];noise=[]
    for u,h in frame.groupby("u",sort=True):
        ids=rng.permutation(h.i.to_numpy());n=len(ids)
        nt=max(1,math.ceil(.2*n));nv=max(1,math.ceil(.3*n)-nt)
        tr=ids[:n-nt-nv];p=max(1,len(tr)//10)
        if len(tr)<=2*p:raise ValueError("Insufficient clean support")
        core,probe,select=tr[:-2*p],tr[-2*p:-p],tr[-p:]
        unseen=np.setdiff1d(np.arange(ni),ids)
        added=rng.choice(unseen,min(len(unseen),max(1,int(.2*n))),replace=False)
        for (r,c),ss in zip(parts,(np.r_[core,added],probe,select,ids[n-nt-nv:n-nt],ids[n-nt:])):
            r.extend([u]*len(ss));c.extend(ss)
        noise.extend((int(u),int(i)) for i in added)
    a,b,sel,v,t=[csr(r,c,(nu,ni)) for r,c in parts]
    d=Data(a,b,v,t,sparse.csr_matrix((ni,0)),sparse.csr_matrix((nu,0)),np.arange(nu),np.arange(ni),"svv-v3").validate()
    assert all(sel.multiply(m).nnz==0 for m in (a,b,v,t))
    ns=csr(*zip(*noise),(nu,ni)) if noise else sparse.csr_matrix((nu,ni))
    flags=np.asarray(ns[np.repeat(np.arange(nu),np.diff(a.indptr)),a.indices]).ravel()>0
    return d,sel,flags

def scores(h,dec,db):
    return expit(np.tanh(h)@dec.T+db)

def game(contrib,bias,utility,rng,permutations):
    """Antithetic pair means are independent MC sampling units."""
    n=len(contrib);full=bias+contrib.sum(0)
    empty=float(utility(bias[None])[0]);end=float(utility(full[None])[0])
    pairs=[];bz=[]
    for _ in range(permutations//2):
        p=rng.permutation(n);m=np.zeros(n)
        for order in (p,p[::-1]):
            h=np.vstack([bias,bias+np.cumsum(contrib[order],axis=0)])
            m[order]+=np.diff(utility(h))/2
        pairs.append(m)
        # Independent random subsets, one marginal per player.
        for _ in range(2):
            mask=rng.integers(0,2,n);h=bias+mask@contrib
            without=h-mask[:,None]*contrib
            bz.append(utility(without+contrib)-utility(without))
    a=np.asarray(pairs);phi=a.mean(0)
    se=a.std(0,ddof=1)/np.sqrt(len(a))
    eps=.001
    c=dict(shapley=phi,gradient=(utility(full+eps*contrib)-utility(full-eps*contrib))/(2*eps),
           singleton=utility(bias+contrib)-empty,loo=end-utility(full-contrib),banzhaf=np.mean(bz,axis=0))
    # MC uncertainty is derived from independent antithetic pair means.
    return c,se,dict(efficiency=abs(phi.sum()-(end-empty)),interaction_residual=float(np.linalg.norm(phi-c["singleton"])),
                      mean_mc_se=float(se.mean()),delta=end-empty)

def shared_strength(credit,se,count,alpha):
    """Confidence in the high/low credit contrast; common strength for all soft arms.
    Descriptive reliability, not a calibrated probability or confidence interval.
    """
    ix=np.argsort(credit,kind="stable")
    low=ix[:count];high=ix[count:]
    gap=max(0.,float(credit[high].mean()-credit[low].mean()))
    uncertainty=float(np.sqrt(np.mean(se**2)))
    return alpha*gap/(gap+2*uncertainty+1e-12)

def rank_weights(c):
    return (rankdata(c,method="average")-.5)/len(c)

def action(c,count,alpha=.25,hard=False):
    # Same selected count and total weight for every soft/hard arm.
    order=np.argsort(c,kind="stable")[:count]
    w=np.ones(len(c),np.float32);w[order]=0. if hard else 1.-alpha
    chosen=np.zeros(len(c),bool);chosen[order]=True
    return w,chosen

def crossfit_consistency(d,seed):
    """Other-user-only KNN and EASE. Zero diagonals, no self-support."""
    rng=np.random.default_rng(seed);folds=np.array_split(rng.permutation(d.shape[0]),2)
    k=np.zeros(d.core.nnz,np.float64);e=k.copy()
    for held in folds:
        train=np.setdiff1d(np.arange(d.shape[0]),held)
        fit=d.core[train]
        kw=item_weights(fit,"itemknn");ew=item_weights(fit,"ease")
        for u in held:
            start,stop=d.core.indptr[u:u+2];ids=d.core.indices[start:stop]
            k[start:stop]=np.asarray(kw[ids][:,ids].sum(0)).ravel()
            e[start:stop]=ew[np.ix_(ids,ids)].sum(0)
        del kw,ew
    return k,e

@torch.no_grad()
def value_all(model,d,seed,permutations,fraction,alpha):
    rng=np.random.default_rng(seed)
    enc=model.encoder.weight.detach().cpu().numpy().T.astype(np.float64)
    bias=model.encoder.bias.detach().cpu().numpy().astype(np.float64)
    dec=model.decoder.weight.detach().cpu().numpy().astype(np.float64);db=model.decoder.bias.detach().cpu().numpy().astype(np.float64)
    k,e=crossfit_consistency(d,seed+1)
    weights={a:np.ones(d.core.nnz,np.float32) for a in ARMS}
    chosen={a:np.zeros(d.core.nnz,bool) for a in ARMS};diag=[]
    for u in range(d.shape[0]):
        start,stop=d.core.indptr[u:u+2];ids=d.core.indices[start:stop];h=enc[ids];n=len(ids)
        count=min(n-1,max(1,int(fraction*n)))
        p=d.probe[u].indices
        consistency=.5*(rank_weights(k[start:stop])+rank_weights(e[start:stop]))
        w=(.5+consistency);w/=w.sum()
        def svv(x):
            return scores(x,dec[ids],db[ids]).mean(-1)
        def collab(x):
            return .75*(scores(x,dec[ids],db[ids])@w)+.25*scores(x,dec[p],db[p]).mean(-1)
        # Same sampled permutations/subsets, random and shuffle directions
        # for both utilities. Separate RNG for user-level random controls.
        gs=int(rng.integers(2**32-1));rand=rng.normal(size=n);perm=rng.permutation(n)
        base_score=scores(bias+h.sum(0),dec[ids],db[ids])
        strength=0.
        for name,util in (("svv",svv),("collab",collab)):
            c,se,dg=game(h,bias,util,np.random.default_rng(gs),permutations)
            if name=="svv":strength=shared_strength(c["shapley"],se,count,alpha)
            # Same realized strength for every method and both games; do not
            # give a Shapley-only uncertainty policy or a different budget.
            c.update(random=rand,shuffle=c["shapley"][perm],inverse=-c["shapley"],loss=-(1-base_score)**2)
            for method,credit in c.items():
                arm=f"{name}_{method}"
                weights[arm][start:stop],chosen[arm][start:stop]=action(credit,count,strength)
                if name=="svv":
                    arm=f"hard_{method}"
                    weights[arm][start:stop],chosen[arm][start:stop]=action(credit,count,alpha,True)
            diag.append(dict(user=u,game=name,players=n,shared_strength=strength,**dg,
                             action_agreement=float(np.mean(chosen[f"{name}_shapley"][start:stop]==chosen[f"{name}_gradient"][start:stop])),
                             low_credit_se=float(se[np.argsort(c["shapley"])[:count]].mean())))
        for name,credit in (("knn",k[start:stop]),("ease",e[start:stop])):
            weights[name][start:stop],chosen[name][start:stop]=action(credit,count,strength)
        weights["uniform"][start:stop]=1-strength*count/n
        if (u+1)%1000==0:print(f"Matched valuation {u+1}/{d.shape[0]}",flush=True)
    return weights,chosen,pd.DataFrame(diag)

def matrix_for(core,w):
    m=core.copy();m.data*=w;m.eliminate_zeros();return m

def fit(model,matrix,selection,seen,initial,seed,epochs,batch,device,path):
    """Fixed maximum training budget, shared selection rule, resumable.
    No attribution or assessment label enters loss or selection."""
    model.load_state_dict(initial)
    rng=np.random.default_rng(seed);gen=torch.Generator(device=device).manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    first=0;best=-1.;best_epoch=0;state=None;history=[]
    if path.exists():
        s=torch.load(path,map_location=device,weights_only=False)
        model.load_state_dict(s["model"]);opt.load_state_dict(s["optimizer"]);rng.bit_generator.state=s["rng"];gen.set_state(s["generator"].cpu())
        first=s["epoch"];best=s["best"];best_epoch=s["best_epoch"];state=s["selected"];history=s["history"]
    for ep in range(first,epochs):
        st=time.perf_counter();model.train();order=rng.permutation(matrix.shape[0]);losses=[]
        for start in range(0,len(order),batch):
            x=torch.as_tensor(matrix[order[start:start+batch]].toarray(),device=device,dtype=torch.float32)
            mask=torch.rand(x.shape,generator=gen,device=device)<.5
            logits=model(x*mask)
            loss=-(x*F.log_softmax(logits,dim=-1)).sum(-1).div(x.sum(-1).clamp_min(1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
        if ep==0 or (ep+1)%2==0 or ep+1==epochs:
            met,_=evaluate(model,matrix,seen,selection,batch,device)
            row=dict(epoch=ep+1,loss=float(np.mean(losses)),seconds=time.perf_counter()-st,**met);history.append(row)
            if met["ndcg"]>best:
                best=met["ndcg"];best_epoch=ep+1;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(json.dumps(row),flush=True)
            atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,generator=gen.get_state(),
                             epoch=ep+1,best=best,best_epoch=best_epoch,selected=state,history=history),path)
    if state is None:raise RuntimeError("No selection checkpoint")
    model.load_state_dict(state)
    return best_epoch,best,history

def run_seed(a,frame,nu,ni,seed,root):
    d,sel,noise=split_v3(frame,nu,ni,seed);out=root/str(seed);out.mkdir(parents=True,exist_ok=True)
    lock=dict(seed=seed,split=d.fingerprint,selection_sha=digest(sel),source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name("svv_control.py"),Path(__file__).with_name("data.py"),Path(__file__).with_name("report.py"),Path(__file__).with_name("dv_positive.py"))},
              data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest() if a.dataset=="cds" else None,
              config={k:v for k,v in vars(a).items() if k not in ("out","stage","baseline_only")})
    lp=out/"declaration.json"
    if lp.exists() and json.loads(lp.read_text())!=lock:raise ValueError("Changed V3 declaration")
    lp.write_text(json.dumps(lock,indent=2))
    torch.manual_seed(seed);device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    model=DAE(ni,a.hidden,"multdae").to(device);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    # Attribution probes excluded from selection candidate set; no selection
    # positive is in the valuation game's fixed reward vector.
    selection_seen=d.train;assessment_seen=d.train+sel
    print(json.dumps(dict(seed=seed,users=nu,items=ni,core=d.core.nnz,attribution=d.probe.nnz,selection=sel.nnz,assessment=d.val.nnz)),flush=True)
    ep,best,history=fit(model,d.core,sel,selection_seen,initial,seed+1,a.epochs,a.batch,device,out/"unpruned.pt")
    pop,_=evaluate(None,d.core,selection_seen,sel,a.batch,device,popularity=np.asarray(d.core.sum(0)).ravel())
    checks=dict(baseline_skill=best>pop["ndcg"],baseline_floor=best>=.02)
    baseline=dict(seed=seed,selected_epoch=ep,selection_ndcg=best,popularity=pop,checks=checks,collapse=collapse_diagnostics(model,d.core,a.batch,device),history=history)
    (out/"baseline.json").write_text(json.dumps(baseline,indent=2));print(json.dumps(baseline,indent=2),flush=True)
    if a.baseline_only or (not all(checks.values()) and a.dataset!="fixture"):return None
    cache=out/"actions.npz";dgpath=out/"games.csv"
    if cache.exists() and dgpath.exists():
        with np.load(cache) as c:
            weights={arm:c["w_"+arm] for arm in ARMS};chosen={arm:c["c_"+arm] for arm in ARMS}
        diag=pd.read_csv(dgpath)
    else:
        weights,chosen,diag=value_all(model,d,seed+2,a.permutations,a.fraction,a.alpha)
        diag.to_csv(dgpath,index=False);tmp=out/"actions.partial.npz"
        np.savez_compressed(tmp,**{"w_"+k:v for k,v in weights.items()},**{"c_"+k:v for k,v in chosen.items()});tmp.replace(cache)
    # All non-uniform actions select identical counts within each user.
    count=np.add.reduceat(chosen[PRIMARY].astype(int),d.core.indptr[:-1])
    for arm in ARMS:
        if arm in ("unpruned","uniform"):continue
        np.testing.assert_array_equal(np.add.reduceat(chosen[arm].astype(int),d.core.indptr[:-1]),count)
        if not arm.startswith("hard_"):
            np.testing.assert_allclose(np.add.reduceat(weights[arm],d.core.indptr[:-1]),np.add.reduceat(weights["uniform"],d.core.indptr[:-1]),rtol=1e-6,atol=1e-5)
    rows=[];summary={}
    for arm in ARMS:
        if arm.startswith("hard_") and a.skip_hard:continue
        print("ARM "+arm,flush=True);m=matrix_for(d.core,weights[arm])
        final=out/(arm+"_complete.pt")
        if final.exists():
            saved=torch.load(final,map_location="cpu",weights_only=True);metric=saved["metrics"];users=saved["users"].numpy()
        else:
            ep,best,hist=fit(model,m,sel,selection_seen,initial,seed+1,a.epochs,a.batch,device,out/(arm+".pt"))
            metric,users=evaluate(model,m,assessment_seen,d.val,a.batch,device)
            r=chosen[arm];metric.update(selected_epoch=ep,selection_ndcg=best,attenuated=int(r.sum()),noise_precision=float(noise[r].mean()) if r.any() else None,
                                        weight_mass=float(weights[arm].sum()),effective_attenuated=int((weights[arm]<1-1e-7).sum()),
                                        noise_mass_precision=float(np.dot(1-weights[arm],noise)/(1-weights[arm]).sum()) if (1-weights[arm]).sum()>0 else None)
            atomic_save(dict(metrics=metric,users=torch.as_tensor(users)),final)
        summary[arm]=metric;rows.extend(dict(user=int(u),arm=arm,ndcg=n,recall=r) for u,n,r in users);print(json.dumps(dict(arm=arm,**metric)),flush=True)
    table=pd.DataFrame(rows);table.to_csv(out/"users.csv",index=False)
    piv=table.pivot(index="user",columns="arm",values="ndcg")
    comparisons=[paired(piv[PRIMARY]-piv[k]) for k in piv if k!=PRIMARY]
    names=[k for k in piv if k!=PRIMARY]
    adjusted=holm([x["t_p"] for x in comparisons])
    stats={k:dict(**v,t_p_holm=float(p)) for k,v,p in zip(names,comparisons,adjusted)}
    s=summary[PRIMARY];un=summary["unpruned"];uni=summary["uniform"]
    checks.update(noise_precision_vs_random=s["noise_precision"]>summary["svv_random"]["noise_precision"] and s["noise_mass_precision"] is not None and s["noise_mass_precision"]>summary["svv_random"]["noise_mass_precision"],
                  margin_vs_uniform=s["ndcg"]-uni["ndcg"]>=.002,ndcg_vs_unpruned=s["ndcg"]>un["ndcg"],
                  recall_guard=s["recall"]>=un["recall"]-.002,coverage_guard=s["coverage"]>=un["coverage"],
                  efficiency=float(diag.efficiency.max())<1e-6)
    checks.update({f"ndcg_vs_{c}":s["ndcg"]>summary["svv_"+c]["ndcg"] for c in CREDITS if c!="shapley"})
    checks.update({f"ndcg_vs_{c}":s["ndcg"]>summary[c]["ndcg"] for c in ("knn","ease")})
    assert set(checks)==REQUIRED
    report=dict(seed=seed,declaration=lock,primary=PRIMARY,summary=summary,checks=checks,pass_gate=all(checks.values()),paired_user=stats,
                diagnostics={g:{"efficiency_max":float(t.efficiency.max()),"mean_mc_se":float(t.mean_mc_se.mean()),"mean_shared_strength":float(t.shared_strength.mean()),"action_agreement":float(t.action_agreement.mean())} for g,t in diag.groupby("game")})
    (out/"result.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["cds","fixture"],default="cds");p.add_argument("--data",default="data/cds-ratings.txt");p.add_argument("--out",default="runs/svv-v3")
    p.add_argument("--stage",choices=["screen","confirm"],default="screen");p.add_argument("--baseline-only",action="store_true")
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--hidden",type=int,default=200);p.add_argument("--batch",type=int,default=256)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--permutations",type=int,default=64);p.add_argument("--fraction",type=float,default=.20);p.add_argument("--alpha",type=float,default=.75)
    p.add_argument("--skip-hard",action="store_true")
    a=p.parse_args()
    if a.permutations<4 or a.permutations%2 or not 0<a.fraction<.5 or not 0<a.alpha<1 or min(a.epochs,a.hidden,a.batch,a.threads)<1:raise ValueError("Invalid budget")
    torch.set_num_threads(a.threads);root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    f,nu,ni=load(a.data,a.dataset,SCREEN)
    if a.stage=="confirm":
        if a.baseline_only:raise ValueError("Confirmation must execute all declared arms")
        screen=json.loads((root/str(SCREEN)/"result.json").read_text())
        if not screen["pass_gate"] or set(screen["checks"])!=REQUIRED or not all(screen["checks"].values()):raise RuntimeError("Screen failed; preserve failure")
        if screen["declaration"]["config"]!={k:v for k,v in vars(a).items() if k not in ("out","stage","baseline_only")}:raise RuntimeError("Confirmation configuration mismatch")
        for name,sha in screen["declaration"]["source_hashes"].items():
            if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=sha:raise RuntimeError("Confirmation source mismatch")
        if a.dataset=="cds" and hashlib.sha256(Path(a.data).read_bytes()).hexdigest()!=screen["declaration"]["data_sha256"]:raise RuntimeError("Confirmation data mismatch")
    seeds=(SCREEN,) if a.stage=="screen" else CONFIRM
    results=[run_seed(a,f,nu,ni,seed,root) for seed in seeds]
    if a.stage=="confirm" and all(r is not None for r in results):
        arms=results[0]["summary"]
        means={k:float(np.mean([r["summary"][k]["ndcg"] for r in results])) for k in arms}
        delta={k:paired([r["summary"][PRIMARY]["ndcg"]-r["summary"][k]["ndcg"] for r in results]) for k in arms if k!=PRIMARY}
        required=("unpruned","uniform","knn","ease")+tuple("svv_"+c for c in CREDITS if c!="shapley")
        names=list(required);adjusted=holm([delta[k]["t_p"] for k in names])
        confirm_checks={k:all(r["summary"][PRIMARY]["ndcg"]>r["summary"][k]["ndcg"] for r in results) and delta[k]["mean"]>0 and float(p)<.05 for k,p in zip(names,adjusted)}
        evidence=dict(dataset=a.dataset,method="svv-v3",primary=PRIMARY,seeds=list(seeds),mean_ndcg=means,paired_seed=delta,
                      holm={k:float(p) for k,p in zip(names,adjusted)},checks=confirm_checks,screen_checks=[r["checks"] for r in results],
                      pass_gate=all(r["pass_gate"] for r in results) and all(confirm_checks.values()),
                      scope="Five new split seeds on the same dataset, not an external or final-test replication")
        (root/"confirmation.json").write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=="__main__":main()
