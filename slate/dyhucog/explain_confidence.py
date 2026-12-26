"""Conditional local score explanations for protected DyHuCoG.

The players partition the full observed history. The background, item
embeddings, attention gates and effective weights are held fixed. This
explains the deployed local score margin exactly, not a whole-graph
counterfactual or retraining utility.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from .train import dataset,model_for,unpack,save_json
from .report import paired,holm

def groups_for(messages,max_groups):
    n=len(messages);g=min(n,max_groups)
    if g==n:return np.arange(n,dtype=int)
    x=messages/np.maximum(np.linalg.norm(messages,axis=1,keepdims=True),1e-12)
    centers=[0];dist=1-x@x[0]
    for _ in range(1,g):
        dist[centers]=-np.inf
        j=int(np.argmax(dist));centers.append(j)
        dist=np.minimum(dist,1-x@x[j])
    labels=np.argmax(x@x[centers].T,axis=1)
    # Guarantee each anchor has its own nonempty group, even with duplicate vectors.
    labels[centers]=np.arange(g)
    return labels

def coalition_game(messages,weights,labels,bg,diff,local_scale):
    g=int(labels.max())+1;mass=np.bincount(labels,weights=weights,minlength=g)
    numer=np.bincount(labels,weights=weights*(messages@diff),minlength=g)
    masks=((np.arange(1<<g)[:,None]>>np.arange(g))&1).astype(float)
    m=masks@mass;v=masks@numer
    baseline=float(bg@diff)
    local=np.divide(v,m,out=np.zeros_like(v),where=m>1e-12)
    values=baseline+local_scale*local
    return values,mass,numer

def exact_shapley(values):
    g=int(round(math.log2(len(values))))
    if len(values)!=1<<g or g<1:raise ValueError("Expected complete nonempty game")
    c=np.zeros(g)
    for mask in range(len(values)):
        size=mask.bit_count()
        if size==g:continue
        scale=1/(g*math.comb(g-1,size))
        for i in range(g):
            if not mask&(1<<i):c[i]+=scale*(values[mask|(1<<i)]-values[mask])
    return c

def mc(values,rng,paths):
    g=int(round(math.log2(len(values))))
    if paths<4 or paths%2:raise ValueError("Even antithetic path budget >=4 required")
    pairs=[]
    for _ in range(paths//2):
        p=rng.permutation(g);a=np.zeros(g)
        for order in (p,p[::-1]):
            mask=0
            for i in order:
                nxt=mask|(1<<int(i));a[i]+=(values[nxt]-values[mask])/2;mask=nxt
        pairs.append(a)
    a=np.asarray(pairs)
    return a.mean(0),a.std(0,ddof=1)/np.sqrt(len(a))

def curves(values,credit):
    """Signed supporting-group deletion/insertion, full game held fixed."""
    order=np.argsort(-credit,kind="stable");full=len(values)-1
    masks=[0]
    for i in order:masks.append(masks[-1]|(1<<int(i)))
    delete=values[full]-values[full^np.asarray(masks[1:])]
    insert=values[np.asarray(masks[1:])]-values[0]
    return float(delete.mean()),float(insert.mean()),float(delete[0]),float(insert[0])

def audit_game(values,mass,numer,local_scale,rng):
    phi=exact_shapley(values);g=len(phi);full=len(values)-1
    singleton=values[1<<np.arange(g)]-values[0]
    loo=values[full]-values[full^(1<<np.arange(g))]
    gradient=local_scale*(numer-mass*numer.sum()/mass.sum())/mass.sum()
    credits=dict(exact=phi,singleton=singleton,loo=loo,gradient=gradient,random=rng.normal(size=g))
    diag=dict(efficiency=float(abs(phi.sum()-(values[-1]-values[0]))),local_margin_delta=float(values[-1]-values[0]))
    estimates={}
    for budget in (32,64,128):
        x,se=mc(values,rng,budget);y,_=mc(values,rng,budget)
        scale=np.linalg.norm(x)*np.linalg.norm(y)
        diag.update({f"mae_{budget}":float(np.abs(x-phi).mean()),f"rmse_{budget}":float(np.sqrt(np.mean((x-phi)**2))),
                     f"cosine_{budget}":float(x@y/scale) if scale>1e-12 else None,
                     f"interval_coverage_{budget}":float(np.mean(np.abs(x-phi)<=1.96*se+1e-12)),
                     f"mean_se_{budget}":float(se.mean()),f"mc_efficiency_{budget}":float(abs(x.sum()-(values[-1]-values[0])))})
        estimates[budget]=(x,se)
        if budget==64:credits["mc64"]=x
    for k,c in credits.items():
        a,b,c1,d=curves(values,c)
        diag.update({f"deletion_{k}":a,f"insertion_{k}":b,f"comprehensiveness_{k}":c1,f"sufficiency_gain_{k}":d})
    return phi,estimates,diag

@torch.no_grad()
def audit(run,out=None,users=256,groups=8,seed=7201):
    run=Path(run);out=Path(out or run/"explanations");out.mkdir(parents=True,exist_ok=True)
    if not 2<=groups<=12 or users<1:raise ValueError("Invalid explanation budget")
    m=json.loads((run/"manifest.json").read_text());a=SimpleNamespace(**m["config"])
    if a.model!="dyhucog" or a.fusion!="protected" or not a.validation_only:raise ValueError("Require protected validation-only DyHuCoG")
    src={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    if m["source"]!=src:raise RuntimeError("Model source mismatch")
    ckpath=run/"selected.pt";done=json.loads((run/"complete.json").read_text())
    sha=hashlib.sha256(ckpath.read_bytes()).hexdigest()
    if sha!=done["checkpoint_sha256"]:raise RuntimeError("Checkpoint digest mismatch")
    torch.set_num_threads(a.threads)
    dev=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    d=dataset(a)
    if d.fingerprint!=m["split_sha"]:raise RuntimeError("Split mismatch")
    model=model_for(a,d,dev);unpack(model,torch.load(ckpath,map_location="cpu",weights_only=False));model.eval()
    start=time.perf_counter();z,aux=model(False)
    item=z[model.nu:].cpu().numpy().astype(np.float64)
    msg=model.messages(z[model.nu:]).cpu().numpy().astype(np.float64)
    bg=aux["background"].cpu().numpy().astype(np.float64)
    weights=aux["effective_weight"].cpu().numpy().astype(np.float64)
    rng=np.random.default_rng(seed)
    eligible=np.flatnonzero((np.diff(d.core.indptr)>=2)&(np.diff(d.train.indptr)<=d.shape[1]-2))
    sample=np.sort(rng.choice(eligible,min(users,len(eligible)),replace=False))
    if not len(sample):raise ValueError("No eligible explanation users")
    rows=[];members=[]
    for u in sample:
        lo,hi=d.core.indptr[u:u+2];ids=d.core.indices[lo:hi]
        raw=model.score_all(z,torch.as_tensor([u],device=dev))[0].cpu().numpy().copy()
        raw[d.train[u].indices]=-np.inf
        p,n=np.argsort(-raw,kind="stable")[:2]
        diff=item[p]-item[n];labels=groups_for(msg[ids],groups)
        v,mass,numer=coalition_game(msg[ids],weights[lo:hi],labels,bg[u],diff,model.local_scale)
        # Match actual model scores; use a scale-aware float32 tolerance.
        actual=float(raw[p]-raw[n]);err=abs(v[-1]-actual)
        phi,estimates,dg=audit_game(v,mass,numer,model.local_scale,np.random.default_rng(np.random.SeedSequence([seed,int(u)])))
        rows.append(dict(user=int(u),item=int(p),alternative=int(n),history=len(ids),players=len(phi),margin=actual,
                         reconstruction_error=float(err),relative_reconstruction_error=float(err/max(1.,abs(actual),abs(float(raw[p])),abs(float(raw[n])))),**dg))
        for j,x in enumerate(phi):
            row=dict(user=int(u),item=int(p),alternative=int(n),group=j,history_items=json.dumps(ids[labels==j].tolist()),weight_mass=float(mass[j]),shapley=float(x))
            for k,(c,se) in estimates.items():row.update({f"mc_{k}":float(c[j]),f"se_{k}":float(se[j])})
            members.append(row)
    f=pd.DataFrame(rows);f.to_csv(out/"users.csv",index=False);pd.DataFrame(members).to_csv(out/"groups.csv",index=False)
    controls=("singleton","loo","gradient","random")
    comparisons={}
    for metric in ("deletion","insertion","comprehensiveness","sufficiency_gain"):
        results=[paired(f[metric+"_mc64"]-f[metric+"_"+k]) for k in controls]
        comparisons[metric]={k:dict(**r,t_p_holm=float(p)) for k,r,p in zip(controls,results,holm([r["t_p"] for r in results]))}
    means={k:float(f[k].mean()) for k in f.select_dtypes(include=np.number).columns if k not in ("user","item","alternative") and np.isfinite(f[k].mean())}
    checks=dict(score_fidelity=bool(f.relative_reconstruction_error.max()<1e-5),
                exact_efficiency=bool(f.efficiency.max()<1e-8),
                mc_efficiency=bool(f.mc_efficiency_128.max()<1e-8),
                finite_explanations=bool(np.isfinite(f[["margin","reconstruction_error","efficiency","mae_64"]]).all().all()))
    # Fidelity is a mathematical correctness criterion. Deletion and insertion
    # are empirical ranking-of-support diagnostics, not guaranteed by Shapley.
    result=dict(scope="Conditional local margin, all history grouped into <=max_groups disjoint players; global encoder fixed; no causal or whole-graph claim",
                checkpoint_sha256=sha,split_sha=d.fingerprint,source=src,users=len(f),max_groups=groups,seed=seed,
                seconds=time.perf_counter()-start,mean=means,max_score_error=float(f.reconstruction_error.max()),
                max_relative_score_error=float(f.relative_reconstruction_error.max()),max_efficiency=float(f.efficiency.max()),
                comparisons=comparisons,checks=checks,pass_fidelity=all(checks.values()))
    # Paired diagnostics may contain NaNs for constant deltas; keep JSON strict.
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    result=clean(result);save_json(out/"result.json",result);print(json.dumps(result,indent=2),flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--out");p.add_argument("--users",type=int,default=256);p.add_argument("--groups",type=int,default=8);p.add_argument("--seed",type=int,default=7201)
    a=p.parse_args();audit(a.run,a.out,a.users,a.groups,a.seed)
if __name__=="__main__":main()
