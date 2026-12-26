"""Reviewer evidence from a validation-selected checkpoint; test is untouched."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from .train import dataset,model_for,unpack,save_json
from .game import estimate,game_for

def ndcg(scores,seen,rel,k=20):
    s=scores.copy();s[seen]=-np.inf
    top=np.argsort(-s,kind="stable")[:k];top=top[np.isfinite(s[top])]
    disc=1/np.log2(np.arange(2,k+2))
    return float((np.isin(top,rel)*disc[:len(top)]).sum()/disc[:min(k,len(rel))].sum())

def audit(path,count=256):
    path=Path(path);m=json.loads((path/"manifest.json").read_text());cfg=m["config"]
    if cfg["model"]!="dyhucog":raise ValueError("DyHuCoG only")
    a=argparse.Namespace(**cfg);d=dataset(a)
    if d.fingerprint!=m["split_sha"]:raise ValueError("split mismatch")
    model=model_for(a,d,torch.device("cpu"));unpack(model,torch.load(path/"selected.pt",map_location="cpu",weights_only=False))
    model.eval()
    with torch.no_grad():
        z,aux=model(False);item=z[model.nu:].numpy()
        msg=model.messages(z[model.nu:]).numpy()
        bg=aux["background"].numpy();weights=aux["effective_weight"].numpy()
    rng=np.random.default_rng(a.seed+9999);eligible=np.flatnonzero((np.diff(d.core.indptr)>=2)&(np.diff(d.probe.indptr)>0))
    selected=rng.choice(eligible,min(count,len(eligible)),replace=False)
    rows=[];convergence=[];hier=[]
    for u in selected:
        st,en=d.core.indptr[u:u+2];ids=d.core.indices[st:en];w=weights[st:en]
        seen=d.train.indices[d.train.indptr[u]:d.train.indptr[u+1]];rel=d.val.indices[d.val.indptr[u]:d.val.indptr[u+1]]
        p=d.probe.indices[d.probe.indptr[u]:d.probe.indptr[u+1]][:4]
        neg=rng.choice(np.setdiff1d(np.arange(model.ni),seen),len(p),replace=True)
        diff=item[p]-item[neg];target=item[p].mean(0);target/=max(np.linalg.norm(target),1e-8)
        chosen=np.sort(rng.choice(len(ids),min(6,len(ids)),replace=False))
        value=game_for(msg[ids],w,bg[u],diff,target,chosen,context=0 if model.ablation=="no_context" else .02,diversity=0 if model.ablation=="no_diversity" else .02,local_scale=model.local_scale)
        exact,_,res=estimate(value,len(chosen),rng,exact=True)
        phi,se,_=estimate(value,len(chosen),rng,a.permutations)
        groups=np.arange(len(chosen))//2
        owen,_,ores=estimate(value,len(chosen),rng,permutations=200,groups=groups)
        hier.append(dict(user=int(u),groups=len(np.unique(groups)),shapley_efficiency=res,owen_efficiency=ores,
                         group_sums=[float(owen[groups==g].sum()) for g in np.unique(groups)]))
        if len(convergence)<40*5*8:
            for budget in (10,25,50,100,200):
                for trial in range(8):
                    est,_,_=estimate(value,len(chosen),rng,budget)
                    convergence.append(dict(user=int(u),players=len(chosen),budget=budget,trial=trial,
                                            mse=float(((est-exact)**2).mean()),mae=float(np.abs(est-exact).mean())))
        def score(keep):
            local=np.average(msg[ids][keep],axis=0,weights=w[keep]) if keep.any() else np.zeros(item.shape[1])
            return ndcg((bg[u]+model.local_scale*local)@item.T,seen,rel,a.k)
        full=np.ones(len(ids),bool);base=score(full);outside=full.copy();outside[chosen]=False;empty=score(outside)
        order=np.argsort(-phi);random_order=rng.permutation(len(chosen))
        # Rank-faithfulness is conditional on the fixed global encoder; held-out validation labels are evaluation only.
        effects=[]
        for j in chosen:
            keep=full.copy();keep[j]=False;effects.append(base-score(keep))
        rho=spearmanr(phi,effects).statistic if np.std(phi)>0 and np.std(effects)>0 else np.nan
        for fraction in (.25,.5,1.):
            n=max(1,int(np.ceil(len(chosen)*fraction)))
            for name,ordr in (("shapley",order),("random",random_order),("inverse",order[::-1])):
                top=chosen[ordr[:n]]
                dele=full.copy();dele[top]=False;ins=outside.copy();ins[top]=True
                rows.append(dict(user=int(u),fraction=fraction,arm=name,base_ndcg=base,deletion_drop=base-score(dele),
                                 insertion_gain=score(ins)-empty,spearman=float(rho) if np.isfinite(rho) else None,
                                 exact_mae=float(np.abs(phi-exact).mean()),mean_se=float(se.mean())))
    import pandas as pd
    pd.DataFrame(rows).to_csv(path/"fidelity.csv",index=False)
    pd.DataFrame(convergence).to_csv(path/"mc_convergence.csv",index=False)
    save_json(path/"hierarchy.json",hier)
    if convergence:
        table=pd.DataFrame(convergence).groupby("budget").mse.mean()
        slope=float(np.polyfit(np.log(table.index),np.log(np.maximum(table.values,1e-15)),1)[0])
    else:slope=None
    save_json(path/"audit.json",dict(users=len(selected),convergence_loglog_mse_slope=slope,
                                    scope="conditional local-history validation ranking, not whole-graph deletion"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run");p.add_argument("--users",type=int,default=256);a=p.parse_args();audit(a.run,a.users)
