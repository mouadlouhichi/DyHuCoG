"""Exact conditional explanations of the fused score, including fixed
complementary-score offsets and fixed user-wise neural normalization.
Global encoder, expert bank and standardization are held fixed.
"""
import json
import numpy as np
import pandas as pd
import torch
from dyhucog.explain_confidence import groups_for,coalition_game,audit_game,mc
from dyhucog.report import paired,holm
from tools.fusion_v4 import FusionScorer
from tools.reproduction_training_v4 import write

@torch.no_grad()
def audit_fused(m,bank,weights,d,seen,seed,users,out):
    m.eval();z,aux=m(False)
    item=z[m.nu:].cpu().numpy().astype(np.float64)
    msg=m.messages(z[m.nu:]).cpu().numpy().astype(np.float64)
    bg=aux["background"].cpu().numpy().astype(np.float64)
    w=aux["effective_weight"].cpu().numpy().astype(np.float64)
    bias=m.tail_bias.cpu().numpy()
    scorer=FusionScorer(m,bank,weights,seen)
    eligible=np.flatnonzero((np.diff(d.core.indptr)>=2)&(np.diff(d.train.indptr)<=d.shape[1]-2))
    rng=np.random.default_rng(seed)
    sample=np.sort(rng.choice(eligible,min(users,len(eligible)),replace=False))
    rows=[];groups=[]
    for u in sample:
        ids_t=torch.as_tensor([u],device=z.device)
        raw,nr,sd,offset=scorer.parts(z,ids_t)
        a=float(weights["neural"])/float(sd[0])
        final=float(weights["neural"])*nr[0]+offset[0]
        score=final.copy();score[d.train[u].indices]=-np.inf
        p,n=np.argsort(-score,kind="stable")[:2]
        lo,hi=d.core.indptr[u:u+2];ids=d.core.indices[lo:hi];labels=groups_for(msg[ids],8)
        v,mass,numer=coalition_game(msg[ids],w[lo:hi],labels,bg[u],item[p]-item[n],m.local_scale)
        bank_margin=float(offset[0,p]-offset[0,n]);tail=float(bias[n]-bias[p])
        v=a*(v+tail)+bank_margin
        actual=float(final[p]-final[n])
        phi,est,dg=audit_game(v,mass,numer,m.local_scale*a,rng)
        p50,se50=mc(v,rng,50)
        dg.update(mae_50=float(np.abs(p50-phi).mean()),coverage_50=float(np.mean(np.abs(p50-phi)<=1.96*se50+1e-12)),
                  mc_efficiency_50=float(abs(p50.sum()-(v[-1]-v[0]))))
        rows.append(dict(user=int(u),item=int(p),alternative=int(n),margin=actual,baseline=float(v[0]),
                         expert_offset=bank_margin,tail_offset=a*tail,neural_scale=a,
                         score_error=abs(v[-1]-actual),
                         relative_error=abs(v[-1]-actual)/max(1.,abs(float(final[p])),abs(float(final[n]))),**dg))
        for j,x in enumerate(phi):
            row=dict(user=int(u),group=j,items=json.dumps(ids[labels==j].tolist()),shapley=float(x),
                     mc50=float(p50[j]),se50=float(se50[j]),mass=float(mass[j]))
            for k,(c,se) in est.items():row.update({f"mc_{k}":float(c[j]),f"se_{k}":float(se[j])})
            groups.append(row)
    f=pd.DataFrame(rows)
    if not len(f):raise ValueError("No fused explanation users")
    f.to_csv(out/"fused_explanation_users.csv",index=False)
    pd.DataFrame(groups).to_csv(out/"fused_explanation_groups.csv",index=False)
    checks=dict(score_fidelity=bool(f.relative_error.max()<1e-5),
                exact_efficiency=bool(f.efficiency.max()<1e-8),
                mc_efficiency=bool(max(f.mc_efficiency_50.max(),f.mc_efficiency_128.max())<1e-8),
                finite=bool(np.isfinite(f[["score_error","efficiency","mae_50"]]).all().all()))
    comp={}
    for metric in ("deletion","insertion","comprehensiveness","sufficiency_gain"):
        names=("singleton","loo","gradient","random")
        q=[paired(f[metric+"_mc64"]-f[metric+"_"+k]) for k in names]
        comp[metric]={k:dict(**r,t_p_holm=float(p)) for k,r,p in zip(names,q,holm([r["t_p"] for r in q]))}
    result=dict(scope="Exact conditional fused margin with fixed experts, normalization and encoder; Monte Carlo approximation uncertainty only",
                users=len(f),checks=checks,pass_fidelity=all(checks.values()),
                max_error=float(f.score_error.max()),max_efficiency=float(f.efficiency.max()),
                means={k:float(f[k].mean()) for k in f.select_dtypes(include=np.number) if k not in ("user","item","alternative")},
                paired=comp)
    write(out/"fused_explanation.json",result);return result
