"""Frozen-parameter actual graph edge intervention with identical candidates.
Delete one interaction per sampled user simultaneously, rebuild incidence,
adjacency and meta-path graphs. This is not per-user independent retraining.
"""
from dataclasses import replace
import numpy as np
import scipy.sparse as sp
import torch
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.reproduction_training_v4 import make_model,known_view,restore,write

def audit(a,d,assessment,device,cfg,checkpoint,out,users=128):
    w=np.asarray(checkpoint["weights"])
    if len(w)!=d.core.nnz:raise ValueError("weight/edge identity mismatch")
    pop=np.asarray(d.core.sum(0)).ravel()
    eligible=[]
    for u in range(d.shape[0]):
        lo,hi=d.core.indptr[u:u+2]
        if hi-lo>=3 and assessment.val[u].nnz and np.ptp(w[lo:hi])>1e-8:eligible.append(u)
    if not eligible:
        result=dict(status="no differentiated edge weights",eligible=0,pass_diagnostic=False)
        write(out/"graph_deletion.json",result);return result
    rng=np.random.default_rng(a.seed+556)
    selected=np.sort(rng.choice(eligible,min(users,len(eligible)),replace=False))
    plans={k:[] for k in ("high","random","low")};pop_matched=0
    for u in selected:
        lo,hi=d.core.indptr[u:u+2];ix=np.arange(lo,hi);ww=w[ix]
        high=int(ix[np.argmax(ww)]);low=int(ix[np.argmin(ww)])
        bins=np.floor(np.log2(1+pop[d.core.indices[ix]]))
        target=np.floor(np.log2(1+pop[d.core.indices[high]]))
        matches=ix[(bins==target)&(ix!=high)]
        if len(matches):random=int(rng.choice(matches));pop_matched+=1
        else:random=int(rng.choice(ix[ix!=high]))
        for k,j in (("high",high),("random",random),("low",low)):plans[k].append(j)
    target=assessment.val.copy()
    mask=np.zeros(d.shape[0],dtype=np.float32);mask[selected]=1.
    target=(sp.diags(mask)@target).tocsr()
    # Evaluation retains original known training history, including deleted
    # positives. Candidate set therefore stays identical across interventions.
    eval_data=replace(assessment,val=target)
    metrics={};rows={}
    for name,deleted in {"none":[],**plans}.items():
        keep=np.ones(d.core.nnz,bool);keep[deleted]=False
        new=d.core.copy();new.data[~keep]=0.;new.eliminate_zeros();new.sort_indices()
        model_data=replace(d,core=new).validate()
        m=make_model(known_view(model_data),device,a.dim,cfg,a.seed,"adaptive",None)
        restore(m,checkpoint["parameters"],w[keep]);m.clear_cache();m.eval()
        met,r=evaluate(m,eval_data,"val",20,cutoffs=(5,10,20))
        if not np.array_equal(r["users"],selected):raise ValueError("deletion candidate cohort mismatch")
        metrics[name]=met;rows[name]=r["ndcg"]
        np.savez_compressed(out/("graph_deletion_"+name+"_users.npz"),**r)
        del m
    drops={k:float(np.mean(rows["none"]-rows[k])) for k in plans}
    # A positive high-v-random gap means larger ranking degradation.
    comps={k:paired(rows[k]-rows["high"]) for k in ("random","low")}
    for k,p in zip(comps,holm([r["t_p"] for r in comps.values()])):comps[k]["t_p_holm"]=float(p)
    result=dict(status="completed",scope="simultaneous frozen-parameter graph deletion; same seen mask; not retraining",
                eligible=len(eligible),users=len(selected),popularity_matched_random=pop_matched,
                metrics=metrics,drops=drops,comparisons=comps,pass_diagnostic=bool(drops["high"]>drops["random"] and drops["high"]>drops["low"]))
    write(out/"graph_deletion.json",result);return result
