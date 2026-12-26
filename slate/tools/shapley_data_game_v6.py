"""V6: exact finite-horizon training-example group valuation.

The local game trains a bounded user residual on CORE triples, with frozen
item representations. Inner probe A values coalitions; disjoint probe B
audits transfer. These are group Shapley values, not individual-edge Shapley
or exact full-network retraining values. Global DyHuCoG then trains on the
same original edge set with the resulting fixed loss weights.
"""
import math
import numpy as np
from tools.shapley_action_pilot import exact_shapley,mobius
from tools.shapley_personalized_v3 import smooth_topk,taylor2
from tools.shapley_interaction_selection import trajectory,MASKS
from tools.shapley_ranking_v5 import grouping
from dyhucog.report import paired

RULES=("uniform","shapley","singleton","loo","banzhaf","gradient","random","shuffle",
       "inverse","shapley_pair","pair_additive","pair_shuffle","oracle")
PAIRS=[(i,j) for i in range(4) for j in range(i+1,4)]
PAIR_MASKS=np.array([(1<<i)|(1<<j) for i,j in PAIRS])

def centered(x,mass):
    x=np.asarray(x,dtype=np.float64)
    x=x-np.dot(mass,x)
    norm=np.sqrt(np.dot(mass,x*x))
    return x/norm if norm>1e-10 else np.zeros(4)

def weight_map(scores,mass,budget):
    # Equal per-user total example mass AND equal weighted RMS perturbation
    # for all informative nonuniform policies. Uniform remains the zero-dose
    # control. Use a common positivity cap, not policy-specific shrinkage.
    directions={k:centered(x,mass) for k,x in scores.items()}
    if any(np.linalg.norm(x)<1e-8 for x in directions.values()):
        return {k:np.ones(4) for k in RULES},0.
    peak=max(np.max(np.abs(x)) for x in directions.values())
    strength=min(budget,.9/peak)
    result={"uniform":np.ones(4),**{k:1+strength*x for k,x in directions.items()}}
    for k,x in result.items():
        assert np.isclose(np.dot(mass,x),1) and np.min(x)>=.1-1e-9
        assert np.isclose(np.sqrt(np.dot(mass,(x-1)**2)),0 if k=="uniform" else strength)
    return result,float(strength)

def pair_mix(single,pair):
    # Nonlinear distribution over actual two-group choices, unlike the V5
    # linear inclusion mapping that collapsed to marginal Shapley credit.
    q=np.array([single[i]+single[j]+pair[k] for k,(i,j) in enumerate(PAIRS)])
    q=(q-q.mean())/max(q.std(),1e-9)
    p=np.exp(q-q.max());p/=p.sum()
    inc=np.zeros(4)
    for k,(i,j) in enumerate(PAIRS):inc[[i,j]]+=p[k]
    return inc

def credit(v,fd,rng):
    phi=exact_shapley(v);single=v[1<<np.arange(4)]-v[0]
    loo=v[-1]-v[15^(1<<np.arange(4))]
    bz=np.array([np.mean([v[s|(1<<i)]-v[s] for s in range(16) if not s&(1<<i)]) for i in range(4)])
    s,p=taylor2(v);h=mobius(v)
    best=int(PAIR_MASKS[np.argmax(v[PAIR_MASKS])])
    out=dict(shapley=phi,singleton=single,loo=loo,banzhaf=bz,gradient=fd,
             random=rng.normal(size=4),shuffle=phi[rng.permutation(4)],inverse=-phi,
             shapley_pair=pair_mix(s,p),pair_additive=pair_mix(s,np.zeros(6)),
             pair_shuffle=pair_mix(s,p[rng.permutation(6)]),oracle=MASKS[best])
    inter=sum(abs(h[s]) for s in range(1,16) if s.bit_count()>=2)
    return out,dict(efficiency=float(abs(phi.sum()-(v[-1]-v[0]))),
                    interaction_abs=float(inter),
                    interaction_fraction=float(inter/max(np.abs(h[1:]).sum(),1e-15)),
                    range=float(np.ptp(v)),phi=phi.tolist())

def self_test():
    rng=np.random.default_rng(11)
    v=np.array([sum(i+1 for i in range(4) if m&(1<<i))+(8 if m&7==7 else 0) for m in range(16)],float)
    scores,diag=credit(v,np.arange(4),rng)
    assert diag["efficiency"]<1e-10
    mass=np.array([.2,.25,.25,.3])
    w,b=weight_map(scores,mass,.65)
    assert b>0 and np.allclose(w["shapley"]-1,1-w["inverse"])
    for x in w.values():assert np.isclose(np.dot(mass,x),1)
    x=rng.normal(size=(28,6));m=rng.normal(size=28)
    ids=np.repeat(np.arange(4),7)
    dd=trajectory(x,m,MASKS[:,ids],6,.05,.5)
    assert np.allclose(dd[0],0) and np.max(np.linalg.norm(dd,axis=1))<=.5+1e-10
    print("V6 exact training-example game, matched weights and trajectory tests passed")

def value(model,d,device,seed,budget=.65,steps=8,cap_ratio=.25,progress=None):
    import torch
    model.eval()
    with torch.no_grad():
        z,aux=model(False)
        item=z[model.nu:].cpu().numpy().astype(np.float64)
        users=z[:model.nu].cpu().numpy().astype(np.float64)
        bg=aux["background"].cpu().numpy().astype(np.float64)
        local=aux["local"].cpu().numpy().astype(np.float64)
        msg=model.messages(z[model.nu:]).cpu().numpy().astype(np.float64)
        eff=aux["effective_weight"].cpu().numpy().astype(np.float64)
        tail=model.tail_bias.cpu().numpy().astype(np.float64)
    known=(d.core+d.probe+d.val).tocsr()
    W={k:np.ones(d.core.nnz,np.float32) for k in RULES}
    diagnostics=[];gaps={k:[] for k in RULES}
    user_count=d.shape[0]
    for lo in range(0,user_count,128):
        batch=np.arange(lo,min(lo+128,user_count))
        with torch.no_grad():
            raw=model.score_all(z,torch.as_tensor(batch,device=device)).cpu().numpy().astype(np.float64)
        for ix,u in enumerate(batch):
            left,right=d.core.indptr[u:u+2];ids=d.core.indices[left:right]
            probe=d.probe[u].indices
            if len(ids)<8 or len(probe)<2:continue
            rng=np.random.default_rng(np.random.SeedSequence([seed,int(u),1601]))
            # Probe A defines utility, B is never used for weights/scale.
            p=rng.permutation(probe);cut=len(p)//2
            cal=p[:cut];audit=p[cut:]
            s=raw[ix];mask=np.ones(d.shape[1],bool);mask[known[u].indices]=False
            eligible=np.flatnonzero(mask)
            if len(eligible)<64:continue
            hard=eligible[np.argsort(-s[eligible],kind="stable")[:128]]
            # All core examples, not only 8 sampled graph edges.
            groups=grouping(ids,item)
            lab=np.empty(len(ids),np.int64)
            for k,g in enumerate(groups):lab[np.searchsorted(ids,g)]=k
            mass=np.bincount(lab,minlength=4)/len(ids)
            neg=rng.choice(hard,len(ids),replace=True)
            diff=item[ids]-item[neg]
            # Match the existing trainer's leave-positive-out local pooling.
            ew=eff[left:right];total=ew.sum();remain=total-ew
            pool=(local[u]*total-msg[ids]*ew[:,None])/np.maximum(remain[:,None],1e-8)
            pool[remain<=1e-8]=0
            query=bg[u]+model.local_scale*pool
            margins=(query*diff).sum(1)-tail[ids]+tail[neg]
            g0=(1/(1+np.exp(np.clip(margins,-60,60))))@diff/len(ids)
            cap=cap_ratio*max(np.linalg.norm(users[u]),1e-8)
            if np.linalg.norm(g0)<1e-10:continue
            lr=cap/(steps*np.linalg.norm(g0))
            temp=max(.05,float(s[hard[:64]].std())*.25)
            coal=trajectory(diff,margins,MASKS[:,lab],steps,lr,cap)
            v=smooth_topk(coal,item,s,cal,hard[:64],temp)
            if np.ptp(v)<1e-8:continue
            # First-order influence proxy, using a small one-group step.
            tiny=trajectory(diff,margins,np.eye(4)[:,lab],1,lr*.01,cap)
            fd=(smooth_topk(tiny,item,s,cal,hard[:64],temp)-v[0])/.01
            scores,diag=credit(v,fd,rng)
            weights,strength=weight_map(scores,mass,budget*len(cal)/(len(cal)+1))
            if strength==0:continue
            for k in RULES:W[k][left:right]=weights[k][lab]
            # Same local learner, same examples and total weight mass.
            w=np.stack([weights[k][lab] for k in RULES])
            dd=trajectory(diff,margins,w,steps,lr,cap)
            uv=smooth_topk(dd,item,s,audit,hard[:64],temp)
            # Actual full-catalogue audit of the local learning surrogate.
            rank=s[None,:]+dd@item.T
            rank[:,np.r_[ids,cal,d.val[u].indices]]=-np.inf
            top=np.argsort(-rank,axis=1,kind="stable")[:,:20]
            hit=np.isin(top,audit);disc=1/np.log2(np.arange(2,22))
            nd=(hit*disc).sum(1)/disc[:min(len(audit),20)].sum()
            for j,k in enumerate(RULES):gaps[k].append(float(nd[j]-nd[0]))
            dr={k:centered(scores[k],mass) for k in scores}
            agreement={k:float(np.dot(mass,dr["shapley"]*x)) for k,x in dr.items()}
            diagnostics.append(dict(user=int(u),edges=len(ids),cal=len(cal),audit=len(audit),
                strength=strength,agreement=agreement,utility={k:float(x) for k,x in zip(RULES,uv)},
                audit_ndcg={k:float(x) for k,x in zip(RULES,nd)},**diag))
        if progress and (lo%1024==0 or lo+128>=user_count):progress(lo+len(batch),user_count,len(diagnostics))
    if not diagnostics:raise RuntimeError("No informative training-example games")
    # Per-user mass invariant across all training examples.
    for k,w in W.items():
        sums=np.add.reduceat(w.astype(np.float64),d.core.indptr[:-1])
        if not np.allclose(sums,np.diff(d.core.indptr),atol=2e-4,rtol=1e-6):
            raise ArithmeticError("unmatched user loss mass "+k)
    oracle=paired(gaps["oracle"]);sh=paired(gaps["shapley"])
    # A calibration-chosen oracle is not a true upper bound. It is an
    # independent transfer diagnostic on probe B, not a test oracle.
    # Only stop expensive retraining when even the oracle has no observed
    # positive transfer AND Shapley has no positive transfer.
    headroom=bool(oracle["mean"]>0 or sh["mean"]>0)
    summary=dict(eligible=len(diagnostics),active_edges=sum(x["edges"] for x in diagnostics),
                 edge_coverage=sum(x["edges"] for x in diagnostics)/d.core.nnz,
                 efficiency_max=max(x["efficiency"] for x in diagnostics),
                 mean_interaction_fraction=float(np.mean([x["interaction_fraction"] for x in diagnostics])),
                 mean_interaction_abs=float(np.mean([x["interaction_abs"] for x in diagnostics])),
                 mean_strength=float(np.mean([x["strength"] for x in diagnostics])),
                 cosine_with_shapley={k:float(np.mean([x["agreement"][k] for x in diagnostics])) for k in diagnostics[0]["agreement"]},
                 probe_b_gaps={k:paired(v) for k,v in gaps.items()},
                 headroom=headroom,scope="inner probe B local surrogate transfer; checkpoint selected on separate inner tune")
    return W,diagnostics,summary
if __name__=="__main__":self_test()
