"""V4: incremental cooperative credit beyond strong independent denoising.

A cheap frozen-model action screen first, then fresh-split retraining only
if useful complementary signal is observed. V3 remains unchanged.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .svv_control import DAE,load,evaluate,atomic_save
from .svv_v3 import split_v3,fit,game,scores,rank_weights,shared_strength,action,crossfit_consistency,matrix_for
from .data import digest
from .report import paired,holm

PREFLIGHT=6501
SCREEN=6502
CONFIRM=(6503,6504,6505,6506,6507)
PRIMARY="residual_shapley"
RESIDUALS=("shapley","gradient","banzhaf","loo","random","shuffle","inverse")
ARMS=("unpruned","uniform","base","singleton","loss","knn","ease","collab_shapley","collab_gradient","collab_banzhaf","collab_loo","random")+tuple("residual_"+k for k in RESIDUALS)
COMPARATORS=tuple(k for k in ARMS if k not in (PRIMARY,"uniform"))
PRE_CHECKS={"baseline_skill","baseline_floor","efficiency","stable_residual","distinct_action","improves_base","improves_uniform","noise_vs_random","recall_guard","coverage_guard"}
TRAIN_CHECKS={"baseline_skill","baseline_floor","efficiency","stable_residual","distinct_action","margin_vs_uniform","noise_vs_random","recall_guard","coverage_guard"}|{"beats_"+k for k in COMPARATORS}

def centered(x):
    x=np.asarray(x,np.float64)
    return x-x.mean()

def unit(x):
    x=centered(x);norm=np.linalg.norm(x)
    return x/norm if norm>1e-12 else np.zeros_like(x)

def basis_for(features):
    """Orthogonal complement of centered independent predictors.
    SVD handles collinearity and histories too short for identifiable residuals.
    """
    x=np.column_stack([unit(v) for v in features])
    u,s,_=np.linalg.svd(x,full_matrices=False)
    return u[:,s>1e-9]

def orthogonal(x,basis):
    x=centered(x)
    return centered(x-basis@(basis.T@x))

def residual_policy(c1,c2,base,loss,knn,ease,coefficient,rng):
    """Same independent base in all arms; only the added residual differs.
    No outcomes, noise labels or selection labels used to fit the projection.
    Shapley residual equals non-singleton allocated contribution, after projection.
    """
    singleton=(c1["singleton"]+c2["singleton"])/2
    basis=basis_for([rank_weights(singleton),rank_weights(loss),rank_weights(knn),rank_weights(ease),singleton])
    raw1=orthogonal(c1["shapley"]-singleton,basis)
    raw2=orthogonal(c2["shapley"]-singleton,basis)
    mean=(raw1+raw2)/2
    agreement=float(np.dot(unit(raw1),unit(raw2)))
    # Independent MC halves quantify directional stability. Do not amplify
    # residuals with negligible magnitude or residual signal below MC disagreement.
    signal=np.linalg.norm(mean);error=np.linalg.norm(raw1-raw2)/2
    scale_ref=max(np.linalg.norm(centered((c1["shapley"]+c2["shapley"])/2)),1e-12)
    reliability=max(0.,agreement)*signal/(signal+2*error+1e-12)*min(1.,signal/(.1*scale_ref))
    norm=coefficient*np.linalg.norm(centered(base))*reliability
    vec={"shapley":mean}
    for k in ("gradient","banzhaf","loo"):
        vec[k]=orthogonal((c1[k]+c2[k])/2-singleton,basis)
    vec["random"]=orthogonal(rng.normal(size=len(base)),basis)
    vec["shuffle"]=orthogonal(mean[rng.permutation(len(base))],basis)
    vec["inverse"]=-mean
    # If one direction is unidentifiable, all added actions abstain for this
    # user. This keeps residual perturbation norms strictly matched.
    directions={k:unit(v) for k,v in vec.items()}
    if any(np.linalg.norm(v)<.5 for v in directions.values()):norm=0.
    out={k:base+norm*v for k,v in directions.items()}
    return out,dict(cosine=agreement,reliability=float(reliability),residual_norm=float(norm),
                    relative_interaction=float(signal/scale_ref),rank=int(basis.shape[1]),
                    max_norm_error=float(max(abs(np.linalg.norm(out[k]-base)-norm) for k in out)))

@torch.no_grad()
def value_all(model,d,seed,permutations,fraction,alpha,coefficient):
    rng=np.random.default_rng(seed)
    enc=model.encoder.weight.detach().cpu().numpy().T.astype(np.float64)
    bias=model.encoder.bias.detach().cpu().numpy().astype(np.float64)
    dec=model.decoder.weight.detach().cpu().numpy().astype(np.float64);db=model.decoder.bias.detach().cpu().numpy().astype(np.float64)
    k,e=crossfit_consistency(d,seed+1)
    weights={a:np.ones(d.core.nnz,np.float32) for a in ARMS}
    chosen={a:np.zeros(d.core.nnz,bool) for a in ARMS};rows=[]
    for u in range(d.shape[0]):
        start,stop=d.core.indptr[u:u+2];ids=d.core.indices[start:stop];h=enc[ids];n=len(ids)
        count=min(n-1,max(1,int(fraction*n)));p=d.probe[u].indices
        kk=k[start:stop];ee=e[start:stop]
        consistency=.5*(rank_weights(kk)+rank_weights(ee))
        w=.5+consistency;w/=w.sum()
        def utility(x):
            return .75*(scores(x,dec[ids],db[ids])@w)+.25*scores(x,dec[p],db[p]).mean(-1)
        c1,se1,d1=game(h,bias,utility,rng,permutations//2)
        c2,se2,d2=game(h,bias,utility,rng,permutations//2)
        c={key:(c1[key]+c2[key])/2 for key in c1}
        se=np.sqrt(se1**2+se2**2)/2
        loss=-(1-scores(bias+h.sum(0),dec[ids],db[ids]))**2
        # Fixed equal-rank ensemble of strong individual predictors; no fitted
        # coefficients or label-based choice. Raw collaborative controls remain.
        base=np.mean([rank_weights(v) for v in (c["singleton"],loss,kk,ee)],axis=0)
        augmented,diag=residual_policy(c1,c2,base,loss,kk,ee,coefficient,rng)
        strength=shared_strength(c["shapley"],se,count,alpha)
        controls=dict(base=base,singleton=c["singleton"],loss=loss,knn=kk,ease=ee,random=rng.normal(size=n))
        controls.update({"collab_"+key:c[key] for key in ("shapley","gradient","banzhaf","loo")})
        controls.update({"residual_"+key:v for key,v in augmented.items()})
        for arm,credit in controls.items():
            weights[arm][start:stop],chosen[arm][start:stop]=action(credit,count,strength)
        weights["uniform"][start:stop]=1-strength*count/n
        a=chosen[PRIMARY][start:stop];b=chosen["base"][start:stop]
        diag.update(user=u,players=n,efficiency=max(d1["efficiency"],d2["efficiency"]),strength=strength,
                    changed=bool(np.any(a!=b) and strength>1e-7),swaps=int((a&~b).sum()),selected=count,
                    action_difference=float(np.abs(weights[PRIMARY][start:stop]-weights["base"][start:stop]).sum()))
        rows.append(diag)
        if (u+1)%1000==0:print(f"Complementary valuation {u+1}/{d.shape[0]}",flush=True)
    counts=np.add.reduceat(chosen[PRIMARY].astype(int),d.core.indptr[:-1])
    masses=np.add.reduceat(weights["uniform"],d.core.indptr[:-1])
    for arm in ARMS:
        if arm in ("unpruned","uniform"):continue
        np.testing.assert_array_equal(np.add.reduceat(chosen[arm].astype(int),d.core.indptr[:-1]),counts)
        np.testing.assert_allclose(np.add.reduceat(weights[arm],d.core.indptr[:-1]),masses,atol=1e-5,rtol=1e-6)
    return weights,chosen,pd.DataFrame(rows)

def provenance(a,seed,d,sel):
    source=Path(__file__).parent
    names=("svv_v4.py","svv_v3.py","svv_control.py","data.py","report.py","dv_positive.py")
    return dict(seed=seed,split=d.fingerprint,selection_sha=digest(sel),
                source_hashes={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names},
                data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest() if a.dataset=="cds" else None,
                config={k:v for k,v in vars(a).items() if k not in ("out","stage")})

def validate_previous(p,a,stage):
    r=json.loads(p.read_text())
    expected=PRE_CHECKS if stage=="preflight" else TRAIN_CHECKS
    expected_seed=PREFLIGHT if stage=="preflight" else SCREEN
    if r["seed"]!=expected_seed or r["primary"]!=PRIMARY or r["stage"]!=stage or set(r["checks"])!=expected or not r["pass_gate"] or not all(r["checks"].values()):
        raise RuntimeError(f"{stage} gate failed; preserve result and stop")
    lock=r["declaration"]
    if lock["seed"]!=expected_seed:raise RuntimeError("Evidence seed mismatch")
    if lock["config"]!={k:v for k,v in vars(a).items() if k not in ("out","stage")}:
        raise RuntimeError("Configuration mismatch")
    for n,sha in lock["source_hashes"].items():
        if hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()!=sha:raise RuntimeError("Source mismatch")
    if a.dataset=="cds" and hashlib.sha256(Path(a.data).read_bytes()).hexdigest()!=lock["data_sha256"]:raise RuntimeError("Data mismatch")

def paired_results(rows):
    frame=pd.DataFrame(rows);p=frame.pivot(index="user",columns="arm",values="ndcg")
    names=[k for k in p if k!=PRIMARY];raw=[paired(p[PRIMARY]-p[k]) for k in names]
    return frame,{k:dict(**r,t_p_holm=float(v)) for k,r,v in zip(names,raw,holm([r["t_p"] for r in raw]))}

def run_seed(a,frame,nu,ni,seed,root,stage):
    d,sel,noise=split_v3(frame,nu,ni,seed);out=root/str(seed);out.mkdir(parents=True,exist_ok=True)
    lock=provenance(a,seed,d,sel);lp=out/"declaration.json"
    if lp.exists() and json.loads(lp.read_text())!=lock:raise ValueError("Changed declaration")
    lp.write_text(json.dumps(lock,indent=2))
    torch.manual_seed(seed);device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    model=DAE(ni,a.hidden,"multdae").to(device);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    selection_seen=d.train;assessment_seen=d.train+sel
    ep,best,_=fit(model,d.core,sel,selection_seen,initial,seed+1,a.epochs,a.batch,device,out/"unpruned.pt")
    pop,_=evaluate(None,d.core,selection_seen,sel,a.batch,device,popularity=np.asarray(d.core.sum(0)).ravel())
    checks=dict(baseline_skill=best>pop["ndcg"],baseline_floor=best>=.02)
    print(json.dumps(dict(seed=seed,stage=stage,selected_epoch=ep,selection_ndcg=best,popularity_ndcg=pop["ndcg"],checks=checks)),flush=True)
    if not all(checks.values()) and a.dataset!="fixture":
        (out/"baseline_failure.json").write_text(json.dumps(dict(declaration=lock,checks=checks,pass_gate=False),indent=2));return None
    cache=out/"actions.npz";dg=out/"games.csv"
    if cache.exists() and dg.exists():
        with np.load(cache) as z:
            weights={k:z["w_"+k] for k in ARMS};chosen={k:z["c_"+k] for k in ARMS}
        diag=pd.read_csv(dg)
    else:
        weights,chosen,diag=value_all(model,d,seed+2,a.permutations,a.fraction,a.alpha,a.coefficient)
        diag.to_csv(dg,index=False);tmp=out/"actions.partial.npz"
        np.savez_compressed(tmp,**{"w_"+k:v for k,v in weights.items()},**{"c_"+k:v for k,v in chosen.items()});tmp.replace(cache)
    # Verify cached or newly generated weights before any evaluation.
    counts=np.add.reduceat(chosen[PRIMARY].astype(int),d.core.indptr[:-1]);mass=np.add.reduceat(weights["uniform"],d.core.indptr[:-1])
    for arm in ARMS:
        assert weights[arm].shape==(d.core.nnz,) and np.isfinite(weights[arm]).all()
        assert weights[arm].min()>=1-a.alpha-1e-6 and weights[arm].max()<=1+1e-6
        if arm not in ("unpruned","uniform"):
            np.testing.assert_array_equal(np.add.reduceat(chosen[arm].astype(int),d.core.indptr[:-1]),counts)
            np.testing.assert_allclose(np.add.reduceat(weights[arm],d.core.indptr[:-1]),mass,atol=1e-5,rtol=1e-6)
    rows=[];summary={};st=time.perf_counter()
    for arm in ARMS:
        print("ARM "+arm,flush=True)
        m=matrix_for(d.core,weights[arm]);final=out/(arm+"_complete.pt")
        if stage!="preflight" and final.exists():
            saved=torch.load(final,map_location="cpu",weights_only=True);metric=saved["metrics"];users=saved["users"].numpy()
        else:
            if stage=="preflight" or arm=="unpruned":
                selected_epoch=ep;selection_ndcg=best
            else:
                selected_epoch,selection_ndcg,_=fit(model,m,sel,selection_seen,initial,seed+1,a.epochs,a.batch,device,out/(arm+".pt"))
            metric,users=evaluate(model,m,assessment_seen,d.val,a.batch,device)
            r=chosen[arm];mass=1-weights[arm]
            metric.update(selected_epoch=selected_epoch,selection_ndcg=selection_ndcg if stage!="preflight" or arm=="unpruned" else None,
                          attenuated=int(r.sum()),noise_precision=float(noise[r].mean()) if r.any() else None,
                          noise_mass_precision=float(np.dot(mass,noise)/mass.sum()) if mass.sum()>0 else None,weight_mass=float(weights[arm].sum()))
            if stage!="preflight":atomic_save(dict(metrics=metric,users=torch.as_tensor(users)),final)
        summary[arm]=metric;rows.extend(dict(user=int(u),arm=arm,ndcg=n,recall=r) for u,n,r in users)
        print(json.dumps(dict(arm=arm,**metric)),flush=True)
    table,stats=paired_results(rows);table.to_csv(out/"users.csv",index=False)
    s=summary[PRIMARY];un=summary["unpruned"];base=summary["base"];uni=summary["uniform"];rand=summary["residual_random"]
    a1=chosen[PRIMARY]&~chosen["base"];b1=chosen["base"]&~chosen[PRIMARY]
    assert a1.sum()==b1.sum()
    diagnostics=dict(efficiency_max=float(diag.efficiency.max()),mean_residual_cosine=float(diag.cosine.mean()),
                     mean_reliability=float(diag.reliability.mean()),changed_user_fraction=float(diag.changed.mean()),
                     swapped_edges=int(a1.sum()),swap_noise_precision_new=float(noise[a1].mean()) if a1.any() else None,
                     swap_noise_precision_old=float(noise[b1].mean()) if b1.any() else None,
                     mean_relative_interaction=float(diag.relative_interaction.mean()),max_norm_error=float(diag.max_norm_error.max()),
                     mean_residual_norm=float(diag.residual_norm.mean()),
                     active_residual_fraction=float((diag.residual_norm>1e-12).mean()),
                     evaluation_seconds=time.perf_counter()-st)
    checks.update(efficiency=diagnostics["efficiency_max"]<1e-6 and diagnostics["max_norm_error"]<1e-8,
                  stable_residual=diagnostics["mean_residual_cosine"]>=.5,
                  distinct_action=diagnostics["changed_user_fraction"]>=.05,
                  noise_vs_random=s["noise_precision"]>rand["noise_precision"] and s["noise_mass_precision"] is not None and s["noise_mass_precision"]>rand["noise_mass_precision"],
                  recall_guard=s["recall"]>=un["recall"]-.002,coverage_guard=s["coverage"]>=un["coverage"])
    if stage=="preflight":
        checks.update(improves_base=s["ndcg"]>base["ndcg"],improves_uniform=s["ndcg"]>uni["ndcg"])
        assert set(checks)==PRE_CHECKS
    else:
        checks["margin_vs_uniform"]=s["ndcg"]-uni["ndcg"]>=.002
        checks.update({"beats_"+k:s["ndcg"]>summary[k]["ndcg"] for k in COMPARATORS})
        assert set(checks)==TRAIN_CHECKS
    result=dict(stage=stage,seed=seed,primary=PRIMARY,declaration=lock,summary=summary,diagnostics=diagnostics,
                paired_user=stats,checks=checks,pass_gate=all(checks.values()),
                scope="Frozen-input intervention only" if stage=="preflight" else "Matched retraining with independent checkpoint selection; no final test")
    (out/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["cds","fixture"],default="cds");p.add_argument("--data",default="data/cds-ratings.txt");p.add_argument("--out",default="runs/svv-v4")
    p.add_argument("--stage",choices=["preflight","screen","confirm"],default="preflight")
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--hidden",type=int,default=200);p.add_argument("--batch",type=int,default=256)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--permutations",type=int,default=64);p.add_argument("--fraction",type=float,default=.2);p.add_argument("--alpha",type=float,default=.75);p.add_argument("--coefficient",type=float,default=.25)
    a=p.parse_args()
    if a.permutations<8 or a.permutations%4 or min(a.epochs,a.hidden,a.batch,a.threads)<1 or not 0<a.alpha<1 or not 0<a.fraction<.5 or not 0<a.coefficient<=.5:raise ValueError("Invalid budget")
    torch.set_num_threads(a.threads);root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    f,nu,ni=load(a.data,a.dataset,PREFLIGHT)
    if a.stage!="preflight" and a.dataset!="fixture":validate_previous(root/str(PREFLIGHT)/"result.json",a,"preflight")
    if a.stage=="confirm" and a.dataset!="fixture":validate_previous(root/str(SCREEN)/"result.json",a,"screen")
    seeds=(PREFLIGHT,) if a.stage=="preflight" else (SCREEN,) if a.stage=="screen" else CONFIRM
    result=[run_seed(a,f,nu,ni,seed,root,a.stage) for seed in seeds]
    if a.stage=="confirm" and all(x is not None for x in result):
        names=list(COMPARATORS)+["uniform"]
        delta={k:paired([r["summary"][PRIMARY]["ndcg"]-r["summary"][k]["ndcg"] for r in result]) for k in names}
        adjusted=holm([delta[k]["t_p"] for k in names])
        checks={k:bool(delta[k]["positive"]==len(seeds) and np.isfinite(p) and p<.05) for k,p in zip(names,adjusted)}
        evidence=dict(dataset=a.dataset,method="svv-v4",primary=PRIMARY,seeds=list(seeds),paired_seed=delta,
                      holm={k:float(v) for k,v in zip(names,adjusted)},checks=checks,
                      mean_ndcg={k:float(np.mean([r["summary"][k]["ndcg"] for r in result])) for k in ARMS},
                      pass_gate=all(r["pass_gate"] for r in result) and all(checks.values()),
                      scope="Five fresh split seeds on same dataset; not external validation; no final test")
        (root/"confirmation.json").write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
    if any(r is None or not r["pass_gate"] for r in result):print("STOP: declared stage did not pass; do not proceed.",flush=True)
if __name__=="__main__":main()
