"""User-local finite-horizon interaction-group valuation and matched pruning.
All global DyHuCoG components remain frozen; only a bounded user residual is
learned. Calibration and audit probe items are disjoint per user. Prior
checkpoint may have used probes; results are exploratory, not held-out claims.
"""
import argparse, json, time, math
from pathlib import Path
import numpy as np
from tools.shapley_action_pilot import exact_shapley, mobius, self_test

NAMES=("balanced","shapley","singleton","loo","directional","random","shuffle","inverse","coalition_oracle")
MASKS=((np.arange(16)[:,None]>>np.arange(4))&1).astype(float)
PAIR_MASKS=np.flatnonzero(MASKS.sum(1)==2)

def trajectory(diff, initial, weights, steps, lr, cap):
    """Fit actual user-vector residual by repeated BPR gradient steps.
    Constant denominator (32), same training positives/negatives across arms;
    group weights can zero examples. No probe gradients enter this fit.
    """
    diff=np.asarray(diff,dtype=np.float64)
    w=np.asarray(weights,dtype=np.float64)
    delta=np.zeros((len(w),diff.shape[1]),dtype=np.float64)
    for _ in range(steps):
        margin=initial[None,:]+delta@diff.T
        g=(w/(1+np.exp(np.clip(margin,-60,60))))@diff/len(diff)
        delta+=lr*g
        n=np.linalg.norm(delta,axis=1,keepdims=True)
        delta*=np.minimum(1.,cap/np.maximum(n,1e-15))
    return delta

def utility(delta, diffs, margins):
    # Fixed near-cutoff negatives, pairwise log-sigmoid. Higher is better.
    return -np.logaddexp(0,-(margins[None,:]+delta@diffs.T)).mean(axis=1)

def top_two(score):
    idx=np.argsort(-np.asarray(score),kind="stable")[:2]
    w=np.zeros(4);w[idx]=1
    return w

def match_norm(delta,target):
    n=np.linalg.norm(delta,axis=1,keepdims=True)
    return delta*(target/np.maximum(n,1e-15))

def game_test():
    self_test()
    rng=np.random.default_rng(1)
    diff=rng.normal(size=(32,8)); margin=rng.normal(size=32)
    masks=np.repeat(MASKS,8,axis=1)
    d=trajectory(diff,margin,masks,4,.1,.5)
    assert np.allclose(d[0],0) and np.max(np.linalg.norm(d,axis=1))<=.5+1e-12
    v=utility(d,diff,margin)
    p=exact_shapley(v)
    assert np.isclose(p.sum(),v[-1]-v[0])
    assert np.allclose(match_norm(d[1:3],.25).shape,(2,8))
    assert np.allclose(np.linalg.norm(match_norm(d[1:3],.25),axis=1),.25)
    print("user-local trajectory self tests passed")

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path,default=Path("interaction_selection.json"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--users",type=int,default=512)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--scales",nargs="+",type=float,default=[.10,.25])
    args=p.parse_args()
    if args.self_test:game_test();return
    if args.run is None or args.data is None:p.error("--run and --data required")
    if args.users<1 or args.steps<2 or any(not 0<x<=.5 for x in args.scales):p.error("bad budget")
    import torch
    import pandas as pd
    from types import SimpleNamespace
    from tools.adaptive_dyhucog import data_for, sha
    from tools.adaptive_training import make_model,restore,write
    start=time.perf_counter()
    a=SimpleNamespace(**json.loads((args.run/"declaration.json").read_text())["config"])
    a.data=str(args.data);torch.set_num_threads(a.threads)
    device=torch.device(args.device);d,_=data_for(a)
    e=json.loads((args.run/"locked_candidates.json").read_text())["entries"]["adaptive_confidence"]
    path=args.run/"adaptive_confidence"/Path(e["path"]).name/"selected.pt"
    if sha(path)!=e["sha256"]:raise ValueError("checkpoint digest mismatch")
    if json.loads((path.parent/"config.json").read_text())["split"]!=d.fingerprint:raise ValueError("split mismatch")
    ck=torch.load(path,map_location="cpu",weights_only=False)
    m=make_model(d,device,a.dim,e["cfg"],a.seed,"adaptive",None)
    restore(m,ck["parameters"],ck["weights"])
    m.live_emb=False;m.live_intent=False;m.clear_cache();m.eval()
    eligible=np.flatnonzero((np.diff(d.core.indptr)>=32)&(np.diff(d.probe.indptr)>=2)&(np.diff(d.train.indptr)<=d.shape[1]-40))
    if not len(eligible):raise ValueError("no eligible users (32 core and 2 probe interactions required)")
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,881]))
    users=np.sort(rng.choice(eligible,min(args.users,len(eligible)),replace=False))
    with torch.no_grad():
        z,_=m(False)
        item=z[m.nu:].cpu().numpy().astype(np.float64)
        user=z[users].cpu().numpy().astype(np.float64)
        raw=m.score_all(z,torch.as_tensor(users,device=device)).cpu().numpy().astype(np.float64)
    manifest=dict(checkpoint=e["sha256"],split=d.fingerprint,users=users.tolist(),steps=args.steps,
                  scales=args.scales,device=args.device,torch=str(torch.__version__))
    rows=[];by_scale={}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        prior=json.loads(args.out.read_text())
        if prior.get("manifest")!=manifest:raise ValueError("Output settings mismatch; use new path")
        rows=prior.get("rows",[]);by_scale=prior.get("by_scale",{})
    for scale in args.scales:
        if str(scale) in by_scale:continue
        new=[]
        for j,u in enumerate(users):
            rng=np.random.default_rng(np.random.SeedSequence([a.seed,882,int(u)]))
            core=d.core[u].indices;probe=rng.permutation(d.probe[u].indices)
            cal=probe[:len(probe)//2];audit=probe[len(probe)//2:]
            seen=d.train[u].indices
            s=raw[j];blocked=np.zeros(d.shape[1],bool);blocked[seen]=True
            negs=np.argsort(-np.where(blocked,-np.inf,s),kind="stable")[:min(100,(~blocked).sum())]
            # Four equally sized groups spanning initial margin difficulty.
            pos=rng.choice(core,32,replace=False)
            pos=pos[np.argsort(s[pos],kind="stable")]
            neg=rng.choice(negs,32,replace=True)
            diffs=item[pos]-item[neg];margins=s[pos]-s[neg]
            # Calibration utility targets candidates around the ranking cutoff.
            hard=negs[4:min(36,len(negs))]
            if not len(hard):raise ValueError("empty near-cutoff negatives")
            cp=np.repeat(cal,len(hard));cn=np.tile(hard,len(cal))
            cdiff=item[cp]-item[cn];cmargin=s[cp]-s[cn]
            base_norm=max(np.linalg.norm(user[j]),1e-8);cap=scale*base_norm
            g0=(1/(1+np.exp(np.clip(margins,-60,60))))@diffs/len(diffs)
            lr=cap/(args.steps*max(np.linalg.norm(g0),1e-10))
            coal=trajectory(diffs,margins,np.repeat(MASKS,8,axis=1),args.steps,lr,cap)
            v=utility(coal,cdiff,cmargin)
            phi=exact_shapley(v);h=mobius(v)
            singleton=v[1<<np.arange(4)]-v[0];loo=v[-1]-v[15^(1<<np.arange(4))]
            cg=(1/(1+np.exp(np.clip(cmargin,-60,60))))@cdiff/len(cdiff)
            grad_groups=((1/(1+np.exp(np.clip(margins,-60,60))))[:,None]*diffs).reshape(4,8,-1).sum(1)/32
            directional=grad_groups@cg
            scores=dict(shapley=phi,singleton=singleton,loo=loo,directional=directional,
                        random=rng.normal(size=4),shuffle=rng.permutation(phi),inverse=-phi)
            balanced=np.zeros(32)
            for g in range(4):balanced[8*g+rng.choice(8,4,replace=False)]=1
            policies={"balanced":balanced,**{k:np.repeat(top_two(vv),8) for k,vv in scores.items()},
                      "coalition_oracle":np.repeat(MASKS[PAIR_MASKS[np.argmax(v[PAIR_MASKS])]],8)}
            assert all(w.sum()==16 for w in policies.values())
            # All selected-data arms see exactly sixteen unique positives, fixed
            # negatives and steps. Match final residual norm to balanced arm.
            dd=trajectory(diffs,margins,np.array(list(policies.values()))*2,args.steps,lr,cap)
            target=float(np.linalg.norm(dd[0]))
            norms=np.linalg.norm(dd,axis=1)
            matched=bool((norms>1e-12).all() and target>1e-12)
            if not matched:
                # No silent policy-specific fallback; flag and exclude all arms for this user.
                continue
            dd=match_norm(dd,target)
            if not np.allclose(np.linalg.norm(dd,axis=1),target,rtol=1e-8,atol=1e-10):raise AssertionError("norm mismatch")
            # Full catalogue audit: mask core and calibration positives; retain audit positives.
            audit_mask=np.zeros(d.shape[1],bool);audit_mask[core]=True;audit_mask[cal]=True
            result={}
            eval_d=np.concatenate((np.zeros((1,item.shape[1])),dd),axis=0)
            all_scores=s[None,:]+eval_d@item.T
            all_scores[:,audit_mask]=-np.inf
            top=np.argsort(-all_scores,axis=1,kind="stable")[:,:20]
            hits=np.isin(top,audit);discount=1/np.log2(np.arange(2,22))
            ideal=discount[:min(len(audit),20)].sum()
            ndcg=(hits*discount).sum(1)/ideal;recall=hits.sum(1)/len(audit)
            for i,name in enumerate(("no_adaptation",*policies)):
                result[name]=dict(ndcg=float(ndcg[i]),recall=float(recall[i]),residual_norm=float(np.linalg.norm(eval_d[i])))
            un=sum(abs(h[k]) for k in range(1,16) if k.bit_count()>=2)
            new.append(dict(user=int(u),scale=scale,phi=phi.tolist(),utility=v.tolist(),
                            efficiency_error=float(abs(phi.sum()-(v[-1]-v[0]))),
                            interaction_abs=float(un),interaction_fraction=float(un/max(np.abs(h[1:]).sum(),1e-15)),
                            cal_items=len(cal),audit_items=len(audit),metrics=result))
        if not new:raise ValueError("no nondegenerate matched users")
        names=("no_adaptation",*NAMES)
        means={name:{metric:float(np.mean([r["metrics"][name][metric] for r in new]))
                     for metric in ("ndcg","recall","residual_norm")} for name in names}
        gaps={name:means["shapley"]["ndcg"]-means[name]["ndcg"] for name in names if name!="shapley"}
        # Per-user paired differences; do not treat scales as independent.
        by_scale[str(scale)]=dict(means=means,ndcg_gaps=gaps,users=len(new),excluded=len(users)-len(new),
                mean_interaction_fraction=float(np.mean([r["interaction_fraction"] for r in new])),
                mean_interaction_abs=float(np.mean([r["interaction_abs"] for r in new])),
                positive_users={name:int(sum(r["metrics"]["shapley"]["ndcg"]>r["metrics"][name]["ndcg"] for r in new)) for name in gaps},
                max_efficiency_error=max(r["efficiency_error"] for r in new))
        rows.extend(new)
        write(args.out,dict(scope="exploratory matched user-local data selection; report all scales; not fresh held-out confirmation",
                            manifest=manifest,rows=rows,by_scale=by_scale,seconds=time.perf_counter()-start))
        print(json.dumps(dict(scale=scale,**by_scale[str(scale)]),indent=2),flush=True)
    flat=[dict(user=r["user"],scale=r["scale"],interaction_fraction=r["interaction_fraction"],
               **{f"ndcg_{k}":v["ndcg"] for k,v in r["metrics"].items()}) for r in rows]
    pd.DataFrame(flat).to_csv(args.out.with_suffix(".csv"),index=False)
    print("completed",len(by_scale),"scales",flush=True)
if __name__=="__main__":main()
