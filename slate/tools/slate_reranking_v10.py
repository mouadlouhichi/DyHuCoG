"""V10 locked cooperative slate reranking with cross-fitted relevance.

Preserve the uniform protected checkpoint and V9 fusion coefficients when
available. All decisions use probe/tune only. Candidate generation is
full-catalogue, with a shared fixed top-M pool; no relevant item injection.
A new slate game is NOT a repair of the original graph-credit claim.
"""
import argparse,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.adaptive_dyhucog import sha
from tools.reproduction_data_v4 import data_for
from tools.reproduction_campaign_v4 import model_from
from tools.reproduction_training_v4 import write
from tools.fusion_v4 import Bank,FusionScorer,normalize
from tools.shapley_retrain_v6 import fusion_select
from tools.slate_game_v10 import (RULES,STATIC,credit,make_facets,relevance,
    game_inputs,static_credits,rank_static,rank_dynamic,self_test,interaction_audit)

def fit_logistic(x,y):
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-5)
    x=np.column_stack([np.ones(len(x)),(x-mu)/sd]).astype(np.float64)
    y=y.astype(float)
    if not y.any() or y.all():return np.zeros(x.shape[1]),mu,sd
    def obj(b):
        z=x@b
        l=np.logaddexp(0,z)-y*z
        g=x.T@(expit(z)-y)/len(y)
        g[1:]+=.01*b[1:]
        return float(l.mean()+.005*(b[1:]**2).sum()),g
    b=np.zeros(x.shape[1]);b[0]=np.log(y.mean()/(1-y.mean()))
    res=minimize(obj,b,jac=True,method="L-BFGS-B",options={"maxiter":100})
    if not np.isfinite(res.x).all():raise ValueError("nonfinite relevance fit")
    return res.x,mu,sd

def logits(fit,x):
    b,mu,sd=fit
    return b[0]+((x-mu)/sd)@b[1:]

def build_candidates(m,d,bank,weights,device,width):
    # The same normalization as the V9 fusion scorer, not a fresh score
    # normalization using outer labels or outer relevance.
    views={"probe":d.core+d.val,"tune":d.train,"outer":d.core+d.probe+d.val}
    result={k:{"ids":[],"base":[],"features":[]} for k in views}
    m.eval()
    with torch.no_grad():
        z,_=m(False);items=z[m.nu:].cpu().numpy()
        for lo in range(0,d.shape[0],128):
            users=np.arange(lo,min(lo+128,d.shape[0]))
            raw=m.score_all(z,torch.as_tensor(users,device=device)).cpu().numpy()
            expert=bank.scores(users)
            parts={"neural":normalize(raw,users,d.train)[0],**{k:normalize(v,users,d.train)[0] for k,v in expert.items()}}
            offset=np.zeros_like(parts["neural"])
            for key,w in weights.items():
                if key!="neural" and w:offset+=float(w)*parts[key]
            base=float(weights.get("neural",1.))*parts["neural"]+offset
            spread=np.std(np.stack([parts[k] for k in ("neural","knn","ease") if k!="ease" or bank.ease is not None]),axis=0)
            for name,seen in views.items():
                score=base.copy();rr,cc=seen[users].nonzero();score[rr,cc]=-np.inf
                ix=np.argsort(-score,axis=1,kind="stable")[:,:width]
                v=np.take_along_axis(score,ix,axis=1)
                if not np.isfinite(v).all():raise ValueError("candidate width exceeds unseen items")
                cols=[np.take_along_axis(parts[k],ix,axis=1) for k in ("neural","knn","ease","genre","tail")]
                cols.extend([v,np.take_along_axis(spread,ix,axis=1),np.broadcast_to(np.log1p(np.arange(width)),v.shape)])
                result[name]["ids"].append(ix);result[name]["base"].append(v)
                result[name]["features"].append(np.stack(cols,axis=-1).astype(np.float32))
        for name in result:result[name]={k:np.concatenate(v) for k,v in result[name].items()}
    return result,items

def tune_metrics(top,target,meta):
    n,k=top.shape;users=np.flatnonzero(np.diff(target.indptr)>0)
    t=top[users];hits=np.asarray(target[np.repeat(users,k),t.ravel()]).reshape(t.shape)>0
    counts=np.diff(target.indptr)[users];discount=1/np.log2(np.arange(2,k+2))
    nd=(hits*discount).sum(1)/np.cumsum(discount)[np.minimum(k,counts)-1]
    rec=hits.sum(1)/counts
    ild=None
    if meta.shape[1]:
        feat=meta[t.ravel()].toarray().reshape(len(t),k,-1).astype(np.float32)
        feat/=np.maximum(np.linalg.norm(feat,axis=-1,keepdims=True),1e-8)
        sim=feat@feat.transpose(0,2,1);tr=np.triu_indices(k,1)
        ild=float(np.mean(1-sim[:,tr[0],tr[1]]))
    return dict(ndcg=float(nd.mean()),recall=float(rec.mean()),coverage=float(len(np.unique(t))/target.shape[1]),ild=ild)

def feasible(m,b):
    return m["recall"]>=b["recall"]-.002 and m["coverage"]>=b["coverage"]-.002 and (b["ild"] is None or m["ild"] is not None and m["ild"]>=b["ild"]-.005)
def objective(m):return m["ndcg"]+.025*m["coverage"]+.01*(m["ild"] or 0.)
def take(ids,ix):return np.take_along_axis(ids,ix,axis=1)

class LockedRanker:
    def __init__(self,model,top):self.model=model;self.top=top;self.nu=model.nu;self.ni=model.ni
    def eval(self):self.model.eval();return self
    def __call__(self,train_views=False):return self.model(train_views)
    def score_all(self,z,users):
        ix=torch.as_tensor(self.top[users.cpu().numpy()],device=z.device)
        scores=torch.full((len(users),self.ni),-torch.inf,device=z.device,dtype=z.dtype)
        scores.scatter_(1,ix,torch.arange(ix.shape[1],0,-1,device=z.device,dtype=z.dtype).expand_as(ix))
        return scores

def audit_explanations(ids,rel,facets,pref,rank,lam,target,seed):
    # Evaluate the fixed selected slate, not an input-graph intervention.
    # All credit types see the same slate and actual set utility.
    rng=np.random.default_rng(seed);n,k=rank.shape;rr=np.arange(n)[:,None]
    sel=take(ids,rank);r=take(rel,rank)
    a,w=game_inputs(sel,r,facets,pref)
    c,err=credit(a,w)
    users=np.flatnonzero(np.diff(target.indptr)>0)
    hits=np.asarray(target[np.repeat(np.arange(n),k),sel.ravel()]).reshape(sel.shape)>0
    disc=1/np.log2(np.arange(2,k+2))
    scores={key:r+lam*k*x for key,x in c.items()}
    scores["relevance"]=r;scores["random"]=rng.random(r.shape)
    scores["low_shapley"]=-scores["shapley"]
    q=max(1,k//4)
    def v(mask):
        return (r*mask).sum(1)+lam*k*np.einsum("bf,bf->b",1-np.prod(1-a*mask[:,:,None],axis=1),w)
    full=v(np.ones(r.shape));rows={}
    for key,s in scores.items():
        ix=np.argsort(-s,axis=1,kind="stable")
        keep=np.ones(r.shape);keep[rr,ix[:,:q]]=0
        # Fixed-budget deletion and insertion over original selected slate; insertion
        # evaluates selected subsets, not retraining or causal user behavior.
        drop=full-v(keep);ins=np.zeros(r.shape);ins[rr,ix[:,:q]]=1
        gain=v(ins);hitdrop=(hits*disc*(1-keep)).sum(1)
        rows[key]=dict(deletion=float(drop[users].mean()),insertion=float(gain[users].mean()),
            observed_discounted_hit_loss=float(hitdrop[users].mean()))
    return dict(scope="fixed-slate surrogate deletion/insertion at 25%; held-out hit loss is descriptive, not neural input faithfulness",
        efficiency_max=float(err.max()),lambda_=lam,removed=q,metrics=rows,
        high_vs_random=rows["shapley"]["deletion"]>rows["random"]["deletion"],
        high_vs_low=rows["shapley"]["deletion"]>rows["low_shapley"]["deletion"])

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--v9",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=4);p.add_argument("--pool",type=int,default=60)
    p.add_argument("--clusters",type=int,default=8)
    p.add_argument("--lambdas",type=float,nargs="+",default=[0.,.125,.25,.5,1.,2.,4.])
    args=p.parse_args()
    if args.self_test:self_test();return
    if args.run is None or args.out is None:p.error("run and out required")
    if args.pool<20 or args.clusters<1 or args.threads<1 or any(x<0 for x in args.lambdas) or 0. not in args.lambdas:p.error("invalid settings; lambda zero must be included")
    start=time.perf_counter();torch.set_num_threads(args.threads)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.threads):run(args,start)

def run(args,start):
    decl=json.loads((args.run/"declaration.json").read_text());a=SimpleNamespace(**decl["config"])
    d,outer=data_for(a);device=torch.device(args.device)
    if d.fingerprint!=decl["split"] or outer.fingerprint!=decl["outer_split"]:raise ValueError("split mismatch")
    e=json.loads((args.run/"locked_candidates.json").read_text())["entries"]["graph_uniform"]
    m=model_from(a,d,device,e);bank=Bank(d)
    source="inner_tune";v9_hash=None
    if args.v9 is not None:
        lockpath=args.v9/"lock.json";lock=json.loads(lockpath.read_text())
        if lock["manifest"]["checkpoint"]!=e["sha256"] or lock["manifest"]["split"]!=d.fingerprint or lock["manifest"]["outer"]!=outer.fingerprint:raise ValueError("V9 fusion checkpoint/split mismatch")
        weights=lock["fusion"]["accuracy"]["weights"];v9_hash=sha(lockpath);source="V9 locked shared accuracy fusion"
    else:weights=fusion_select(m,d,bank)["accuracy"]["weights"]
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    sources={str(q.relative_to(root)):sha(q) for q in [*root.joinpath("dyhucog").glob("*.py"),*root.joinpath("tools").glob("reproduction_*v4.py"),root/"tools/slate_game_v10.py",Path(__file__).resolve(),root/"tools/fusion_v4.py",root/"tools/shapley_retrain_v6.py"]}
    manifest=dict(checkpoint=e["sha256"],split=d.fingerprint,outer=outer.fingerprint,
        source=source,v9_lock=v9_hash,weights=weights,sources=sources,
        settings={k:v for k,v in vars(args).items() if k not in ("run","out","self_test","v9")},seed=a.seed,torch=str(torch.__version__))
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("manifest mismatch")
    if not mp.exists():write(mp,manifest)
    result=out/"result.json"
    if result.exists():
        lock=json.loads((out/"lock.json").read_text())
        if lock["manifest"]!=manifest or sha(out/"locked_slates.npz")!=lock["sha256"]:raise ValueError("locked slate digest")
        print("Completed V10 assessment exists",flush=True);return
    width=min(args.pool,int((d.shape[1]-np.diff((d.core+d.probe+d.val).tocsr().indptr)).min()))
    if width<20:raise ValueError("fewer than 20 unseen candidates for some users")
    cand,items=build_candidates(m,d,bank,weights,device,width)
    facets,pref,unititems=make_facets(items,d.item_meta,d.core,a.seed+1001,args.clusters)
    n=d.shape[0];rng=np.random.default_rng(a.seed+1002);fold=np.zeros(n,int);fold[rng.permutation(n)[n//2:]]=1
    probe=cand["probe"];labels=np.asarray(d.probe[np.repeat(np.arange(n),width),probe["ids"].ravel()]).reshape(n,width)>0
    diagnostics=[]
    for v in cand.values():v["logit"]=np.zeros((n,width))
    for f in (0,1):
        train=fold!=f;hold=fold==f;valid=train&(np.diff(d.probe.indptr)>0)
        fit=fit_logistic(probe["features"][valid].reshape(-1,probe["features"].shape[-1]),labels[valid].ravel())
        for v in cand.values():v["logit"][hold]=logits(fit,v["features"][hold])
        y=labels[hold].ravel();pr=expit(probe["logit"][hold].ravel());prior=float(labels[valid].mean())
        diagnostics.append(dict(fold=f,positives=int(y.sum()),brier=float(np.mean((pr-y)**2)),constant_brier=float(np.mean((prior-y)**2))))
    print(json.dumps(dict(stage="relevance_fit",folds=diagnostics,pool=width,source=source)),flush=True)
    tune=cand["tune"];outerc=cand["outer"];k=20
    base=tune_metrics(tune["ids"][:,:k],d.val,d.item_meta)
    fits=[]
    for mix in (0.,.25,.5,.75,1.):
        r=(1-mix)*relevance(tune["base"])+mix*relevance(tune["logit"])
        met=tune_metrics(take(tune["ids"],np.argsort(-r,axis=1,kind="stable")[:,:k]),d.val,d.item_meta)
        fits.append(dict(mix=mix,metrics=met,feasible=feasible(met,base)))
    chosen=max([x for x in fits if x["feasible"]],key=lambda x:(x["metrics"]["ndcg"],-x["mix"]))
    mix=chosen["mix"]
    tr=(1-mix)*relevance(tune["base"])+mix*relevance(tune["logit"])
    ore=(1-mix)*relevance(outerc["base"])+mix*relevance(outerc["logit"])
    tc,terr=static_credits(tune["ids"],tr,facets,pref,a.seed+1003)
    oc,oerr=static_credits(outerc["ids"],ore,facets,pref,a.seed+1004)
    # Separate confidence ablation: use expert disagreement only as a
    # heuristic reliability proxy, not a calibrated epistemic uncertainty.
    def confidence(v,r):
        spread=v["features"][:,:,6].astype(float)
        return r/(1+spread)
    for v,r,c in ((tune,tr,tc),(outerc,ore,oc)):
        # Same exact coverage formula with attenuated facet activation;
        # do not attenuate the base relevance term.
        q=[];rel_conf=confidence(v,r)
        for i in range(0,n,128):
            sl=slice(i,i+128);aa,ww=game_inputs(v["ids"][sl],rel_conf[sl],facets,pref[sl])
            q.append(credit(aa,ww)[0]["shapley"])
        c["shapley_confidence"]=np.concatenate(q)
    rules=(*RULES,"shapley_confidence")
    def ordering(v,r,c,rule,lam):
        if rule in c:return rank_static(r,c[rule],lam,k)
        return rank_dynamic(v["ids"],r,facets,pref,unititems,lam,k,rule)
    grid={}
    common=chosen["metrics"]
    for rule in rules:
        grid[rule]=[]
        for lam in args.lambdas:
            ix=ordering(tune,tr,tc,rule,lam)
            met=tune_metrics(take(tune["ids"],ix),d.val,d.item_meta)
            grid[rule].append(dict(lam=lam,metrics=met,feasible=feasible(met,common),objective=objective(met)))
        print(json.dumps(dict(stage="calibration",rule=rule,choices=len(grid[rule]))),flush=True)
    best={rule:max([r for r in rs if r["feasible"]],key=lambda x:(x["objective"],-x["lam"])) for rule,rs in grid.items()}
    lam=best["shapley"]["lam"]
    # Keep zero-dose fallback scientifically honest; no forced credit.
    alt=[r for r in grid["shapley"] if r["feasible"] and r["metrics"]["coverage"]>=.397 and r["metrics"]["ndcg"]>=common["ndcg"]-.004]
    cover=max(alt,key=lambda x:x["metrics"]["ndcg"]) if alt else None
    orders={"protected":np.broadcast_to(np.arange(k),(n,k)).copy(),
            "uniform":np.argsort(-ore,axis=1,kind="stable")[:,:k]}
    for rule in rules:
        orders[rule]=ordering(outerc,ore,oc,rule,lam)
        orders["tuned_"+rule]=ordering(outerc,ore,oc,rule,best[rule]["lam"])
    if cover is not None:orders["coverage_target"]=ordering(outerc,ore,oc,"shapley",cover["lam"])
    top={name:take(outerc["ids"],ix) for name,ix in orders.items()}
    if any(np.asarray(outer.train[np.repeat(np.arange(n),k),v.ravel()]).ravel().any() for v in top.values()):raise ValueError("seen item in locked slate")
    for v in top.values():
        if np.any(np.diff(np.sort(v,axis=1),axis=1)==0):raise ValueError("duplicate item")
    changed=float(np.mean(np.any(top["shapley"]!=top["uniform"],axis=1)))
    write(out/"calibration.json",dict(probe_fit=diagnostics,relevance=fits,chosen=chosen,grid=grid,best=best,coverage_target=cover))
    np.savez_compressed(out/"locked_slates.npz",**top)
    write(out/"lock.json",dict(manifest=manifest,sha256=sha(out/"locked_slates.npz"),lambda_=lam,mix=mix,chosen=best,changed=changed))
    # No outer labels read above. Verify exact V9 backbone reproduction on
    # the reused split separately, before interpreting the slate results.
    metrics={};pred={};users=None;od=out/"predictions";od.mkdir(exist_ok=True)
    for name,v in top.items():
        met,pr=evaluate(LockedRanker(m,v),outer,"val",20,cutoffs=(5,10,20))
        if users is None:users=pr["users"]
        if not np.array_equal(users,pr["users"]):raise ValueError("unmatched users")
        if not np.array_equal(pr["top"],v[users]):raise ValueError("locked ranking changed in evaluator")
        metrics[name]=met;pred[name]=pr["ndcg"]
        np.savez_compressed(od/(name+".npz"),**pr)
        print(json.dumps(dict(stage="outer",arm=name,ndcg=met["ndcg"],recall=met["recall"],coverage=met["coverage"],ild=met["ild"])),flush=True)
    exact,_=evaluate(FusionScorer(m,bank,weights,d.train),outer,"val",20)
    if abs(exact["ndcg"]-metrics["protected"]["ndcg"])>1e-10:raise ValueError("protected candidate ranking mismatch")
    names=[x for x in metrics if x not in ("shapley","tuned_shapley")]
    raw=[paired(pred["shapley"]-pred[x]) for x in names]
    comparisons={key:dict(**v,t_p_holm=float(h)) for key,v,h in zip(names,raw,holm([v["t_p"] for v in raw]))}
    interactions=interaction_audit(outerc["ids"],ore,facets,pref,a.seed+1006)
    explanation=audit_explanations(outerc["ids"],ore,facets,pref,orders["shapley"],lam,outer.val,a.seed+1005)
    s=metrics["shapley"];u=metrics["uniform"];b=metrics["protected"]
    controls=("uniform","singleton","loo","banzhaf","shuffle","random","inverse","order2","greedy","mmr",
              "tuned_singleton","tuned_loo","tuned_banzhaf","tuned_greedy","tuned_mmr")
    checks=dict(active=lam>0 and changed>0,efficiency=max(terr,oerr,explanation["efficiency_max"])<1e-8,
        margin=s["ndcg"]-u["ndcg"]>=.002,beats_protected=s["ndcg"]>b["ndcg"],
        specificity=all(s["ndcg"]>metrics[x]["ndcg"] for x in controls),
        corrected_significance=all(comparisons[x]["t_p_holm"]<.05 and comparisons[x]["mean"]>0 for x in controls),
        coverage=s["coverage"]>=max(u["coverage"],b["coverage"])-.002,
        recall=s["recall"]>=max(u["recall"],b["recall"])-.002,
        diversity=s["ild"] is not None and u["ild"] is not None and s["ild"]>=u["ild"]-.005,
        slate_deletion=explanation["high_vs_random"] and explanation["high_vs_low"])
    agreement={}
    for key,x in oc.items():
        p0=oc["shapley"]-oc["shapley"].mean(1,keepdims=True);q=x-x.mean(1,keepdims=True)
        agreement[key]=float(np.mean(np.sum(p0*q,1)/np.maximum(np.linalg.norm(p0,axis=1)*np.linalg.norm(q,axis=1),1e-12)))
    write(result,dict(scope="V10 fixed-backbone cooperative slate reranking; reused split exploratory; no original graph-credit or paper-parity proof",
        manifest=manifest,pool=width,changed=changed,lambda_=lam,mix=mix,agreement=agreement,
        efficiency=max(terr,oerr),interactions=interactions,probe_fit=diagnostics,metrics=metrics,comparisons=comparisons,
        explanation=explanation,confidence_scope="heuristic expert disagreement ablation, not calibrated predictive uncertainty",checks=checks,pass_gate=all(checks.values()),seconds=time.perf_counter()-start))
    import pandas as pd
    pd.DataFrame(metrics).T.to_csv(out/"summary.csv")
    print(json.dumps(dict(checks=checks,pass_gate=all(checks.values()),lambda_=lam,mix=mix,seconds=time.perf_counter()-start),indent=2),flush=True)
if __name__=="__main__":main()
