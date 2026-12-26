"""V14 cross-fitted Shapley-specific residual intervention with preserved pure V13 audit.
No outer relevance in policy construction. Reused split remains exploratory.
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
from tools.slate_game_v10 import (credit,make_facets,relevance,game_inputs,static_credits,rank_static,rank_dynamic,interaction_audit)
from tools.slate_game_v11 import group_ids,slate_ild,guard
from tools.slate_game_v12 import repair
from tools.slate_game_v13 import RULES,GAMES,STATIC,games,pair_preferences,terms,signed_credit,dynamic
from tools.slate_residual_v14 import calibrate,self_test,RULES as RESIDUAL_RULES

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
    p.add_argument("--lambdas",type=float,nargs="+",default=[0.,.25,.5,1.,1.5,2.,2.5,3.,4.])
    p.add_argument("--ild-budget",type=float,default=.004)
    args=p.parse_args()
    if args.self_test:self_test();return
    if args.run is None or args.out is None:p.error("run and out required")
    if not 0<=args.ild_budget<=.005 or args.pool<20 or args.clusters<1 or args.threads<1 or any(x<0 for x in args.lambdas) or 0. not in args.lambdas:p.error("invalid settings; lambda zero must be included")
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
    sources={str(q.relative_to(root)):sha(q) for q in [*root.joinpath("dyhucog").glob("*.py"),*root.joinpath("tools").glob("reproduction_*v4.py"),root/"tools/slate_game_v10.py",root/"tools/slate_game_v11.py",root/"tools/slate_game_v12.py",root/"tools/slate_game_v13.py",root/"tools/slate_residual_v14.py",Path(__file__).resolve(),root/"tools/fusion_v4.py",root/"tools/shapley_retrain_v6.py"]}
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
        print("Completed V14 assessment exists",flush=True);return
    width=min(args.pool,int((d.shape[1]-np.diff((d.core+d.probe+d.val).tocsr().indptr)).min()))
    if width<20:raise ValueError("fewer than 20 unseen candidates")
    cand,items=build_candidates(m,d,bank,weights,device,width)
    facets,pref,unititems=make_facets(items,d.item_meta,d.core,a.seed+1001,args.clusters)
    n=d.shape[0];k=20;groups=group_ids(d,pref)
    pairs=pair_preferences(facets,pref,d.item_meta.shape[1])
    # Cross-fit relevance on disjoint users' inner probe labels.
    # Choose a small blend on tune only; raw historical controls retain
    # the original base fusion relevance regardless of this choice.
    target={"probe":d.probe,"tune":d.val}
    rng=np.random.default_rng(a.seed+1002);fold=np.zeros(n,int);fold[rng.permutation(n)[n//2:]]=1
    probe=cand["probe"];labels=np.asarray(d.probe[np.repeat(np.arange(n),width),probe["ids"].ravel()]).reshape(n,width)>0
    for v in cand.values():v["logit"]=np.zeros((n,width))
    diagnostics=[]
    for f in (0,1):
        valid=(fold!=f)&(np.diff(d.probe.indptr)>0);hold=fold==f
        fit=fit_logistic(probe["features"][valid].reshape(-1,probe["features"].shape[-1]),labels[valid].ravel())
        for v in cand.values():v["logit"][hold]=logits(fit,v["features"][hold])
        y=labels[hold].ravel();p=expit(probe["logit"][hold].ravel());prior=float(labels[valid].mean())
        diagnostics.append(dict(fold=f,brier=float(np.mean((p-y)**2)),constant_brier=float(np.mean((prior-y)**2))))
    tv=cand["tune"];base_t=tune_metrics(tv["ids"][:,:k],d.val,d.item_meta)
    mixes=[]
    for mix in (0.,.15,.3,.5):
        rr=(1-mix)*relevance(tv["base"])+mix*relevance(tv["logit"])
        met=tune_metrics(take(tv["ids"],np.argsort(-rr,axis=1,kind="stable")[:,:k]),d.val,d.item_meta)
        mixes.append(dict(mix=mix,metrics=met,feasible=feasible(met,base_t)))
    # Freeze relevance at the validated historical fusion. Learned
    # relevance remains a diagnostic, not a hidden second intervention.
    mix=0.
    print(json.dumps(dict(stage="relevance",mix=mix,diagnostics=diagnostics)),flush=True)
    cached={}
    for i,name in enumerate(("probe","tune","outer")):
        v=cand[name];original=relevance(v["base"]);rel=(1-mix)*original+mix*relevance(v["logit"])
        matched,raw,dose,e,me=games(v["ids"],rel,facets,pref,a.seed+1101+i,pairs)
        historical=raw["full"]
        base=np.argsort(-rel,axis=1,kind="stable")[:,:k]
        bi=slate_ild(take(v["ids"],base),d.item_meta)
        cached[name]=dict(ids=v["ids"],rel=rel,original=original,historical=historical,matched=matched,raw=raw,dose=dose,
            base=base,base_ild=bi,efficiency=e,match_error=me)
    def make(name,rule,game,lam,do_repair=True,raw=False):
        q=cached[name]
        if rule in STATIC:
            c=q["raw"][game][rule] if raw else q["matched"][game][rule]
            ix=np.argsort(-(q["rel"]+k*np.broadcast_to(lam,(n,))[:,None]*c),axis=1,kind="stable")[:,:k]
        else:ix=dynamic(q["ids"],q["rel"],facets,pref,unititems,pairs,q["dose"][game],lam,k,rule,game,matched=not raw)
        if do_repair:return repair(q["ids"],ix,q["base"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)
        return ix,dict(swaps=0,reverted=0)
    def measure(name,ix,subset=None):
        q=cached[name];t=take(q["ids"],ix)
        y=target[name]
        if subset is not None:t=t[subset];y=y[subset]
        return tune_metrics(t,y,d.item_meta)
    baseline={name:measure(name,cached[name]["base"]) for name in target}
    # Two deterministic disjoint user folds of inner tune only. Penalize
    # unstable gain between folds, rather than selecting a lucky mean.
    tune_users=np.flatnonzero(np.diff(d.val.indptr)>0)
    tune_folds=np.array_split(np.random.default_rng(a.seed+1317).permutation(tune_users),2)
    def ndcg_rows(ix):
        top=take(cached["tune"]["ids"],ix)
        hits=np.asarray(d.val[np.repeat(np.arange(n),k),top.ravel()]).reshape(n,k)>0
        disc=1/np.log2(np.arange(2,k+2))
        count=np.diff(d.val.indptr)
        return (hits*disc).sum(1)/np.maximum(np.cumsum(disc)[np.maximum(np.minimum(k,count)-1,0)],1e-12)
    base_rows=ndcg_rows(cached["tune"]["base"])
    def robust(ix,met):
        delta=ndcg_rows(ix)-base_rows
        gains=[float(delta[u].mean()) for u in tune_folds if len(u)]
        return objective(met)-.25*(max(gains)-min(gains)),gains
    # Learn a single shared group schedule for each candidate game from
    # probe labels. No tuning or outer labels used in these schedules.
    # Independently learned control schedules receive the same grid.
    # For every rule the group policy is trained using its own probe
    # predictions, and the common schedule is the selected Shapley one.
    schedules={};rows={};chosen={}
    for rule in RULES:
        rows[rule]=[]
        for game in GAMES:
            group_grid={str(g):[] for g in range(4)}
            global_grid=[]
            for lam in args.lambdas:
                ix,_=make("probe",rule,game,lam,False)
                for g in range(4):
                    sub=np.flatnonzero(groups==g)
                    if not len(sub) or not target["probe"][sub].nnz:continue
                    met=measure("probe",ix,sub)
                    bm=measure("probe",cached["probe"]["base"],sub)
                    group_grid[str(g)].append(dict(lam=lam,metrics=met,feasible=feasible(met,bm)))
                # Tune global strengths under the same label-free guard.
                tix,nfix=make("tune",rule,game,lam,True)
                met=measure("tune",tix)
                score,gains=robust(tix,met)
                global_grid.append(dict(game=game,kind="global",dose=[float(lam)]*4,
                    metrics=met,feasible=feasible(met,baseline["tune"]),objective=score,fold_gains=gains,repair=nfix))
            doses=[]
            for g in range(4):
                viable=[v for v in group_grid[str(g)] if v["feasible"]]
                doses.append(float(max(viable,key=lambda v:(objective(v["metrics"]),-v["lam"]))["lam"]) if viable else 0.)
            schedules[rule+"_"+game]=dict(doses=doses,probe=group_grid)
            # A damped adaptive schedule protects against group overfitting;
            # the multiplier and game are selected on disjoint inner tune.
            for factor in (.5,.75,1.):
                dd=np.asarray(doses)*factor
                tix,nfix=make("tune",rule,game,dd[groups],True)
                met=measure("tune",tix)
                score,gains=robust(tix,met)
                global_grid.append(dict(game=game,kind="adaptive",dose=dd.tolist(),metrics=met,
                    feasible=feasible(met,baseline["tune"]),objective=score,fold_gains=gains,repair=nfix))
            rows[rule].extend(global_grid)
        chosen[rule]=max([v for v in rows[rule] if v["feasible"]],key=lambda v:(v["objective"],-sum(v["dose"])))
        print(json.dumps(dict(stage="calibration",rule=rule,chosen=chosen[rule])),flush=True)
    primary=chosen["shapley"];game=primary["game"];lam=np.asarray(primary["dose"])[groups]
    # Additional raw (unmatched magnitude) controls with equal opportunity
    # to select strength. Preserve original V10 exact comparator as fixed.
    raw_grid={};raw_best={}
    for rule in RULES:
        rr=[]
        for g in GAMES:
            for strength in args.lambdas:
                ix,_=make("tune",rule,g,strength,False,True)
                met=measure("tune",ix);score,gains=robust(ix,met)
                rr.append(dict(game=g,lam=strength,metrics=met,feasible=feasible(met,baseline["tune"]),objective=score,fold_gains=gains))
        raw_grid[rule]=rr
        raw_best[rule]=max([v for v in rr if v["feasible"]],key=lambda v:(v["objective"],-v["lam"]))
    q=cached["outer"];orders={"protected":np.broadcast_to(np.arange(k),(n,k)).copy(),"uniform":q["base"]}
    repairs={}
    for rule in RULES:
        orders[rule],repairs[rule]=make("outer",rule,game,lam,True)
        p=chosen[rule]
        orders["tuned_"+rule],repairs["tuned_"+rule]=make("outer",rule,p["game"],np.asarray(p["dose"])[groups],True)
        orders["raw_tuned_"+rule],_=make("outer",rule,raw_best[rule]["game"],raw_best[rule]["lam"],False,True)
    orders["v10_shapley"]=rank_static(q["original"],q["historical"]["shapley"],2.,k)
    orders["v10_banzhaf"]=rank_static(q["original"],q["historical"]["banzhaf"],2.,k)
    # Direct factorial consolidation: preserve V10's exact raw policy and
    # apply the identical V12 item repair to both Shapley and Banzhaf.
    orders["v10_shapley_item_repair"],repairs["v10_shapley_item_repair"]=repair(q["ids"],orders["v10_shapley"],q["base"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)
    orders["v10_banzhaf_item_repair"],repairs["v10_banzhaf_item_repair"]=repair(q["ids"],orders["v10_banzhaf"],q["base"],q["base_ild"],d.item_meta,q["rel"],args.ild_budget)
    # Full-game independently tuned Shapley is descriptive if another
    # game wins the predeclared robust primary selection.
    pfull=max([v for v in rows["shapley"] if v["game"]=="full" and v["feasible"]],key=lambda v:(v["objective"],-sum(v["dose"])))
    orders["full_tuned_shapley"],repairs["full_tuned_shapley"]=make("outer","shapley","full",np.asarray(pfull["dose"])[groups],True)

    # Recompute V11 historical full-game Shapley with its original
    # common normalization and whole-user guard, independent of new mix.
    from tools.slate_game_v11 import games as games11
    old,_,_,_,_=games11(q["ids"],q["original"],facets,pref,a.seed+1103)
    oldbase=orders["protected"]
    oldild=slate_ild(take(q["ids"],oldbase),d.item_meta)
    oldix=np.argsort(-(q["original"]+k*3.*old["full"]["shapley"]),axis=1,kind="stable")[:,:k]
    orders["v11_shapley"],_=guard(q["ids"],oldix,oldbase,oldild,d.item_meta,.004)
    # Preserve the capacity-aware V12 comparisons at their declared doses.
    from tools.slate_game_v12 import games as games12
    cap,_,_,_,_=games12(q["ids"],q["original"],facets,pref,a.seed+1103)
    for rule in ("shapley","banzhaf","loo","fixed_size"):
        ix=np.argsort(-(q["original"]+k*1.5*cap["capped"][rule]),axis=1,kind="stable")[:,:k]
        orders["v12_"+rule],_=repair(q["ids"],ix,oldbase,oldild,d.item_meta,q["original"],.004)
    orders["shapley_no_guard"],_=make("outer","shapley",game,lam,False)
    orders["shapley_whole_user_guard"],_=guard(q["ids"],orders["shapley_no_guard"],q["base"],q["base_ild"],d.item_meta,args.ild_budget)
    # Keep every V13 pure policy and its original gate unchanged. The
    # enhanced residual has a separate family of comparisons and gates.
    residual_game="complement25";residual_lam=np.full(n,1.5)
    orders["v13_fixed_anchor"],repairs["v13_fixed_anchor"]=make("outer","shapley",residual_game,residual_lam,True)
    residual_orders,residual_repairs,residual_info=calibrate(cached,residual_game,residual_lam,groups,d,a.seed+1417,k,args.ild_budget,measure,feasible,objective)
    residual_info["anchor"]=dict(game=residual_game,dose=1.5,arm="v13_fixed_anchor")
    if residual_info["fallback"] and not np.array_equal(residual_orders["residual_shapley"],orders["v13_fixed_anchor"]):
        raise ValueError("zero-dose residual does not replay fixed reference")
    orders.update(residual_orders);repairs.update(residual_repairs)
    print(json.dumps(dict(stage="residual_screen",active_users=residual_info["active_users"],fallback=residual_info["fallback"],
        probe_gains={key:v["probe_oof_gain"] for key,v in residual_info["calibration"].items()},
        diagnostics=residual_info["diagnostics"])),flush=True)
    top={name:take(q["ids"],ix) for name,ix in orders.items()}
    if any(np.asarray(outer.train[np.repeat(np.arange(n),k),v.ravel()]).ravel().any() for v in top.values()):raise ValueError("seen item in locked slate")
    for v in top.values():
        if np.any(np.diff(np.sort(v,axis=1),axis=1)==0):raise ValueError("duplicate item")
    changed=float(np.mean(np.any(top["shapley"]!=top["uniform"],axis=1)))
    write(out/"calibration.json",dict(full_shapley=pfull,relevance=mixes,relevance_mix=mix,probe_fit=diagnostics,baseline=baseline,group_counts=np.bincount(groups,minlength=4).tolist(),
        schedules=schedules,grid=rows,chosen=chosen,raw_grid=raw_grid,raw_best=raw_best,residual=residual_info))
    np.savez_compressed(out/"locked_slates.npz",**top)
    write(out/"lock.json",dict(manifest=manifest,sha256=sha(out/"locked_slates.npz"),primary=primary,full_shapley=pfull,relevance_mix=mix,
        chosen=chosen,raw_best=raw_best,changed=changed,repairs=repairs,residual=residual_info))
    metrics={};pred={};users=None;od=out/"predictions";od.mkdir(exist_ok=True)
    for name,v in top.items():
        met,pr=evaluate(LockedRanker(m,v),outer,"val",20,cutoffs=(5,10,20))
        if users is None:users=pr["users"]
        if not np.array_equal(users,pr["users"]) or not np.array_equal(pr["top"],v[users]):raise ValueError("locked ranking mismatch")
        metrics[name]=met;pred[name]=pr["ndcg"]
        np.savez_compressed(od/(name+".npz"),**pr)
        print(json.dumps(dict(stage="outer",arm=name,ndcg=met["ndcg"],recall=met["recall"],coverage=met["coverage"],ild=met["ild"])),flush=True)
    exact,_=evaluate(FusionScorer(m,bank,weights,d.train),outer,"val",20)
    if abs(exact["ndcg"]-metrics["protected"]["ndcg"])>1e-10:raise ValueError("protected fusion mismatch")
    names=[x for x in metrics if x not in ("shapley","tuned_shapley","v13_fixed_anchor") and not x.startswith("residual_")]
    pp=[paired(pred["shapley"]-pred[x]) for x in names]
    comparisons={key:dict(**v,t_p_holm=float(h)) for key,v,h in zip(names,pp,holm([v["t_p"] for v in pp]))}
    # Faithfulness to the exact declared coverage game, separate from the
    # centered/RMS-normalized policy score and metadata guard.
    explanation=explain_selected(q["ids"],q["rel"],facets,pref,orders["shapley"],lam,game,outer.val,a.seed+1109,pairs)
    s=metrics["shapley"];u=metrics["uniform"];b=metrics["protected"]
    controls=("uniform",*[x for x in RULES if x!="shapley"],
        *["tuned_"+x for x in RULES if x!="shapley"],
        *["raw_tuned_"+x for x in RULES if x!="shapley"],"v10_banzhaf","v10_banzhaf_item_repair","v12_banzhaf","v12_loo","v12_fixed_size")
    checks=dict(active=changed>0 and bool(np.any(lam>0)),efficiency=max(v["efficiency"] for v in cached.values())<1e-8 and explanation["efficiency_max"]<1e-8,
        matched_dose=max(v["match_error"] for v in cached.values())<1e-10,
        margin=s["ndcg"]-u["ndcg"]>=.002,beats_protected=s["ndcg"]>b["ndcg"],
        specificity=all(s["ndcg"]>metrics[x]["ndcg"] for x in controls),
        corrected_significance=all(comparisons[x]["t_p_holm"]<.05 and comparisons[x]["mean"]>0 for x in controls),
        coverage=s["coverage"]>=max(u["coverage"],b["coverage"])-.002,
        recall=s["recall"]>=max(u["recall"],b["recall"])-.002,
        diversity=s["ild"] is not None and u["ild"] is not None and b["ild"] is not None and s["ild"]>=max(u["ild"],b["ild"])-.005,
        slate_deletion=explanation["high_vs_random"] and explanation["high_vs_low"])
    # Separate primary residual comparison family, including all prior
    # principal controls, pure Shapley and matched/tuned residual controls.
    enhanced="residual_shapley"
    rcontrols=tuple(dict.fromkeys((*controls,"shapley","v13_fixed_anchor",*["residual_"+x for x in RESIDUAL_RULES if x!="shapley"],
        *["residual_tuned_"+x for x in RESIDUAL_RULES if x!="shapley"])))
    rnames=[x for x in metrics if x not in (enhanced,"residual_tuned_shapley")]
    rp=[paired(pred[enhanced]-pred[x]) for x in rnames]
    rcomp={key:dict(**v,t_p_holm=float(h)) for key,v,h in zip(rnames,rp,holm([v["t_p"] for v in rp]))}
    rs=metrics[enhanced]
    rchanged=float(np.mean(np.any(top[enhanced]!=top["v13_fixed_anchor"],axis=1)))
    rexplanation=explain_selected(q["ids"],q["rel"],facets,pref,orders[enhanced],residual_lam,residual_game,outer.val,a.seed+1109,pairs)
    rchecks=dict(active=float(np.mean(np.any(top[enhanced]!=top["uniform"],axis=1)))>0,
        efficiency=checks["efficiency"] and rexplanation["efficiency_max"]<1e-8,
        matched_dose=checks["matched_dose"] and max(v["rms_error"] for v in residual_info["diagnostics"].values())<1e-10,
        margin=rs["ndcg"]-u["ndcg"]>=.002,beats_protected=rs["ndcg"]>b["ndcg"],
        specificity=all(rs["ndcg"]>metrics[x]["ndcg"] for x in rcontrols),
        corrected_significance=all(rcomp[x]["t_p_holm"]<.05 and rcomp[x]["mean"]>0 for x in rcontrols),
        coverage=rs["coverage"]>=max(u["coverage"],b["coverage"])-.002,
        recall=rs["recall"]>=max(u["recall"],b["recall"])-.002,
        diversity=rs["ild"] is not None and u["ild"] is not None and b["ild"] is not None and rs["ild"]>=max(u["ild"],b["ild"])-.005,
        slate_deletion=rexplanation["high_vs_random"] and rexplanation["high_vs_low"],
        residual_active=residual_info["active_users"]>0 and rchanged>0,
        incremental_residual=rcomp["v13_fixed_anchor"]["mean"]>0 and rcomp["v13_fixed_anchor"]["t_p_holm"]<.05)
    residual_info.update(changed_vs_pure=rchanged,checks=rchecks,pass_gate=all(rchecks.values()),
        controls=list(rcontrols),comparisons=rcomp,explanation=rexplanation,
        explanation_scope="underlying exact selected-slate utility only; learned residual policy is not exact Shapley")
    interactions=interaction_audit(q["ids"],q["rel"],facets,pref,a.seed+1006)
    write(result,dict(scope="V14 pure V13 plus separate learned residual policy; reused split exploratory; no graph-credit or original-paper parity proof",
        manifest=manifest,pool=width,changed=changed,primary=primary,relevance_mix=mix,probe_fit=diagnostics,repairs=repairs,controls=list(controls),
        group_counts=np.bincount(groups,minlength=4).tolist(),efficiency=max(v["efficiency"] for v in cached.values()),
        match_error=max(v["match_error"] for v in cached.values()),interactions=interactions,
        interaction_scope="original full coverage game only; signed complementarity does not share same-sign order mass",
        metrics=metrics,comparisons=comparisons,explanation=explanation,checks=checks,residual=residual_info,
        pass_gate=all(checks.values()),seconds=time.perf_counter()-start))
    import pandas as pd
    pd.DataFrame(metrics).T.to_csv(out/"summary.csv")
    print(json.dumps(dict(checks=checks,pass_gate=all(checks.values()),primary=primary,residual_checks=rchecks,residual_pass_gate=all(rchecks.values()),residual_active_users=residual_info["active_users"],residual_changed=rchanged,seconds=time.perf_counter()-start),indent=2),flush=True)

def explain_selected(ids,rel,facets,pref,rank,lam,game,target,seed,pairs):
    n,k=rank.shape;m=ids.shape[1];r=take(rel,rank);sel=take(ids,rank)
    a,w=terms(sel,r,facets,pref,pairs,game)
    cs,e=signed_credit(a,w);err=float(e.max())
    L=k*lam[:,None]
    scores={key:r+L*v for key,v in cs.items()}
    scores["relevance"]=r;scores["random"]=np.random.default_rng(seed).random(r.shape);scores["low_shapley"]=-scores["shapley"]
    users=np.flatnonzero(np.diff(target.indptr)>0)
    hits=np.asarray(target[np.repeat(np.arange(n),k),sel.ravel()]).reshape(sel.shape)>0
    disc=1/np.log2(np.arange(2,k+2))
    def v(mask):
        cov=np.einsum("bf,bf->b",1-np.prod(1-a*mask[:,:,None],axis=1),w)
        return (r*mask).sum(1)+L[:,0]*cov
    full=v(np.ones_like(r));rows={};rr=np.arange(n)[:,None]
    for key,sc in scores.items():
        ix=np.argsort(-sc,axis=1,kind="stable")[:,:max(1,k//4)]
        keep=np.ones_like(r);keep[rr,ix]=0.
        rows[key]=dict(deletion=float((full-v(keep))[users].mean()),
            insertion=float(v(1-keep)[users].mean()),
            observed_discounted_hit_loss=float((hits*disc*(1-keep)).sum(1)[users].mean()))
    return dict(scope="fixed selected-slate attribution for the chosen signed coverage game; not full reranking-policy or neural graph faithfulness",
        efficiency_max=err,metrics=rows,high_vs_random=rows["shapley"]["deletion"]>rows["random"]["deletion"],
        high_vs_low=rows["shapley"]["deletion"]>rows["low_shapley"]["deletion"])

if __name__=="__main__":main()
