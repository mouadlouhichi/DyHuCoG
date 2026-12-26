"""Bounded two-family adaptive search, locked assessment, fresh confirmation.
All historical model modules and failed gates remain unchanged."""
import argparse, hashlib, json, math, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dyhucog.data import csr,synthetic
from dyhucog.released import ensure_released,load_released
from dyhucog.confidence import build,read_weights
from dyhucog.evaluate import evaluate
from dyhucog.explain_confidence import groups_for,coalition_game,audit_game
from dyhucog.report import paired,holm
from .adaptive_training import BASE,SPACE,AdaptiveModel,train_to,make_model,restore,write,clean,SessionBudgetReached

PRIMARY="adaptive_confidence"
MATCHED="adaptive_uniform"
SEED=7401
SPLIT=20261401
CONFIRM=(7402,7403,7404,7405,7406)
POLICIES={"confidence_uniform":"uniform","confidence_random":"random","confidence_singleton":"singleton",
          "confidence_loss":"loss","confidence_knn":"knn","confidence_ease":"ease","confidence_graph":"base","confidence_rank":"base"}
OLD=("reference","continuation","dyhucog_uniform","dyhucog_shapley",*POLICIES)
CREDIT_CONTROLS=("uniform","gradient","singleton","random","shuffle","inverse")
ABLATIONS=("no_hyper","no_dynamic","no_hierarchy","no_attention","no_context","no_preference","no_autoencoder","no_contrast","no_diversity","no_ib","uniform_transfer_gate","no_local_pool")
FINALIST_CONTROLS=("uniform","gradient","singleton")

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source():
    root=Path(__file__).resolve().parents[1]
    files=[Path(__file__).resolve(),root/"tools/adaptive_training.py",*sorted((root/"dyhucog").glob("*.py"))]
    return {str(p.relative_to(root)):sha(p) for p in files}

def split_tuning(d,seed):
    rng=np.random.default_rng(seed);parts=[([],[]),([],[])]
    for u in range(d.shape[0]):
        ids=rng.permutation(d.core[u].indices)
        n=min(max(1,int(.1*len(ids))),len(ids)-2) if len(ids)>=3 else 0
        for (r,c),v in zip(parts,(ids[n:],ids[:n])):
            r.extend([u]*len(v));c.extend(v)
    core,tune=[csr(r,c,d.shape) for r,c in parts]
    if not tune.nnz:raise ValueError("No tuning positives")
    training=replace(d,core=core,val=tune).validate()
    assessment=replace(d,core=core,probe=d.probe+tune).validate()
    assert not tune.multiply(assessment.val).nnz
    assert (training.core+tune!=d.core).nnz==0
    return training,assessment

def data_for(a):
    original=load_released(a.data,split_seed=a.split_seed,view_mode="topk") if a.dataset=="ihgcl" else synthetic(a.seed)
    return split_tuning(original,a.seed+31)

def initial_configs(seed,n):
    rng=np.random.default_rng(seed)
    first=[dict(BASE,mode="progressive",lr=.001,backbone_lr=.0007,distill=.01,residual_cap=.35,hard_negatives=4,diversity=.06,cold_prior=True),
           dict(BASE,mode="joint",lr=.001,backbone_lr=.0003,distill=.01,residual_cap=.35,hard_negatives=4,diversity=.03,cold_prior=True),
           dict(BASE,mode="embeddings",lr=.002,backbone_lr=.0015,distill=.0,residual_cap=.35,hard_negatives=4,diversity=.06),
           dict(BASE,mode="frozen",lr=.002,distill=.01,residual_cap=.50,hard_negatives=4,diversity=.03)]
    out=first[:n]
    while len(out)<n:
        cfg={k:clean(rng.choice(v)) for k,v in SPACE.items()}
        if cfg not in out:out.append(cfg)
    return out

def mutations(parents,existing,n,seed):
    rng=np.random.default_rng(seed);out=[]
    while len(out)<n:
        cfg=parents[len(out)%len(parents)].copy()
        for k in rng.choice(list(SPACE),size=int(rng.integers(2,6)),replace=False):cfg[k]=clean(rng.choice(SPACE[k]))
        if cfg not in existing and cfg not in out:out.append(cfg)
    return out

def entry(path,cfg,kind,policy,placement,best,credit="uniform",ablation="none",budget=None):
    return dict(path=str(path),cfg=cfg,kind=kind,policy=policy,placement=placement,best=best,credit=credit,ablation=ablation,budget=budget)

def search(a,d,device,root,policy,reference,teacher,anchor):
    root.mkdir(parents=True,exist_ok=True)
    first=initial_configs(a.seed+101,a.trials);trials={f"trial_{i:02d}":cfg for i,cfg in enumerate(first)};results={}
    def trial(name,budget):
        path=root/name
        failed=path/"failed.json"
        if failed.exists():return
        try:
            results[name]=train_to(a,d,device,path,trials[name],"adaptive",policy,"rank",reference,teacher,budget,a.rungs[-1],anchor,"shapley")
        except FloatingPointError as e:
            results.pop(name,None);write(failed,dict(reason=str(e),budget=budget))
    for name in trials:trial(name,a.rungs[0])
    def order(names):return sorted((k for k in names if k in results),key=lambda n:(tuple(results[n]["key"]),n),reverse=True)
    parents=[trials[k] for k in order(trials)[:3]]
    if not parents:raise RuntimeError("Every initial trial failed numerically")
    mp=root/"mutations.json"
    if mp.exists():extra=json.loads(mp.read_text())
    else:
        extra=mutations(parents,list(trials.values()),a.mutations,a.seed+102);write(mp,extra)
    for i,cfg in enumerate(extra,start=len(first)):
        name=f"trial_{i:02d}";trials[name]=cfg;trial(name,a.rungs[0])
    active=list(trials)
    for j,budget in enumerate(a.rungs[1:],1):
        plan=root/f"promotion_{j}.json"
        if plan.exists():active=json.loads(plan.read_text())
        else:
            active=order(active)[:max(1,math.ceil(len(active)/2))];write(plan,active)
        if not active:raise RuntimeError("No promotable trials")
        for name in active:trial(name,budget)
    ranked=order(active)
    if not ranked:raise RuntimeError("No completed candidate")
    # Additional equal-budget cooperative screening in BOTH search families.
    # Rank finalists on tuning only, with exact same hyperparameters and
    # checkpoint-selection rule for each credit control.
    finals=ranked[:min(a.finalists,len(ranked))];frows=[];fcontrols={}
    for name in finals:
        fcontrols[name]={}
        for credit in FINALIST_CONTROLS:
            path=root/name/("matched_"+credit)
            b=train_to(a,d,device,path,trials[name],"adaptive",policy,"rank",reference,teacher,a.rungs[-1],a.rungs[-1],anchor,credit)
            fcontrols[name][credit]=entry(path,trials[name],"adaptive",policy,"rank",b,credit,budget=a.rungs[-1])
        nd=results[name]["metrics"]["ndcg"]
        gaps={k:nd-v["best"]["metrics"]["ndcg"] for k,v in fcontrols[name].items()}
        violation=max(0.,.002-gaps["uniform"])+sum(max(0.,-gaps[k]) for k in ("gradient","singleton"))
        key=[int(results[name]["key"][0] and gaps["uniform"]>=.002 and gaps["gradient"]>0 and gaps["singleton"]>0),
             results[name]["key"][1]-violation,nd]
        frows.append(dict(name=name,gaps=gaps,key=key))
    win=max(frows,key=lambda r:(tuple(r["key"]),r["name"]))["name"]
    write(root/"search_result.json",dict(winner=win,config=trials[win],best=results[win],finalists=frows,
                                         candidates=[dict(name=k,config=v,best=results.get(k)) for k,v in trials.items()]))
    result=entry(root/win,trials[win],"adaptive",policy,"rank",results[win],"shapley",budget=a.rungs[-1])
    result["matched_controls"]=fcontrols[win]
    return result

def gates(s):
    p=s[PRIMARY];u=s["dyhucog_uniform"]
    out={f"beats_{k}":p["ndcg"]>s[k]["ndcg"] for k in OLD}
    out.update(margin_vs_uniform=p["ndcg"]-s["confidence_uniform"]["ndcg"]>=.002,
               recall_guard=p["recall"]>=u["recall"]-.002,coverage_guard=p["coverage"]>=u["coverage"],
               diversity_guard=p["ild"]>=u["ild"] if u["ild"] is not None else p["latent_ild"]>=u["latent_ild"],
               margin_vs_tuned_uniform=p["ndcg"]-s[MATCHED]["ndcg"]>=.002,
               beats_equal_budget_continuation=p["ndcg"]>s["equal_budget_continuation"]["ndcg"])
    return {k:bool(v) for k,v in out.items()}

@torch.no_grad()
def explain(m,d,seed,users,out):
    m.eval();z,aux=m(False);item=z[m.nu:].cpu().numpy().astype(np.float64)
    msg=m.messages(z[m.nu:]).cpu().numpy().astype(np.float64);bg=aux["background"].cpu().numpy().astype(np.float64)
    w=aux["effective_weight"].cpu().numpy().astype(np.float64);bias=m.tail_bias.cpu().numpy()
    eligible=np.flatnonzero((np.diff(d.core.indptr)>=2)&(np.diff(d.train.indptr)<=d.shape[1]-2))
    rng=np.random.default_rng(seed);sample=np.sort(rng.choice(eligible,min(users,len(eligible)),replace=False));rows=[];details=[]
    for u in sample:
        raw=m.score_all(z,torch.tensor([u],device=z.device))[0].cpu().numpy()
        raw[d.train[u].indices]=-np.inf;p,n=np.argsort(-raw,kind="stable")[:2]
        lo,hi=d.core.indptr[u:u+2];ids=d.core.indices[lo:hi];labels=groups_for(msg[ids],8)
        v,mass,numer=coalition_game(msg[ids],w[lo:hi],labels,bg[u],item[p]-item[n],m.local_scale)
        v=v-float(bias[p])+float(bias[n]);actual=float(raw[p]-raw[n])
        phi,est,dg=audit_game(v,mass,numer,m.local_scale,rng)
        rows.append(dict(user=int(u),item=int(p),alternative=int(n),actual=actual,score_error=abs(v[-1]-actual),
                         relative_error=abs(v[-1]-actual)/max(1.,abs(float(raw[p])),abs(float(raw[n]))),
                         history=len(ids),players=len(phi),background=float(v[0]),tail_margin=float(bias[n]-bias[p]),**dg))
        for j,x in enumerate(phi):
            r=dict(user=int(u),group=j,items=json.dumps(ids[labels==j].tolist()),shapley=float(x),mass=float(mass[j]))
            for k,(c,se) in est.items():r.update({f"mc_{k}":float(c[j]),f"se_{k}":float(se[j])})
            details.append(r)
    f=pd.DataFrame(rows)
    if not len(f):raise ValueError("No explanation users")
    f.to_csv(out/"explanation_users.csv",index=False);pd.DataFrame(details).to_csv(out/"explanation_groups.csv",index=False)
    checks=dict(score_fidelity=bool(f.relative_error.max()<1e-5),exact_efficiency=bool(f.efficiency.max()<1e-8),
                mc_efficiency=bool(f.mc_efficiency_128.max()<1e-8),finite_explanations=bool(np.isfinite(f[["score_error","efficiency","mae_64"]]).all().all()))
    stats={}
    for metric in ("deletion","insertion","comprehensiveness","sufficiency_gain"):
        names=("singleton","loo","gradient","random")
        raw=[paired(f[metric+"_mc64"]-f[metric+"_"+k]) for k in names]
        stats[metric]={k:dict(**r,t_p_holm=float(p)) for k,r,p in zip(names,raw,holm([r["t_p"] for r in raw]))}
    return dict(users=len(f),checks=checks,pass_fidelity=all(checks.values()),max_score_error=float(f.score_error.max()),
                means={k:float(f[k].mean()) for k in f.select_dtypes(include=np.number) if k not in ("user","item","alternative")},
                paired_explanation=stats,scope="Conditional grouped local margin; global features and tail offset fixed; MC approximation uncertainty only")

def prepare(a,d,device,root,locked_cfg=None):
    teacher_file=root/"teacher.npz";build(d,teacher_file,a.seed+21,a.threads,str(device),a.teacher_epochs,200,.5,.2)
    teacher={k:read_weights(d,teacher_file,k)[0] for k in ("base","uniform","random","singleton","loss","knn","ease")}
    entries={};reference=None;anchor=None
    def fixed(name,kind,policy=None,placement="both",credit="uniform",budget=None,cfg=None,ablation="none"):
        c=cfg if cfg is not None else BASE.copy();path=root/"controls"/name;b=budget or a.control_epochs
        best=train_to(a,d,device,path,c,kind,policy,placement,None if kind=="reference" else reference,teacher,b,b,anchor,credit,ablation)
        entries[name]=entry(path,c,kind,policy,placement,best,credit,ablation,b)
    fixed("reference","reference",budget=a.reference_epochs,cfg=dict(BASE,lr=.005))
    reference=torch.load(Path(entries["reference"]["path"])/"selected.pt",map_location="cpu",weights_only=False)["parameters"]
    fixed("continuation","continuation")
    fixed("equal_budget_continuation","continuation",budget=a.rungs[-1])
    fixed("dyhucog_uniform","legacy")
    fixed("dyhucog_shapley","legacy",credit="shapley")
    for name,policy in POLICIES.items():
        fixed(name,"legacy",policy,"graph" if name=="confidence_graph" else "rank" if name=="confidence_rank" else "both")
    anchor=entries["dyhucog_uniform"]["best"]["metrics"]
    if locked_cfg is None:
        entries[PRIMARY]=search(a,d,device,root/PRIMARY,"base",reference,teacher,anchor)
        entries[MATCHED]=search(a,d,device,root/MATCHED,"uniform",reference,teacher,anchor)
    else:
        fixed(PRIMARY,"adaptive","base","rank","shapley",a.rungs[-1],locked_cfg[PRIMARY])
        fixed(MATCHED,"adaptive","uniform","rank","shapley",a.rungs[-1],locked_cfg[MATCHED])
    cfg=entries[PRIMARY]["cfg"]
    for credit in CREDIT_CONTROLS:
        cached=entries[PRIMARY].get("matched_controls",{}).get(credit)
        if cached:entries["credit_"+credit]=cached
        else:fixed("credit_"+credit,"adaptive","base","rank",credit,a.rungs[-1],cfg)
    # Same selected hyperparameters, same max epochs, no per-ablation search.
    if not a.skip_ablations:
        for abl in ABLATIONS:fixed(abl,"adaptive","base","rank","shapley",a.rungs[-1],cfg,abl)
    for e in entries.values():e["sha256"]=sha(Path(e["path"])/"selected.pt")
    return entries

def evaluate_locked(a,d,assessment,device,root,entries):
    for e in entries.values():
        if sha(Path(e["path"])/"selected.pt")!=e["sha256"]:raise RuntimeError("Selected checkpoint digest mismatch")
    ref=torch.load(Path(entries["reference"]["path"])/"selected.pt",map_location="cpu",weights_only=False)["parameters"]
    summary={};rows={};ex=None
    start=time.perf_counter()
    for name,e in entries.items():
        m=make_model(d,device,a.dim,e["cfg"],a.seed,e["kind"],ref if e["kind"]!="reference" else None,e["ablation"])
        ck=torch.load(Path(e["path"])/"selected.pt",map_location="cpu",weights_only=False)
        restore(m,ck["parameters"],ck["weights"])
        if isinstance(m,AdaptiveModel):m.phase(ck["best"]["epoch"])
        summary[name],rows[name]=evaluate(m,assessment,"val",20,cutoffs=(5,10,20))
        if not np.array_equal(rows[name]["users"],rows["reference"]["users"]):raise RuntimeError("Unmatched assessment users")
        np.savez_compressed(root/(name+"_assessment_users.npz"),**rows[name])
        if name==PRIMARY:ex=explain(m,assessment,a.seed+81,a.audit_users,root)
        del m
    checks=gates(summary);names=[k for k in summary if k!=PRIMARY]
    stats={}
    for metric in ("ndcg","recall","ild","cold_item_recall"):
        raw=[paired(rows[PRIMARY][metric]-rows[k][metric]) for k in names]
        stats[metric]={k:dict(**v,t_p_holm=float(q)) for k,v,q in zip(names,raw,holm([v.get("t_p",np.nan) for v in raw]))}
    # Shapley optimization is a separate scientific gate; do not assert
    # that faithful explanations alone establish a prediction advantage.
    cooperative={k:bool(summary[PRIMARY]["ndcg"]>summary["credit_"+k]["ndcg"]) for k in CREDIT_CONTROLS}
    cooperative["margin_vs_uniform"]=bool(summary[PRIMARY]["ndcg"]-summary["credit_uniform"]["ndcg"]>=.002)
    result=dict(summary=summary,accuracy_checks=checks,accuracy_pass=all(checks.values()),explanation=ex,
                cooperative_checks=cooperative,cooperative_pass=all(cooperative.values()),
                pass_gate=all(checks.values()) and ex["pass_fidelity"] and all(cooperative.values()),paired_user=stats,
                seconds=time.perf_counter()-start,scope="Locked development assessment, never released test; no post-assessment tuning")
    write(root/"assessment.json",result);pd.DataFrame(summary).T.to_csv(root/"assessment_metrics.csv")
    print(json.dumps(clean(result),indent=2),flush=True);return clean(result)

def run(a):
    root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    a.data=str(Path(ensure_released(a.data)).resolve()) if a.dataset=="ihgcl" else None
    d,assessment=data_for(a)
    lock=dict(config={k:v for k,v in vars(a).items() if k not in ("stage","out","deadline","session_hours")},source=source(),
              tuning_split=d.fingerprint,assessment_split=assessment.fingerprint,device=str(device),torch=str(torch.__version__),numpy=np.__version__)
    lp=root/"declaration.json"
    if lp.exists() and json.loads(lp.read_text())!=lock:raise RuntimeError("Declaration mismatch: retain original config/source or choose new root")
    if not lp.exists():write(lp,lock)
    locked=root/"locked_candidates.json"
    if a.stage=="search":
        if locked.exists():
            print((root/"tuning_result.json").read_text());return
        entries=prepare(a,d,device,root)
        summary={k:v["best"]["metrics"] for k,v in entries.items()};checks=gates(summary)
        result=dict(summary=summary,checks=checks,tuning_pass=all(checks.values()),winner=entries[PRIMARY],matched_winner=entries[MATCHED],
                    scope="Tuning only; no assessment or released test ranking")
        write(root/"tuning_result.json",result);write(locked,dict(entries=entries,tuning_pass=all(checks.values())))
        print(json.dumps(clean(result),indent=2));return
    if not locked.exists():raise RuntimeError("Finish search first")
    entries=json.loads(locked.read_text())["entries"]
    if a.stage=="assess":
        if (root/"assessment.json").exists():print((root/"assessment.json").read_text());return
        evaluate_locked(a,d,assessment,device,root,entries);return
    result=json.loads((root/"assessment.json").read_text())
    if not result["pass_gate"]:raise RuntimeError("Assessment failed; no confirmation and no retuning on this split")
    fixed_cfg={k:entries[k]["cfg"] for k in (PRIMARY,MATCHED)}
    records=[]
    for i,seed in enumerate(CONFIRM,1):
        b=argparse.Namespace(**vars(a));b.seed=seed;b.split_seed=a.split_seed+i
        tr,ass=data_for(b);path=root/"confirmation"/str(seed);path.mkdir(parents=True,exist_ok=True)
        manifest=dict(seed=seed,split_seed=b.split_seed,tuning=tr.fingerprint,assessment=ass.fingerprint,configs=fixed_cfg,source=source())
        mp=path/"declaration.json"
        if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError("Confirmation declaration mismatch")
        if not mp.exists():write(mp,manifest)
        lk=path/"locked_candidates.json"
        if lk.exists():e=json.loads(lk.read_text())["entries"]
        else:e=prepare(b,tr,device,path,fixed_cfg);write(lk,dict(entries=e))
        if (path/"assessment.json").exists():r=json.loads((path/"assessment.json").read_text())
        else:r=evaluate_locked(b,tr,ass,device,path,e)
        records.append(r)
    names=[*OLD,MATCHED,"equal_budget_continuation",*("credit_"+k for k in CREDIT_CONTROLS)]
    stats=[paired([r["summary"][PRIMARY]["ndcg"]-r["summary"][k]["ndcg"] for r in records]) for k in names]
    adj=holm([v["t_p"] for v in stats]);checks={k:bool(v["positive"]==5 and np.isfinite(q) and q<.05) for k,v,q in zip(names,stats,adj)}
    result=dict(seeds=list(CONFIRM),checks=checks,paired_seed={k:dict(**v,t_p_holm=float(q)) for k,v,q in zip(names,stats,adj)},
                mean_ndcg={k:float(np.mean([r["summary"][k]["ndcg"] for r in records])) for k in records[0]["summary"]},
                pass_gate=all(r["pass_gate"] for r in records) and all(checks.values()),
                scope="Five new development splits, same released dataset; overlapping users; no independent final test")
    write(root/"confirmation.json",result);print(json.dumps(clean(result),indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["ihgcl","synthetic"],default="ihgcl");p.add_argument("--data",default="data/ihgcl-ml1m")
    p.add_argument("--out",default="runs/adaptive-dyhucog");p.add_argument("--stage",choices=["search","assess","confirm"],default="search")
    p.add_argument("--seed",type=int,default=SEED);p.add_argument("--split-seed",type=int,default=SPLIT)
    p.add_argument("--reference-epochs",type=int,default=60);p.add_argument("--control-epochs",type=int,default=15)
    p.add_argument("--teacher-epochs",type=int,default=12);p.add_argument("--trials",type=int,default=8);p.add_argument("--mutations",type=int,default=4)
    p.add_argument("--rungs",nargs="+",type=int,default=[6,15,30]);p.add_argument("--finalists",type=int,default=2);p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--dim",type=int,default=64);p.add_argument("--cl-samples",type=int,default=1024)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--audit-users",type=int,default=256);p.add_argument("--skip-ablations",action="store_true")
    p.add_argument("--session-hours",type=float,default=0.,help="Operational cutoff, zero is unlimited; not a tuning parameter")
    a=p.parse_args()
    if a.session_hours<0:raise ValueError("Negative session budget")
    a.deadline=time.monotonic()+3600*a.session_hours if a.session_hours else None
    if min(a.reference_epochs,a.control_epochs,min(a.rungs))<2 or sorted(set(a.rungs))!=a.rungs or (a.dataset!="synthetic" and a.rungs[0]<3) or min(a.trials,a.threads,a.teacher_epochs,a.batch,a.dim,a.audit_users,a.finalists)<1 or a.mutations<0:raise ValueError("Invalid search budget")
    if a.dataset!="synthetic" and (a.skip_ablations or a.seed!=SEED or a.split_seed!=SPLIT):raise ValueError("Real reviewer campaign uses predeclared seeds and ablations")
    try:run(a)
    except SessionBudgetReached as e:print(str(e),flush=True)
if __name__=="__main__":main()
