"""Deterministic, non-selective reviewer evidence exports."""
import csv, json, itertools, math
from pathlib import Path
import numpy as np
from scipy import stats

METRICS=("ndcg","recall","coverage","diversity","contextual_relevance","cold_user","cold_item")
HISTORICAL={"scope":"original article; not a result of this locked evaluation or directly comparable",
            "ml1m":{"ndcg20":.2775,"recall20":.2362},
            "amazon":{"ndcg20":.0306,"recall20":.0417}}
STAT_RULE=("Two-sided paired t on seed means (primary); paired t and signed-rank on per-user "
           "seed-averaged differences (secondary); Holm per metric and analysis family. "
           "No post-hoc test switching. Zero-variance nonzero differences have no defined t statistic. "
           "Five-seed exact sign-flip sensitivity has minimum two-sided p=0.0625.")
def distribution(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return {"n":0}
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else 0.,
        min=float(x.min()),p25=float(np.quantile(x,.25)),median=float(np.median(x)),p75=float(np.quantile(x,.75)),max=float(x.max()))
def split_statistics(train,val,test):
    seen=train.maximum(val)
    eligible=(test.getnnz(1)>0)&(train.shape[1]-seen.getnnz(1)>=20)
    v=(val.getnnz(1)>0)&(train.shape[1]-train.getnnz(1)>=20)
    return dict(train_items_per_user=distribution(train.getnnz(1)),validation_items_per_eligible_user=distribution(val.getnnz(1)[v]),
        test_items_per_eligible_user=distribution(test.getnnz(1)[eligible]),test_candidates_per_eligible_user=distribution((train.shape[1]-seen.getnnz(1))[eligible]),
        validation_users=int(v.sum()),test_users=int(eligible.sum()),
        training_users_by_degree={str(k):int((train.getnnz(1)==k).sum()) for k in (0,1,2)},
        training_edges_eligible_for_cooperative_game=int(train.getnnz(1)[train.getnnz(1)>=3].sum()))
def coverage(row):
    s=row["refresh_stats"][-1]
    pairs=sum(row["pairs"]);weighted=sum(row["weighted_pairs"])
    return dict(eligible_edges=s["eligible_edges"],total_edges=s["total_edges"],credited_edges=s["credited_edges"],
        ever_nonuniform_edges=s["distinct_active_edges"],final_nonuniform_edges=s["active_edges"],
        credited_fraction_eligible=s["credited_edges"]/max(1,s["eligible_edges"]),
        eligible_fraction_all=s["eligible_edges"]/max(1,s["total_edges"]),
        ever_nonuniform_fraction_all=s["distinct_active_edges"]/max(1,s["total_edges"]),
        pairs=pairs,weighted_pairs=weighted,weighted_pair_fraction=weighted/max(1,pairs))
def convergence(rows):
    groups={}
    for r in rows:groups.setdefault(r["permutations"],[]).append(r["mse"])
    points=[dict(permutations=k,mse=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else 0.,n=len(v)) for k,v in sorted(groups.items())]
    positive=[p for p in points if p["mse"]>0]
    slope=float(stats.linregress(np.log([p["permutations"] for p in positive]),np.log([p["mse"] for p in positive])).slope) if len(positive)>=2 else None
    return dict(points=points,observed_log_log_slope=slope,theoretical_mse_slope=-1.,zero_mse_budgets=len(points)-len(positive))
def _rank_pair(a,b):
    a=np.asarray(a);b=np.asarray(b)
    active=(np.abs(a-1)>1e-7)|(np.abs(b-1)>1e-7)
    rho=None
    if len(a)>=2 and np.ptp(a)>1e-12 and np.ptp(b)>1e-12:
        rho=float(stats.spearmanr(a,b).statistic)
    n=max(1,len(a)//4)
    # Stable interaction IDs break ties. Report neutral count separately.
    top_a=set(np.argsort(-a,kind="stable")[:n]);top_b=set(np.argsort(-b,kind="stable")[:n])
    union=top_a|top_b
    return dict(spearman=rho,jaccard=len(top_a&top_b)/len(union),rms=float(np.sqrt(np.mean((a-b)**2))),
                active_fraction=float(active.mean()),neutral_fraction_a=float(np.mean(abs(a-1)<=1e-7)),neutral_fraction_b=float(np.mean(abs(b-1)<=1e-7)))
def stability(rows):
    within=[];across=[]
    for seed,row in rows:
        rec=row["refresh_weights"]
        for a,b in zip(rec,rec[1:]):
            for u in a["users"]:
                within.append(dict(seed=seed,from_epoch=a["epoch"],to_epoch=b["epoch"],user=int(u),**_rank_pair(a["users"][u],b["users"][u])))
    for (sa,a),(sb,b) in itertools.combinations(rows,2):
        if a["refresh_items"]!=b["refresh_items"]:raise ValueError("Unaligned stability users/items")
        for x,y in zip(a["refresh_weights"],b["refresh_weights"]):
            if x["epoch"]!=y["epoch"]:raise ValueError("Unaligned refresh epochs")
            for u in x["users"]:
                across.append(dict(seed_a=sa,seed_b=sb,epoch=x["epoch"],user=int(u),**_rank_pair(x["users"][u],y["users"][u])))
    def summarize(rs):
        return {k:distribution([r[k] for r in rs if r[k] is not None]) for k in ("spearman","jaccard","rms","active_fraction","neutral_fraction_a","neutral_fraction_b")}
    return dict(within_refresh=summarize(within),across_seed=summarize(across)),within,across
def csv_write(path,rows):
    path=Path(path)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        if keys:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
            for r in rows:w.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    tmp.replace(path)
def export(out,seeds,records,summary):
    metrics=[];costs=[];tuning=[];workload=[];diagnostics=[];fidelity=[];examples=[];conv=[];refresh=[];userdist=[];comparisons=[]
    shapley=[];doses=[]
    for seed,rec in zip(seeds,records):
        for name,row in rec.items():
            metrics.append(dict(seed=seed,method=name,split=row["metric_split"],**{k:row.get(k) for k in METRICS}))
            cost=dict(seed=seed,method=name,fit_seconds=row.get("selected_fit_seconds",row.get("fit_seconds")),
                tuning_seconds=row.get("tuning_seconds"),all_trial_fit_seconds=row.get("all_trial_fit_seconds"),
                evaluation_seconds=row.get("evaluation_seconds"),credit_seconds=row.get("credit_seconds"),episode_seconds=row.get("episode_seconds"),
                convergence_seconds=row.get("convergence_seconds"),deletion_seconds=row.get("deletion_seconds"),
                sampled_process_peak_rss_mib=row.get("sampled_process_peak_rss_mib"),gpu_allocator_peak_mib=row.get("gpu_allocator_peak_mib"),
                wall_seconds=row.get("wall_seconds"),setup_seconds=row.get("setup_cost",{}).get("wall_seconds"),setup_peak_rss_mib=row.get("setup_cost",{}).get("sampled_process_peak_rss_mib"))
            costs.append(cost)
            for trial,x in enumerate(row.get("trials",[])):
                tuning.append(dict(seed=seed,method=name,trial=trial,selected=trial==row.get("selected_trial"),**{k:v for k,v in x.items() if k not in ("pairs","audit","factor_sha256","learning_curve")}))
                for point in x.get("learning_curve",[]):diagnostics.append(dict(seed=seed,method=name,trial=trial,**point))
            for ep,x in enumerate(row["audit"]):workload.append(dict(seed=seed,method=name,epoch=ep+1,**x))
            if "refresh_stats" in row:
                doses.append(dict(seed=seed,method=name,**coverage(row)))
                refresh.extend(dict(seed=seed,method=name,**s) for s in row["refresh_stats"])
            for idx,key in enumerate(("recall","ndcg","diversity"),1):
                userdist.append(dict(seed=seed,method=name,metric=key,**distribution(np.asarray(row["per_user"])[:,idx])))
        if "shapley" in rec:
            r=rec["shapley"];shapley.append((seed,r))
            conv.extend(dict(seed=seed,**x) for x in r["convergence"])
            examples.extend(dict(seed=seed,**x) for x in r["explanation_examples"])
            for label,d in r["graph_deletion"].items():
                fidelity.append(dict(seed=seed,intervention=label,ndcg=d["ndcg"],ndcg_drop=r["ndcg"]-d["ndcg"],
                                     recall=d["recall"],recall_drop=r["recall"]-d["recall"]))
    for family in ("native_comparisons","deletion_comparisons"):
        for name,metrics_ in summary.get(family,{}).items():
            for metric,scopes in metrics_.items():
                for scope,v in scopes.items():comparisons.append(dict(family=family,comparison=name,metric=metric,scope=scope,**v))
    for name,rows in (("seed_metrics",metrics),("complexity",costs),("tuning_results",tuning),("workload_audit",workload),
        ("baseline_learning_curves",diagnostics),("fidelity",fidelity),("explanation_examples",examples),("monte_carlo_trials",conv),
        ("refresh_diagnostics",refresh),("per_user_distributions",userdist),("paired_statistics",comparisons),
        ("ablation_results",[r for r in metrics if not r["method"].startswith("baseline_")])):
        csv_write(out/(name+".csv"),rows)
    if summary["mode"]=="diagnostic":
        result=records[0];mf=result["baseline_mf"]["ndcg"]
        hpcf=result.get("baseline_hpcf",{}).get("ndcg")
        flags=[]
        for k,v in result.items():
            if not k.startswith("baseline_"):continue
            curve=v.get("trials",[{}])[v.get("selected_trial",0)].get("learning_curve",[])
            by_epoch={p["epoch"]:p["ndcg"] for p in curve}
            early,mid,late=(by_epoch.get(i) for i in (2,20,40))
            flags.append(dict(method=k,validation_ndcg=v["ndcg"],ratio_to_mf=v["ndcg"]/mf if mf else None,
                ratio_to_hpcf=v["ndcg"]/hpcf if hpcf else None,
                panel_epoch2=early,panel_epoch20=mid,panel_epoch40=late,
                panel_gain_20_to_40=None if mid is None or late is None else late-mid,
                review_required=bool((mf and v["ndcg"]<.5*mf) or (hpcf and v["ndcg"]<.5*hpcf) or mid is None or late is None or (late is not None and mid is not None and late<=mid))))
        summary["diagnostic_review"]={"native_shapley_minus_uniform":result["shapley"]["ndcg"]-result["uniform"]["ndcg"],
            "baseline_flags":flags,
            "note":"Engineering triage only; inspect selected and all trial curves at epochs 2,10,20,40. No exclusion or test-dependent selection."}
    if shapley:
        summary["effective_weighting"]=doses
        csv_write(out/"effective_weighting.csv",summary["effective_weighting"])
        summary["monte_carlo"]=convergence(conv)
        csv_write(out/"monte_carlo_convergence.csv",summary["monte_carlo"]["points"])
        summary["weight_stability"],within,across=stability(shapley)
        csv_write(out/"stability_across_refreshes.csv",within);csv_write(out/"stability_across_seeds.csv",across)
    return summary
