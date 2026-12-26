"""Reviewer evidence. Keep historical and new experimental results separate."""
import argparse
import os
import csv
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .paper_style import apply, RED, BLUE, GRAY, PURPLE, effect_axis, short_name, signed_bars

ROOT=Path(__file__).resolve().parents[1]

def historical_source(source=None):
    return Path(source or os.environ.get("DYHUCOG_HISTORICAL_DIR") or ROOT/"results/historical")

def require_historical(source=None):
    source=historical_source(source)
    if not (source/"provenance.json").is_file():
        raise FileNotFoundError("Historical evidence is optional. Fetch the experimental archive as described in README.md and pass --source PATH or set DYHUCOG_HISTORICAL_DIR.")
    return source

CONTROL=("uniform","degree","attention","random")
LABEL={"shapley":"Shapley","uniform":"Uniform","degree":"Degree","attention":"Attention","random":"Random",
       "shapley_no_aux":"No context/diversity","full":"Full","no_context":"No context","no_diversity":"No diversity",
       "no_global_hypergraph":"No global hypergraph","uniform_transfer_gate":"Equal transfer gate","genre_mf":"GenreMF",
       "matched_tuned_banzhaf":"Tuned Banzhaf (matched)","raw_tuned_banzhaf":"Tuned Banzhaf (raw)"}

def label(k):return LABEL.get(k,short_name(k))
def read(path):return json.loads(Path(path).read_text())
def csvrows(path):
    with Path(path).open(newline="") as f:return list(csv.DictReader(f))
def table(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    fig.savefig(out/(name+".svg"),bbox_inches="tight")
    plt.close(fig)
def forest(ax,rows,title):
    if not rows:ax.set_axis_off();return
    y=np.arange(len(rows))
    m=np.asarray([float(r["mean_difference"]) for r in rows])
    lo=np.asarray([float(r["ci95_low"]) for r in rows])
    hi=np.asarray([float(r["ci95_high"]) for r in rows])
    ax.errorbar(m,y,xerr=[np.maximum(0,m-lo),np.maximum(0,hi-m)],fmt="D",color=RED,markersize=4.5,capsize=3)
    ax.axvline(0,color="#888",linewidth=1)
    ax.set_yticks(y,[label(r["comparator"]) for r in rows]);ax.invert_yaxis()
    effect_axis(ax)
    ax.set_title(title,loc="left",fontsize=11);ax.grid(axis="x",alpha=.2)

def metric_bars(ax,rows,key,title):
    if not rows:ax.set_axis_off();return
    y=np.arange(len(rows));m=[float(r["mean"]) for r in rows];sd=[float(r.get("sd") or 0) for r in rows]
    names=[r.get("model",r.get("arm","")) for r in rows]
    ax.barh(y,m,xerr=sd,color=[RED if k in ("shapley","full") else BLUE for k in names],capsize=2)
    ax.set_yticks(y,[label(k) for k in names]);ax.invert_yaxis();ax.set_xlabel(key)
    ax.set_title(title,loc="left",fontsize=11);ax.grid(axis="x",alpha=.2)
def historical(out,source=None):
    apply()
    source=require_historical(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    native=[];paired=[];components=[];component_pairs=[]
    for dataset in ("ml1m","amazon"):
        native.extend(csvrows(source/(dataset+"_matched.csv")))
        paired.extend(csvrows(source/(dataset+"_paired.csv")))
        components.extend(csvrows(source/(dataset+"_components.csv")))
        component_pairs.extend(csvrows(source/(dataset+"_components_paired.csv")))
    table(out/"native_metrics.csv",native);table(out/"native_paired.csv",paired)
    table(out/"component_metrics.csv",components);table(out/"component_paired.csv",component_pairs)
    table(out/"genre_matched.csv",read(source/"genre_mf_paired.json"))
    fig,axs=plt.subplots(1,2,figsize=(10,3.4))
    for ax,d,t in zip(axs,("ml1m","amazon"),("MovieLens-1M","Amazon-Book")):
        rows=[next(r for r in paired if r["dataset"]==d and r["metric"]=="ndcg" and r["comparator"]==c) for c in CONTROL]
        forest(ax,rows,t)
    fig.suptitle("Historical native weight-source isolation",fontsize=12)
    save(fig,out,"01_native_isolation")
    fig,axs=plt.subplots(2,2,figsize=(10,7.2))
    for i,(d,title) in enumerate((("ml1m","MovieLens-1M"),("amazon","Amazon-Book"))):
        for j,(metric,name) in enumerate((("ndcg","NDCG@20"),("coverage","Coverage"))):
            metric_bars(axs[i,j],[r for r in components if r["dataset"]==d and r["metric"]==metric],name,title)
    fig.suptitle("Historical component ablations (mean ± seed SD)",fontsize=12)
    save(fig,out,"02_component_ablations")
    ranking=read(source/"ranking.json")
    table(out/"ranking_metrics.csv",[dict(model=k,**v) for k,v in ranking["metrics"].items()])
    rows=[dict(comparator=k,mean_difference=v["mean"],ci95_low=v["ci95"][0],ci95_high=v["ci95"][1],holm_p=v.get("holm_p")) for k,v in ranking["paired_selected"].items()]
    table(out/"ranking_paired.csv",rows)
    fig,ax=plt.subplots(figsize=(7.2,3.2));forest(ax,rows,"Historical cooperative ranking (reused development split)")
    save(fig,out,"03_ranking_contribution")
    genre=read(source/"genre_mf_paired.json")
    fig,ax=plt.subplots(figsize=(6.3,2.5))
    for i,r in enumerate(genre):
        m=r["mean_difference"];ax.errorbar(m,i,xerr=[[m-r["ci95_low"]],[r["ci95_high"]-m]],fmt="o",color=RED,capsize=3)
    ax.axvline(0,color="#888");ax.set_yticks(range(len(genre)),[r["metric"].upper()+"@20" for r in genre])
    ax.set_xlabel("Native DyHuCoG minus genre-aware MF (95% CI)")
    ax.set_title("Historical independent context-matched baseline",loc="left",fontsize=11)
    save(fig,out,"04_genre_matched")
    mc=csvrows(source/"native_monte_carlo.csv")
    workload=csvrows(source/"native_workload.csv")
    table(out/"monte_carlo.csv",mc);table(out/"runtime_workload.csv",workload)
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.6))
    for d,title in (("ml1m","MovieLens-1M"),("amazon","Amazon-Book")):
        r=sorted((v for v in mc if v["dataset"]==d),key=lambda v:int(v["permutations"]))
        b=[int(v["permutations"]) for v in r]
        axs[0].plot(b,[float(v["mean_mse"]) for v in r],marker="o",label=title)
        axs[1].plot(b,[1000*float(v["mean_seconds"]) for v in r],marker="o",label=title)
    axs[0].set(xlabel="Permutations",ylabel="Mean MSE vs exact credit",xscale="log",yscale="log")
    axs[1].set(xlabel="Permutations",ylabel="Mean estimation time (ms)",xscale="log")
    for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Historical native Shapley estimation diagnostics",fontsize=12)
    save(fig,out,"05_monte_carlo_runtime")
    coverage=[]
    for d in ("ml1m","amazon"):
        x=[r for r in paired if r["dataset"]==d and r["metric"]=="ndcg" and r["comparator"] in CONTROL]
        passed=sum(float(r["ci95_low"])>0 and float(r["wilcoxon_holm_p"])<.05 for r in x)
        coverage.append(dict(dataset=d,requested_controls=len(x),positive_supported=passed,not_positive_supported=len(x)-passed,
                             scope="Historical user-paired evidence; no required superiority margin"))
    table(out/"requested_control_status.csv",coverage)
    table(out/"reviewer_scope.csv",[
        dict(point="1 Evaluation and statistics",evidence="Historical aggregate metrics, paired confidence intervals, corrected tests, observed workloads and exact-credit estimation diagnostics",status="Partial; original protocol and raw provenance must be reconciled separately"),
        dict(point="2 Independent Shapley contribution",evidence="Native matched sources, genre-aware baseline and component ablations",status="Investigated; positive native advantage not established"),
        dict(point="3 Formal cooperative game",evidence="Exact local enumeration, signed ranking credit and source implementation",status="Code available; manuscript notation and implementation correspondence need verification"),
        dict(point="4 Hierarchical clustering",evidence="Outside this recommendation repository",status="Use Paper 2 evidence"),
        dict(point="5 Explanation and reproduction",evidence="Historical ranking findings and native estimation diagnostics; new runner exports graph deletion and refresh stability",status="Partial until new diagnostics and original reproduction are verified"),
        dict(point="6 Manuscript presentation",evidence="Outside this recommendation repository",status="Use revised thesis and response letter")])
    (out/"scope.txt").write_text("Historical records only. Native and ranking results use different protocols. No new training was executed.\n")
    print("Historical reviewer tables and figures:",out)

def new_run(run,out):
    apply()
    run,out=Path(run),Path(out);out.mkdir(parents=True,exist_ok=True)
    decl=read(run/"declaration.json");summary=read(run/"summary.json")
    seeds=decl["seeds"];rows=[];paired=[]
    for seed,metrics in zip(seeds,summary["native_seed_metrics"]):
        for k,v in metrics.items():rows.append(dict(seed=seed,model=k,**v))
    table(out/"native_seed_metrics.csv",rows)
    for k,metrics in summary["native_comparisons"].items():
        for metric,scopes in metrics.items():
            for scope,v in scopes.items():
                ci=v.get("ci95");paired.append(dict(comparator=k,metric=metric,scope=scope,mean_difference=v["mean"],ci95_low=ci[0] if ci else None,ci95_high=ci[1] if ci else None,p=v.get("p"),holm_p=v.get("holm_p"),wilcoxon_holm_p=v.get("wilcoxon_holm_p"),cohens_dz=v.get("cohens_dz"),n=v["n"]))
    table(out/"native_paired.csv",paired)
    subset=[r for r in paired if r["metric"]=="ndcg" and r["scope"]=="seed" and r["comparator"] in CONTROL and r["ci95_low"] is not None]
    if subset:
        fig,ax=plt.subplots(figsize=(7.2,3.4));forest(ax,subset,"New native experiment: seed-level paired effects")
        save(fig,out,"01_native_isolation")
    table(out/"protocol.csv",[{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in decl.items() if k!="source"}])
    timing=[];deletions=[];curves=[];refresh=[];rank_explain=[];ranking=[];examples=[]
    for seed in seeds:
        folder=run/str(seed)
        for k in summary["native_seed_metrics"][0]:
            p=folder/(k+".json")
            if p.is_file():
                r=read(p);timing.append(dict(seed=seed,model=k,fit_seconds=r.get("fit_seconds"),evaluation_seconds=r.get("evaluation_seconds"),pairs=sum(r.get("pairs",[])),epochs=len(r.get("pairs",[])),tuning_trials=r.get("tuning_trials",0),validation_ndcg=r.get("validation_ndcg"),selected_hyperparameters=json.dumps(r["selected_hyperparameters"]) if r.get("selected_hyperparameters") else None,cold_user_ndcg=r.get("cold_user"),cold_item_ndcg=r.get("cold_item"),cold_user_count=r.get("cold_user_count"),cold_item_user_count=r.get("cold_item_user_count")))
        r=read(folder/"shapley.json")
        curves.extend(dict(seed=seed,**v) for v in r.get("convergence",[]))
        before=np.asarray(r["per_user"],float)
        for kind,v in r.get("graph_deletion",{}).items():
            after=np.asarray(v["per_user"],float)
            if not np.array_equal(before[:,0],after[:,0]):raise ValueError("Unmatched deletion users")
            mask=np.isin(before[:,0],[int(u) for u in r.get("refresh_items",{})])
            for scope,keep in (("all",np.ones(len(before),bool)),("anchor",mask)):
                if keep.any():deletions.append(dict(seed=seed,intervention=kind,scope=scope,users=int(keep.sum()),ndcg_drop=float(np.mean(before[keep,2]-after[keep,2]))))
        prev={};ever=set()
        for snap in r.get("refresh_weights",[]):
            changed=0;corr=[]
            for u,weights in snap["users"].items():
                w=np.asarray(weights,float)
                for i in np.flatnonzero(np.abs(w-1)>1e-7):ever.add((u,int(i)))
                changed+=int(np.sum(np.abs(w-1)>1e-7))
                if u in prev and np.ptp(w)>0 and np.ptp(prev[u])>0:
                    rho=stats.spearmanr(w,prev[u]).statistic
                    if np.isfinite(rho):corr.append(float(rho))
                prev[u]=w
            active_edges=snap.get("active_edges",changed)
            distinct_edges=snap.get("distinct_active_edges",len(ever))
            total_edges=snap.get("total_edges",r.get("training_edges"))
            refresh.append(dict(seed=seed,epoch=snap["epoch"],active_edges=active_edges,distinct_active_edges=distinct_edges,total_edges=total_edges,coverage=distinct_edges/total_edges if total_edges else None,mean_rank_stability=float(np.mean(corr)) if corr else None))
        for backbone in ("uniform","shapley"):
            p=folder/("ranking_"+backbone)/"explanation.json"
            if p.exists():
                z=read(p);rank_explain.extend(dict(seed=seed,encoder=backbone,method=k,**v) for k,v in z["metrics"].items())
        snaps=r.get("refresh_weights",[])
        if snaps and r.get("refresh_items"):
            u=sorted(r["refresh_items"],key=int)[0]
            for item,w in zip(r["refresh_items"][u],snaps[-1]["users"][u]):
                examples.append(dict(seed=seed,user=u,item=item,weight=w,epoch=snaps[-1]["epoch"]))
    table(out/"runtime_workload.csv",timing);table(out/"monte_carlo.csv",curves);table(out/"graph_deletion.csv",deletions)
    table(out/"refresh_stability.csv",refresh);table(out/"slate_explanations.csv",rank_explain);table(out/"interaction_examples.csv",examples)
    for backbone,rs in summary.get("ranking_seed_metrics",{}).items():
        for seed,r in zip(seeds,rs):
            ranking.extend(dict(seed=seed,encoder=backbone,model=k,**v) for k,v in r.items())
    table(out/"ranking_seed_metrics.csv",ranking)
    table(out/"factorial_ndcg.csv",summary.get("factorial_ndcg",[]))
    if curves:
        budgets=sorted({r["permutations"] for r in curves});m=[np.mean([r["mse"] for r in curves if r["permutations"]==b]) for b in budgets]
        fig,ax=plt.subplots(figsize=(5.8,3.4));ax.plot(budgets,m,marker="o",color=RED);ax.set_xscale("log");ax.set_yscale("log" if min(m)>0 else "linear")
        ax.set(xlabel="Permutation budget",ylabel="MSE against exact credit",title="Native Monte Carlo convergence");save(fig,out,"02_monte_carlo")
    if deletions:
        fig,ax=plt.subplots(figsize=(5.8,3.4))
        kinds=sorted({r["intervention"] for r in deletions if r["scope"]=="all"})
        ax.bar(kinds,[np.mean([r["ndcg_drop"] for r in deletions if r["scope"]=="all" and r["intervention"]==k]) for k in kinds],color=BLUE)
        ax.axhline(0,color="#888");ax.set(ylabel="Mean NDCG@20 drop",title="Joint native graph deletion");save(fig,out,"03_graph_deletion")
    if refresh:
        fig,ax=plt.subplots(figsize=(5.8,3.4))
        for seed in seeds:
            z=[r for r in refresh if r["seed"]==seed and r["coverage"] is not None]
            if z:ax.plot([r["epoch"] for r in z],[100*r["coverage"] for r in z],marker="o",label=str(seed))
        ax.set(xlabel="Epoch",ylabel="Distinct changed edges (%)",title="Actual refresh coverage")
        if ax.lines:ax.legend()
        save(fig,out,"04_refresh_coverage")
    if summary.get("factorial_ndcg"):
        z=summary["factorial_ndcg"];keys=[k for k in z[0] if k!="seed"]
        fig,ax=plt.subplots(figsize=(8,4))
        ax.barh(range(len(keys)),[np.mean([r[k] for r in z]) for k in keys],color=BLUE)
        ax.set_yticks(range(len(keys)),[k.replace("_"," ") for k in keys]);ax.invert_yaxis();ax.set_xlabel("NDCG@20");ax.set_title("Native encoder, retrieval and cooperative ranking")
        save(fig,out,"05_factorial")
    (out/"scope.txt").write_text("New integrated run. "+("One-seed or shortened pilot: not confirmation. " if len(seeds)<5 or decl["epochs"]<120 else "Five-seed full schedule. ")+"Previously used splits are not fresh independent confirmation.\n")
    print("New run reviewer tables and figures:",out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run",type=Path);p.add_argument("--source",type=Path)
    a=p.parse_args()
    if a.run:new_run(a.run,a.output)
    else:historical(a.output,a.source)

if __name__=="__main__":main()
