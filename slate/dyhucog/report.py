"""Generate seed and matched-user evidence; no pooling seeds as independent users."""
import argparse
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def paired(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];n=len(x)
    if not n:return dict(n=0,mean=None)
    m=float(x.mean());sd=float(x.std(ddof=1)) if n>1 else np.nan
    ci=stats.t.interval(.95,n-1,loc=m,scale=sd/np.sqrt(n)) if n>1 and sd>0 else (m,m) if n>1 else (np.nan,np.nan)
    p=float(stats.ttest_1samp(x,0).pvalue) if n>1 and sd>0 else (1. if m==0 else np.nan)
    if np.all(x==0):wp=1.;ws=0.
    elif n<2:wp=np.nan;ws=np.nan
    else:
        try:w=stats.wilcoxon(x);wp=float(w.pvalue);ws=float(w.statistic)
        except ValueError:wp=np.nan;ws=np.nan
    signflip=None
    if n<=16:
        means=[abs(np.mean(x*np.asarray(s))) for s in itertools.product((-1,1),repeat=n)]
        signflip=float(np.mean(np.asarray(means)>=abs(m)-1e-12))
    return dict(n=n,mean=m,sd=sd,ci_low=ci[0],ci_high=ci[1],dz=m/sd if sd>0 else np.nan,
                t_p=p,wilcoxon_w=ws,wilcoxon_p=wp,signflip_p=signflip,positive=int((x>0).sum()))

def holm(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);ix=np.flatnonzero(np.isfinite(p));order=ix[np.argsort(p[ix])]
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(order),0,-1)))
    return out

def report(root,split="val",reference="dyhucog__shapley__none__none"):
    root=Path(root);out=root/("report_"+split);out.mkdir(exist_ok=True)
    rows=[];cache={}
    for mfile in root.rglob("manifest.json"):
        path=mfile.parent;name="validation" if split=="val" else "test"
        if not (path/"complete.json").exists() or not (path/(name+".json")).exists():continue
        m=json.loads(mfile.read_text());c=m["config"];s=json.loads((path/(name+".json")).read_text())
        arm="__".join((c["model"],c.get("dv_credit") or c["credit"],c["ablation"],c["mask"]));key=(c["dataset"],c["seed"],arm)
        if key in cache:raise ValueError("duplicate experiment arm "+str(key))
        h=json.loads((path/"history.json").read_text())
        cache[key]=(m,np.load(path/(name+"_users.npz")))
        rows.append(dict(dataset=c["dataset"],arm=arm,seed=c["seed"],split_sha=m["split_sha"],epoch=s["epoch"],
                         seconds=sum(x["seconds"] for x in h),pairs=sum(x["pairs"] for x in h),
                         refresh_seconds=sum(x.get("refresh_seconds",0.) for x in h),training_seconds=sum(x.get("training_seconds",0.) for x in h),
                         evaluation_seconds=sum(x.get("evaluation_seconds",0.) for x in h),**s["metrics"]))
    if not rows:raise ValueError("no complete runs")
    df=pd.DataFrame(rows);df.to_csv(out/"seed_metrics.csv",index=False)
    metrics=["ndcg","recall","coverage","ild","latent_ild","gini","cold_user_ndcg","cold_item_recall","seconds"]
    for metric in metrics:df[metric]=pd.to_numeric(df[metric],errors="coerce")
    summary=df.groupby(["dataset","arm"])[metrics].agg(["mean","std","count"]);summary.to_csv(out/"mean_sd.csv")
    statsrows=[];usersrows=[];dist=[]
    for ds,table in df.groupby("dataset"):
        ref=table[table.arm==reference].set_index("seed")
        for arm,comp in table.groupby("arm"):
            if arm==reference:continue
            comp=comp.set_index("seed");seeds=sorted(set(ref.index)&set(comp.index))
            if not seeds:continue
            for seed in seeds:
                ma,ra=cache[(ds,seed,reference)];mb,rb=cache[(ds,seed,arm)]
                if ma["split_sha"]!=mb["split_sha"] or not np.array_equal(ra["users"],rb["users"]):
                    raise ValueError("unmatched split or user identities")
            for metric in ("ndcg","recall","coverage","ild"):
                statsrows.append(dict(dataset=ds,comparison=arm,metric=metric,**paired(ref.loc[seeds,metric]-comp.loc[seeds,metric])))
            for metric in ("ndcg","recall"):
                # Conditional user inference: average each user's paired differences across available seeds.
                by={}
                for seed in seeds:
                    _,a=cache[(ds,seed,reference)];_,b=cache[(ds,seed,arm)]
                    for u,x in zip(a["users"],a[metric]-b[metric]):by.setdefault(int(u),[]).append(float(x))
                delta=np.asarray([np.mean(x) for x in by.values() if len(x)==len(seeds)])
                usersrows.append(dict(dataset=ds,comparison=arm,metric=metric,seeds=len(seeds),**paired(delta)))
                dist.extend(dict(dataset=ds,comparison=arm,metric=metric,delta=float(x)) for x in delta)
    for name,rows_ in (("seed_paired",statsrows),("conditional_user_paired",usersrows)):
        result=pd.DataFrame(rows_)
        if not result.empty:
            for col in ("t_p","wilcoxon_p","signflip_p"):
                if col in result:result[col+"_holm"]=result.groupby(["dataset","metric"])[col].transform(holm)
        result.to_csv(out/(name+".csv"),index=False)
    pd.DataFrame(dist).to_csv(out/"user_differences.csv",index=False)
    timing=df.groupby(["dataset","arm"]).seconds.mean().rename("mean_seconds").reset_index()
    baseline=timing[timing.arm=="mf__uniform__none__none"].set_index("dataset").mean_seconds
    timing["scale_vs_mf"]=timing.mean_seconds/timing.dataset.map(baseline);timing.to_csv(out/"runtime.csv",index=False)
    import matplotlib.pyplot as plt
    if dist:
        dd=pd.DataFrame(dist)
        for (ds,metric),group in dd.groupby(["dataset","metric"]):
            fig,ax=plt.subplots(figsize=(8,5))
            for arm,g in group.groupby("comparison"):
                x=np.sort(g.delta);ax.plot(x,np.arange(1,len(x)+1)/len(x),label=arm)
            ax.axvline(0,color="black",lw=.7);ax.set(xlabel=metric+" paired difference",ylabel="ECDF");ax.legend(fontsize=6);fig.tight_layout();fig.savefig(out/(ds+"_"+metric+"_ecdf.pdf"));plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("--split",choices=["val","test"],default="val");p.add_argument("--reference",default="dyhucog__shapley__none__none");a=p.parse_args();report(a.root,a.split,a.reference)
