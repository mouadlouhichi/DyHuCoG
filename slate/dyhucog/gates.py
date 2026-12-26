"""Predeclared numerical engineering gates; absence of evidence never passes."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .train import save_json

FULL="dyhucog__shapley__none__none"
def gate(root,split="val",min_seeds=5):
    path=Path(root)/("report_"+split)
    table=pd.read_csv(path/"seed_metrics.csv")
    paired=pd.read_csv(path/"seed_paired.csv") if (path/"seed_paired.csv").stat().st_size>1 else pd.DataFrame()
    results={}
    for dataset,df in table.groupby("dataset"):
        full=df[df.arm==FULL].set_index("seed")
        def compare(arm,metric,threshold,require_positive=False):
            other=df[df.arm==arm].set_index("seed")
            seeds=sorted(set(full.index)&set(other.index))
            if len(seeds)<min_seeds:return dict(status="insufficient",seeds=len(seeds))
            a,b=full.loc[seeds],other.loc[seeds]
            if not (a.split_sha==b.split_sha).all():raise ValueError("split mismatch")
            x=(a[metric]-b[metric]).dropna()
            if len(x)<min_seeds:return dict(status="insufficient",seeds=len(x))
            return dict(status="pass" if x.mean()>=threshold and (not require_positive or (x>0).all()) else "fail",
                        seeds=len(x),mean_delta=float(x.mean()),positive=int((x>0).sum()),margin=threshold)
        outcomes={
            "architecture_vs_ihgcl_rebuilt":compare("ihgcl_rebuilt__uniform__none__none","ndcg",0,True),
            "shapley_vs_attention":compare("dyhucog__attention__none__none","ndcg",0,True),
            "shapley_vs_random":compare("dyhucog__random__none__none","ndcg",0,True),
            "architecture_vs_lightgcn":compare("lightgcn__uniform__none__none","ndcg",.005),
            "shapley_vs_uniform":compare("dyhucog__uniform__none__none","ndcg",.002,True),
            "shapley_vs_gradient":compare("dyhucog__gradient__none__none","ndcg",0,True),
            "shapley_vs_singleton":compare("dyhucog__singleton__none__none","ndcg",0,True),
            "shapley_vs_shuffle":compare("dyhucog__shuffle__none__none","ndcg",0,True),
            "shapley_vs_popularity":compare("dyhucog__popularity__none__none","ndcg",0,True),
            "recall_noninferiority_point_estimate":compare("dyhucog__uniform__none__none","recall",-.002),
            "coverage":compare("dyhucog__uniform__none__none","coverage",0),
            "semantic_diversity":compare("dyhucog__uniform__none__none","ild",0)}
        # This is not a statistical equivalence/noninferiority test and does not replace inference.
        results[dataset]=outcomes
    save_json(path/"gates.json",results);print(json.dumps(results,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("--split",choices=["val","test"],default="val");p.add_argument("--min-seeds",type=int,default=5);a=p.parse_args();gate(a.root,a.split,a.min_seeds)
