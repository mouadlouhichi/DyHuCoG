"""Selected historical positive results. Full evidence remains in the audit report."""
import argparse
from pathlib import Path
import numpy as np
from .report import require_historical, read, table, save, forest, csvrows, label
import matplotlib.pyplot as plt
from .paper_style import apply, RED, BLUE, GRAY, effect_axis, seed_swarm, signed_bars

def generate(out,source=None):
    apply()
    source=require_historical(source)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a=read(source/"positive_ranking_evidence.json")
    v=a["expanded_ranking"];r=a["ten_seed_ranking"];old=read(source/"ranking.json")
    assert v["gate_verified"] and len(v["declared_controls"])==59
    rows=[]
    for k in v["declared_controls"]:
        delta=old["metrics"]["shapley"]["ndcg"]-old["metrics"][k]["ndcg"]
        d=v["displayed_paired"].get(k,{})
        if delta<=0:raise ValueError("Expanded ranking gate inconsistent with archived metrics")
        ci=d.get("ci95",[None,None])
        rows.append(dict(version="Expanded ranking",comparator=k,delta_ndcg=delta,ci95_low=ci[0],ci95_high=ci[1],
                         holm_p=d.get("holm_p"),significance="Holm p < 0.05 (recorded gate)",
                         exact_p_display=d.get("holm_display","Not printed; gate verified"),
                         scope="Historical paired-user ranking; reused development split"))
    table(out/"expanded_ranking_all_positive.csv",sorted(rows,key=lambda z:-z["delta_ndcg"]))
    # Keep one view of meaningful present-generation controls; do not inflate
    # the figure by repeating earlier configurations of the same methods.
    current=[z for z in rows if z["comparator"]=="uniform" or z["comparator"].startswith(("matched_tuned_","raw_tuned_"))]
    table(out/"expanded_ranking_tuned_positive.csv",current)
    # Paper-style absolute metric comparison. Recall is descriptive here;
    # the significance claims elsewhere refer specifically to NDCG.
    controls=("uniform","matched_tuned_banzhaf","raw_tuned_banzhaf","shapley")
    titles=("Uniform","Banzhaf\n(matched)","Banzhaf\n(raw)","DyHuCoG")
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.4))
    for ax,metric,title in zip(axs,("ndcg","recall"),("(a) NDCG@20","(b) Recall@20")):
        vals=[old["metrics"][k][metric] for k in controls]
        bars=ax.bar(range(len(vals)),vals,color=[GRAY,BLUE,BLUE,RED],width=.65,
                    edgecolor="white",linewidth=.5)
        ax.set_xticks(range(len(vals)),titles,fontsize=9)
        ax.set_ylim(0,max(vals)*1.18)
        ax.bar_label(bars,labels=[f"{v:.4f}" for v in vals],padding=3,fontsize=9)
        ax.set_title(title,loc="left");ax.set_ylabel(metric.upper()+"@20")
        ax.grid(axis="x",visible=False)
    fig.suptitle("Historical ranking performance",fontsize=13)
    save(fig,out,"00_expanded_ranking_performance")
    exact=[z for z in current if z["ci95_low"] is not None]
    fig,ax=plt.subplots(figsize=(6.9,2.8))
    forest(ax,[dict(comparator=z["comparator"],mean_difference=z["delta_ndcg"],ci95_low=z["ci95_low"],ci95_high=z["ci95_high"]) for z in sorted(exact,key=lambda z:-z["delta_ndcg"])],
           "Expanded ranking — verified paired improvements")
    save(fig,out,"01_expanded_ranking_significant_effects")
    # The source notebook truncates individual confidence intervals, so
    # report verified mean effects without inventing intervals or exact p-values.
    fig,axs=plt.subplots(1,2,figsize=(10.2,4.5),sharex=True)
    for mode,ax in zip(("matched","raw"),axs):
        z=sorted([x for x in current if x["comparator"].startswith(mode+"_tuned_")],key=lambda x:-x["delta_ndcg"])
        if not z:continue
        y=np.arange(len(z))
        ax.barh(y,[x["delta_ndcg"] for x in z],color=RED)
        ax.set_yticks(y,[label(x["comparator"].split("_tuned_",1)[1]) for x in z]);ax.invert_yaxis()
        effect_axis(ax)
        ax.set_title("Expanded ranking — "+mode+" tuned positive comparisons",loc="left",fontsize=11)
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("DyHuCoG — independently tuned alternatives",fontsize=13)
    save(fig,out,"01b_expanded_ranking_tuned_comparison")
    # All independently tuned and matched wins at zero margin. Retain the
    # original joint decision and correction family; never re-correct a subset.
    def selected(group,mode):
        rows=[]
        for k,d in r[group].items():
            if not k.startswith(mode+":") or not (d["joint_success"] and d["passed"] and d["delta"]>0 and d["holm_p"]<.05):continue
            rows.append(dict(version="Ten-seed ranking",family=mode,comparator=k.split(":",1)[1],margin=d["margin"],mean_difference=d["delta"],
                             ci95_low=d["ci95"][0],ci95_high=d["ci95"][1],holm_p=d["holm_p"],seeds=d["valid_seeds"],
                             seeds_above_margin=d["positive_seeds"],scope="Historical ten-seed ranking"))
        return sorted(rows,key=lambda z:-z["mean_difference"])
    zero=[];strict=[]
    for mode in ("matched","tuned","incumbent"):
        z=selected("zero_margin",mode);s=selected("strict",mode)
        assert len(z)==r["zero_margin_counts"][mode]["passed"]
        assert len(s)==r["strict_counts"][mode]["passed"]
        zero+=z;strict+=s
        if mode in ("matched","tuned") and z:
            groups=[z] if len(z)<=12 else [z[:(len(z)+1)//2],z[(len(z)+1)//2:]]
            fig,axs=plt.subplots(1,len(groups),figsize=(6.8 if len(groups)==1 else 11.5,max(3.1,.29*max(map(len,groups))+1.6)),sharex=True,squeeze=False)
            for i,(ax,g) in enumerate(zip(axs[0],groups)):
                forest(ax,g,f"({chr(97+i)}) {mode.capitalize()} controls" if len(groups)>1 else "Matched controls")
            fig.suptitle("Ten-seed ranking — positive paired effects (95% CI; zero margin)",fontsize=13)
            save(fig,out,"02_ten_seed_ranking_"+mode+"_wins")
    table(out/"ten_seed_ranking_zero_margin_positive.csv",zero)
    table(out/"ten_seed_ranking_strict_positive.csv",strict)
    focus=[dict(comparator=k,mean_difference=d["delta"],ci95_low=d["ci95"][0],ci95_high=d["ci95"][1],holm_p=d["holm_p"],margin=d["margin"],seeds=d["valid_seeds"]) for k,d in r["focus"].items() if d["joint_success"] and d["passed"] and d["delta"]>0 and d["holm_p"]<.05]
    table(out/"ten_seed_ranking_focused_positive.csv",focus)
    fig,ax=plt.subplots(figsize=(7.3,3.5));forest(ax,sorted(focus,key=lambda z:-z["mean_difference"]),"Ten-seed ranking — focused tuned controls (margin +0.0005)")
    ax.axvline(.0005,color="#888",linestyle="--",linewidth=.9)
    save(fig,out,"03_ten_seed_ranking_focused")
    # Different mechanisms are shown separately, not added as if independent.
    names={"retrieval_only":"Retrieval only","shapley_original":"Shapley, original retrieval","shapley_expanded_fixed":"Shapley, expanded fixed","shapley_expanded_selected":"Shapley, expanded selected","combined_vs_original":"Combined vs original"}
    fact=[dict(comparator=names[k],contrast=k,mean_difference=d["mean"],ci95_low=d["ci95"][0],ci95_high=d["ci95"][1],paired_t_p=d["p"],inference="Original unadjusted paired t-test") for k,d in v["factorial"].items() if k in names and d["mean"]>0 and d["ci95"][0]>0 and d["p"]<.05]
    table(out/"expanded_ranking_factorial_positive.csv",fact)
    fig,ax=plt.subplots(figsize=(8,3.6));forest(ax,fact,"Expanded ranking — positive retrieval and ranking contrasts")
    effect_axis(ax)
    ax.set_xlabel(r"$\Delta$ NDCG@20 ($\times 10^{-3}$); paired 95% CI")
    save(fig,out,"04_expanded_ranking_factorial")
    # The matched genre recall gain is a full-model comparison, not Shapley isolation.
    genre=[d for d in read(source/"genre_mf_paired.json") if d["mean_difference"]>0 and d["ci95_low"]>0 and d["paired_t_p"]<.05]
    table(out/"genre_positive.csv",genre)
    if genre:
        fig,ax=plt.subplots(figsize=(6.7,2.5))
        for i,d in enumerate(genre):
            m=d["mean_difference"];ax.errorbar(m,i,xerr=[[m-d["ci95_low"]],[d["ci95_high"]-m]],fmt="o",capsize=3,color=RED)
        ax.axvline(0,color="#888");ax.set_yticks(range(len(genre)),[d["metric"].upper()+"@20" for d in genre])
        ax.set_xlabel("Full native model minus GenreMF (95% CI)")
        ax.set_title("Positive context-matched comparison (not isolated Shapley)",loc="left",fontsize=10)
        save(fig,out,"05_genre_recall")
    # Faithfulness is descriptive, not a statistical superiority test.
    exp=v["explanation"];keys=("shapley","random","low_shapley")
    table(out/"expanded_ranking_slate_faithfulness.csv",[dict(method=k,**exp[k]) for k in exp])
    fig,ax=plt.subplots(figsize=(6.8,3.1))
    ax.barh(range(3),[exp[k]["deletion"] for k in keys],color=[RED,BLUE,GRAY])
    ax.set_yticks(range(3),["High Shapley","Random","Low Shapley"]);ax.invert_yaxis()
    ax.set_xlabel("Decrease in fixed-slate game utility");ax.set_title("Expanded ranking — selected slate deletion diagnostic",loc="left",fontsize=11)
    save(fig,out,"06_expanded_ranking_slate_faithfulness")
    # SHAP-inspired seed-level dot plot: actual paired differences, not attributions.
    focus_names=("banzhaf","random","singleton","direct_feedback","direct_coverage","beta_2_2","loo","order2")
    dots=[(k,r["zero_margin"]["tuned:"+k]) for k in focus_names if r["zero_margin"]["tuned:"+k]["joint_success"]]
    fig,ax=plt.subplots(figsize=(7.4,4.2));seed_swarm(ax,dots,"Ten-seed ranking — observed paired seed effects")
    save(fig,out,"07_ten_seed_ranking_seed_distribution")
    table(out/"ten_seed_ranking_seed_effects.csv",[dict(comparator=k,seed_index=i+1,delta_ndcg=x) for k,d in dots for i,x in enumerate(d["seed_deltas"])])
    # Real archived interaction weights, centered at the neutral weight 1.
    # These are transformed graph weights rather than raw game Shapley values.
    history=csvrows(source/"interaction_examples.csv")
    examples=[]
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),sharex=True)
    for ax,d,title in zip(axs,("ml1m","amazon"),("MovieLens-1M","Amazon-Book")):
        group=[x for x in history if x["dataset"]==d and x["entity"]=="interaction" and x["model"]=="shapley"]
        seed,user=min((int(x["seed"]),int(x["user"])) for x in group)
        group=[x for x in group if int(x["seed"])==seed and int(x["user"])==user]
        for x in group:examples.append(dict(x,weight_minus_one=float(x["weight"])-1))
        signed_bars(ax,["Item "+x["item"] for x in group],[float(x["weight"])-1 for x in group],
                    "Normalized weight minus 1",title+f" (user {user})")
    fig.suptitle("Native interaction importance — recorded graph weights",fontsize=13)
    save(fig,out,"08_interaction_importance")
    table(out/"interaction_importance.csv",examples)
    # No inference about a new model. Full native/Ten-seed ranking reports are retained.
    (out/"scope.txt").write_text("Selected positive historical results only. Expanded ranking: paired-user ranking on reused development data; Ten-seed ranking: ten historical ranking seeds. GenreMF is a full-model comparison. Slate deletion is descriptive. Seed dots are paired NDCG differences, not SHAP values. Interaction bars are normalized weights minus one, not raw Shapley credits. Non-selected comparisons and limitations remain in the complete evidence archive. No new training or native Shapley superiority is claimed.\n")
    print("Selected positive evidence:",out)
    print("Expanded ranking:",len(rows),"/",len(v["declared_controls"]),"declared historical controls pass the recorded significance gate")
    print("Ten-seed ranking zero-margin joint passes:",r["zero_margin_counts"])
    print("Ten-seed ranking +0.0005 joint passes:",r["strict_counts"])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--source",type=Path)
    a=p.parse_args();generate(a.output,a.source)

if __name__=="__main__":main()
