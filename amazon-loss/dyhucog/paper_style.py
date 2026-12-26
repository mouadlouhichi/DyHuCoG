"""Publication style from the original DyHuCoG figure-generation script.

Red denotes DyHuCoG, blue/gray denotes controls. SHAP-inspired displays
use observed weights or actual additive game credits, never synthetic values.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

RED="#e74c3c"
BLUE="#3498db"
GRAY="#95a5a6"
PURPLE="#9b59b6"
GREEN="#2ecc71"
SHAP_POS="#ff0051"
SHAP_NEG="#008bfb"

def apply():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family":"serif",
        "font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],
        "font.size":11,"axes.labelsize":12,"axes.titlesize":12,
        "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":9,
        "figure.titlesize":13,"axes.facecolor":"white","figure.facecolor":"white",
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#666666","axes.linewidth":.7,
        "axes.grid":True,"grid.alpha":.23,"grid.linestyle":"--",
        "figure.dpi":110,"savefig.dpi":300,"savefig.bbox":"tight",
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "axes.unicode_minus":True})

def effect_axis(ax):
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x*1000:.1f}"))
    ax.set_xlabel(r"$\Delta$ NDCG@20 ($\times 10^{-3}$)")
    ax.grid(axis="y",visible=False)
    ax.grid(axis="x",visible=True)

def short_name(k):
    fixed={"uniform":"Uniform","shapley":"DyHuCoG","random":"Random","shuffle":"Shuffled credit",
           "loo":"Leave-one-out","order2":"Order 2","order3":"Order 3","fixed_size":"Fixed-size",
           "direct_feedback":"Direct feedback","direct_coverage":"Direct coverage","singleton":"Singleton",
           "banzhaf":"Banzhaf","beta_small":"Beta-small","beta_large":"Beta-large","inverse":"Inverse",
           "relevance_order":"Relevance order","middle_mixture":"Middle mixture","gradient_at_k":"Gradient@K",
           "outside_middle":"Outside-middle","band_tail":"Tail band",
           "matched_tuned_banzhaf":"Banzhaf (matched)","raw_tuned_banzhaf":"Banzhaf (raw)"}
    if k in fixed:return fixed[k]
    if k.startswith("beta_"):
        return "Beta("+",".join(k.split("_")[1:])+")"
    if k.startswith("fixed_"):return "Fixed-"+k.split("_",1)[1]
    if k.startswith("band_start"):return "Band "+k.removeprefix("band_start")
    return k.replace("_"," ")

def seed_swarm(ax,rows,title):
    # Each dot is an actual recorded seed-level paired difference. Vertical
    # offsets are deterministic layout only; this is NOT a SHAP beeswarm.
    for i,(name,d) in enumerate(rows):
        x=np.asarray(d["seed_deltas"],float)
        order=np.argsort(x,kind="stable")
        y=np.empty(len(x));y[order]=np.linspace(-.15,.15,len(x))
        ax.scatter(x,i+y,s=26,c=np.where(x>=0,SHAP_POS,SHAP_NEG),alpha=.8,
                   edgecolors="white",linewidths=.35,zorder=3)
        ax.scatter(d["delta"],i,marker="D",s=36,facecolor="white",edgecolor="#222222",linewidth=.9,zorder=4)
    ax.set_yticks(range(len(rows)),[short_name(k) for k,_ in rows]);ax.invert_yaxis()
    ax.axvline(0,color="#555555",lw=.8);effect_axis(ax)
    ax.set_title(title,loc="left")
    ax.legend(handles=[Line2D([],[],marker="o",ls="",color=SHAP_POS,label="Positive seed"),
                       Line2D([],[],marker="o",ls="",color=SHAP_NEG,label="Negative seed"),
                       Line2D([],[],marker="D",ls="",markerfacecolor="white",markeredgecolor="#222222",color="#222222",label="Mean")],
              loc="lower center",bbox_to_anchor=(.5,-.32),ncol=3,frameon=False)

def signed_bars(ax,labels,values,xlabel,title):
    x=np.asarray(values,float);order=np.argsort(-np.abs(x),kind="stable")
    y=np.arange(len(order));x=x[order]
    ax.barh(y,x,color=np.where(x>=0,SHAP_POS,SHAP_NEG),height=.66)
    ax.set_yticks(y,[str(labels[i]) for i in order]);ax.invert_yaxis()
    ax.axvline(0,color="#444444",linewidth=.8)
    ax.set_xlabel(xlabel);ax.set_title(title,loc="left")
    ax.grid(axis="y",visible=False);ax.grid(axis="x",visible=True)
