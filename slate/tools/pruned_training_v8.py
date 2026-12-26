"""From-scratch actual protected DyHuCoG graph retraining after V8 pruning."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from tools.reproduction_training_v8 import BASE,train_to,make_model,restore,known_view,write
from tools.adaptive_dyhucog import sha

def retrain(args,a,original,datasets,e,out,device):
    a=SimpleNamespace(**vars(a));a.reference_epochs=args.reference_epochs
    a.control_epochs=args.adapt_epochs;a.rungs=[args.adapt_epochs]
    a.deadline=None;a.threads=args.threads;a.device=args.device
    cfg=dict(e["cfg"],refresh_batches=0)
    result={};work={}
    for k,d in datasets.items():
        folder=out/"neural"/k
        a.reference_hash=None
        ref_cfg=dict(BASE,layers=cfg.get("layers",3),lr=.005,reg=.00005)
        ref=train_to(a,d,device,folder/"reference",ref_cfg,"reference",None,"rank",None,{},
                     args.reference_epochs,args.reference_epochs)
        rp=folder/"reference"/"selected.pt"
        a.reference_hash=sha(rp)
        state=torch.load(rp,map_location="cpu",weights_only=False)["parameters"]
        best=train_to(a,d,device,folder/"adaptive",cfg,"adaptive",None,"rank",state,{},
                      args.adapt_epochs,args.adapt_epochs,ref["metrics"],"uniform")
        p=folder/"adaptive"/"selected.pt"
        result[k]=dict(path=str(p.resolve()),sha256=sha(p),cfg=cfg,selected=best,
                       reference_sha=a.reference_hash,split=d.fingerprint)
        h=[x for part in ("reference","adaptive") for x in json.loads((folder/part/"history.json").read_text())]
        work[k]=dict(epochs=len(h),pairs=sum(x["pairs"] for x in h),batches=sum(x["batches"] for x in h),
                     seconds=sum(x["seconds"] for x in h),core_edges=d.core.nnz)
    if len({(v["epochs"],v["pairs"],v["batches"]) for k,v in work.items() if k!="full"})!=1:
        raise ValueError("Unequal neural workload among pruned arms")
    write(out/"neural_workload.json",work)
    return result

def load_arm(a,d,device,e):
    p=Path(e["path"])
    if sha(p)!=e["sha256"] or d.fingerprint!=e["split"]:raise ValueError("neural lock mismatch")
    m=make_model(known_view(d),device,a.dim,e["cfg"],a.seed,"adaptive",None)
    s=torch.load(p,map_location="cpu",weights_only=False)
    restore(m,s["parameters"],s["weights"]);m.clear_cache();m.eval()
    return m
