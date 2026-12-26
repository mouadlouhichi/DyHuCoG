"""Validation-only replay and directional fidelity of exact transfer players."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .train import dataset,model_for,unpack,save_json
from .transfer import transfer_table,exact_shapley
from .evaluate import evaluate
from .audit import ndcg

def audit(path,count=256):
    path=Path(path)
    m=json.loads((path/"manifest.json").read_text());a=argparse.Namespace(**m["config"])
    if not a.validation_only or not a.paired_transfer or (path/"test.json").exists():
        raise ValueError("Only validation-only transfer runs")
    complete=json.loads((path/"complete.json").read_text());checkpoint=path/"selected.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=complete["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    if m["source"]!=actual:raise ValueError("Source mismatch")
    d=dataset(a)
    if d.fingerprint!=m["split_sha"]:raise ValueError("Split mismatch")
    torch.set_num_threads(a.threads)
    model=model_for(a,d,torch.device("cpu"))
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if ck["epoch"]!=complete["selected_epoch"]:raise ValueError("Epoch mismatch")
    unpack(model,ck)
    metrics,replay=evaluate(model,d,"val",a.k)
    old=json.loads((path/"validation.json").read_text())
    if old["epoch"]!=ck["epoch"]:raise ValueError("Validation epoch mismatch")
    for key in ("ndcg","recall","coverage"):
        if not np.isclose(metrics[key],old["metrics"][key],atol=1e-6,rtol=0):
            raise ValueError("Validation replay differs: "+key)
    saved=np.load(path/"validation_users.npz")
    if not np.array_equal(replay["users"],saved["users"]):raise ValueError("User mismatch")
    model.eval()
    with torch.no_grad():
        z,aux=model(False);item=z[model.nu:].numpy();msg=model.messages(z[model.nu:]).numpy()
        bg=aux["background"].numpy();gate=aux["edge_gate"].numpy()
    core=d.core;raw=model.weight.cpu().numpy()
    eligible=np.flatnonzero((np.diff(core.indptr)>=2)&(np.diff(d.probe.indptr)>0)&(np.diff(d.val.indptr)>0))
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,9981]))
    selected=rng.choice(eligible,min(count,len(eligible)),replace=False)
    rows=[]
    for u in selected:
        lo,hi=core.indptr[u:u+2];ids=core.indices[lo:hi]
        n=min(6,len(ids)//2);chosen=rng.choice(len(ids),2*n,replace=False);pairs=chosen.reshape(-1,2)
        aa,bb=pairs.T;w=raw[lo:hi].astype(float);g=gate[lo:hi].astype(float)
        amount=.25*np.minimum.reduce([w[aa]-.25,w[bb]-.25,2.5-w[aa],2.5-w[bb]]).clip(min=0)
        seen=d.train[u].indices;rel=d.val[u].indices
        probe=d.probe[u].indices[:4];neg=rng.choice(np.setdiff1d(np.arange(model.ni),seen),len(probe),replace=True)
        values,grad=transfer_table(msg[ids],w,g,bg[u],item[probe]-item[neg],pairs,amount,model.local_scale)
        phi=exact_shapley(values,n)
        def score(weights):
            eff=1+g*(weights-1)
            user=bg[u]+model.local_scale*np.average(msg[ids],axis=0,weights=eff)
            return ndcg(user@item.T,seen,rel,a.k)
        base=score(w)
        for name,credit in (("shapley",phi),("gradient",grad),("singleton",values[1<<np.arange(n)]-values[0]),("random",rng.normal(size=n)),("inverse",-phi)):
            norm=max(np.sqrt(np.mean(credit**2)),1e-10)
            change=amount*np.tanh(credit/norm)*min(a.kappa,1.)*.65
            proposed=w.copy();proposed[aa]+=change;proposed[bb]-=change
            rows.append(dict(user=int(u),arm=name,base_ndcg=base,ndcg_delta=score(proposed)-base,
                             absolute_transfer=float(np.abs(change).sum()),efficiency=float(abs(phi.sum()-(values[-1]-values[0])))))
    pd.DataFrame(rows).to_csv(path/"transfer_fidelity.csv",index=False)
    summary=pd.DataFrame(rows).groupby("arm").ndcg_delta.agg(["mean","std","count"]).to_dict("index") if rows else {}
    # pandas returns NaN for singleton standard deviation; JSON remains strict.
    summary={k:{kk:(float(vv) if np.isfinite(vv) else None) for kk,vv in v.items()} for k,v in summary.items()}
    save_json(path/"transfer_audit.json",dict(users=len(selected),checkpoint_sha256=complete["checkpoint_sha256"],
              ndcg_replay=metrics["ndcg"],top_exact=bool(np.array_equal(saved["top"],replay["top"])),directional=summary,
              scope="Conditional transfer at validation-selected checkpoint; no test evaluation or tuning; not whole-graph attribution."))
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path");p.add_argument("--users",type=int,default=256);a=p.parse_args();audit(a.path,a.users)
