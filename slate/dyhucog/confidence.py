"""Train-only cross-fitted collaborative confidence for protected DyHuCoG.

No Shapley score is used to compute these learning weights. Teacher training
and valuation use only core interactions; held-out user rows never fit teachers.
"""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from .svv_control import DAE,train,item_weights
from .svv_v3 import rank_weights

POLICIES=("base","uniform","random","singleton","loss","knn","ease")
MAX_ITEMS=5000

def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_hashes():
    root=Path(__file__).parent
    return {n:hash_file(root/n) for n in ("confidence.py","svv_control.py","svv_v3.py","data.py")}

def soft_weights(credit,count,alpha):
    # Exact mass-matched budget with deterministic stable ties.
    result=np.ones(len(credit),np.float32)
    if count:result[np.argsort(credit,kind="stable")[:count]]=1-alpha
    return result

def signals(model,ids):
    """Singleton reconstruction and leave-self-out prediction confidence.

    Both evaluate the same fixed observed target set; logit sigmoid is
    a confidence score, not calibrated probability. No query label used.
    """
    enc=model.encoder.weight.detach().cpu().numpy().T
    dec=model.decoder.weight.detach().cpu().numpy()
    b=model.encoder.bias.detach().cpu().numpy()
    db=model.decoder.bias.detach().cpu().numpy()
    h=enc[ids];di=dec[ids];bias=db[ids]
    full=b+h.sum(0)
    loo=np.einsum("ij,ij->i",np.tanh(full-h),di)+bias
    loss=expit(loo)
    # Each interaction alone predicts the observed set (minus empty utility).
    empty=expit(np.tanh(b)@di.T+bias).mean()
    singleton=np.concatenate([expit(np.tanh(b+h[i:i+128])@di.T+bias).mean(1)-empty for i in range(0,len(h),128)])
    return singleton,loss

def build(d,path,seed,threads=4,device="cpu",epochs=12,hidden=200,alpha=.5,fraction=.2):
    if d.shape[1]>MAX_ITEMS:raise ValueError("Exact cross-fit EASE teacher currently supports <=5000 items; use a separately validated sparse teacher for larger catalogues")
    if not 0<alpha<1 or not 0<fraction<.5 or epochs<1 or hidden<1:raise ValueError("Invalid confidence budget")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    manifest=dict(split=d.fingerprint,source=source_hashes(),seed=seed,epochs=epochs,hidden=hidden,alpha=alpha,fraction=fraction,device=str(device),threads=threads,core=d.core.nnz)
    meta=path.with_suffix(".json")
    if path.exists() or meta.exists():
        if not (path.exists() and meta.exists()):raise RuntimeError("Incomplete teacher cache; use a new path or remove incomplete cache")
        m=json.loads(meta.read_text())
        if m["declaration"]!=manifest or m["sha256"]!=hash_file(path):raise ValueError("Confidence cache provenance mismatch")
        return m
    torch.set_num_threads(threads);dev=torch.device(device)
    rng=np.random.default_rng(seed);folds=np.array_split(rng.permutation(d.shape[0]),2)
    if min(map(len,folds))<1:raise ValueError("Crossfit requires two nonempty user folds")
    weights={name:np.ones(d.core.nnz,np.float32) for name in POLICIES}
    fold_ids=np.empty(d.shape[0],np.int8);st=time.perf_counter()
    for fold,held in enumerate(folds):
        fit_ids=np.setdiff1d(np.arange(d.shape[0]),held)
        core=d.core[fit_ids]
        torch.manual_seed(seed+fold+1)
        dae=DAE(d.shape[1],hidden,"multdae").to(dev)
        train(dae,core,epochs,256,seed+fold+11,dev)
        dae.eval()
        # Keep the teacher on CPU for NumPy evaluation.
        dae=dae.cpu()
        kw=item_weights(core,"itemknn");ew=item_weights(core,"ease")
        fold_ids[held]=fold
        for u in held:
            a,b=d.core.indptr[u:u+2];ids=d.core.indices[a:b];n=len(ids)
            if n<2:continue
            count=min(n-1,max(1,int(fraction*n)))
            singleton,loss=signals(dae,ids)
            knn=np.asarray(kw[ids][:,ids].sum(0)).ravel()
            ease=ew[np.ix_(ids,ids)].sum(0)
            base=np.mean([rank_weights(x) for x in (singleton,loss,knn,ease)],axis=0)
            c=dict(base=base,singleton=singleton,loss=loss,knn=knn,ease=ease,random=np.random.default_rng(np.random.SeedSequence([seed,int(u),17])).normal(size=n))
            for name,v in c.items():weights[name][a:b]=soft_weights(v,count,alpha)
            weights["uniform"][a:b]=1-alpha*count/n
        del dae,kw,ew
        print(f"Confidence fold {fold+1}/2 complete: {len(held)} held-out users",flush=True)
    masses=np.add.reduceat(weights["uniform"],d.core.indptr[:-1])
    for name,w in weights.items():
        assert np.isfinite(w).all() and np.all(w>0) and np.all(w<=1)
        np.testing.assert_allclose(np.add.reduceat(w,d.core.indptr[:-1]),masses,rtol=1e-6,atol=1e-5)
    tmp=path.with_suffix(".partial.npz");np.savez_compressed(tmp,**weights,fold_ids=fold_ids);tmp.replace(path)
    m=dict(declaration=manifest,sha256=hash_file(path),seconds=time.perf_counter()-st,
           summary={k:dict(mean=float(v.mean()),std=float(v.std()),min=float(v.min()),max=float(v.max())) for k,v in weights.items()})
    tmp=meta.with_suffix(".partial.json");tmp.write_text(json.dumps(m,indent=2));tmp.replace(meta)
    print(json.dumps(m,indent=2),flush=True);return m

def read_weights(d,path,policy):
    if policy not in POLICIES:raise ValueError("Unknown confidence policy")
    path=Path(path);m=json.loads(path.with_suffix(".json").read_text())
    if m["sha256"]!=hash_file(path) or m["declaration"]["split"]!=d.fingerprint or m["declaration"]["source"]!=source_hashes():raise ValueError("Confidence file provenance mismatch")
    with np.load(path) as f:w=f[policy].copy()
    if w.shape!=(d.core.nnz,) or not np.all(np.isfinite(w)&(w>0)&(w<=1)):raise ValueError("Invalid confidence weights")
    return w,m
