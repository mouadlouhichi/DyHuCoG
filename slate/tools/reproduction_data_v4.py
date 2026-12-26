"""Protocol-explicit split adapter for V4. Exact historical replay requires
the original, verified ID-aligned split; reconstructed splits are not parity."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import scipy.sparse as sp
from dyhucog.data import Data,csr,movielens,movielens10m,amazon,synthetic
from dyhucog.download import ensure_dataset
from dyhucog.released import load_released

def imported(path):
    p=Path(path)
    def matrix(name):
        m=sp.load_npz(p/(name+".npz")).tocsr()
        m.sum_duplicates();m.eliminate_zeros();m.sort_indices()
        if not np.isfinite(m.data).all() or not np.all(m.data==1):
            raise ValueError("binary input required: "+name)
        return m.astype(np.float32)
    tr,va,te=[matrix(n) for n in ("train","validation","test")]
    im=matrix("item_meta");um=matrix("user_meta")
    uid=np.load(p/"user_ids.npy",allow_pickle=False);iid=np.load(p/"item_ids.npy",allow_pickle=False)
    if len(uid)!=tr.shape[0] or len(iid)!=tr.shape[1] or len(np.unique(uid))!=len(uid) or len(np.unique(iid))!=len(iid):
        raise ValueError("invalid original ID alignment")
    return Data(tr,sp.csr_matrix(tr.shape,dtype=np.float32),va,te,im,um,uid,iid,
                "imported-original-split-unverified-provenance").validate()

def original(a):
    if a.dataset=="ihgcl":return load_released(a.data,split_seed=a.split_seed,view_mode="topk")
    if a.dataset=="external":return imported(a.data)
    if a.dataset in ("hpcf-ml10m","hpcf-amazon"):
        from tools.hpcf_release_v4 import load_verified
        return load_verified(a.dataset.split("-",1)[1],a.data)
    if a.dataset=="ml1m-historical":
        import hashlib
        p=Path(a.data);p.mkdir(parents=True,exist_ok=True)
        f=p/"ml-1m.zip";ensure_dataset("ml1m",f)
        with f.open("rb") as h:
            if hashlib.file_digest(h,"sha256").hexdigest()!="a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20":
                raise ValueError("Historical ML1M archive hash mismatch")
        d=movielens(f,a.split_seed,4,"temporal")
        return replace(d,protocol="recovered-2026-temporal-70/10/20-rating4-not-original-paper-parity")
    if a.dataset=="synthetic":return synthetic(a.split_seed)
    if a.dataset=="amazon":return amazon(a.data,a.split_seed)
    if a.dataset in ("ml1m","ml10m"):
        p=Path(a.data);p.mkdir(parents=True,exist_ok=True)
        f=p/("ml-1m.zip" if a.dataset=="ml1m" else "ml-10m.zip")
        ensure_dataset(a.dataset,f)
        d=(movielens if a.dataset=="ml1m" else movielens10m)(f,a.split_seed,4,"random")
        # Reconstruct a 60/20/20-like per-user split from the binary union.
        # This is NOT the original random_testsize implementation.
        all_items=d.core+d.probe+d.val+d.test
        rng=np.random.default_rng(a.split_seed)
        parts=[([],[]) for _ in range(3)]
        for u in range(d.shape[0]):
            ids=rng.permutation(all_items[u].indices)
            n=len(ids);nv=max(1,n//5);nt=max(1,n//5)
            for (rr,cc),x in zip(parts,(ids[nv+nt:],ids[:nv],ids[nv:nv+nt])):
                rr.extend([u]*len(x));cc.extend(x)
        tr,va,te=[csr(r,c,d.shape) for r,c in parts]
        return replace(d,core=tr,probe=sp.csr_matrix(tr.shape,dtype=np.float32),val=va,test=te,
                       protocol=f"{a.dataset}-rating4-reconstructed-per-user-60/20/20-not-paper-parity").validate()
    raise ValueError(a.dataset)

def data_for(a):
    d=original(a)
    # Independent internal tuning and calibration subsets of the outer training
    # portion. Keep the same split across model seeds. Never use outer val/test
    # to construct a graph or choose the training schedule.
    tr=d.core+d.probe
    rng=np.random.default_rng(a.split_seed+31)
    parts=[([],[]) for _ in range(3)]
    for u in range(d.shape[0]):
        ids=rng.permutation(tr[u].indices)
        n=len(ids);nprobe=min(max(1,n//10),max(0,n-2));ntune=min(max(1,n//10),max(0,n-nprobe-1))
        if n<3:nprobe=ntune=0
        for (r,c),x in zip(parts,(ids[nprobe+ntune:],ids[:nprobe],ids[nprobe:nprobe+ntune])):
            r.extend([u]*len(x));c.extend(x)
    core,probe,tune=[csr(r,c,d.shape) for r,c in parts]
    assert (core+probe+tune!=tr).nnz==0
    if not probe.nnz or not tune.nnz:raise ValueError("empty internal split")
    training=replace(d,core=core,probe=probe,val=tune).validate()
    assessment=replace(d,core=core,probe=probe+tune).validate()
    return training,assessment
