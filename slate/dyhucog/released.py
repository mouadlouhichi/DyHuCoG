"""Pinned public IHGCL benchmark data; no upstream Python code imported.
Graph provenance audit is diagnostic, not a proof of historical non-exposure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request,urlopen
from zipfile import ZipFile
import numpy as np
import scipy.sparse as sp
from .data import Data,csr
from .download import ensure_dataset

REVISION="e99132f3de5a279567d6985ea5357fb10b80a0bb"
URL=f"https://raw.githubusercontent.com/wangyu0627/IHGCL/{REVISION}/data/movielens-1m/"
BLOBS={
    "train.txt":"3d95ec3506b8f905b8a4aefcff03d9e8b28d3419",
    "test.txt":"ae550f1adf11c3d34b962b2cfd0c72be201ca862",
    "pre_A.npz":"36f2ad3a3d8f3ba603f58b03402f3d3004fa02a0",
    "umu_processed.npz":"1e30cac53a5470caeef954cee829c331670454b8",
    "uou_processed.npz":"ddbecc2b7827d0e41d6198c1a26abaa66f34533b",
    "mum_processed.npz":"ec6f1fd5369a752360b7f625b50876b13b53a74e",
    "mgm_processed.npz":"aa60c1f1bacb19cc91918413f6a4904fafe1a4b8",
}
def blob_sha(path):
    b=Path(path).read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()

def download(path,name):
    p=Path(path)/name
    if p.is_file() and blob_sha(p)==BLOBS[name]:return p
    p.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as out:
                tmp=Path(out.name)
                with urlopen(Request(URL+name,headers={"User-Agent":"DyHuCoG-reproduction"}),timeout=120) as src:
                    shutil.copyfileobj(src,out)
            if blob_sha(tmp)!=BLOBS[name]:raise ValueError("Git blob checksum mismatch: "+name)
            tmp.replace(p);print("Verified",name,flush=True);return p
        except (OSError,ValueError):
            if attempt==2:raise
            time.sleep(2**attempt)
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)

def ensure_released(path=None,graphs=False):
    path=Path(path or "data/ihgcl-ml1m").resolve()
    for name in BLOBS if graphs else ("train.txt","test.txt"):download(path,name)
    ensure_dataset("ml1m",path/"ml-1m.zip")
    return path

def read_pairs(path):
    rr=[];cc=[]
    for line in Path(path).read_text().splitlines():
        a=list(map(int,line.split()))
        if not a:continue
        if min(a)<0:raise ValueError("negative released IDs")
        rr.extend([a[0]]*(len(a)-1));cc.extend(a[1:])
    return np.asarray(rr,np.int64),np.asarray(cc,np.int64)

def read_release(path):
    path=Path(path);a=read_pairs(path/"train.txt");b=read_pairs(path/"test.txt")
    shape=tuple(int(max(x.max(),y.max())+1) for x,y in zip(a,b))
    tr=csr(*a,shape);te=csr(*b,shape)
    if tr.nnz!=len(a[0]) or te.nnz!=len(b[0]) or tr.multiply(te).nnz:
        raise ValueError("duplicate or overlapping released interactions")
    return tr,te

def aligned_metadata(path,tr,te):
    # Verify raw-ID offset using the ENTIRE released interaction union.
    # Metadata is never guessed from sorted ID lists or item degree.
    with ZipFile(Path(path)/"ml-1m.zip") as z:
        def read(name):return z.read("ml-1m/"+name).decode("latin1").splitlines()
        raw=np.array([list(map(int,x.split("::"))) for x in read("ratings.dat")])
        movies={int(x[0]):x[2].split("|") for x in map(lambda l:l.split("::"),read("movies.dat"))}
        users={int(x[0]):[x[3]] for x in map(lambda l:l.split("::"),read("users.dat"))}
    union=tr+te
    matches=[]
    for du in (0,1):
        for di in (0,1):
            u=raw[:,0]-du;i=raw[:,1]-di
            if min(u.min(),i.min())<0 or u.max()>=tr.shape[0] or i.max()>=tr.shape[1]:continue
            candidate=csr(u,i,tr.shape)
            if candidate.nnz==union.nnz and (candidate!=union).nnz==0:matches.append((du,di))
    if len(matches)!=1:
        raise ValueError("Released IDs cannot be uniquely aligned to raw ratings by verified offsets. Supply/implement an audited mapping; never guess metadata.")
    du,di=matches[0]
    def features(ids,lookup):
        labels=sorted({v for n in ids for v in lookup.get(int(n),[])})
        ix={v:j for j,v in enumerate(labels)}
        rows=[];cols=[]
        for j,n in enumerate(ids):
            for v in lookup.get(int(n),[]):rows.append(j);cols.append(ix[v])
        return csr(rows,cols,(len(ids),len(labels)))
    uid=np.arange(tr.shape[0])+du;iid=np.arange(tr.shape[1])+di
    return features(iid,movies),features(uid,users),uid,iid,{"user_offset":du,"item_offset":di,"raw_interactions":len(raw),"exact_union_match":True}

def split_release(tr,te,im,um,uid,iid,seed=20261205,fixed=False,probe_fraction=.10,val_fraction=.125):
    # Keep released test exactly; inner split depends on fixed split seed, never model seed.
    if fixed:
        empty=sp.csr_matrix(tr.shape,dtype=np.float32)
        return Data(tr,empty.copy(),empty.copy(),te,im,um,uid,iid,"ihgcl-released-fixed-budget").validate()
    rng=np.random.default_rng(seed);parts=[([],[]) for _ in range(3)]
    for u in range(tr.shape[0]):
        x=tr[u].indices.copy();rng.shuffle(x)
        if len(x)<3:raise ValueError("insufficient released training history for disjoint probes")
        nv=min(max(1,int(len(x)*val_fraction)),len(x)-2)
        npb=min(max(1,int((len(x)-nv)*probe_fraction)),len(x)-nv-1)
        for (rr,cc),v in zip(parts,(x[nv+npb:],x[nv:nv+npb],x[:nv])):
            rr.extend([u]*len(v));cc.extend(v)
    d=Data(*(csr(*p,tr.shape) for p in parts),te,im,um,uid,iid,"ihgcl-released-inner-val-probe").validate()
    if (d.core+d.probe+d.val!=tr).nnz:raise AssertionError("released training reconstruction failed")
    return d

def load_released(path,fixed=False,split_seed=20261205,view_mode="factorized",dense=False):
    path=ensure_released(path)
    tr,te=read_release(path);im,um,uid,iid,_=aligned_metadata(path,tr,te)
    if dense and fixed:raise ValueError("Dense bridge requires inner validation and probes")
    d=split_release(tr,te,im,um,uid,iid,split_seed,fixed,
                    probe_fraction=.05 if dense else .10,val_fraction=.05 if dense else .125)
    if dense:d.protocol="ihgcl-released-dense-inner-val-probe"
    if view_mode=="released":
        if not fixed:raise ValueError("Released precomputed graphs cannot be used with inner validation/probe")
        checked=audit_release(path,path/"graph_support_audit.json",True)
        if not checked["all_released_graphs_supported"]:
            raise ValueError("Released graph support audit failed. Use train-only factorized or binary mode; see graph_support_audit.json.")
        d.released_views=tuple(support(sp.load_npz(path/(n+"_processed.npz"))) for n in ("umu","uou","mum","mgm"))
    return d

def support(a):
    a=a.tocsr(copy=True);a.eliminate_zeros();a.data[:]=1;return a

def support_audit(graph,factor_train,factor_full,chunk=128):
    # Only materialize row blocks, never a dense n x n co-occurrence matrix.
    graph=support(graph)
    if graph.shape!=(factor_train.shape[0],)*2:raise ValueError("released graph shape mismatch")
    n=graph.shape[0];train_only=full_only=unknown=0
    for k in range(0,n,chunk):
        g=graph[k:k+chunk]
        a=support(factor_train[k:k+chunk]@factor_train.T)
        b=support(factor_full[k:k+chunk]@factor_full.T)
        tr=g.multiply(a).nnz;fu=g.multiply(b).nnz
        train_only+=tr;full_only+=fu-tr;unknown+=g.nnz-fu
    return dict(edges=graph.nnz,supported_by_train=train_only,
                supported_only_by_full_interactions=full_only,unsupported_even_by_full=unknown,
                safe_train_support=(full_only+unknown==0))

def audit_release(path,out,graphs=True):
    path=ensure_released(path,graphs=graphs)
    tr,te=read_release(path);im,um,uid,iid,alignment=aligned_metadata(path,tr,te);full=tr+te
    result=dict(upstream_revision=REVISION,files={n:blob_sha(path/n) for n in BLOBS if (path/n).is_file()},
                shape=list(tr.shape),train=tr.nnz,test=te.nnz,alignment=alignment,graphs={})
    if graphs:
        cached=sp.load_npz(path/"pre_A.npz").tocsr()
        if not np.isfinite(cached.data).all():raise ValueError("Nonfinite released collaborative weights")
        a=support(cached)
        train_block=support(sp.bmat([[None,tr],[tr.T,None]],format="csr"))
        test_block=support(sp.bmat([[None,te],[te.T,None]],format="csr"))
        if a.shape!=train_block.shape:raise ValueError("pre_A shape mismatch")
        degree=np.asarray(train_block.sum(1)).ravel().astype(np.float64)
        inv=np.divide(1,np.sqrt(degree),out=np.zeros_like(degree),where=degree>0)
        expected=sp.diags(inv)@train_block@sp.diags(inv)
        delta=(cached-expected).tocsr()
        max_error=float(np.max(np.abs(delta.data),initial=0.))
        result["adjacency"]=dict(edges=a.nnz,train_edges=a.multiply(train_block).nnz,
                                 missing_train_edges=train_block.nnz-a.multiply(train_block).nnz,
                                 normalized_max_abs_error=max_error,
                                 heldout_test_edges=a.multiply(test_block).nnz,
                                 other_edges=a.nnz-a.multiply(train_block).nnz-a.multiply(test_block).nnz)
        for n,x,y in (("umu",tr,full),("mum",tr.T.tocsr(),full.T.tocsr()),("uou",um,um),("mgm",im,im)):
            result["graphs"][n]=support_audit(sp.load_npz(path/(n+"_processed.npz")),x,y)
        result["all_released_graphs_supported"]=all(x["safe_train_support"] for x in result["graphs"].values()) and result["adjacency"]["heldout_test_edges"]==0 and result["adjacency"]["other_edges"]==0 and result["adjacency"]["missing_train_edges"]==0 and max_error<=1e-6
    result["scope"]="Support audit detects edges that require held-out interactions under the declared meta-path; it cannot establish selection, preprocessing or historical non-exposure. Main experiments rebuild from core."
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ihgcl-ml1m");p.add_argument("--out",default="runs/ihgcl_release_audit.json");p.add_argument("--no-graphs",action="store_true");a=p.parse_args()
    audit_release(a.data,a.out,not a.no_graphs)
