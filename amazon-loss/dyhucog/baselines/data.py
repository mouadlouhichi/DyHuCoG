from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import hashlib
import zipfile
import numpy as np
import scipy.sparse as sp

def csr(rows, cols, shape):
    x = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=shape)
    x.data[:] = 1
    x.sort_indices()
    return x

def digest(*matrices):
    h = hashlib.sha256()
    for m in matrices:
        for a in (np.asarray(m.shape, dtype=np.int64), m.indptr.astype(np.int64), m.indices.astype(np.int64)):
            h.update(a.tobytes())
    return h.hexdigest()

@dataclass
class Data:
    core: sp.csr_matrix
    probe: sp.csr_matrix
    val: sp.csr_matrix
    test: sp.csr_matrix
    item_meta: sp.csr_matrix
    user_meta: sp.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    protocol: str
    @property
    def shape(self): return self.core.shape
    @cached_property
    def train(self): return self.core + self.probe
    @property
    def fingerprint(self): return digest(self.core, self.probe, self.val, self.test, self.item_meta, self.user_meta)
    def validate(self):
        for i,a in enumerate((self.core,self.probe,self.val,self.test)):
            assert a.shape == self.shape
            for b in (self.core,self.probe,self.val,self.test)[i+1:]:
                assert not a.multiply(b).nnz, "split leakage"
        assert self.item_meta.shape[0] == self.shape[1]
        assert self.user_meta.shape[0] == self.shape[0]
        assert np.all(np.diff(self.core.indptr)>0)
        assert np.all(np.diff(self.train.indptr)<self.shape[1])
        return self

def movielens(path, seed=42, min_rating=4, protocol="temporal"):
    path=Path(path)
    if protocol not in ("temporal","random"): raise ValueError(protocol)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        def read(suffix):
            return z.read(next(n for n in names if n.endswith(suffix))).decode("latin1").splitlines()
        small=any(n.endswith("u.data") for n in names)
        if small:
            raw=[tuple(map(int,l.split())) for l in read("u.data")]
            movies=[l.split("|") for l in read("u.item")]
            im={int(l[0]):[str(i) for i,x in enumerate(l[5:]) if x=="1"] for l in movies}
            um={int(l[0]):[l[3]] for l in (x.split("|") for x in read("u.user"))}
        else:
            raw=[tuple(map(int,l.split("::"))) for l in read("ratings.dat")]
            im={int(l[0]):l[2].split("|") for l in (x.split("::") for x in read("movies.dat"))}
            um={int(l[0]):[l[3]] for l in (x.split("::") for x in read("users.dat"))}
    grouped={}
    for u,i,r,t in raw:
        if r>=min_rating: grouped.setdefault(u,{})[i]=t
    grouped={u:v for u,v in grouped.items() if len(v)>=5}
    users=np.array(sorted(grouped))
    items=np.array(sorted({i for v in grouped.values() for i in v}))
    lookup={i:j for j,i in enumerate(items)}
    shape=(len(users),len(items)); rng=np.random.default_rng(seed)
    splits=[([],[]) for _ in range(4)]
    for uid,u in enumerate(users):
        seq=np.array([lookup[i] for i,t in sorted(grouped[u].items(),key=lambda x:(x[1],x[0]))])
        if protocol=="random": rng.shuffle(seq)
        n=len(seq); nt=max(1,int(n*.2)); nv=max(1,int(n*.1)); tr=seq[:n-nt-nv]
        # Training-only disjoint attribution probes. Keep >=2 graph interactions where possible.
        npb=min(max(1,int(len(tr)*.1)),len(tr)-2)
        if npb>0:
            pr=tr[-npb:]; co=tr[:-npb]
        else: pr=tr[:0]; co=tr
        for (rr,cc),ss in zip(splits,(co,pr,seq[n-nt-nv:n-nt],seq[n-nt:])):
            rr.extend([uid]*len(ss)); cc.extend(ss)
    def meta(ids, mapping):
        keys=sorted({k for i in ids for k in mapping.get(i,[])})
        ix={k:j for j,k in enumerate(keys)}
        pairs=[(j,ix[k]) for j,i in enumerate(ids) for k in mapping.get(i,[])]
        rr,cc=zip(*pairs) if pairs else ([],[])
        return csr(rr,cc,(len(ids),len(keys)))
    return Data(*(csr(r,c,shape) for r,c in splits),meta(items,im),meta(users,um),users,items,
                f"ml-{protocol}-70/10/20-rating>={min_rating}-train-probe").validate()

def movielens10m(path,seed=42,min_rating=4,protocol="temporal"):
    """Large archive, half-star ratings, no user demographics. Chunked numeric storage."""
    if protocol not in ("temporal","random"):raise ValueError(protocol)
    dtype=np.dtype([("u","i4"),("i","i4"),("r","f4"),("t","i8")])
    import itertools
    chunks=[]
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        with z.open(next(n for n in names if n.endswith("/ratings.dat"))) as raw:
            while True:
                lines=list(itertools.islice(raw,100000))
                if not lines:break
                def parse(line):
                    u,i,r,t=line.split(b"::")
                    return int(u),int(i),float(r),int(t)
                a=np.fromiter((parse(l) for l in lines),dtype=dtype,count=len(lines))
                chunks.append(a[a["r"]>=min_rating])
        movies={}
        for line in z.read(next(n for n in names if n.endswith("/movies.dat"))).decode("utf-8",errors="replace").splitlines():
            i,_,genres=line.split("::",2)
            movies[int(i)]=genres.split("|")
    a=np.concatenate(chunks);del chunks
    if not len(a):raise ValueError("No qualifying ratings")
    # Last timestamp wins if duplicate IDs occur; official dataset is unique.
    a.sort(order=["u","i","t"])
    keep=np.r_[(a["u"][1:]!=a["u"][:-1])|(a["i"][1:]!=a["i"][:-1]),True]
    a=a[keep]
    users,counts=np.unique(a["u"],return_counts=True)
    good=users[counts>=5];a=a[np.isin(a["u"],good)]
    if not len(a):raise ValueError("No eligible users")
    users,counts=np.unique(a["u"],return_counts=True);items=np.unique(a["i"])
    shape=(len(users),len(items));u=np.repeat(np.arange(len(users),dtype=np.int32),counts)
    i=np.searchsorted(items,a["i"]).astype(np.int32)
    ends=np.r_[0,np.cumsum(counts)];labels=np.empty(len(a),np.int8)
    rng=np.random.default_rng(seed)
    for j,(lo,hi) in enumerate(zip(ends[:-1],ends[1:])):
        ix=np.arange(lo,hi)
        if protocol=="random":rng.shuffle(ix)
        else:ix=ix[np.lexsort((i[ix],a["t"][ix]))]
        n=hi-lo;nt=max(1,int(n*.2));nv=max(1,int(n*.1));tr=n-nt-nv
        npb=min(max(1,int(tr*.1)),tr-2)
        labels[ix[:tr-npb]]=0;labels[ix[tr-npb:tr]]=1;labels[ix[tr:tr+nv]]=2;labels[ix[tr+nv:]]=3
    matrices=[csr(u[labels==k],i[labels==k],shape) for k in range(4)]
    genres=sorted({g for item in items for g in movies.get(int(item),[])})
    keys={g:j for j,g in enumerate(genres)}
    pairs=[(j,keys[g]) for j,item in enumerate(items) for g in movies.get(int(item),[])]
    rr,cc=zip(*pairs) if pairs else ([],[])
    meta=csr(rr,cc,(len(items),len(genres)))
    return Data(*matrices,meta,sp.csr_matrix((len(users),0),dtype=np.float32),users,items,
                f"ml10m-{protocol}-70/10/20-rating>={min_rating}-train-probe").validate()

def amazon(path, seed=42):
    # Released binary train.txt/test.txt, one user and a list of item IDs per line.
    path=Path(path); rng=np.random.default_rng(seed)
    def read(name):
        out={}
        for line in (path/name).read_text().splitlines():
            a=list(map(int,line.split()))
            if len(a)>1: out.setdefault(a[0],set()).update(a[1:])
        return out
    tr,te=read("train.txt"),read("test.txt")
    if any(tr[u]&te.get(u,set()) for u in tr): raise ValueError("released split overlaps")
    users=np.array(sorted(u for u in tr if len(tr[u])>=4 and te.get(u)))
    items=np.array(sorted({i for u in users for i in tr[u]|te[u]}))
    ix={i:j for j,i in enumerate(items)}
    shape=(len(users),len(items)); splits=[([],[]) for _ in range(4)]
    for j,u in enumerate(users):
        seq=np.array(sorted(tr[u]));rng.shuffle(seq)
        nv=max(1,int(.125*len(seq))); npb=min(max(1,int(.1*len(seq))),len(seq)-nv-2)
        co=seq[:len(seq)-nv-npb]; pr=seq[len(co):len(seq)-nv]; va=seq[-nv:]
        for (rr,cc),ss in zip(splits,(co,pr,va,sorted(te[u]))):
            rr.extend([j]*len(ss));cc.extend(ix[i] for i in ss)
    return Data(*(csr(r,c,shape) for r,c in splits),sp.csr_matrix((shape[1],0)),sp.csr_matrix((shape[0],0)),users,items,"amazon-released-test-train-val-probe").validate()

def synthetic(seed=42):
    rng=np.random.default_rng(seed); u,i=32,48
    parts=[([],[]) for _ in range(4)]
    for a in range(u):
        ids=rng.choice(i,12,replace=False)
        for (r,c),v in zip(parts,(ids[:7],ids[7:8],ids[8:10],ids[10:])):
            r.extend([a]*len(v));c.extend(v)
    return Data(*(csr(r,c,(u,i)) for r,c in parts),csr(np.arange(i),np.arange(i)%6,(i,6)),
                csr(np.arange(u),np.arange(u)%4,(u,4)),np.arange(u),np.arange(i),"synthetic").validate()

def triples(data,rng):
    a=data.core; seen=data.train
    u=np.repeat(np.arange(a.shape[0]),np.diff(a.indptr)); p=a.indices.copy()
    n=rng.integers(a.shape[1],size=len(p))
    bad=np.asarray(seen[u,n]).ravel()>0
    while bad.any():
        n[bad]=rng.integers(a.shape[1],size=int(bad.sum()))
        ix=np.flatnonzero(bad)
        bad[ix]=np.asarray(seen[u[ix],n[ix]]).ravel()>0
    order=rng.permutation(len(u))
    return u[order],p[order],n[order]
