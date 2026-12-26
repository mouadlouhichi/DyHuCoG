"""Explicit data inputs and verified chronological MovieLens preparation."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np
from scipy import sparse

ML1M_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"

def prepare_movielens(archive, output):
    archive, output = Path(archive), Path(output)
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != ML1M_SHA256:
            raise ValueError("Use the original MovieLens-1M archive.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    with ZipFile(archive) as z:
        with z.open("ml-1m/ratings.dat") as f:
            events=np.array([line.split(b"::") for line in f], dtype=np.int64)
        with z.open("ml-1m/movies.dat") as f:
            movies={int(i):g.split("|") for i,_,g in (line.decode("latin1").strip().split("::") for line in f)}
    events=events[events[:,2]>=4]
    counts=np.bincount(events[:,0])
    events=events[counts[events[:,0]]>=5]
    events=events[np.lexsort((events[:,1],events[:,3],events[:,0]))]
    user_ids,users,counts=np.unique(events[:,0],return_inverse=True,return_counts=True)
    item_ids=np.array(sorted(movies),dtype=np.int64)
    items=np.searchsorted(item_ids,events[:,1])
    assert np.array_equal(item_ids[items],events[:,1])
    rank=np.arange(len(users))-np.repeat(np.cumsum(counts)-counts,counts)
    ts=counts-np.maximum(1,counts//5)
    vs=ts-np.maximum(1,counts//10)
    split=(rank>=vs[users]).astype(int)+(rank>=ts[users])
    output.mkdir(parents=True,exist_ok=True)
    for i,name in enumerate(("train","validation","test")):
        keep=split==i
        m=sparse.csr_matrix((np.ones(keep.sum(),np.float32),(users[keep],items[keep])),shape=(len(user_ids),len(item_ids)))
        sparse.save_npz(output/(name+".npz"),m)
    vocabulary=sorted({g for item in item_ids for g in movies[item]})
    meta=np.asarray([[g in movies[item] for g in vocabulary] for item in item_ids],np.float32)
    np.save(output/"context.npy",meta)
    np.save(output/"user_ids.npy",user_ids)
    np.save(output/"item_ids.npy",item_ids)

def load(folder,dataset):
    folder=Path(folder)
    matrices=[]
    for name in ("train","validation","test"):
        m=sparse.load_npz(folder/(name+".npz")).tocsr().astype(np.float32)
        m.sum_duplicates();m.eliminate_zeros();m.sort_indices()
        if not np.isfinite(m.data).all() or np.any(m.data<0):
            raise ValueError("Invalid interactions")
        m.data[:]=1
        matrices.append(m)
    train,val,test=matrices
    if not train.shape==val.shape==test.shape or train.multiply(val).nnz or train.multiply(test).nnz or val.multiply(test).nnz:
        raise ValueError("Splits must be aligned and disjoint.")
    if (folder/"context.npy").is_file():
        context=np.load(folder/"context.npy",allow_pickle=False).astype(np.float32)
    elif dataset=="amazon":
        degree=train.getnnz(axis=0)
        bins=np.minimum(np.floor(np.log2(degree+1)).astype(int),15)
        context=np.eye(16,dtype=np.float32)[bins]
        context[degree==0]=0
    else:
        raise FileNotFoundError("Aligned context.npy is required for MovieLens.")
    if context.ndim!=2 or context.shape[0]!=train.shape[1] or not np.isfinite(context).all() or np.any(context<0):
        raise ValueError("Invalid item context geometry")
    return train,val,test,context

def fingerprint(*values):
    h=hashlib.sha256()
    for x in values:
        arrays=(np.asarray(x.shape),x.indptr,x.indices,x.data) if sparse.issparse(x) else (np.asarray(x.shape),x)
        for a in arrays:
            h.update(np.ascontiguousarray(a))
    return h.hexdigest()

AMAZON_SHA256="4eef98de29004f373ffa9d1ea352816505c90b81c7b9390529e884413643b78e"
AMAZON_PAYLOADS={
 "trnMat.pkl":"1edd2a596f6990d251e0872dd3217f74ee9ecdfd1636fba516e40c8d892b99be",
 "valMat.pkl":"02d479710d69b8d2c09594889b73f91515efd8cae72d7c641cc0985f1ec8b344",
 "tstMat.pkl":"8d6166faec027053cf1b086145d5b32a9d755d07a420e91fe4df19be47e37e84"}
REFERENCE_COUNTS={"ml1m":(6034,3883,407809,54854,112609,6034),
                  "amazon":(78578,77801,2240156,320023,640045,77259)}
def reference_data(archive,dataset):
    """Always reconstruct the reference from the hash-locked source, never arbitrary NPZ."""
    from tempfile import TemporaryDirectory
    archive=Path(archive)
    expected=ML1M_SHA256 if dataset=="ml1m" else AMAZON_SHA256
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError("Wrong reference archive")
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        if dataset=="ml1m":
            prepare_movielens(archive,folder)
        else:
            import pickletools, subprocess, shutil
            if not shutil.which("unrar"):
                raise RuntimeError("Install unrar before loading the pinned Amazon archive")
            mats={}
            for name in AMAZON_PAYLOADS:
                raw=subprocess.check_output(["unrar","p","-inul",str(archive.resolve()),name])
                if hashlib.sha256(raw).hexdigest()!=AMAZON_PAYLOADS[name]:raise ValueError(name)
                r,c,w=[v for op,v,_ in pickletools.genops(raw) if op.name=="BINBYTES"]
                row,col=[np.frombuffer(t,dtype="<i4") for t in (r,c)]
                matrix=sparse.csr_matrix((np.frombuffer(w,dtype="<f8").astype("f"),(row,col)),shape=(78578,77801))
                mats[name]=matrix
            for name,split in zip(AMAZON_PAYLOADS,("train","validation","test")):
                sparse.save_npz(folder/(split+".npz"),mats[name])
        a,b,c,x=load(folder,dataset)
    actual=(*a.shape,a.nnz,b.nnz,c.nnz,int((c.getnnz(1)>0).sum()))
    if actual!=REFERENCE_COUNTS[dataset]:raise ValueError((actual,REFERENCE_COUNTS[dataset]))
    return a,b,c,x

# Candidate A: externally released assignment, fixed before rating filtering.
IHGCL_REVISION = "e99132f3de5a279567d6985ea5357fb10b80a0bb"
IHGCL_HASHES = {
    "train.txt": "4c88147bb8fde056b437d51b28b3d5f4ac699d0b3addb81767972c6db40ef717",
    "test.txt": "c29d535498965beaccf332f9bbbd2645b2b0c42863456df6999d41590568adf1",
}
CANDIDATE_A_COUNTS = (6034,3706,460126,0,115146,5987)
CANDIDATE_A_SPLIT = "9a39eb07b77d48f7d70daa2e70c3f56137a79fd428260ab4956bcbd9ab6e4b16"
CANDIDATE_A_IDENTITY = "2bd20688557534c6a6b6e66957e6b409b50127251bb5e72b96f193e46462b9c0"
INNER_SEED = 941

def _checked_sha(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong pinned source: {Path(path).name}")

def _release_pairs(path):
    pairs=[]
    for line in Path(path).read_text().splitlines():
        row=list(map(int,line.split()))
        if row:pairs.extend((row[0],i) for i in row[1:])
    a=np.asarray(pairs,dtype=np.int64).reshape(-1,2)
    if len(a)!=len(np.unique(a,axis=0)):raise ValueError("Duplicate assignment interactions")
    return a

def _released_matrices(rows, movies, train_pairs, test_pairs):
    """Candidate A identity construction; require the exact raw zero-based pair union."""
    if rows.ndim!=2 or rows.shape[1]!=4 or np.any(rows[:,:2]<=0):
        raise ValueError("Invalid raw ratings")
    width=int(rows[:,1].max());n_users=int(rows[:,0].max())
    def encode(a):
        if np.any(a<0) or np.any(a[:,0]>=n_users) or np.any(a[:,1]>=width):
            raise ValueError("Out-of-range assignment IDs")
        return a[:,0]*width+a[:,1]
    rawids=rows[:,:2]-1;keys=encode(rawids)
    a,b=encode(train_pairs),encode(test_pairs)
    if (len(np.unique(keys))!=len(keys) or len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b)
            or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(keys))):
        raise ValueError("Released assignments do not exactly partition raw rating pairs")
    pos=rows[:,2]>=4;isfit=np.isin(keys,a)
    counts=np.bincount(rawids[pos,0],minlength=n_users)
    fitcounts=np.bincount(rawids[pos&isfit,0],minlength=n_users)
    users=np.flatnonzero((counts>=5)&(fitcounts>0));items=np.unique(rawids[:,1])
    u_map=np.full(n_users,-1);u_map[users]=np.arange(len(users))
    i_map=np.full(width,-1);i_map[items]=np.arange(len(items))
    valid=pos&(u_map[rawids[:,0]]>=0)
    def matrix(mask):
        m=sparse.csr_matrix((np.ones(mask.sum(),np.float32),
            (u_map[rawids[mask,0]],i_map[rawids[mask,1]])),shape=(len(users),len(items)))
        m.sort_indices();return m
    fit,test=matrix(valid&isfit),matrix(valid&~isfit)
    labels=sorted({g for j in items for g in movies.get(int(j)+1,[])})
    ctx=np.asarray([[g in movies.get(int(j)+1,[]) for g in labels] for j in items],np.float32)
    return fit,test,ctx,users+1,items+1

def candidate_a_data(archive, assignment_dir):
    """Load the exact Candidate A reference, not a newly randomized 80/20 split."""
    if assignment_dir is None:raise ValueError("Candidate A requires --assignment-dir with both pinned files")
    directory=Path(assignment_dir)
    _checked_sha(archive,ML1M_SHA256)
    for name,expected in IHGCL_HASHES.items():_checked_sha(directory/name,expected)
    with ZipFile(archive) as z:
        with z.open("ml-1m/ratings.dat") as f:
            rows=np.array([line.split(b"::") for line in f],dtype=np.int64)
        with z.open("ml-1m/movies.dat") as f:
            movies={int(i):g.split("|") for i,_,g in (line.decode("latin1").strip().split("::") for line in f)}
    a,b=(_release_pairs(directory/name) for name in ("train.txt","test.txt"))
    if (len(rows),len(a),len(b),int((rows[:,2]>=4).sum()))!=(1000209,799823,200386,575281):
        raise ValueError("Unexpected raw assignment counts")
    train,test,ctx,users,items=_released_matrices(rows,movies,a,b)
    empty=sparse.csr_matrix(train.shape,dtype=np.float32)
    counts=(*train.shape,train.nnz,0,test.nnz,int((test.getnnz(1)>0).sum()))
    if counts!=CANDIDATE_A_COUNTS or fingerprint(train,empty,test,ctx)!=CANDIDATE_A_SPLIT or fingerprint(users,items)!=CANDIDATE_A_IDENTITY:
        raise ValueError("Candidate A population or identity fingerprint mismatch")
    return train,test,ctx

def inner_candidate_a_split(train):
    """Identical training-only validation rule to executed Candidate A baseline notebook."""
    rng=np.random.default_rng(INNER_SEED)
    rr=[];cc=[]
    for u in range(train.shape[0]):
        ids=train[u].indices
        if len(ids)>=3:
            hold=rng.choice(ids,size=max(1,int(.1*len(ids))),replace=False)
            rr.extend([u]*len(hold));cc.extend(hold)
    val=sparse.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=train.shape)
    core=train-val;core.eliminate_zeros();core.sort_indices();val.sort_indices()
    if core.multiply(val).nnz or (core+val!=train).nnz:raise ValueError("Inner partition mismatch")
    return core,val

def reviewer_data(archive,dataset,mode,assignment_dir=None):
    """Return phase matrices plus a stable protocol lock binding tuning to final refit."""
    if dataset=="ml1m":
        train,test,ctx=candidate_a_data(archive,assignment_dir)
        core,val=inner_candidate_a_split(train)
        empty=sparse.csr_matrix(train.shape,dtype=np.float32)
        lock=dict(name="IHGCL released MovieLens-1M 80/20; training-only inner validation and full-train refit",
                  revision=IHGCL_REVISION,assignment_sha256=IHGCL_HASHES,
                  identity_sha256=CANDIDATE_A_IDENTITY,inner_seed=INNER_SEED,
                  reference_split=fingerprint(train,empty,test,ctx),
                  tuning_split=fingerprint(core,val,test,ctx),
                  reference_counts=list(CANDIDATE_A_COUNTS),
                  tuning_counts=[*core.shape,core.nnz,val.nnz,test.nnz,int((test.getnnz(1)>0).sum())])
        if mode=="campaign":return train,empty,test,ctx,lock
        return core,val,test,ctx,lock
    if dataset!="amazon":raise ValueError(dataset)
    train,val,test,ctx=reference_data(archive,dataset)
    key=fingerprint(train,val,test,ctx)
    lock=dict(name="HCCF supplied Amazon-Book 70/10/20 (no timestamps)",
              archive_sha256=AMAZON_SHA256,payload_sha256=AMAZON_PAYLOADS,
              reference_split=key,tuning_split=key,reference_counts=list(REFERENCE_COUNTS["amazon"]))
    return train,val,test,ctx,lock
