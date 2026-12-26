import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor,cho_solve

def row_unit(x):
    n=np.sqrt(np.asarray(x.power(2).sum(1)).ravel())
    return (sp.diags(1/np.maximum(n,1e-12))@x).tocsr()

def sparse_knn(x,k=80,block=256):
    n=x.shape[1];degree=np.asarray(x.sum(0)).ravel()
    rr=[];cc=[];vv=[]
    for start in range(0,n,block):
        gram=(x[:,start:start+block].T@x).tocsr()
        for j in range(gram.shape[0]):
            i=start+j;lo,hi=gram.indptr[j:j+2];ids=gram.indices[lo:hi];co=gram.data[lo:hi]
            w=co/np.maximum(np.sqrt(degree[i]*degree[ids]),1e-8)*co/(co+10.)
            keep=(ids!=i)&(w>0);ids=ids[keep];w=w[keep]
            if len(ids)>k:
                take=np.lexsort((ids,-w))[:k];ids=ids[take];w=w[take]
            rr.extend([i]*len(ids));cc.extend(ids.tolist());vv.extend(w.tolist())
    return sp.csr_matrix((np.array(vv,np.float32),(rr,cc)),shape=(n,n))

class Bank:
    def __init__(self,d,ease_limit=6000):
        self.d=d;self.x=d.core.astype(np.float32)
        self.knn=sparse_knn(self.x)
        self.ease=None
        if d.shape[1]<=ease_limit:
            g=(self.x.T@self.x).toarray().astype(np.float64)
            g.flat[::len(g)+1]+=300.
            inv=cho_solve(cho_factor(g,check_finite=False),np.eye(len(g)),check_finite=False)
            self.ease=(-inv/np.diag(inv)[None,:]).astype(np.float32)
            np.fill_diagonal(self.ease,0.)
        self.item_features=row_unit(d.item_meta.astype(np.float32))
        self.profile=row_unit(self.x@self.item_features)
        self.pop=np.log1p(np.asarray(self.x.sum(0)).ravel())
    def scores(self,users):
        a=self.x[users]
        knn=(a@self.knn).toarray()
        ease=a@self.ease if self.ease is not None else np.zeros_like(knn)
        genre=(self.profile[users]@self.item_features.T).toarray()
        return dict(knn=knn,ease=ease,genre=genre,
                    tail=np.broadcast_to(-self.pop,knn.shape))

def normalize(scores,users,seen):
    # Normalize on eligible training-unseen candidates only, then apply the
    # identical affine transformation to all scores. No relevance labels.
    x=np.asarray(scores,dtype=np.float64);mask=np.ones(x.shape,bool)
    rr,cc=seen[users].nonzero();mask[rr,cc]=False
    n=mask.sum(1,keepdims=True)
    mu=np.sum(np.where(mask,x,0),axis=1,keepdims=True)/np.maximum(n,1)
    sd=np.sqrt(np.sum(np.where(mask,(x-mu)**2,0),axis=1,keepdims=True)/np.maximum(n,1))
    sd=np.maximum(sd,1e-6)
    return ((x-mu)/sd).astype(np.float32),sd[:,0]
