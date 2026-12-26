"""Independent CORE-only retrieval expansion, not credited to Shapley."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor,cho_solve
from tools.fusion_v4 import Bank,FusionScorer
from dyhucog.evaluate import evaluate
from tools.slate_reranking_v13 import feasible

class ExpandedBank:
    def __init__(self,bank):
        self.bank=bank;self.x=bank.x;self.d=bank.d
        n=self.x.shape[1]
        if n>6000:raise ValueError("expanded dense EASE is ML1M-only")
        gram=(self.x.T@self.x).toarray().astype(float)
        self.ease={}
        for reg in (100.,1000.):
            g=gram.copy();g.flat[::n+1]+=reg
            inv=cho_solve(cho_factor(g,check_finite=False),np.eye(n),check_finite=False)
            b=(-inv/np.diag(inv)[None,:]).astype(np.float32);np.fill_diagonal(b,0.)
            self.ease["ease"+str(int(reg))]=b
        # RP3beta-inspired alpha=1, beta=.3/.6, top-100 item neighbors.
        u=np.asarray(self.x.sum(1)).ravel();i=np.asarray(self.x.sum(0)).ravel()
        ui=sp.diags(1/np.maximum(u,1))@self.x
        iu=sp.diags(1/np.maximum(i,1))@self.x.T
        a=(iu@ui).tocsr();a.setdiag(0);a.eliminate_zeros()
        self.rp={}
        for beta in (.3,.6):
            rr=[];cc=[];vv=[];penalty=np.maximum(i,1)**(-beta)
            for j in range(n):
                lo,hi=a.indptr[j:j+2];idx=a.indices[lo:hi];v=a.data[lo:hi]*penalty[idx]
                order=np.lexsort((idx,-v))[:100];rr.extend([j]*len(order));cc.extend(idx[order]);vv.extend(v[order])
            self.rp["rp"+str(int(beta*10))]=sp.csr_matrix((np.asarray(vv,np.float32),(rr,cc)),shape=(n,n))
    def scores(self,users):
        r=self.bank.scores(users);a=self.x[users]
        r.update({k:a@b for k,b in self.ease.items()});r.update({k:(a@b).toarray() for k,b in self.rp.items()})
        return r

def search(model,bank,d,weights,locked=None):
    rows=[]
    if locked is not None:return locked,rows
    base,_=evaluate(FusionScorer(model,bank,weights,d.train),d,"val",20)
    grid=[weights.copy()]
    for key in ("ease100","ease1000","rp3","rp6"):
        for w in (.15,.35,.7):
            grid.append(dict(weights,**{key:w}))
            if key.startswith("ease"):grid.append(dict(weights,ease=0.,**{key:w}))
    for w in grid:
        met,_=evaluate(FusionScorer(model,bank,w,d.train),d,"val",20)
        rows.append(dict(weights=w,metrics=met,feasible=feasible(met,base)))
    return max([r for r in rows if r["feasible"]],key=lambda r:r["metrics"]["ndcg"])["weights"],rows
