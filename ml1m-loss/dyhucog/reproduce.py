"""Locked five-seed campaign: local inputs, local adapters, no network fetch.
Numerical training, ranking and evaluation routines transferred from the completed campaign.
The module is an executable entry point; import is side-effect free.
"""

if __name__ == "__main__":
    import argparse
    import torch
    parser=argparse.ArgumentParser(description="DyHuCoG: locked five-seed reproduction")
    parser.add_argument("--data-dir",default="data")
    parser.add_argument("--raw-zip",default="")
    parser.add_argument("--train-file",default="")
    parser.add_argument("--test-file",default="")
    parser.add_argument("--output-root",default="runs/five_seed")
    parser.add_argument("--resume-from",default="")
    parser.add_argument("--protocol",choices=("released","temporal"),default="temporal")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--run-seeds",type=int,nargs="+",choices=(2025,2026,2027,2028,2029))
    parser.add_argument("--smoke",action="store_true",help="Synthetic test only; no real data needed")
    parser.add_argument("--schedule-pilot",nargs="+",default=None,metavar="U:W",help="Validation-only schedule pilot, e.g. 120:4 84:40 44:80 0:124 (unweighted:weighted epochs); the test split is never scored")
    parser.add_argument("--pilot-seed",type=int,default=2024,help="Pilot seed; kept outside the campaign seeds")
    parser.add_argument("--pilot-lr",type=float,default=1e-3)
    args=parser.parse_args()
    assert args.threads>0


    MODE = "archive"  # fixed exploratory transfer; do not change
    SEED = 2025
    SEEDS = (2025, 2026, 2027, 2028, 2029)
    RUN_SEEDS = tuple(args.run_seeds) if args.run_seeds else SEEDS
    RESUME_FROM = args.resume_from
    assert set(RUN_SEEDS)<=set(SEEDS) and len(RUN_SEEDS)>0
    PROTOCOL = args.protocol
    RUN_BASELINES = True
    BASELINE_NAMES = ("mf","ncf","lightgcn","recdcl","hccf","hpcf","genremf","sgl","simgcl","lightgcl")
    FIXED_NATIVE_DOSE = 1.0
    assert PROTOCOL in ("released","temporal")
    EPOCHS = 84       # uniform phase; every method trains EPOCHS+CONT_EPOCHS=124 epochs in total
    THREADS = args.threads
    DEVICE = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    RESUME = True
    RUN_REAL = not args.smoke
    DOSE = 1.0        # fixed, not selected using test
    TUNE_DOSES = (0., .5, 1., 1.5, 2.)
    HISTORY_CAP = 60  # History cap for the auxiliary episode planner
    EPISODES = 4
    K = 20
    POOL = 80
    MARGIN = .002
    BOOT = 2000
    RAW_ZIP = args.raw_zip
    IHGCL_TRAIN = args.train_file
    IHGCL_TEST = args.test_file
    assert MODE in ("archive", "screen") and EPOCHS > 0 and HISTORY_CAP >= 2
    QUALITY = dict(recall=.01,coverage=.01,ild=.004,metadata_ild=.004)  # original E4 thresholds
    assert MODE == "archive"

    # Predictive continuation settings; lock before assessment.
    PRED_EPISODES=4
    MAX_PLAYERS=8
    PRED_DOSES=(.125,.5,1.)
    CONT_EPOCHS=40    # Shapley-weighted phase for native arms; same schedule for baselines
    CONT_LR=.0003
    PRED_CL_WEIGHT=.01   # new shared contrastive branch, not original V4 parity
    PRED_CL_TEMP=.2
    RUN_RAW=True
    RUN_FIXED_SLATE_REFERENCE=False

    assert MAX_PLAYERS<=10 and max(PRED_DOSES)<=1 and CONT_EPOCHS>0

    REFRESH_EVERY=10  # credits recomputed every REFRESH_EVERY weighted epochs
    NEURAL_SHARE=.25 # fixed training-only item similarity contribution
    assert 0<REFRESH_EVERY and 0<=NEURAL_SHARE<=1
    def weighted_phases():return max(1,CONT_EPOCHS//REFRESH_EVERY)  # last phase absorbs any remainder


    import os, sys, time, math, json, hashlib, zipfile, random
    from pathlib import Path
    from functools import lru_cache
    import numpy as np
    import scipy.sparse as sp
    from scipy.special import beta as beta_fn, expit
    from scipy.optimize import minimize
    from scipy.stats import ttest_1samp
    import pandas as pd
    import torch
    from torch import nn
    from numpy.polynomial.legendre import leggauss
    def display(x): print(x.to_string() if hasattr(x, 'to_string') else x, flush=True)
    from threadpoolctl import threadpool_limits
    os.environ['OMP_NUM_THREADS'] = str(THREADS)
    torch.set_num_threads(THREADS)
    threadpool_limits(THREADS)
    assert DEVICE != 'cuda' or torch.cuda.is_available(), 'Enable GPU in Kaggle notebook settings.'
    DEV = torch.device(DEVICE)
    BASE = Path(args.output_root).expanduser().resolve()
    OUT = BASE / PROTOCOL
    OUT.mkdir(parents=True, exist_ok=True)
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def dump(path, value):
        p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(value,indent=2,allow_nan=False)); tmp.replace(p)
    def seed_all(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    def log(stage, **kw):
        x=dict(stage=stage, **kw); print(json.dumps(x),flush=True)
        with (OUT/'progress.jsonl').open('a') as f: f.write(json.dumps(x)+'\n')
    print('Device:', DEV, 'Output:', OUT, 'Torch:', torch.__version__, flush=True)

    PIN = 'e99132f3de5a279567d6985ea5357fb10b80a0bb'
    HASHES = {'zip':'a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20',
              'train':'4c88147bb8fde056b437d51b28b3d5f4ac699d0b3addb81767972c6db40ef717',
              'test':'c29d535498965beaccf332f9bbbd2645b2b0c42863456df6999d41590568adf1'}
    DATA_DIR=Path(args.data_dir).expanduser().resolve()
    def obtain(explicit, filename, expected):
        p=Path(explicit).expanduser().resolve() if explicit else DATA_DIR/filename
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}. Supply the exact input file; see README.")
        if sha(p)!=expected:
            raise ValueError(f"SHA-256 mismatch for {p}; refusing a different dataset or split.")
        return p
    def release_pairs(p):
        out=[]
        for line in Path(p).read_text().splitlines():
            row=list(map(int,line.split()))
            if row:out.extend((row[0],i) for i in row[1:])
        a=np.asarray(out,dtype=np.int64); assert len(a)==len(np.unique(a,axis=0)); return a
    def csrhash(x):
        x=x.tocsr();x.sort_indices(); h=hashlib.sha256()
        for a in (np.asarray(x.shape,dtype='<i8'), x.indptr.astype('<i8'),x.indices.astype('<i8')):h.update(a.tobytes())
        return h.hexdigest()
    def load_data():
        raw=obtain(RAW_ZIP,'ml-1m.zip',HASHES['zip'])
        tr=obtain(IHGCL_TRAIN,'train.txt',HASHES['train']);te=obtain(IHGCL_TEST,'test.txt',HASHES['test'])
        with zipfile.ZipFile(raw) as z:
            rows=np.array([list(map(int,l.split('::'))) for l in z.read('ml-1m/ratings.dat').decode().splitlines()],dtype=np.int64)
            movie_lines=z.read('ml-1m/movies.dat').decode('latin1').splitlines()
        assert len(rows)==1000209 and rows[:,0].max()==6040
        train_pairs=release_pairs(tr);test_pairs=release_pairs(te)
        assert len(train_pairs)==799823 and len(test_pairs)==200386
        width=int(rows[:,1].max()); encode=lambda a:a[:,0]*width+a[:,1]
        rawids=(rows[:,:2]-1); keys=encode(rawids)
        assert len(np.unique(keys))==len(keys)
        a,b=encode(train_pairs),encode(test_pairs)
        assert not np.intersect1d(a,b).size and np.array_equal(np.sort(np.r_[a,b]),np.sort(keys)), 'Released assignment does not align exactly with raw zero-based IDs'
        pos=rows[:,2]>=4; assert pos.sum()==575281
        isfit=np.isin(keys,a); counts=np.bincount(rawids[pos,0],minlength=6040); fitcounts=np.bincount(rawids[pos&isfit,0],minlength=6040)
        users=np.flatnonzero((counts>=5)&(fitcounts>0)); items=np.unique(rawids[:,1]); assert len(users)==6034 and len(items)==3706
        u_map=np.full(6040,-1);u_map[users]=np.arange(len(users));i_map=np.full(width,-1);i_map[items]=np.arange(len(items))
        valid=pos&(u_map[rawids[:,0]]>=0)
        def matrix(mask):
            m=sp.csr_matrix((np.ones(mask.sum(),np.float32),(u_map[rawids[mask,0]],i_map[rawids[mask,1]])),shape=(len(users),len(items)));m.sort_indices();return m
        fit,test=matrix(valid&isfit),matrix(valid&~isfit)
        assert (fit.nnz,test.nnz,int((test.getnnz(1)>0).sum()))==(460126,115146,5987), 'Archived population counts differ'
        assert fit.multiply(test).nnz==0
        genres={int(x.split('::')[0])-1:x.split('::')[-1].split('|') for x in movie_lines}; labels=sorted(set(g for j in items for g in genres.get(int(j),[])));gi={g:k for k,g in enumerate(labels)}
        meta=np.zeros((len(items),len(labels)),np.float32)
        for k,j in enumerate(items):
            for g in genres.get(int(j),[]):meta[k,gi[g]]=1
        return fit,test,meta,users,items

    def validation_split(fit,seed):
        r=fit.copy(); rng=np.random.default_rng(seed); held=[];us=[]
        for u in range(fit.shape[0]):
            lo,hi=fit.indptr[u:u+2];n=hi-lo
            if n<5:continue
            pos=rng.choice(np.arange(lo,hi),size=max(1,n//10),replace=False);r.data[pos]=0;held.extend(fit.indices[pos]);us.extend([u]*len(pos))
        r.eliminate_zeros();val=sp.csr_matrix((np.ones(len(us),np.float32),(us,held)),shape=fit.shape);val.sort_indices();return r,val

    def sparse_tensor(m,device):
        c=m.tocoo();ix=torch.from_numpy(np.vstack([c.row,c.col]).astype(np.int64)); v=torch.from_numpy(c.data.astype(np.float32))
        return torch.sparse_coo_tensor(ix,v,c.shape,device=device).coalesce()
    def normalize(m):
        u=1/(np.sqrt(np.asarray(m.sum(1)).ravel()+1e-8)+1e-8);i=1/(np.sqrt(np.asarray(m.sum(0)).ravel()+1e-8)+1e-8)
        return m.multiply(u[:,None]).multiply(i).tocsr()
    class Projection(nn.Module):
        def __init__(self,train,dim=32,hedges=128,layers=2,steps=3,device=DEV):
            super().__init__();self.layers=layers;self.steps=steps
            self.reg=[]
            def w(shape,reg=True):
                p=nn.Parameter(torch.empty(shape,device=device));nn.init.xavier_uniform_(p)
                if reg:self.reg.append(p)
                return p
            self.U=w((train.shape[0],dim));self.I=w((train.shape[1],dim));self.um=w((dim,hedges));self.im=w((dim,hedges))
            self.uh=nn.ParameterList([w((hedges,hedges),False) for _ in range(layers*steps)]);self.ih=nn.ParameterList([w((hedges,hedges),False) for _ in range(layers*steps)])
            self.ut=nn.ParameterList([w((dim,2)) for _ in range(layers)]);self.it=nn.ParameterList([w((dim,2)) for _ in range(layers)])
            self.ub=nn.ParameterList([nn.Parameter(torch.zeros(2,device=device)) for _ in range(layers)]);self.ib=nn.ParameterList([nn.Parameter(torch.zeros(2,device=device)) for _ in range(layers)])
            g=normalize(train);self.register_buffer('g',sparse_tensor(g,device),persistent=False);self.register_buffer('gt',sparse_tensor(g.T.tocsr(),device),persistent=False)
        @staticmethod
        def act(x):return torch.maximum(x,.5*x)
        def global_h(self,x,a,weights,l):
            p=self.act(a.T@x)
            for j in range(self.steps):p=self.act(p.T@weights[l*self.steps+j]).T+p
            return self.act(a@p)
        @staticmethod
        def decomp(s,d):
            p=(s*d).sum(1,keepdim=True)*d/((d*d).sum(1,keepdim=True)+1e-12);return p,s-p
        def transfer(self,s,l,w,b):
            p,r=self.decomp(s,l);g=torch.softmax(l@w+b,dim=1);return g[:,0:1]*p+g[:,1:2]*r
        def forward(self):
            us=[self.U];it=[self.I];a=self.U@self.um;b=self.I@self.im
            for l in range(self.layers):
                lu=self.act(torch.sparse.mm(self.g,it[-1]));li=self.act(torch.sparse.mm(self.gt,us[-1]));gu=self.global_h(us[-1],a,self.uh,l);gi=self.global_h(it[-1],b,self.ih,l)
                us.append(lu+self.decomp(gu,lu)[0]+self.transfer(us[-1],lu,self.ut[l],self.ub[l]));it.append(li+self.decomp(gi,li)[0]+self.transfer(it[-1],li,self.it[l],self.ib[l]))
            return sum(us),sum(it)
    class PairSampler:
        def __init__(self,train,seed):self.train=train;self.rng=np.random.RandomState(seed)
        def pairs(self,batch,limit=40):
            u,p,n=[],[],[];m=self.train.shape[1]
            for j in batch:
                seen=self.train[j].indices;cnt=min(limit,len(seen))
                if not cnt:self.rng.choice(m);continue
                if len(seen)==m:continue
                pos=self.rng.choice(seen,cnt,replace=True);excluded=set(seen);neg=[]
                while len(neg)<cnt:
                    z=self.rng.choice(m)
                    if z not in excluded:neg.append(z)
                u.extend([j]*cnt);p.extend(pos);n.extend(neg)
            return [torch.tensor(x,dtype=torch.long,device=DEV) for x in (u,p,n)]
    def train_encoder(core,manifest,lr=.001):
        seed_all(SEED);m=Projection(core);opt=torch.optim.Adam(m.parameters(),lr=lr);sam=PairSampler(core,SEED);ck=OUT/'encoder.pt';start=0;step=0
        if ck.exists():
            assert RESUME,'Checkpoint exists; use a fresh output directory or RESUME=True.'
            q=torch.load(ck,map_location='cpu',weights_only=False);assert q['manifest']==manifest,'Checkpoint protocol mismatch'
            m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);sam.rng.set_state(q['sampler']);start=q['epoch'];step=q['step'];torch.set_rng_state(q['rng']);print('Resuming epoch',start,flush=True)
        for ep in range(start,EPOCHS):
            t=time.monotonic();losses=[];uu=sam.rng.permutation(core.shape[0])[:10000]
            for k in range(0,len(uu),256):
                u,p,n=sam.pairs(uu[k:k+256]);
                if not len(u):continue
                opt.param_groups[0]['lr']=lr*.96**(step//(10000//256));opt.zero_grad(set_to_none=True)
                U,I=m();margin=(U[u]*(I[p]-I[n])).sum(1);loss=torch.relu(1-margin).sum()/256+.001*sum((w*w).sum() for w in m.reg)
                loss.backward();opt.step();step+=1;losses.append(float(loss.detach().cpu()))
            tmp=ck.with_suffix('.tmp');torch.save(dict(manifest=manifest,model=m.state_dict(),optimizer=opt.state_dict(),sampler=sam.rng.get_state(),epoch=ep+1,step=step,rng=torch.get_rng_state()),tmp);tmp.replace(ck)
            log('encoder',epoch=ep+1,total=EPOCHS,loss=float(np.mean(losses)),seconds=round(time.monotonic()-t,2))
        if not ck.exists():
            torch.save(dict(manifest=manifest,model=m.state_dict(),optimizer=opt.state_dict(),sampler=sam.rng.get_state(),epoch=0,step=0,rng=torch.get_rng_state()),ck)
        with torch.no_grad(): U,I=m();return U.cpu().numpy(),I.cpu().numpy()

    RULES=('shapley','banzhaf','fixed_size','beta_small','beta_large','singleton','loo','order2','random','shuffle','inverse')
    CONTROLS=tuple(r for r in RULES if r!='shapley')
    def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
    def make_facets(items,meta,core,seed):
        x=unit(items.astype(float));rng=np.random.default_rng(seed);k=min(8,len(x));c=x[rng.choice(len(x),k,replace=False)].copy()
        for _ in range(12):
            ix=np.argmax(x@c.T,axis=1)
            for j in range(k):
                if np.any(ix==j):c[j]=unit(x[ix==j].mean(0))
        s=x@c.T;soft=np.exp(6*(s-s.max(1,keepdims=True)));soft/=soft.sum(1,keepdims=True)
        m=meta.astype(float);m/=np.maximum(m.sum(1,keepdims=True),1);fac=np.c_[m,soft];return fac

    def preference(fac,ids,meta_dim):
        p=fac[ids].sum(0)+.5
        if meta_dim:p[:meta_dim]*=.5/p[:meta_dim].sum();p[meta_dim:]*=.5/p[meta_dim:].sum()
        else:p/=p.sum()
        return p

    def terms(ids,r,fac,p,meta_dim,eta):
        a=np.clip(.85*r[:,None]*fac[ids],0,.85);x=fac[:,meta_dim:] if fac.shape[1]-meta_dim>=2 else fac;offset=fac.shape[1]-x.shape[1]
        l,h=np.triu_indices(x.shape[1],1)
        if not len(l) or eta==0:return a,p
        x=x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-12);weight=p[offset+l]*p[offset+h]*(1-.75*np.clip((x[:,l]*x[:,h]).sum(0),0,1));ix=np.argsort(-weight,kind='stable')[:3];w=weight[ix];w/=max(w.sum(),1e-12)
        aa=a[:,offset+l[ix]];bb=a[:,offset+h[ix]];union=1-(1-aa)*(1-bb)
        return np.c_[a,aa,bb,union],np.r_[(1-eta)*p,eta*w,eta*w,-eta*w]
    @lru_cache(None)
    def nodes(n):
        x,w=leggauss(n);return (x+1)/2,w/2

    def all_credits(a,w):
        n=len(a)
        def marginal(t):
            z=1-t*a;return (a/z)@(np.prod(z,axis=0)*w)
        def integrate(alpha,beta):
            t,q=nodes((n+alpha+beta-1)//2);return sum((z*x**(alpha-1)*(1-x)**(beta-1)/beta_fn(alpha,beta))*marginal(x) for x,z in zip(t,q))
        phi=integrate(1,1);full=(1-np.prod(1-a,axis=0))@w;err=abs(phi.sum()-full)
        assert err<1e-9,'Efficiency failure'
        s=min(19,n-1);q=1-a
        if s==n-1:fixed=marginal(1.)
        else:
            e=np.zeros((s+1,a.shape[1]));e[0]=1
            for j in range(1,n+1):
                z=np.arange(1,min(j,s)+1)[:,None]/j;e[1:len(z)+1]=(1-z)*e[1:len(z)+1]+z*q[j-1]*e[:len(z)]
            ex=np.ones_like(a)
            for j in range(1,s+1):ex=(n*e[j]-j*q*ex)/(n-j)
            fixed=(a*ex)@w
        single=a@w;second=-.5*(a*(a.sum(0)-a))@w
        return dict(shapley=phi,banzhaf=marginal(.5),fixed_size=fixed,beta_small=integrate(1,4),beta_large=integrate(4,1),singleton=single,loo=marginal(1.),order2=single+second),err

    def exact_test():
        rng=np.random.default_rng(91);a=rng.uniform(.01,.7,(6,2));w=np.array([1.,1.,-1.]);a=np.c_[a,1-(1-a[:,0])*(1-a[:,1])];q,e=all_credits(a,w)
        v=np.array([(1-np.prod(1-a[[j for j in range(6) if m>>j&1]],axis=0))@w for m in range(64)])
        phi=np.zeros(6);bz=np.zeros(6)
        for i in range(6):
            for m in range(64):
                if m>>i&1:continue
                d=v[m|1<<i]-v[m];s=m.bit_count();phi[i]+=d/(6*math.comb(5,s));bz[i]+=d/32
        assert np.max(abs(q['shapley']-phi))<1e-12 and np.max(abs(q['banzhaf']-bz))<1e-12
        assert np.allclose(q['fixed_size'],q['loo']);print('Exact signed game, brute-force Shapley and Banzhaf checks passed')

    def top(ids,values,k):
        if len(ids)>k:
            cut=np.partition(values,-k)[-k];sel=np.flatnonzero(values>=cut)
        else:sel=np.arange(len(ids))
        return sel[np.lexsort((ids[sel],-values[sel]))[:k]]
    def graph(core):
        # Item-history hypergraph S = D_i^-1/2 H D_u^-1 H^T D_i^-1/2.
        u=np.maximum(1,core.getnnz(1))**-.5;i=np.maximum(1,core.getnnz(0))**-.5;h=core.multiply(u[:,None]).multiply(i).T.tocsr();ht=h.T.tocsr();blocks=[]
        for lo in range(0,h.shape[0],128):
            b=(h[lo:lo+128]@ht).tocsr()
            for j in range(b.shape[0]):
                x,y=b.indptr[j:j+2];ids=b.indices[x:y];v=b.data[x:y];v[ids==lo+j]=0;keep=top(ids,v,64);vals=v[keep].copy();v[:]=0;v[keep]=vals
            b.eliminate_zeros();blocks.append(b)
        return sp.vstack(blocks,format='csr')
    def episode_plan(core):
        rng=np.random.default_rng(SEED+510);players=[];held=[[] for _ in range(EPISODES)]
        for u in range(core.shape[0]):
            ids=core[u].indices;n=len(ids)
            if n<3:players.append(np.array([],int));[h.append(np.array([],int)) for h in held];continue
            count=min(5,max(1,n//5));# keep a reserve of nonplayers for different episodes
            nplayer=min(HISTORY_CAP,max(1,n-2*count));p=np.sort(rng.choice(ids,nplayer,replace=False));players.append(p);rest=np.setdiff1d(ids,p)
            for h in held:h.append(np.sort(rng.choice(rest,min(count,len(rest)),replace=False)))
        return players,held

    def reduced_graph(core,held):
        r=core.copy();
        for u,ids in enumerate(held):
            lo,hi=r.indptr[u:u+2];r.data[lo+np.searchsorted(r.indices[lo:hi],ids)]=0
        r.eliminate_zeros();return r,graph(r)

    def shrink(a):
        a=np.array(a);a-=a.mean(1,keepdims=True);mu=a.mean(0)
        if len(a)<2:return np.zeros_like(mu)
        se=a.std(0,ddof=1)/np.sqrt(len(a));return mu*mu**2/(mu**2+se**2+1e-12)

    def credits_for_history(core,fac,meta_dim,eta=.25):
        players,held=episode_plan(core);bank=[{} for _ in players];anchor=[{} for _ in players];rng=np.random.default_rng(SEED+911);maxerr=0.;first=None
        for ep,h in enumerate(held):
            t=time.monotonic();reduced,g=reduced_graph(core,h)
            if first is None:first=(reduced,g,h)
            for u,p in enumerate(players):
                if not len(p):continue
                key=tuple(h[u]);
                if key in bank[u]:continue
                # Scores from the graph after all episode targets have been removed.
                r=np.asarray(g[p][:,h[u]].sum(1)).ravel();r=(r-r.min())/max(float(r.max()-r.min()),1e-8)
                if np.max(r)<1e-12:r=np.full(len(p),.5) # fixed no-signal relevance fallback
                known=np.setdiff1d(core[u].indices,h[u]);pref=preference(fac,known,meta_dim)
                a,w=terms(p,r,fac,pref,meta_dim,eta);c,e=all_credits(a,w);maxerr=max(maxerr,e)
                a0,w0=terms(p,r,fac,pref,meta_dim,0.);c0,e0=all_credits(a0,w0);maxerr=max(maxerr,e0)
                c['shuffle']=rng.permutation(c['shapley']);c['random']=rng.normal(size=len(p));c['inverse']=-c['shapley'];bank[u][key]=c;anchor[u][key]=c0['shapley']
                if (u+1)%1000==0:log('credits',episode=ep+1,users=u+1,total=len(players))
            log('episode_complete',episode=ep+1,seconds=round(time.monotonic()-t,2))
        # Each family stores a sparse history delta, with identical positions per user.
        matched={r:[] for r in RULES};raw={r:[] for r in RULES};active=0;matcherr=0.;masserr=0.;minw=1.;distinct=[]
        for u,p in enumerate(players):
            n=len(p);d=bank[u];distinct.append(len(d))
            if not d or n<2:
                for r in RULES:matched[r].append(np.zeros(n));raw[r].append(np.zeros(n))
                continue
            z={r:shrink([v[r] for v in d.values()]) for r in RULES};z={r:v-v.mean() for r,v in z.items()};ref=shrink(list(anchor[u].values()));ref-=ref.mean();rms=lambda x:float(np.sqrt(np.mean(x*x)))
            # Degeneracy is treated symmetrically, not silently credited as a win.
            norms={r:rms(v) for r,v in z.items()};target=rms(ref)
            m={r:(z[r]/norms[r]*target if target>1e-12 and min(norms.values())>1e-12 else np.zeros(n)) for r in RULES}
            # One shared scale enforces weights >= .2 at all tested strengths.
            maxdose=max(DOSE,*TUNE_DOSES);peak=max((np.max(np.abs(v),initial=0) for v in m.values()),default=0);scale=min(1.,.8/(maxdose*12*peak+1e-12))
            m={r:12*v*scale for r,v in m.items()};active+=int(rms(m['shapley'])>1e-12);matcherr=max(matcherr,max(abs(rms(v)-rms(m['shapley'])) for v in m.values()))
            for r in RULES:
                v=12*z[r];v*=min(1.,.8/(maxdose*np.max(np.abs(v),initial=0)+1e-12));raw[r].append(v);matched[r].append(m[r]);masserr=max(masserr,abs(m[r].sum()),abs(v.sum()));minw=min(minw,float(np.min(1+maxdose*m[r],initial=1)),float(np.min(1+maxdose*v,initial=1)))
        assert matcherr<1e-10 and masserr<1e-8 and minw>=.2-1e-10
        diag=dict(max_efficiency_error=maxerr,matched_rms_error=matcherr,max_mass_error=masserr,min_edge_weight=minw,active_users=active,users=len(players),distinct_episodes_mean=float(np.mean(distinct)),fixed_size_degenerate_short_histories=sum(0<len(p)<=20 for p in players))
        return players,matched,raw,first,diag

    def features(g,history,candidates,degrees):
        links=g[history][:,candidates];count=links.getnnz(0);votes=np.asarray(links.sum(0)).ravel();size=len(history);share=count/max(1,size)
        return np.c_[np.log1p(degrees[candidates]),np.log1p(votes),share,votes/np.maximum(count,1),share*np.log1p(size)]
    def train_attention(first,core):
        reduced,g,held=first; rng=np.random.default_rng(SEED+123);pos=[];neg=[];d=reduced.getnnz(0)
        eligible=np.array([u for u in range(core.shape[0]) if len(held[u])]);
        for u in rng.permutation(eligible)[:1000]:
            hist=reduced[u].indices;available=np.setdiff1d((reduced[u]@g).indices,core[u].indices)
            if not len(available):continue
            n=rng.choice(available,len(held[u]),replace=len(available)<len(held[u]));pos.append(features(g,hist,held[u],d));neg.append(features(g,hist,n,d))
        if not pos:return np.zeros(5),np.ones(5),np.zeros(5)
        p,n=np.vstack(pos),np.vstack(neg);both=np.r_[p,n];mu=both.mean(0);sd=np.maximum(both.std(0),1e-6);diff=(p-n)/sd
        def obj(w):
            v=diff@w;return np.logaddexp(0,-v).mean()+.01*(w@w),-(diff.T@expit(-v))/len(diff)+.02*w
        q=minimize(obj,np.zeros(5),jac=True,method='L-BFGS-B');assert q.success,q.message;return mu,sd,q.x

    def rescale(x):return (x-x.min())/max(float(x.max()-x.min()),1e-12)
    def diversify(ids,rel,profile,novel):
        sim=(profile[ids]@profile[ids].T).toarray();selected=list(range(16));remaining=np.ones(len(ids),bool);remaining[:16]=False
        while len(selected)<K:
            avail=np.flatnonzero(remaining);best=rel[avail].max();avail=avail[rel[avail]>=best-.08-1e-12];obj=rel[avail]+.1*novel[ids[avail]]-.8*sim[np.ix_(avail,selected)].mean(1);j=avail[np.argmax(obj)];selected.append(j);remaining[j]=False
        return ids[selected]

    def recommend(core,U,I,g,players,delta,dose,gate,profile,novel):
        n,m=core.shape;out=np.empty((n,K),np.int32);pre=np.empty_like(out);degs=core.getnnz(0);mu,sd,w=gate;changed=0
        for lo in range(0,n,128):
            scores=U[lo:lo+128]@I.T
            for j,s in enumerate(scores):
                u=lo+j;h=core[u];seen=h.indices;weights=h.copy();p=players[u]
                if delta is not None and len(p):weights.data[np.searchsorted(seen,p)]=1+dose*delta[u]
                # Core weighted history -> graph propagation -> candidate retrieval.
                v=np.zeros(m);q=(weights@g).tocsr();v[q.indices]=q.data
                mask=np.ones(m,bool);mask[seen]=False;ids=np.flatnonzero(mask);assert len(ids)>=K
                cn=rescale(s[ids].astype(float));gn=rescale(v[ids]);cr=np.empty(len(ids));gr=np.empty(len(ids));cr[np.lexsort((ids,-cn))]=1/(1+np.arange(len(ids))/K);gr[np.lexsort((ids,-gn))]=1/(1+np.arange(len(ids))/K)
                fused=.5*(.5*cn+.5*gn)+.5*(.5*cr+.5*gr)
                pos=top(ids,fused,min(POOL,len(ids)));cand=ids[pos];rel=fused[pos]+.05*expit((features(g,seen,cand,degs)-mu)/sd@w);order=np.lexsort((cand,-rel));cand=cand[order];rel=rescale(rel[order]);pre[u]=cand[:K];out[u]=diversify(cand,rel,profile,novel)
            if (lo//128)%12==0:print(f'  retrieval {min(lo+128,n)}/{n}',flush=True)
        assert not np.any(np.asarray(core[np.repeat(np.arange(n),K),out.ravel()]).ravel()),'Training leakage'
        return pre,out

    def metrics(order,target,profile):
        users=np.flatnonzero(target.getnnz(1)>0);r=order[users];n=len(users);counts=target.getnnz(1)[users];hit=np.asarray(target[np.repeat(users,K),r.ravel()]).reshape(n,K)>0;disc=1/np.log2(np.arange(2,K+2));ideal=np.cumsum(disc)[np.minimum(counts,K)-1];ndcg=hit@disc/ideal
        ild=[]
        for ids in r:
            a=(profile[ids]@profile[ids].T).toarray();ild.append(1-(a.sum()-a.trace())/(K*(K-1)))
        return dict(ndcg=float(ndcg.mean()),recall=float((hit.sum(1)/counts).mean()),precision=float(hit.mean()),coverage=float(np.unique(r).size/target.shape[1]),ild=float(np.mean(ild)),users=n),ndcg

    def holm(p):
        a=np.asarray(p);ix=np.argsort(a);result=np.empty(len(a));result[ix]=np.minimum(1,np.maximum.accumulate(a[ix]*(len(a)-np.arange(len(a)))));return result

    def comparisons(primary,rows,metrics_by_name,primary_metrics,family):
        rng=np.random.default_rng(SEED+50);out=[]
        for name,other in rows.items():
            d=primary-other; n=len(d);means=[]
            for lo in range(0,BOOT,128):means.extend(d[rng.integers(0,n,size=(min(128,BOOT-lo),n))].mean(1))
            low,high=np.quantile(means,[.025,.975]);p=float(ttest_1samp(d,0).pvalue) if d.std()>1e-15 else (1. if abs(d.mean())<1e-15 else 0.)
            om=metrics_by_name[name];pm=primary_metrics;quality=abs(pm['ild']-om['ild'])<=.004 and abs(pm['coverage']-om['coverage'])<=.01 and abs(pm['recall']-om['recall'])<=.01
            out.append(dict(control=name,family=family,delta=float(d.mean()),ci_low=float(low),ci_high=float(high),p=p,quality_matched=bool(quality),positive_users=int((d>0).sum()),users=n))
        for x,p in zip(out,holm([r['p'] for r in out])):x['p_holm']=float(p);x['passes_exploratory']=bool(x['delta']>=MARGIN and x['ci_low']>0 and p<.05 and x['quality_matched'])
        return out

    exact_test()
    seed_all(SEED);sm=sp.csr_matrix((np.ones(12,np.float32),([0,0,0,1,1,1,2,2,2,3,3,3],[0,1,2,1,2,3,2,3,4,0,3,4])),shape=(4,6))
    model=Projection(sm,dim=4,hedges=5,layers=2,steps=3,device=DEV);u,i=model();loss=(u.square().mean()+i.square().mean());loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    g=graph(sm);w=sm[0].copy();w.data[0]=1.4;w.data[1]=.6;assert np.linalg.norm(((w-sm[0])@g).toarray())>0
    print('Projection gradients and native graph intervention passed',flush=True)
    assert K==20 and POOL>=K and EPISODES==4 and max(TUNE_DOSES)>=DOSE

    BASELINE_SOURCE_REVISION = "d3783b2370e8a77d65ca0257585ebce56c3a7c20"

    def profile_for(core):
        p=core.T.multiply(1/np.sqrt(np.maximum(1,core.getnnz(0)))[:,None]).tocsr()
        return (p@p.T).toarray()



    def bind_json(path,value):
        if path.exists():assert json.loads(path.read_text())==value,f'Existing manifest mismatch: {path}; use a separate output directory.'
        else:dump(path,value)



    PRED_RULES=('shapley','banzhaf','fixed_size','beta_small','beta_large','singleton','loo','order2','gradient','random','shuffle','inverse')
    PRED_CONTROLS=tuple(x for x in PRED_RULES if x!='shapley')
    @lru_cache(None)
    def subset_tables(n):
        masks=np.arange(1<<n,dtype=np.int64); bits=((masks[:,None]>>np.arange(n))&1).astype(float); out=[]
        for i in range(n):
            a=masks[(masks&(1<<i))==0]; s=bits[a].sum(1).astype(int)
            w=np.array([1/(n*math.comb(n-1,int(k))) for k in s]);
            fixed=(s==min(3,n-1)).astype(float);fixed/=fixed.sum()
            beta=lambda x,y:beta_fn(s+x,n-1-s+y)/beta_fn(x,y)
            out.append((a,a|(1<<i),w,np.full(len(a),1/len(a)),fixed,beta(1,4),beta(4,1)))
        return bits,out

    def predictive_game(contrib,offset,rng,background_count=0,diagnostics=None):
        n=len(contrib); bits,tables=subset_tables(n)
        size=bits.sum(1); denom=background_count+size+1.
        scale=np.sqrt((background_count+n+1.)/denom)
        logits=(offset[None,:]+bits@contrib)*scale[:,None]
        val=-np.logaddexp(0,-logits).mean(1); val-=val[0]
        c={k:np.empty(n) for k in PRED_RULES}
        for i,(a,b,*weights) in enumerate(tables):
            d=val[b]-val[a]
            for key,w in zip(('shapley','banzhaf','fixed_size','beta_small','beta_large'),weights):c[key][i]=d@w
            single=val[1<<i];c['singleton'][i]=single;c['loo'][i]=val[-1]-val[-1-(1<<i)]
            c['order2'][i]=single+.5*sum(val[(1<<i)|(1<<j)]-single-val[1<<j] for j in range(n) if i!=j)
        full=offset+contrib.sum(0)
        deriv=contrib-full[None,:]/(2*(background_count+n+1.))
        c['gradient']=(deriv*expit(-full)).mean(1)
        c['random']=rng.normal(size=n)*max(c['shapley'].std(),1e-12)
        c['shuffle']=rng.permutation(c['shapley']);c['inverse']=-c['shapley']
        err=float(abs(c['shapley'].sum()-val[-1]));assert err<1e-10
        if diagnostics is not None:
            mob=val.copy()
            for i in range(n):
                ix=np.flatnonzero((np.arange(1<<n)&(1<<i))!=0);mob[ix]-=mob[ix^(1<<i)]
            high=float(np.abs(mob[size>=3]).sum()/max(np.abs(mob[1:]).sum(),1e-12))
            def dist(x,y):
                x=x-x.mean();y=y-y.mean();nx=np.linalg.norm(x);ny=np.linalg.norm(y)
                return float(np.linalg.norm(x/nx-y/ny)) if min(nx,ny)>1e-12 else np.nan
            diagnostics.append([high,dist(c['shapley'],c['banzhaf']),dist(c['shapley'],c['gradient'])])
        return c,err,val

    def player_chunks(rest,rng):
        # Full-history coverage (Point 1): every non-held interaction is a player in exactly
        # one chunk of size 2..MAX_PLAYERS; each chunk is an exact game with the rest as background.
        order=rng.permutation(np.asarray(rest,dtype=np.int64));n=len(order)
        if n<2:return []
        chunks=[order[i:i+MAX_PLAYERS] for i in range(0,n,MAX_PLAYERS)]
        if len(chunks[-1])==1:
            merged=np.concatenate((chunks[-2],chunks[-1]));cut=len(merged)-2
            chunks[-2],chunks[-1]=merged[:cut],merged[cut:]
        return [np.sort(c) for c in chunks]

    def predictive_credit_bank(core,seed,items):
        items=np.asarray(items,dtype=np.float64);items=items/np.maximum(np.linalg.norm(items,axis=1,keepdims=True),1e-12)
        diagnostics=[]
        rng=np.random.default_rng(seed+3001);ne=core.nnz; nr=len(PRED_RULES)
        sums=np.zeros((nr,ne));sq=np.zeros_like(sums);cnt=np.zeros(ne,int);maxerr=0.;first=None;eligible=0
        for ep in range(PRED_EPISODES):
            t=time.monotonic(); held=[];players=[]
            for u in range(core.shape[0]):
                ids=core[u].indices
                if len(ids)<3:held.append(np.array([],int));players.append([]);continue
                h=np.sort(rng.choice(ids,min(4,max(1,len(ids)//5)),replace=False));rest=np.setdiff1d(ids,h)
                held.append(h);players.append(player_chunks(rest,rng))
            reduced,g=reduced_graph(core,held)
            if first is None:first=(reduced,g,held)
            assert all(not len(h) or not reduced[u,h].nnz for u,h in enumerate(held))
            for u,chunks in enumerate(players):
                if not chunks:continue
                h=held[u];known=core[u].indices;hist=reduced[u].indices
                votes=np.asarray((reduced[u]@g).toarray()).ravel();votes[known]=-np.inf
                avail=np.flatnonzero(np.isfinite(votes));
                if not len(avail):continue
                hard=avail[np.lexsort((avail,-votes[avail]))[:min(50,len(avail))]]
                neg=rng.choice(hard,len(h),replace=len(hard)<len(h))
                assert not np.intersect1d(known,neg).size
                diff=(g[hist][:,h]-g[hist][:,neg]).toarray().astype(float)
                # Fixed scale from training-only pairwise contributions, common to all rules.
                scale=max(float(np.sqrt(np.mean(diff**2))*np.sqrt(len(hist))),1e-5)
                diff/=scale
                neural=items[hist]@(items[h]-items[neg]).T
                neural/=max(float(np.sqrt(np.mean(neural**2))*np.sqrt(len(hist))),1e-5)
                diff=(1-NEURAL_SHARE)*diff+NEURAL_SHARE*neural
                for p in chunks:
                    ix=np.searchsorted(hist,p); a=diff[ix]; offset=diff.sum(0)-a.sum(0)
                    c,err,_=predictive_game(a,offset,rng,len(hist)-len(p),diagnostics);maxerr=max(maxerr,err)
                    edge=core.indptr[u]+np.searchsorted(known,p);assert np.array_equal(core.indices[edge],p)
                    v=np.stack([c[r] for r in PRED_RULES]);sums[:,edge]+=v;sq[:,edge]+=v*v;cnt[edge]+=1;eligible+=1
            print('PREDICTIVE_CREDITS',ep+1,'/',PRED_EPISODES,'seconds',round(time.monotonic()-t,1),flush=True)
        mu=sums/np.maximum(cnt,1);var=np.maximum(0,(sq-sums*sums/np.maximum(cnt,1))/np.maximum(cnt-1,1));se2=var/np.maximum(cnt,1)
        # Reliability shrinkage: single observations downweighted, multiple observations use estimated uncertainty.
        reli=np.where(cnt[None,:]>1,mu**2/(mu**2+se2+1e-12),.5);mu*=reli
        raw=np.zeros_like(mu);matched=np.zeros_like(mu);active=0;maxmatch=0.
        for u in range(core.shape[0]):
            lo,hi=core.indptr[u:u+2];obs=cnt[lo:hi]>0
            if obs.sum()<2:continue
            x=mu[:,lo:hi][:,obs].copy();x-=x.mean(1,keepdims=True);norm=np.sqrt(np.mean(x*x,axis=1));
            r=x*4; r*=np.minimum(1,.8/(np.max(abs(r),axis=1,keepdims=True)+1e-12));raw[:,lo+np.flatnonzero(obs)]=r
            if norm.min()<=1e-12:continue
            m=x/norm[:,None]*norm[0]*4;m*=min(1,.8/(np.max(abs(m))+1e-12));matched[:,lo+np.flatnonzero(obs)]=m
            rms=np.sqrt(np.mean(m*m,axis=1));maxmatch=max(maxmatch,float(np.ptp(rms)));active+=1
        for bank in (raw,matched):
            assert np.max(abs(bank))<=.8000001
            for u in range(core.shape[0]):assert np.max(abs(bank[:,core.indptr[u]:core.indptr[u+1]].sum(1)))<1e-8
        diag=dict(max_efficiency_error=maxerr,matched_rms_error=maxmatch,matched_active_users=active,users=core.shape[0],observed_edges=int((cnt>0).sum()),edges=ne,episode_games=eligible)
        if diagnostics:
            arr=np.asarray(diagnostics); names=('higher_order_abs_mass_fraction','shapley_banzhaf_direction_distance','shapley_gradient_direction_distance')
            for j,name in enumerate(names):
                z=arr[:,j];z=z[np.isfinite(z)];diag[name+'_mean']=float(z.mean()) if len(z) else None
        assert maxmatch<1e-10;print('PREDICTIVE_MATH' ,json.dumps(diag),flush=True)
        return dict(raw=raw,matched=matched),first,diag

    # Independent small-game check against explicit permutations.
    import itertools
    rng=np.random.default_rng(42); c,err,v=predictive_game(rng.normal(size=(4,3)),rng.normal(size=3),rng)
    ref=np.zeros(4)
    for perm in itertools.permutations(range(4)):
        mask=0
        for i in perm:ref[i]+=v[mask|(1<<i)]-v[mask];mask|=1<<i
    ref/=math.factorial(4);assert np.allclose(ref,c['shapley'],atol=1e-12)
    print('Exact predictive Shapley permutation test passed')

    # Check the analytic gradient on the continuous extension at full membership.
    a=rng.normal(size=(4,3));off=rng.normal(size=3);bg=5
    c,_,_=predictive_game(a,off,rng,bg)
    def continuous(z):
        return -np.logaddexp(0,-(off+z@a)*np.sqrt((bg+len(z)+1)/(bg+z.sum()+1))).mean()
    z=np.ones(4);eye=np.eye(4);eps=1e-5
    fd=np.array([(continuous(z+eps*e)-continuous(z-eps*e))/(2*eps) for e in eye])
    assert np.allclose(fd,c['gradient'],atol=1e-8)
    print('Normalized utility gradient check passed')


    from torch.nn import functional as F

    def weight_core(core,delta,dose):
        w=core.astype(np.float32,copy=True);w.data=np.array(1+dose*delta,dtype=np.float32,copy=True)
        assert np.isfinite(w.data).all() and w.data.min()>=.19999
        assert np.allclose(np.asarray(w.sum(1)),np.asarray(core.sum(1)),atol=2e-4,rtol=1e-6)
        return w

    def contrast_loss(z,initial,ids):
        ids=torch.unique(ids)[:256];a=F.normalize(z[ids],dim=1);b=F.normalize(initial[ids],dim=1);s=a@b.T/PRED_CL_TEMP;y=torch.arange(len(ids),device=DEV)
        return .5*(F.cross_entropy(s,y)+F.cross_entropy(s.T,y))

    def continuation(core,checkpoint,weights,folder,seed,manifest,epochs=CONT_EPOCHS):
        assert len(weights)>=1
        w=weights[0]
        folder.mkdir(parents=True,exist_ok=True);bind_json(folder/'manifest.json',manifest)
        seed_all(seed);m=Projection(w);q=torch.load(checkpoint,map_location='cpu',weights_only=False);m.load_state_dict(q['model']);del q
        opt=torch.optim.Adam(m.parameters(),lr=CONT_LR);sam=PairSampler(core,seed+555);ck=folder/'trained.pt';start=0
        if ck.exists():
            q=torch.load(ck,map_location='cpu',weights_only=False);assert q['manifest']==manifest;m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);sam.rng.set_state(q['sampler']);start=q['epoch'];del q
        keys=np.repeat(np.arange(core.shape[0],dtype=np.int64),np.diff(core.indptr))*core.shape[1]+core.indices
        for ep in range(start,epochs):
            w=weights[min(ep//REFRESH_EVERY,len(weights)-1)]
            ng=normalize(w);m.g=sparse_tensor(ng,DEV);m.gt=sparse_tensor(ng.T.tocsr(),DEV)
            wt=torch.as_tensor(w.data,device=DEV)
            tick=time.monotonic();losses=[];m.train();users=sam.rng.permutation(core.shape[0])
            for lo in range(0,len(users),256):
                u,p,n=sam.pairs(users[lo:lo+256]);
                if not len(u):continue
                ix=np.searchsorted(keys,(u*core.shape[1]+p).cpu().numpy());idx=torch.as_tensor(ix,device=DEV)
                opt.zero_grad(set_to_none=True);U,I=m();margin=(U[u]*(I[p]-I[n])).sum(1)
                loss=(wt[idx]*torch.relu(1-margin)).sum()/256+.001*sum((a*a).sum() for a in m.reg)
                loss+=PRED_CL_WEIGHT*.5*(contrast_loss(U,m.U,u)+contrast_loss(I,m.I,p))
                loss.backward();opt.step();losses.append(float(loss.detach().cpu()))
            assert losses and np.isfinite(losses).all();tmp=ck.with_suffix('.tmp');torch.save(dict(manifest=manifest,model=m.state_dict(),optimizer=opt.state_dict(),sampler=sam.rng.get_state(),epoch=ep+1),tmp);tmp.replace(ck)
            print('CONTINUE',folder.name,ep+1,'/',epochs,'loss',round(float(np.mean(losses)),5),'seconds',round(time.monotonic()-tick,1),flush=True)
        # Restore the graph associated with the final completed epoch even on a fully cached run.
        w=weights[min((epochs-1)//REFRESH_EVERY,len(weights)-1)];ng=normalize(w)
        m.g=sparse_tensor(ng,DEV);m.gt=sparse_tensor(ng.T.tocsr(),DEV)
        m.eval()
        with torch.no_grad():U,I=m();return U.cpu().numpy(),I.cpu().numpy()

    def predict_order(core,U,I,g,gate,w,width=150):
        n,m=core.shape;width=min(width,int((m-core.getnnz(1)).min()));assert width>=K
        out=np.empty((n,width),np.int32);values=np.empty((n,width),float);gb=g.copy();gb.data[:]=1;deg=core.getnnz(0);mu,sd,b=gate
        for lo in range(0,n,128):
            uu=np.arange(lo,min(lo+128,n));h=core[uu];r,c=h.nonzero();seen=np.zeros((len(uu),m),bool);seen[r,c]=True
            def normrank(a):
                low=np.where(seen,np.inf,a).min(1,keepdims=True);high=np.where(seen,-np.inf,a).max(1,keepdims=True);norm=(a-low)/np.maximum(high-low,1e-12)
                ix=np.argsort(-np.where(seen,-np.inf,norm),axis=1,kind='stable');rank=np.empty_like(norm);np.put_along_axis(rank,ix,np.broadcast_to(1/(1+np.arange(m)/K),rank.shape),1);return norm,rank
            cn,cr=normrank((U[uu]@I.T).astype(float));gn,gr=normrank((w[uu]@g).toarray().astype(float));fused=.25*(cn+gn+cr+gr);fused[seen]=-np.inf
            cand=np.argsort(-fused,axis=1,kind='stable')[:,:width];v=np.take_along_axis((h@g).toarray(),cand,1);c=np.take_along_axis((h@gb).toarray(),cand,1);size=np.maximum(1,h.getnnz(1))[:,None];share=c/size
            f=np.stack([np.log1p(deg[cand]),np.log1p(v),share,v/np.maximum(c,1),share*np.log1p(size)],-1);rel=np.take_along_axis(fused,cand,1)+.05*expit(((f-mu)/sd)@b);ix=np.lexsort((cand,-rel),axis=1)
            out[uu]=np.take_along_axis(cand,ix,1);values[uu]=np.take_along_axis(rel,ix,1)
        assert not np.any(np.asarray(core[np.repeat(np.arange(n),width),out.ravel()]).ravel())
        return out,values




    from scipy.stats import wilcoxon, t as student_t
    ROOT=BASE/PROTOCOL
    ROOT.mkdir(parents=True,exist_ok=True)
    if RUN_REAL and RESUME_FROM:
        import shutil
        source=Path(RESUME_FROM);assert (source/'protocol.json').is_file(), 'Supply the saved campaign directory, not its parent.'
        if not (ROOT/'protocol.json').exists():shutil.copytree(source,ROOT,dirs_exist_ok=True)
        else:assert (ROOT/'protocol.json').read_bytes()==(source/'protocol.json').read_bytes(), 'Resume protocol differs'

    def chronological():
        raw=obtain(RAW_ZIP,'ml-1m.zip',HASHES['zip'])
        with zipfile.ZipFile(raw) as z:
            rows=np.array([list(map(int,l.split('::'))) for l in z.read('ml-1m/ratings.dat').decode().splitlines()]); movies=[l.split('::') for l in z.read('ml-1m/movies.dat').decode('latin1').splitlines()]
        pos=rows[rows[:,2]>=4]; users=np.array(sorted(u for u,c in zip(*np.unique(pos[:,0],return_counts=True)) if c>=5)); items=np.array(sorted(int(x[0]) for x in movies)); um={x:i for i,x in enumerate(users)}; im={x:i for i,x in enumerate(items)}
        groups=[([],[]) for _ in range(3)]
        pos=pos[np.lexsort((pos[:,1],pos[:,3],pos[:,0]))]; starts=np.searchsorted(pos[:,0],users,'left');ends=np.searchsorted(pos[:,0],users,'right')
        for u,start,end in zip(users,starts,ends):
            p=pos[start:end];n=len(p);nt=max(1,n//5);nv=max(1,n//10)
            for (us,it),a in zip(groups,(p[:n-nt-nv],p[n-nt-nv:n-nt],p[n-nt:])):us.extend([um[u]]*len(a));it.extend(im[i] for i in a[:,1])
        def mat(x):return sp.csr_matrix((np.ones(len(x[0]),np.float32),x),shape=(len(users),len(items)))
        tr,va,te=map(mat,groups);genres={int(x[0]):x[-1].split('|') for x in movies};labs=sorted(set(g for a in genres.values() for g in a));meta=np.array([[g in genres[i] for g in labs] for i in items],np.float32)
        assert (tr.nnz,va.nnz,te.nnz)==(407809,54854,112609)
        return tr,va,te,meta,users,items

    def split_inputs():
        if PROTOCOL=='temporal':return chronological()
        f,t,m,u,i=load_data();return f,sp.csr_matrix(f.shape,dtype=np.float32),t,m,u,i

    def normal_direction(x):
        x=np.asarray(x,dtype=float);x=x-x.mean();r=np.sqrt(np.mean(x*x));return x/r if r>1e-12 else np.zeros_like(x)

    def match_native(core,bank,U,I,gate,seed):
        # Fixed common support and mean-one/RMS matching across active arms.
        # Degree uses inverse item degree; attention uses learned train-only E4 gate
        # evaluated on interaction features, not a newly fitted attention model.
        sh=bank['matched'][PRED_RULES.index('shapley')].copy();rnd=bank['matched'][PRED_RULES.index('random')].copy();bz=bank['matched'][PRED_RULES.index('banzhaf')].copy();grad=bank['matched'][PRED_RULES.index('gradient')].copy()
        out={r:np.zeros(core.nnz) for r in ('shapley','degree','attention','random','banzhaf','gradient','uniform')};g=graph(core);degree=core.getnnz(0);mu,sd,b=gate;active=0
        for u in range(core.shape[0]):
            a,z=core.indptr[u:u+2];support=np.flatnonzero(np.abs(sh[a:z])>1e-14);items=core.indices[a:z][support]
            if len(items)<2:continue
            # Same learned pairwise feature gate for all arms; no validation/test labels.
            h=core[u].indices
            at=expit(((features(g,h,items,degree)-mu)/sd)@b)
            values=[sh[a:z][support],1/np.sqrt(np.maximum(1,degree[items])),at,rnd[a:z][support],bz[a:z][support],grad[a:z][support]]
            ds=[normal_direction(v) for v in values];target=float(np.sqrt(np.mean((values[0]-np.mean(values[0]))**2)))
            if target<=1e-12 or any(not np.any(v) for v in ds):continue
            target=min(target,.8/max(np.max(np.abs(v)) for v in ds));active+=1
            for r,v in zip(('shapley','degree','attention','random','banzhaf','gradient'),ds):out[r][a+support]=target*v
        for v in out.values():
            assert np.max(np.abs(v),initial=0)<=.800001
            assert all(abs(v[a:z].sum())<1e-8 for a,z in zip(core.indptr[:-1],core.indptr[1:]))
        for r in out:
            if r!='uniform':assert np.allclose(np.add.reduceat(out[r]**2,core.indptr[:-1]),np.add.reduceat(out['shapley']**2,core.indptr[:-1]),atol=1e-9)
        out['shapley_frozen']=sh
        return out,active

    def ranks(scores,mask):
        scores=np.asarray(scores,dtype=float).copy();scores[mask]=-np.inf
        assert np.isfinite(scores[~mask]).all() and np.all((~mask).sum(1)>=K)
        return np.argsort(-scores,axis=1,kind='stable')[:,:K].astype(np.int32)

    def both_orders(core,known,score,g,gate,weighted):
        n,m=core.shape;raw=np.empty((n,K),np.int32);fused=np.empty_like(raw);gb=g.copy();gb.data[:]=1;deg=core.getnnz(0);mu,sd,b=gate
        for lo in range(0,n,128):
            uu=np.arange(lo,min(n,lo+128));rr,cc=known[uu].nonzero();mask=np.zeros((len(uu),m),bool);mask[rr,cc]=True
            s=np.asarray(score(uu),float);raw[uu]=ranks(s,mask)
            def normrank(a):
                low=np.where(mask,np.inf,a).min(1,keepdims=True);high=np.where(mask,-np.inf,a).max(1,keepdims=True);norm=(a-low)/np.maximum(high-low,1e-12)
                ix=np.argsort(-np.where(mask,-np.inf,norm),axis=1,kind='stable');rank=np.empty_like(norm);np.put_along_axis(rank,ix,np.broadcast_to(1/(1+np.arange(m)/K),rank.shape),1);return norm,rank
            cn,cr=normrank(s);gn,gr=normrank((weighted[uu]@g).toarray());f=.25*(cn+gn+cr+gr);f[mask]=-np.inf
            width=min(150,int((~mask).sum(1).min()));cand=np.argsort(-f,axis=1,kind='stable')[:,:width];h=core[uu];v=np.take_along_axis((h@g).toarray(),cand,1);c=np.take_along_axis((h@gb).toarray(),cand,1);size=np.maximum(1,h.getnnz(1))[:,None];share=c/size
            ft=np.stack([np.log1p(deg[cand]),np.log1p(v),share,v/np.maximum(c,1),share*np.log1p(size)],-1);rel=np.take_along_axis(f,cand,1)+.05*expit(((ft-mu)/sd)@b);idx=np.lexsort((cand,-rel),axis=1)[:,:K];fused[uu]=np.take_along_axis(cand,idx,1)
        for o in (raw,fused):assert not np.any(np.asarray(known[np.repeat(np.arange(n),K),o.ravel()]).ravel())
        return raw,fused

    def measure(order,target,profile,meta):
        us=np.flatnonzero(target.getnnz(1)>0);r=order[us];cnt=target.getnnz(1)[us];hit=np.asarray(target[np.repeat(us,K),r.ravel()]).reshape(len(us),K)>0;disc=1/np.log2(np.arange(2,K+2));nd=hit@disc/np.cumsum(disc)[np.minimum(cnt,K)-1];rec=hit.sum(1)/cnt
        tri=np.triu_indices(K,1);ild=1-profile[r[:,tri[0]],r[:,tri[1]]].mean(1);mn=meta/np.maximum(np.linalg.norm(meta,axis=1,keepdims=True),1e-12);mild=[]
        for lo in range(0,len(r),128):
            x=mn[r[lo:lo+128]];mild.extend(1-(x[:,tri[0]]*x[:,tri[1]]).sum(-1).mean(1))
        metrics=dict(ndcg=float(nd.mean()),recall=float(rec.mean()),coverage=float(np.unique(r).size/target.shape[1]),ild=float(ild.mean()),metadata_ild=float(np.mean(mild)),users=len(us));return metrics,nd,rec

    # Pinned local baseline adapters. No official upstream parity claim.
    # Equal tuning budget for every baseline (Point 3): the same learning-rate trials for all models.
    BASELINE_LRS=(5e-4,1e-3,2e-3,4e-3)
    def baseline(core,meta,name,seed,folder,lr):
        from dyhucog.baselines.data import Data
        from dyhucog.baselines.models import Model
        folder.mkdir(parents=True,exist_ok=True);ck=folder/'checkpoint.pt';empty=sp.csr_matrix(core.shape,dtype=np.float32)
        d=Data(core,empty,empty,empty,sp.csr_matrix(meta),(core@sp.csr_matrix(meta)).tocsr(),np.arange(core.shape[0]),np.arange(core.shape[1]),'reviewer_fixed').validate()
        manifest=dict(model=name,seed=seed,core=csrhash(core),epochs=EPOCHS+CONT_EPOCHS,dim=32,layer=2,source=BASELINE_SOURCE_REVISION,batch_users=256,pair_cap=40,lr=float(lr),contrast=.05,objective='hinge',reg=.001)
        bind_json(folder/'manifest.json',manifest);seed_all(seed);m=Model(d,DEV,name=name,dim=32,layers=2).to(DEV);opt=torch.optim.Adam(m.parameters(),lr=lr);sam=PairSampler(core,seed);start=step=0
        if ck.exists():
            q=torch.load(ck,map_location='cpu',weights_only=False);assert q['manifest']==manifest;m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);sam.rng.set_state(q['sampler']);start=q['epoch'];step=q['step']
        for ep in range(start,EPOCHS+CONT_EPOCHS):
            tick=time.monotonic();seed_all(seed*10000+ep);m.train();users=sam.rng.permutation(core.shape[0])[:10000];losses=[]
            # Pair count is equal; the last CONT_EPOCHS epochs use the same continuation schedule.
            if ep==EPOCHS:
                sam=PairSampler(core,seed+555);users=sam.rng.permutation(core.shape[0]);opt=torch.optim.Adam(m.parameters(),lr=CONT_LR)
            for lo in range(0,len(users),256):
                u,p,n=sam.pairs(users[lo:lo+256]);
                if not len(u):continue
                opt.param_groups[0]['lr']=lr*.96**(step//(10000//256)) if ep<EPOCHS else CONT_LR
                opt.zero_grad(set_to_none=True);z,aux=m();margin=m.score(z,u,p)-m.score(z,u,n);loss=torch.relu(1-margin).sum()/256+.001*m.emb.square().sum()
                if name in ('recdcl','hccf','sgl','simgcl','lightgcl'):
                    ix=torch.unique(torch.cat((u,m.nu+p)))[:256];loss=loss+.05*m.contrast(ix,z,aux)
                loss.backward();opt.step();step+=1;losses.append(float(loss.detach().cpu()))
            assert losses and np.isfinite(losses).all();tmp=ck.with_suffix('.tmp');torch.save(dict(manifest=manifest,model=m.state_dict(),optimizer=opt.state_dict(),sampler=sam.rng.get_state(),epoch=ep+1,step=step),tmp);tmp.replace(ck);print('BASELINE',name,seed,ep+1,'/',EPOCHS+CONT_EPOCHS,'seconds',round(time.monotonic()-tick,1),flush=True)
        m.eval()
        with torch.no_grad():
            z,_=m(False)
        def scorer(uu):
            with torch.no_grad():
                return m.score_all(z,torch.as_tensor(uu,device=DEV)).detach().cpu().numpy()
        return scorer

    def tuned_baseline(core,val,meta,name,seed,folder,known,g,gate,profile):
        # Validation selection only: scores on validation use the training graph alone.
        best=None;trials=[]
        for k,lr in enumerate(BASELINE_LRS):
            scorer=baseline(core,meta,name,seed,folder/f'lr{k}',lr)
            _,vf=both_orders(core,core,scorer,g,gate,core)
            vm=measure(vf,val,profile,meta)[0]
            trials.append(dict(lr=lr,val_ndcg=vm['ndcg'],val_recall=vm['recall']))
            if best is None or vm['ndcg']>best[0]:best=(vm['ndcg'],k,scorer)
        dump(folder/'tuning.json',dict(model=name,trials=trials,selected_trial=best[1],selected_lr=BASELINE_LRS[best[1]],budget=len(BASELINE_LRS)))
        return both_orders(core,known,best[2],g,gate,core)



    # One seed stage, resumable. All choices fixed before scoring the test set.
    NATIVE=('shapley_frozen','shapley','uniform','degree','attention','random','banzhaf','gradient')
    MATCHED=('uniform','degree','attention','random','banzhaf','gradient')
    # Native arm for one encoder learning rate (Point 3, equal tuning budget). Each trial is a full
    # pipeline: encoder, reference refresh, predictive credits, matching, continuation. Scores are kept
    # for validation (known=core) and test (known=core+val); selection happens in select_native.
    def native_arm(core,known,seed,folder,lr,g,gate,rules=None):
        global SEED,OUT
        SEED=int(seed);folder.mkdir(parents=True,exist_ok=True);OUT=folder/'encoder';OUT.mkdir(parents=True,exist_ok=True)
        manifest=dict(protocol=PROTOCOL,core=csrhash(core),seed=SEED,epochs=EPOCHS,architecture='E4 reconstructed projection',revision='reviewer-fixed-v3',device=DEVICE,player_coverage='full_history_chunks_le_8',encoder_lr=float(lr))
        bind_json(OUT/'manifest.json',manifest);U,I=train_encoder(core,manifest,lr);ck=OUT/'encoder.pt'
        # Credits for weighted phase p come from a shared uniform reference trajectory at epoch
        # p*REFRESH_EVERY (chained segments of REFRESH_EVERY epochs), so every arm receives
        # weights from the same embeddings.
        w0=core.copy();phases=weighted_phases();embeddings=[I];refs=[None];prev=ck
        for p in range(1,phases):
            ref=folder/f'reference_{p}'
            embeddings.append(continuation(core,prev,[w0],ref,SEED+p,dict(kind='uniform_refresh',encoder=sha(ck),source=sha(prev),phase=p,epochs=REFRESH_EVERY),epochs=REFRESH_EVERY)[1]);prev=ref/'trained.pt';refs.append(sha(prev))
        deltas=[];diag=[]
        for phase,embedding in enumerate(embeddings):
            path=folder/f'phase{phase}.npz';mfile=folder/f'phase{phase}.json';bind_json(folder/f'phase{phase}_manifest.json',dict(encoder=sha(ck),reference=refs[phase],phase=phase,episodes=PRED_EPISODES,seed=SEED))
            if path.exists():
                assert mfile.exists();q=np.load(path,allow_pickle=False);deltas.append({r:q[r] for r in NATIVE});diag.append(json.loads(mfile.read_text()));q.close()
            else:
                bank,_,maths=predictive_credit_bank(core,SEED+10000*phase,embedding);d,active=match_native(core,bank,U,embedding,gate,SEED);maths['common_control_active_users']=active;maths['player_coverage']='full_history_chunks_le_8';dump(mfile,maths);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**d);tmp.replace(path);deltas.append(d);diag.append(maths)
        for name in rules or NATIVE:
            f=folder/name;f.mkdir(exist_ok=True);scored=f/'scored.npz';weights=[weight_core(core,x[name],FIXED_NATIVE_DOSE) for x in deltas];decl=dict(encoder=sha(ck),seed=SEED,epochs=CONT_EPOCHS,rule=name,encoder_lr=float(lr),weights=[hashlib.sha256(w.data.tobytes()).hexdigest() for w in weights]);bind_json(f/'order_manifest.json',decl)
            if not scored.exists():
                a,b=continuation(core,ck,weights,f,SEED,decl,epochs=CONT_EPOCHS);score=lambda uu:a[uu]@b.T
                vr,vf=both_orders(core,core,score,g,gate,weights[-1]);out=dict(val_raw=vr,val_fused=vf)
                if known is not None:raw,fused=both_orders(core,known,score,g,gate,weights[-1]);out.update(raw=raw,fused=fused)
                tmp=scored.with_suffix('.tmp.npz');np.savez_compressed(tmp,**out);tmp.replace(scored)
            print('NATIVE DONE',SEED,float(lr),name,flush=True)
        return diag

    # Selection (Point 3): the encoder learning rate with the best validation fused NDCG@20 of the
    # DyHuCoG (shapley) arm. Every native rule uses that same trial, so the paired comparisons of
    # Point 1 differ only in the edge weights. Test is never used to select.
    def select_native(folder,lrs,val,profile,meta):
        trials={name:[] for name in NATIVE}
        for k,lr in enumerate(lrs):
            for name in NATIVE:
                with np.load(folder/f'native_lr{k}'/name/'scored.npz',allow_pickle=False) as q:
                    vm=measure(q['val_fused'],val,profile,meta)[0]
                trials[name].append(dict(lr=float(lr),val_ndcg=vm['ndcg'],val_recall=vm['recall']))
        best=max(range(len(lrs)),key=lambda k:(trials['shapley'][k]['val_ndcg'],-k))
        for name in NATIVE:
            with np.load(folder/f'native_lr{best}'/name/'scored.npz',allow_pickle=False) as q:orders={x:q[x] for x in ('raw','fused')}
            f=folder/name;f.mkdir(exist_ok=True);p=f/'orders.npz';tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**orders);tmp.replace(p)
            dump(f/'tuning.json',dict(rule=name,trials=trials[name],selected_by='shapley',selected_trial=best,selected_lr=float(lrs[best]),budget=len(lrs)))
        return {name:float(lrs[best]) for name in NATIVE}

    def run_seed(core,val,known,meta,seed,folder,baselines=True):
        global SEED
        stage_start=time.monotonic();SEED=int(seed);folder.mkdir(parents=True,exist_ok=True);profile=profile_for(core)
        players,held=episode_plan(core);r,g0=reduced_graph(core,held[0]);gate=train_attention((r,g0,held[0]),core);g=graph(core)
        arms={}
        for k,lr in enumerate(BASELINE_LRS):
            arms[k]=native_arm(core,known,seed,folder/f'native_lr{k}',lr,g,gate)
        selected=select_native(folder,BASELINE_LRS,val,profile,meta)
        if baselines:
            for name in BASELINE_NAMES:
                f=folder/('baseline_'+name);f.mkdir(exist_ok=True);p=f/'orders.npz'
                if not p.exists():
                    raw,fused=tuned_baseline(core,val,meta,name,SEED,f,known,g,gate,profile);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,raw=raw,fused=fused);tmp.replace(p)
                print('BASELINE DONE',SEED,name,flush=True)
        dump(folder/'completed.json',dict(seed=SEED,native=list(NATIVE),baselines=list(BASELINE_NAMES) if baselines else [],math={f'native_lr{k}':v for k,v in arms.items()},native_selected_lr=selected,native_lrs=[float(x) for x in BASELINE_LRS],last_invocation_seconds=time.monotonic()-stage_start))

    # Validation-only schedule pilot: chooses how many of the 124 epochs are Shapley-weighted
    # before the campaign is locked. The test split is never scored here.
    PILOT_RULES=('shapley','uniform','banzhaf')
    def schedule_pilot(core,val,meta,seed,root,schedules,lr):
        global EPOCHS,CONT_EPOCHS
        root.mkdir(parents=True,exist_ok=True);prior=(EPOCHS,CONT_EPOCHS);profile=profile_for(core);rows=[]
        players,held=episode_plan(core);r,g0=reduced_graph(core,held[0]);gate=train_attention((r,g0,held[0]),core);g=graph(core)
        for u,w in schedules:
            EPOCHS,CONT_EPOCHS=u,w;tick=time.monotonic();folder=root/f'schedule_{u}_{w}'
            native_arm(core,None,seed,folder,lr,g,gate,PILOT_RULES)
            row=dict(unweighted=u,weighted=w,phases=weighted_phases(),lr=lr,seed=int(seed),seconds=round(time.monotonic()-tick,1))
            for name in PILOT_RULES:
                with np.load(folder/name/'scored.npz',allow_pickle=False) as q:vm=measure(q['val_fused'],val,profile,meta)[0]
                row[f'{name}_val_ndcg']=vm['ndcg'];row[f'{name}_val_recall']=vm['recall']
            row['shapley_minus_uniform']=row['shapley_val_ndcg']-row['uniform_val_ndcg'];row['shapley_minus_banzhaf']=row['shapley_val_ndcg']-row['banzhaf_val_ndcg']
            rows.append(row);dump(root/'pilot.json',dict(split='validation only',rules=list(PILOT_RULES),refresh_every=REFRESH_EVERY,rows=rows));print('PILOT',json.dumps(row),flush=True)
        EPOCHS,CONT_EPOCHS=prior
        return rows

    if RUN_REAL and args.schedule_pilot:
        core,val,_,meta,user_ids,item_ids=split_inputs();assert val.nnz>0,'The pilot needs a validation split. Use --protocol temporal.'
        schedules=[tuple(int(x) for x in s.split(':')) for s in args.schedule_pilot]
        assert all(len(s)==2 and s[0]>=0 and s[1]>0 for s in schedules) and args.pilot_seed not in SEEDS
        schedule_pilot(core,val,meta,args.pilot_seed,BASE/f'{PROTOCOL}_schedule_pilot',schedules,args.pilot_lr)
        raise SystemExit(0)

    if RUN_REAL:
        core,val,test,meta,user_ids,item_ids=split_inputs();known=core+val;assert not known.multiply(test).nnz and not core.multiply(val).nnz
        assert val.nnz>0,'Learning-rate selection needs a validation split; the released protocol has none. Use --protocol temporal.'
        protocol=dict(protocol=PROTOCOL,seeds=list(SEEDS),core=csrhash(core),val=csrhash(val),test=csrhash(test),known=csrhash(known),source=BASELINE_SOURCE_REVISION,epochs=EPOCHS,continuation_epochs=CONT_EPOCHS,episodes=PRED_EPISODES,refresh_every=REFRESH_EVERY,weighted_phases=weighted_phases(),dose=FIXED_NATIVE_DOSE,native=list(NATIVE),baseline=list(BASELINE_NAMES) if RUN_BASELINES else [],pair_cap=40,batch_users=256,selection='equal budget: 4 learning-rate trials per method (native encoder and each baseline); native rules share the trial selected for shapley; validation NDCG@20 only; test scored once per selected trial',rating_min=4,catalogue=core.shape[1],player_coverage='full_history_chunks_le_8',baseline_lrs=list(BASELINE_LRS),native_lrs=list(BASELINE_LRS),baseline_selection='validation NDCG@20 only')
        bind_json(ROOT/'protocol.json',protocol);print('LOCKED',protocol,flush=True)
        for seed in RUN_SEEDS:
            print('START SEED',seed,flush=True);run_seed(core,val,known,meta,seed,ROOT/f'seed_{seed}',RUN_BASELINES)


    # Local synthetic smoke test (RUN_REAL=False and DEVICE=cpu). No real data or scientific claims.
    if not RUN_REAL:
        from tempfile import TemporaryDirectory
        rg=np.random.default_rng(17);a=np.zeros((12,32),np.float32)
        for j in range(12):a[j,rg.choice(32,8,replace=False)]=1
        tiny=sp.csr_matrix(a);b=np.zeros_like(a)
        for j in range(12):b[j,rg.choice(np.flatnonzero(a[j]==0),2,replace=False)]=1
        tg=sp.csr_matrix(b);meta=np.eye(32, dtype=np.float32)[:,:6]
        prior=(EPOCHS,CONT_EPOCHS,REFRESH_EVERY,PRED_EPISODES)
        EPOCHS,CONT_EPOCHS,REFRESH_EVERY,PRED_EPISODES=1,2,1,1
        # Defaults on continuation were bound earlier: use an explicit epoch argument during this test.
        with TemporaryDirectory() as t:
            folder=Path(t);OUT=folder/'encoder';OUT.mkdir();U,I=train_encoder(tiny,{'smoke':True});players,held=episode_plan(tiny);red,g0=reduced_graph(tiny,held[0]);gate=train_attention((red,g0,held[0]),tiny);g=graph(tiny)
            bank,_,diag=predictive_credit_bank(tiny,SEED,I);ds,active=match_native(tiny,bank,U,I,gate,SEED);assert set(ds)==set(NATIVE)
            w=weight_core(tiny,ds['shapley_frozen'],1.)
            U2,I2=continuation(tiny,OUT/'encoder.pt',[w,w],folder/'arm',SEED,{'smoke':True},epochs=2)
            raw,fused=both_orders(tiny,tiny,lambda uu:U2[uu]@I2.T,g,gate,w);m,nd,rec=measure(fused,tg,profile_for(tiny),meta)
            assert len(nd)==12 and 0<=m['ndcg']<=1 and 0<=m['recall']<=1
            bl_raw,bl_fused=tuned_baseline(tiny,tg,meta,'mf',SEED,folder/'baseline_mf',tiny,g,gate,profile_for(tiny))
            assert bl_raw.shape==(12,K) and bl_fused.shape==(12,K)
            assert len(json.loads((folder/'baseline_mf'/'tuning.json').read_text())['trials'])==len(BASELINE_LRS)
            assert not np.any(np.asarray(tiny[np.repeat(np.arange(12),K),bl_fused.ravel()]).ravel())
            for k,lr in enumerate(BASELINE_LRS[:2]):
                native_arm(tiny,tiny,SEED,folder/f'native_lr{k}',lr,g,gate)
            select_native(folder,BASELINE_LRS[:2],tg,profile_for(tiny),meta)
            assert len(json.loads((folder/'shapley'/'tuning.json').read_text())['trials'])==2
            assert np.load(folder/'shapley'/'orders.npz')['fused'].shape==(12,K)
            run_seed(tiny,tg,tiny,meta,SEED,folder/'seed_smoke',False)
            done=json.loads((folder/'seed_smoke'/'completed.json').read_text())
            assert set(done['math'])=={f'native_lr{k}' for k in range(len(BASELINE_LRS))} and set(done['native_selected_lr'])==set(NATIVE)
            assert len(set(done['native_selected_lr'].values()))==1
            rows=schedule_pilot(tiny,tg,meta,SEED+1,folder/'pilot',[(1,2),(0,3)],1e-3)
            assert [(x['unweighted'],x['weighted'],x['phases']) for x in rows]==[(1,2,2),(0,3,3)]
            assert not (folder/'pilot'/'schedule_0_3'/'shapley'/'orders.npz').exists() and 'raw' not in np.load(folder/'pilot'/'schedule_0_3'/'shapley'/'scored.npz').files
            print('Synthetic native training, matching, full-ranking and metric tests passed; no scientific result.',flush=True)
        EPOCHS,CONT_EPOCHS,REFRESH_EVERY,PRED_EPISODES=prior



    # Assessment only after all locked arms complete; no selective row removal.
    if RUN_REAL:
        missing=[s for s in SEEDS if not (ROOT/f'seed_{s}'/'completed.json').exists()]
        if missing:print('Assessment not started; remaining seeds:',missing,flush=True)
    if RUN_REAL and not missing:
        methods=list(NATIVE)+(['baseline_'+x for x in BASELINE_NAMES] if RUN_BASELINES else []);records=[];paired={};distributions=[];profile=profile_for(core);eligible=np.flatnonzero(test.getnnz(1)>0)
        for seed in SEEDS:
            folder=ROOT/f'seed_{seed}';assert (folder/'completed.json').exists()
            for name in methods:
                with np.load(folder/name/'orders.npz',allow_pickle=False) as q:
                    for mode in ('raw','fused'):
                        o=q[mode];assert not np.any(np.asarray(known[np.repeat(np.arange(core.shape[0]),K),o.ravel()]).ravel());m,nd,rec=measure(o,test,profile,meta);records.append(dict(seed=seed,model=name,mode=mode,**m));paired[f'{seed}_{name}_{mode}_ndcg']=nd;paired[f'{seed}_{name}_{mode}_recall']=rec
                        for metric,values in [('ndcg',nd),('recall',rec)]:
                            quart=np.quantile(values,[.25,.5,.75]);distributions.append(dict(seed=seed,model=name,mode=mode,metric=metric,q25=float(quart[0]),median=float(quart[1]),q75=float(quart[2]),zeros=int((values==0).sum()),users=len(values)))
        pd.DataFrame(distributions).to_csv(ROOT/'per_user_distributions.csv',index=False);df=pd.DataFrame(records);df.to_csv(ROOT/'seed_metrics.csv',index=False);agg=df.groupby(['mode','model'])[['ndcg','recall','coverage','ild','metadata_ild']].agg(['mean','std']);agg.to_csv(ROOT/'benchmark.csv');display(agg)
        np.savez_compressed(ROOT/'paired_users.npz',users=user_ids[eligible],**paired)
        comparisons=[]
        for mode in ('raw','fused'):
            for metric in ('ndcg','recall'):
                pairs=[('shapley',x) for x in MATCHED]+[('shapley_frozen',x) for x in methods if x.startswith('baseline_')]+[('shapley_frozen','uniform')]
                for primary,method in pairs:
                    ds=np.stack([paired[f'{seed}_{primary}_{mode}_{metric}']-paired[f'{seed}_{method}_{mode}_{metric}'] for seed in SEEDS]);du=ds.mean(0);dm=ds.mean(1);n=len(du);mean=float(du.mean());se=du.std(ddof=1)/np.sqrt(n);half=float(student_t.ppf(.975,n-1)*se);w=wilcoxon(du) if np.any(du) else None;t=ttest_1samp(du,0) if se>0 else None;seed_half=float(student_t.ppf(.975,len(dm)-1)*dm.std(ddof=1)/np.sqrt(len(dm))) if len(dm)>1 else float('nan');comparisons.append(dict(mode=mode,metric=metric,primary=primary,control=method,n=n,delta=mean,ci_low=mean-half,ci_high=mean+half,dz=float(mean/du.std(ddof=1)) if du.std(ddof=1)>0 else 0.,t=float(t.statistic) if t else 0.,p_t=float(t.pvalue) if t else 1.,W=float(w.statistic) if w else 0.,p_w=float(w.pvalue) if w else 1.,seed_ci_low=mean-seed_half,seed_ci_high=mean+seed_half,positive_seeds=int((dm>0).sum())))
        cf=pd.DataFrame(comparisons)
        for _,ix in cf.groupby(['mode','metric','primary']).groups.items():
            pv=cf.loc[ix,'p_w'].to_numpy();order=np.argsort(pv);out=np.empty(len(pv));out[order]=np.minimum(1,np.maximum.accumulate((len(pv)-np.arange(len(pv)))*pv[order]));cf.loc[ix,'holm_w']=out
        cf.to_csv(ROOT/'paired_comparisons.csv',index=False);display(cf);audit={}
        for mode in ('raw','fused'):
            z=cf[(cf['mode']==mode)&(cf.metric=='ndcg')&(cf.primary=='shapley')&cf.control.isin(MATCHED)];passed=int(((z.delta>=MARGIN)&(z.ci_low>0)&(z.holm_w<.05)).sum());audit[mode]=dict(matched_controls_total=len(z),passed_margin=passed,unresolved_pct=100*(len(z)-passed)/len(z),tuned_controls='not evaluated; fixed settings')
        dump(ROOT/'verdict.json',dict(protocol=protocol,complete=bool(RUN_BASELINES and len(SEEDS)==5),results=audit,scope='five training seeds on one fixed partition; local baseline adapters; no untouched confirmation on reused E4 split; margin diagnostic not full symmetric-quality admission'))
        print('COMPLETE',ROOT,flush=True)

