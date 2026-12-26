"""Exploratory exact Shapley game of actual auxiliary parameter-update actions.
Requires an existing adaptive campaign checkpoint. No assessment/test labels
are used for action selection or audit. The old checkpoint has seen training
probes, so this is a diagnostic, NOT independent confirmation.
"""
import argparse, itertools, json, math, time
from pathlib import Path
import numpy as np

NAMES = ("contrast", "reconstruction_ib", "hyper_context", "diversity")
METHODS = ("rank_only", "uniform", "shapley", "singleton", "loo",
           "directional", "random", "shuffle", "inverse")

def exact_shapley(v):
    v = np.asarray(v, dtype=np.float64)
    n = int(round(math.log2(len(v))))
    if n < 1 or len(v) != 1 << n or not np.isfinite(v).all():
        raise ValueError("finite complete binary-mask game required")
    p = np.zeros(n)
    for i in range(n):
        for s in range(1 << n):
            if s & (1 << i): continue
            k = s.bit_count()
            p[i] += math.factorial(k)*math.factorial(n-k-1)/math.factorial(n)*(v[s | (1 << i)]-v[s])
    return p

def mobius(v):
    h = np.asarray(v, dtype=np.float64).copy()
    for i in range(int(math.log2(len(h)))):
        for s in range(len(h)):
            if s & (1 << i): h[s] -= h[s ^ (1 << i)]
    return h

def coefficients(score, strength=.75):
    s = np.asarray(score, dtype=np.float64)
    if not np.isfinite(s).all(): raise ValueError("nonfinite credit")
    z = (s-s.mean())/max(s.std(), 1e-7)
    x = np.exp(z-z.max()); x /= x.sum()
    return (1-strength)+strength*len(s)*x

def self_test():
    n=4
    additive=np.array([sum(i+1 for i in range(n) if s&(1<<i)) for s in range(1<<n)],float)
    assert np.allclose(exact_shapley(additive),[1,2,3,4])
    v=additive+np.array([8. if s&3==3 else 0. for s in range(16)])
    assert np.allclose(exact_shapley(v),[5,6,3,4])
    assert np.isclose(exact_shapley(v).sum(),v[-1]-v[0])
    assert np.isclose(mobius(v)[3],8)
    assert np.allclose(coefficients(np.zeros(4)),np.ones(4))
    for s in (np.arange(4),-np.arange(4),np.ones(4)):
        a=coefficients(s)
        assert np.isclose(a.sum(),4) and min(a)>=.25
    print("exact-game self tests passed")

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path,default=Path("action_pilot.json"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--users",type=int,default=128)
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--rank-lr",type=float,default=.02)
    p.add_argument("--aux-ratio",type=float,default=.5)
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.run is None or args.data is None: p.error("--run and --data are required")
    if min(args.rounds,args.users,args.batch)<1 or args.rank_lr<=0 or args.aux_ratio<=0:
        p.error("invalid pilot budget")
    import torch
    from torch.nn import functional as F
    from types import SimpleNamespace
    from tools.adaptive_dyhucog import data_for, sha
    from tools.adaptive_training import make_model, restore, write
    from dyhucog.data import triples
    from dyhucog.train import div_loss, seed_everything
    start=time.perf_counter()
    declaration=json.loads((args.run/"declaration.json").read_text())["config"]
    declaration["data"]=str(args.data)
    a=SimpleNamespace(**declaration)
    torch.set_num_threads(a.threads)
    device=torch.device(args.device)
    d,_=data_for(a)
    locked=json.loads((args.run/"locked_candidates.json").read_text())["entries"]
    e=locked["adaptive_confidence"]
    # Relocate paths when previous Kaggle output is attached as a dataset.
    old=Path(e["path"])
    ckpath=args.run/"adaptive_confidence"/old.name/"selected.pt"
    if sha(ckpath)!=e["sha256"]: raise ValueError("checkpoint digest mismatch")
    cfg=e["cfg"]
    trial_decl=json.loads((ckpath.parent/"config.json").read_text())
    if trial_decl["split"]!=d.fingerprint: raise ValueError("split mismatch")
    ck=torch.load(ckpath,map_location="cpu",weights_only=False)
    m=make_model(d,device,a.dim,cfg,a.seed,"adaptive",None)
    restore(m,ck["parameters"],ck["weights"])
    # Probe only residual/module parameters; freeze backbone and intent encoder.
    # This isolates whether auxiliary gradients improve the existing full model.
    m.phase(ck["best"]["epoch"])
    m.live_emb=False; m.live_intent=False
    m.emb.requires_grad_(False); m.intent_encoder.requires_grad_(False)
    m.clear_cache(); m.eval()
    params=[q for q in m.parameters() if q.requires_grad]
    base=[q.detach().clone() for q in params]
    keys=np.repeat(np.arange(d.shape[0],dtype=np.int64),np.diff(d.core.indptr))*d.shape[1]+d.core.indices
    eligible=np.flatnonzero(np.diff(d.probe.indptr)>0)
    if len(eligible)<2: raise ValueError("need disjoint probe users")
    if not params: raise ValueError("no trainable residual parameters")
    seen=d.train
    def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.long)
    def norm(xs):return float(torch.sqrt(sum(x.square().sum() for x in xs)).detach())
    def apply(rank,actions,coef,match_norm=None):
        with torch.no_grad():
            combined=[sum(float(c)*v[j] for c,v in zip(coef,actions)) for j in range(len(params))]
            scale=1.
            if match_norm is not None:
                n=norm(combined); scale=match_norm/n if n>1e-15 else 0.
            for q,b,r,x in zip(params,base,rank,combined):q.copy_(b+r+scale*x)
        m.clear_cache()
    def reset():
        with torch.no_grad():
            for q,b in zip(params,base):q.copy_(b)
        m.clear_cache()
    def probe_pairs(users,rng):
        u=[];pos=[];neg=[]
        for i in users:
            pp=d.probe[i].indices
            blocked=set(seen[i].indices)
            if len(blocked)==d.shape[1]:continue
            for j in rng.choice(pp,min(2,len(pp)),replace=False):
                for _ in range(8):
                    k=int(rng.integers(d.shape[1]))
                    while k in blocked:k=int(rng.integers(d.shape[1]))
                    u.append(i);pos.append(j);neg.append(k)
        if not u: raise ValueError("empty probe")
        return tuple(tensor(x) for x in (u,pos,neg))
    @torch.no_grad()
    def probe_loss(pairs):
        z,_=m(False);u,p,n=pairs
        margin=m.score(z,u,p)-m.score(z,u,n)
        return float(F.softplus(-margin).double().mean())
    @torch.no_grad()
    def audit_metrics(users,pairs):
        z,_=m(False)
        u,p,n=pairs
        margin=m.score(z,u,p)-m.score(z,u,n)
        loss=float(F.softplus(-margin).double().mean())
        scores=m.score_all(z,tensor(users))
        rr,cc=d.core[users].nonzero();scores[rr,cc]=-torch.inf
        k=min(20,d.shape[1]);top=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:k].cpu().numpy()
        hits=np.asarray(d.probe[np.repeat(users,k),top.ravel()]).reshape(top.shape)>0
        discounts=1/np.log2(np.arange(2,k+2))
        counts=np.diff(d.probe.indptr)[users]
        ideal=np.r_[0.,np.cumsum(discounts)][np.minimum(counts,k)]
        return dict(loss=loss,ndcg=float(np.mean((hits*discounts).sum(1)/ideal)),
                    recall=float(np.mean(hits.sum(1)/counts)))
    def grad(loss,retain=True):
        if not loss.requires_grad:return [torch.zeros_like(q) for q in params]
        g=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
        return [torch.zeros_like(q) if x is None else x.detach() for q,x in zip(params,g)]
    def actions_for(rng):
        u,p,n=triples(d,rng)
        u,p,n=u[:args.batch],p[:args.batch],n[:args.batch]
        ix=np.searchsorted(keys,u*d.shape[1]+p)
        uu,pp,nn=tensor(u),tensor(p),tensor(n)
        z,aux=m(False)
        margin=m.query_margin(z,aux,uu,pp,nn,tensor(ix))
        rank=F.softplus(-margin).mean()
        ids=torch.unique(torch.cat((uu,m.nu+pp,m.nu+nn)))
        ids=ids[tensor(rng.choice(len(ids),min(1024,len(ids)),replace=False))]
        h=aux["hyper"]
        hr=.1*F.softplus(-(h[uu]*(h[m.nu+pp]-h[m.nu+nn])).sum(-1)).mean()
        ctx=.005*(1-F.cosine_similarity(aux["views"][1][uu],aux["views"][1][m.nu+pp])).mean()
        losses=(m.contrast(ids,z,aux), .01*aux["rec"]+.001*aux["ib"],
                hr+ctx, cfg["diversity"]*div_loss(m,z,uu[:256],pp[:256],nn[:256],rng))
        r=[-args.rank_lr*x for x in grad(rank)]
        target=norm(r)*args.aux_ratio/len(NAMES)
        directions=[]
        for loss in losses:
            g=grad(loss); n=norm(g)
            directions.append([-target*x/n if n>1e-15 else torch.zeros_like(x) for x in g])
        return r,directions
    rounds=[]
    for j in range(args.rounds):
        seed_everything(a.seed*1000+j)
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,991,j]))
        reset()
        split=rng.permutation(eligible)
        count=min(args.users,len(split)//2)
        cal_users=np.sort(split[:count]);audit_users=np.sort(split[count:2*count])
        cal=probe_pairs(cal_users,rng);audit=probe_pairs(audit_users,rng)
        initial=audit_metrics(audit_users,audit)
        rank,actions=actions_for(rng)
        v=[]
        for mask in range(16):
            apply(rank,actions,[float(bool(mask&(1<<i))) for i in range(4)])
            v.append(-probe_loss(cal))
        v=np.array(v);phi=exact_shapley(v);h=mobius(v)
        singleton=v[1<<np.arange(4)]-v[0]
        loo=v[-1]-v[15^(1<<np.arange(4))]
        fd=[]
        for i in range(4):
            c=np.zeros(4);c[i]=.1;apply(rank,actions,c)
            fd.append((-probe_loss(cal)-v[0])/.1)
        scores={"uniform":np.zeros(4),"shapley":phi,"singleton":singleton,
                "loo":loo,"directional":np.array(fd),"random":rng.normal(size=4),
                "shuffle":rng.permutation(phi),"inverse":-phi}
        un=sum(np.abs(h[mask]) for mask in range(1,16) if mask.bit_count()>=2)
        total=sum(np.abs(h[1:]))
        uniform_norm=norm([sum(v[i] for v in actions) for i in range(len(params))])
        metrics={}
        for name in METHODS:
            c=np.zeros(4) if name=="rank_only" else coefficients(scores[name])
            apply(rank,actions,c,None if name=="rank_only" else uniform_norm)
            met=audit_metrics(audit_users,audit)
            metrics[name]=dict(**met,coefficients=c.tolist(),cal_loss=probe_loss(cal))
        row=dict(round=j,cal_users=count,audit_users=count,initial=initial,
                 utility=v.tolist(),shapley=phi.tolist(),singleton=singleton.tolist(),
                 directional=fd,efficiency_error=float(abs(phi.sum()-(v[-1]-v[0]))),
                 interaction_fraction=float(un/max(total,1e-15)),interaction_abs=float(un),
                 utility_range=float(np.ptp(v)),rank_norm=norm(rank),
                 action_norms=[norm(x) for x in actions],uniform_aux_norm=uniform_norm,
                 metrics=metrics)
        rounds.append(row);print(json.dumps(row),flush=True)
        reset()
        # Incrementally save progress; never mutate input campaign checkpoints.
        args.out.parent.mkdir(parents=True,exist_ok=True)
        write(args.out,dict(scope="exploratory; reused training-probe checkpoint; no original assessment or test",
             source_checkpoint=e["sha256"],players=list(NAMES),rounds=rounds,
             seconds=time.perf_counter()-start))
    means={name:{k:float(np.mean([r["metrics"][name][k] for r in rounds]))
                 for k in ("loss","ndcg","recall")} for name in METHODS}
    gaps={name:means["shapley"]["ndcg"]-means[name]["ndcg"] for name in METHODS if name!="shapley"}
    result=dict(scope="exploratory; repeated checkpoint interventions, not independent seeds",
                source_checkpoint=e["sha256"],players=list(NAMES),rounds=rounds,means=means,
                ndcg_gaps=gaps,seconds=time.perf_counter()-start)
    write(args.out,result);print(json.dumps(dict(means=means,ndcg_gaps=gaps,seconds=result["seconds"]),indent=2))
if __name__=="__main__":main()
