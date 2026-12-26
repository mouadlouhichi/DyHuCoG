"""V6 actual DyHuCoG retraining with cooperative training-example weights.

Fixed common graph, checkpoint, negatives, epochs and total per-user loss mass.
The local valuation game is a proxy; this stage tests transfer to the actual
global learner. Outer validation is locked and never used for selection.
"""
import argparse, hashlib, json, math, time, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from dyhucog.data import triples
from dyhucog.train import seed_everything,sample_negatives,div_loss,save_torch
from dyhucog.evaluate import evaluate
from dyhucog.report import paired,holm
from tools.reproduction_data_v4 import data_for
from tools.reproduction_training_v4 import (make_model,known_view,parameters,restore,
    write,optimizer,score_key)
from tools.reproduction_campaign_v4 import model_from
from tools.adaptive_dyhucog import sha
from tools.shapley_data_game_v6 import RULES,value,self_test
from tools.fusion_v4 import Bank,FusionScorer,grid

def checkpoint(m):
    return dict(parameters=parameters(m),weights=m.weight.detach().cpu().numpy().copy())

def build(a,d,device,cfg,state):
    m=make_model(known_view(d),device,a.dim,cfg,a.seed,"adaptive",None)
    restore(m,state["parameters"],state["weights"])
    m.clear_cache();m.eval()
    return m

def load(p):
    return torch.load(p,map_location="cpu",weights_only=False)

def train_arm(a,d,device,cfg,state,anchor_z,weights,folder,epochs,batch,lr,
              seed,stage,contrast_weighted=False):
    folder.mkdir(parents=True,exist_ok=True)
    # All arms have the same fixed graph, including initially uniform
    # edge credit. Only example-loss weights vary.
    m=build(a,d,device,cfg,state)
    m.cfg["mode"]="embeddings";m.phase(100)
    opt=optimizer(m,dict(cfg,lr=lr,backbone_lr=lr*.5),"adaptive")
    train_data=known_view(d)
    wt=torch.as_tensor(weights,device=device)
    keys=np.repeat(np.arange(d.shape[0],dtype=np.int64),np.diff(d.core.indptr))*d.shape[1]+d.core.indices
    start=0;hist=[];latest=folder/"latest.pt"
    if latest.exists():
        ck=load(latest);restore(m,ck["parameters"],ck["weights"])
        opt.load_state_dict(ck["optimizer"]);start=ck["epoch"];hist=ck["history"]
        if start>epochs:raise ValueError("resume beyond budget")
    for epoch in range(start+1,epochs+1):
        tick=time.perf_counter()
        seed_everything(seed*1000+epoch)
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,1]))
        loss_rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,2]))
        u,p,n=triples(train_data,rng)
        edge=np.searchsorted(keys,u*d.shape[1]+p)
        if not np.array_equal(keys[edge],u*d.shape[1]+p):raise ValueError("edge alignment")
        cand=sample_negatives(train_data,u,n,4,np.random.default_rng(np.random.SeedSequence([seed,epoch,3])))
        # Shared fixed teacher hard negatives: no policy gets an easier
        # negative set, nor additional examples/gradient steps.
        chunks=[]
        with torch.no_grad():
            for ix in range(0,len(u),batch):
                sl=slice(ix,ix+batch)
                uu=torch.as_tensor(u[sl],device=device)
                cc=torch.as_tensor(cand[sl],device=device)
                scores=(anchor_z[uu,None]*anchor_z[m.nu+cc]).sum(-1)-m.tail_bias[cc]
                chunks.append(cc.gather(1,scores.argmax(1,keepdim=True)).squeeze(1).cpu().numpy())
        n=np.concatenate(chunks)
        rate=.5+.5*.5*(1+math.cos(math.pi*(epoch-1)/max(1,epochs-1)))
        for group,r in zip(opt.param_groups,(lr,lr*.5,lr*.25)):group["lr"]=r*rate
        m.train();sums=[];rank_losses=[];grad=0.
        for ix in range(0,len(u),batch):
            sl=slice(ix,ix+batch)
            uu,pp,nn,ee=[torch.as_tensor(x[sl],device=device) for x in (u,p,n,edge)]
            opt.zero_grad(set_to_none=True)
            z,aux=m()
            margin=m.query_margin(z,aux,uu,pp,nn,ee)
            w=wt[ee]
            # Deliberately do not divide by each minibatch's sum of weights:
            # this preserves equal TOTAL per-user loss mass over an epoch.
            rank=(w*F.softplus(-margin)).mean()
            with torch.no_grad():
                teacher=(anchor_z[uu]*(anchor_z[m.nu+pp]-anchor_z[m.nu+nn])).sum(-1)-m.tail_bias[pp]+m.tail_bias[nn]
            ids=torch.unique(torch.cat((uu,m.nu+pp,m.nu+nn)))
            ids=ids[torch.as_tensor(loss_rng.choice(len(ids),min(a.cl_samples,len(ids)),replace=False),device=device)]
            cl=m.contrast(ids,z,aux);h=aux["hyper"]
            hr=.1*F.softplus(-(h[uu]*(h[m.nu+pp]-h[m.nu+nn])).sum(-1)).mean()
            ctx=.005*(1-F.cosine_similarity(aux["views"][1][uu],aux["views"][1][m.nu+pp])).mean()
            # Optional matched edge-weighted contrastive term; same loss
            # family in uniform and Shapley arms, no extra sampled examples.
            edge_cl=z.new_zeros(())
            if contrast_weighted:
                v0=F.normalize(aux["views"][0],dim=-1)
                v1=F.normalize(aux["views"][1],dim=-1)
                cm=(v0[uu]*(v1[m.nu+pp]-v1[m.nu+nn])).sum(-1)/.2
                edge_cl=.05*(w*F.softplus(-cm)).mean()
            div=cfg["diversity"]*div_loss(m,z,uu[:256],pp[:256],nn[:256],loss_rng)
            auxloss=cfg["aux"]*(cl+.01*aux["rec"]+.001*aux["ib"]+hr+ctx)
            reg=cfg.get("reg",.0001)*(m.emb[uu].square().sum(-1).mean()+m.emb[m.nu+pp].square().sum(-1).mean()+m.emb[m.nu+nn].square().sum(-1).mean())
            loss=rank+.02*F.smooth_l1_loss(margin,teacher)+auxloss+div+reg+edge_cl
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
            loss.backward()
            if m.emb.grad is not None:grad+=float(m.emb.grad.norm().detach())
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step();sums.append(float(loss.detach()));rank_losses.append(float(rank.detach()))
        m.clear_cache();m.eval()
        met,_=evaluate(m,d,"val",20)
        row=dict(epoch=epoch,seconds=time.perf_counter()-tick,pairs=len(u),batches=len(sums),
                 loss=float(np.mean(sums)),rank_loss=float(np.mean(rank_losses)),
                 embedding_grad=grad,**met)
        hist.append(row)
        ck=dict(**checkpoint(m),optimizer=opt.state_dict(),epoch=epoch,history=hist)
        save_torch(latest,ck)
        # Persist each completed epoch for common warmup checkpoint selection.
        if stage=="warmup":save_torch(folder/f"epoch_{epoch:03d}.pt",checkpoint(m))
        write(folder/"history.json",hist)
        print(json.dumps(dict(stage=stage,arm=folder.name,**row)),flush=True)
    if not latest.exists():raise RuntimeError("no actual training performed")
    final=load(latest)
    p=folder/"final.pt"
    if not p.exists():save_torch(p,dict(parameters=final["parameters"],weights=final["weights"]))
    return p,hist

def fusion_select(m,d,bank):
    # One common calibration for all policies, selected from inner tuning
    # using the final UNIFORM model. No outer validation is involved.
    rows=[]
    anchor,_=evaluate(m,d,"val",20)
    gs=grid(bank)
    base=dict(neural=1.,knn=0.,ease=0.,genre=0.,tail=0.)
    if bank.ease is not None:
        for e in (.15,.35,.65,1.,1.5):
            for t in (0.,.025,.075,.15):
                gs.append(dict(base,ease=e,tail=t))
    seen=set()
    for weights in gs:
        key=tuple(sorted(weights.items()))
        if key in seen:continue
        seen.add(key)
        met,_=evaluate(FusionScorer(m,bank,weights,d.train),d,"val",20)
        feasible=met["recall"]>=anchor["recall"]-.002 and (anchor["ild"] is None or met["ild"] is not None and met["ild"]>=anchor["ild"]-.005)
        rows.append(dict(weights=weights,metrics=met,feasible=bool(feasible)))
    viable=[r for r in rows if r["feasible"] and r["metrics"]["coverage"]>=anchor["coverage"]-.002]
    if not viable:raise RuntimeError("identity fusion should be feasible")
    accuracy=max(viable,key=lambda r:r["metrics"]["ndcg"])
    # A separate coverage-target operating point, not a relaxation of the
    # raw accuracy gate and not selected on outer results.
    cover=[r for r in rows if r["feasible"] and r["metrics"]["coverage"]>=.397 and r["metrics"]["ndcg"]>=anchor["ndcg"]-.004]
    coverage=max(cover,key=lambda r:r["metrics"]["ndcg"]) if cover else None
    return dict(anchor=anchor,accuracy=accuracy,coverage_target=coverage,candidates=rows,
                scope="inner tune shared coefficients; coverage alternative is descriptive")

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--budget",type=float,default=.65)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--cap",type=float,default=.25)
    p.add_argument("--force-train",action="store_true")
    p.add_argument("--diagnostic-only",action="store_true")
    p.add_argument("--weighted-contrast",action="store_true",help="same additional objective in every retraining arm")
    p.add_argument("--no-fusion",action="store_true")
    args=p.parse_args()
    if args.self_test:self_test();return
    if args.run is None or args.out is None:p.error("--run and --out required")
    if min(args.epochs,args.steps,args.batch,args.threads)<1 or args.warmup<0 or not 0<args.budget<=1 or not 0<args.cap<=.5 or args.lr<=0:p.error("invalid settings")
    start=time.perf_counter();torch.set_num_threads(args.threads)
    decl=json.loads((args.run/"declaration.json").read_text());a=SimpleNamespace(**decl["config"])
    d,assessment=data_for(a);device=torch.device(args.device)
    if d.fingerprint!=decl["split"] or assessment.fingerprint!=decl["outer_split"]:raise ValueError("split mismatch")
    entries=json.loads((args.run/"locked_candidates.json").read_text())["entries"]
    e=entries["graph_uniform"]
    if e["kind"]!="adaptive" or e["credit"]!="uniform":raise ValueError("uniform full architecture required")
    m=model_from(a,d,device,e);cfg=e["cfg"]
    initial=checkpoint(m)
    if not np.allclose(initial["weights"],1.):raise ValueError("starting graph must be uniform")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    manifest=dict(checkpoint=e["sha256"],split=d.fingerprint,outer=assessment.fingerprint,
        seed=a.seed,epochs=args.epochs,warmup=args.warmup,lr=args.lr,batch=args.batch,
        budget=args.budget,steps=args.steps,cap=args.cap,weighted_contrast=args.weighted_contrast,
        fusion=not args.no_fusion,device=args.device,torch=str(torch.__version__),
        threads=args.threads,source={str(Path(__file__).name):sha(Path(__file__)),
        "game":sha(Path(__file__).with_name("shapley_data_game_v6.py")),
        **{str(q.name):sha(q) for q in Path(__file__).parent.glob("reproduction_*v4.py")}})
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError("manifest mismatch; new output directory required")
    if not mp.exists():write(mp,manifest)
    result_path=out/"result.json"
    if result_path.exists():
        old=json.loads(result_path.read_text())
        for q in old["lock"].values():
            if sha(q["path"])!=q["sha256"]:raise ValueError("locked checkpoint changed")
        print("Completed outer audit exists; not rerunning",flush=True);return
    with torch.no_grad():initial_z=m(False)[0].detach().clone()
    initial_inner,_=evaluate(m,d,"val",20)
    initial_path=out/"initial.pt"
    if initial_path.exists():
        prev=load(initial_path)
        if not np.array_equal(prev["weights"],initial["weights"]) or any(not torch.equal(v,prev["parameters"][k]) for k,v in initial["parameters"].items()):raise ValueError("initial state mismatch")
    else:save_torch(initial_path,initial)
    ones=np.ones(d.core.nnz,np.float32)
    # Accuracy-first warmup: select on inner tuning only, including the
    # initial checkpoint. Selection common to ALL subsequent arms.
    warm=initial;warm_epoch=0;warm_path=out/"initial.pt";warm_hist=[]
    if args.warmup:
        _,warm_hist=train_arm(a,d,device,cfg,initial,initial_z,ones,out/"warmup",
                             args.warmup,args.batch,args.lr,a.seed+601,"warmup",False)
        best=max([dict(epoch=0,**initial_inner),*warm_hist],key=lambda r:score_key(r,initial_inner,True))
        warm_epoch=best["epoch"]
        if warm_epoch:
            warm_path=out/"warmup"/f"epoch_{warm_epoch:03d}.pt"
            warm=load(warm_path)
    m=build(a,d,device,cfg,warm)
    with torch.no_grad():anchor_z=m(False)[0].detach().clone()
    write(out/"warmup_selection.json",dict(epoch=warm_epoch,sha256=sha(warm_path),
          initial=initial_inner,history=warm_hist,scope="inner tune only"))
    wp=out/"example_weights.npz";dp=out/"valuation.json"
    if wp.exists() and dp.exists():
        saved=json.loads(dp.read_text())
        if saved["warm_sha"]!=sha(warm_path) or saved["weights_sha"]!=sha(wp):raise ValueError("valuation digest mismatch")
        with np.load(wp,allow_pickle=False) as x:W={k:x[k].copy() for k in RULES}
        diagnostic=saved["summary"]
    else:
        W,rows,diagnostic=value(m,d,device,a.seed+602,args.budget,args.steps,args.cap,
                      lambda n,total,active:print(json.dumps(dict(stage="valuation",users=n,total=total,active=active)),flush=True))
        np.savez_compressed(wp,**W)
        write(dp,dict(warm_sha=sha(warm_path),weights_sha=sha(wp),summary=diagnostic,rows=rows))
    print(json.dumps(dict(stage="signal_check",**{k:v for k,v in diagnostic.items() if k!="probe_b_gaps"})),flush=True)
    if args.diagnostic_only or not diagnostic["headroom"] and not args.force_train:
        write(out/"status.json",dict(status="diagnostic_only" if args.diagnostic_only else "no_transfer_headroom",
            scope="inner probe only; no outer assessment",diagnostic=diagnostic))
        print("Stopped before expensive retraining: see valuation.json. --force-train is a declared exploratory override.",flush=True)
        return
    lock={"initial":dict(path=str((out/"initial.pt").resolve()),sha256=sha(out/"initial.pt")),
          "warm":dict(path=str(warm_path.resolve()),sha256=sha(warm_path))}
    workloads={}
    # Every arm starts at the exact same selected warm checkpoint.
    for k in RULES:
        path,hist=train_arm(a,d,device,cfg,warm,anchor_z,W[k],out/"arms"/k,
                 args.epochs,args.batch,args.lr,a.seed+603,"retrain",args.weighted_contrast)
        lock[k]=dict(path=str(path.resolve()),sha256=sha(path))
        workloads[k]=dict(epochs=len(hist),pairs=sum(r["pairs"] for r in hist),
                          batches=sum(r["batches"] for r in hist),seconds=sum(r["seconds"] for r in hist),
                          total_weight=float(W[k].sum(dtype=np.float64)))
    if len({(q["epochs"],q["pairs"],q["batches"]) for q in workloads.values()})!=1:raise ValueError("unmatched actual training workload")
    if any(abs(q["total_weight"]-d.core.nnz)>max(1.,d.core.nnz*1e-6) for q in workloads.values()):raise ValueError("unmatched loss mass")
    uniform=build(a,d,device,cfg,load(lock["uniform"]["path"]))
    bank=None if args.no_fusion else Bank(d)
    fusion=None if bank is None else fusion_select(uniform,d,bank)
    if fusion is not None:write(out/"fusion_selection.json",fusion)
    # All checkpoint/weight/fusion decisions finalized before outer metrics.
    write(out/"lock.json",dict(manifest=manifest,entries=lock,weights_sha=sha(wp),
          fusion=None if fusion is None else {k:fusion[k] for k in ("accuracy","coverage_target")},workload=workloads))
    metrics={};pred={};users=None
    od=out/"predictions";od.mkdir(exist_ok=True)
    for k,q in lock.items():
        if sha(q["path"])!=q["sha256"]:raise ValueError("lock digest mismatch")
        model=build(a,d,device,cfg,load(q["path"]))
        modes={"raw":model}
        if fusion is not None:
            for mode in ("accuracy","coverage_target"):
                choice=fusion[mode]
                if choice is not None:modes[mode]=FusionScorer(model,bank,choice["weights"],d.train)
        for mode,scorer in modes.items():
            met,pr=evaluate(scorer,assessment,"val",20,cutoffs=(5,10,20))
            if users is None:users=pr["users"]
            if not np.array_equal(users,pr["users"]):raise ValueError("unmatched outer users")
            metrics.setdefault(mode,{})[k]=met;pred.setdefault(mode,{})[k]=pr["ndcg"]
            np.savez_compressed(od/(mode+"_"+k+".npz"),**pr)
            print(json.dumps(dict(stage="outer",mode=mode,arm=k,ndcg=met["ndcg"],
                  coverage=met["coverage"],recall=met["recall"],ild=met["ild"])),flush=True)
    comparisons={}
    for mode,ms in metrics.items():
        comparisons[mode]={}
        for primary in ("shapley","shapley_pair"):
            names=[k for k in ms if k!=primary]
            raw=[paired(pred[mode][primary]-pred[mode][k]) for k in names]
            comparisons[mode][primary]={k:dict(**r,t_p_holm=float(h)) for k,r,h in zip(names,raw,holm([r["t_p"] for r in raw]))}
    raw=metrics["raw"];s=raw["shapley"];u=raw["uniform"];base=raw["initial"];warmm=raw["warm"]
    controls=("uniform","singleton","loo","banzhaf","gradient","random","shuffle","inverse")
    comp=comparisons["raw"]["shapley"]
    checks=dict(active=True,actual_retraining=all(q["epochs"]==args.epochs for q in workloads.values()),
        exact_efficiency=diagnostic["efficiency_max"]<1e-8,
        margin=s["ndcg"]-u["ndcg"]>=.002,
        specificity=all(s["ndcg"]>raw[k]["ndcg"] for k in controls),
        corrected_significance=all(comp[k]["t_p_holm"]<.05 and comp[k]["mean"]>0 for k in controls),
        improves_initial=s["ndcg"]>base["ndcg"],improves_warm=s["ndcg"]>warmm["ndcg"],
        coverage=s["coverage"]>=max(u["coverage"],warmm["coverage"])-.002,
        recall=s["recall"]>=max(u["recall"],warmm["recall"])-.002,
        diversity=s["ild"] is not None and u["ild"] is not None and s["ild"]>=u["ild"]-.005,
        pair_information=raw["shapley_pair"]["ndcg"]>max(raw[k]["ndcg"] for k in ("pair_additive","pair_shuffle")))
    result=dict(scope="V6 one-checkpoint grouped data valuation; reused outer is exploratory; no test or paper parity",
        manifest=manifest,diagnostic=diagnostic,warm_epoch=warm_epoch,forced=bool(not diagnostic["headroom"]),
        metrics=metrics,comparisons=comparisons,checks=checks,pass_gate=all(checks.values()),lock=lock,
        workload=workloads,fusion=None if fusion is None else {k:fusion[k] for k in ("accuracy","coverage_target")},
        seconds=time.perf_counter()-start)
    write(result_path,result)
    import pandas as pd
    for mode,ms in metrics.items():pd.DataFrame(ms).T.to_csv(out/(mode+"_summary.csv"))
    print(json.dumps(dict(checks=checks,pass_gate=result["pass_gate"],seconds=result["seconds"]),indent=2),flush=True)
if __name__=="__main__":main()
