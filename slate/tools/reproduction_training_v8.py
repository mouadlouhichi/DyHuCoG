"""V8 V4 trainer adaptation: retain original observed history in negative and evaluation masks after graph pruning."""
import json, math, time, hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dyhucog.models import Model
from dyhucog.data import digest
from dyhucog.protected import ProtectedModel
from dyhucog.graph import hyper
from dyhucog.data import triples
from dyhucog.train import seed_everything,save_json,save_torch,sample_negatives,div_loss
from dyhucog.evaluate import evaluate
from tools.reproduction_credit_v4 import refresh

BASE=dict(layers=3,reg=.0001,baseline_cl=.05,refresh_batches=0,refresh_users=64,mode="frozen",lr=.0005,backbone_lr=.0003,intent_ratio=.5,distill=.10,
          residual_cap=.20,local_scale=.12,diversity=.02,tail=0.,hard_negatives=1,
          aux=.10,strength=1.,unfreeze=2,kappa=.8,cold_prior=False)
SPACE=dict(mode=("progressive","joint","embeddings","frozen"),
           lr=(.0005,.001,.002,.003),backbone_lr=(.0001,.0003,.0007,.0015),
           intent_ratio=(.25,.5,1.),distill=(.0,.01,.05,.10),
           residual_cap=(.20,.35,.50),local_scale=(.08,.12,.20,.30),
           diversity=(.01,.03,.06,.12),tail=(0.,.025,.06,.12),
           hard_negatives=(1,4,8),aux=(.10,.25,.50),
           strength=(.5,1.,1.5),unfreeze=(2,5),kappa=(.2,.4,.8),cold_prior=(False,True))
class SessionBudgetReached(Exception):pass

def check_session(a):
    if getattr(a,"deadline",None) is not None and time.monotonic()>=a.deadline:
        raise SessionBudgetReached("Session time budget reached; all completed epochs are saved. Resume with identical settings.")

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def write(path,x):save_json(path,clean(x))
def parameters(m):return {k:v.detach().cpu().clone() for k,v in m.named_parameters()}
def restore(m,state,weights):
    with torch.no_grad():
        for k,v in m.named_parameters():v.copy_(state[k].to(v.device))
    m.set_weights(weights)

def known_view(d):
    # Tune IDs originate only inside outer training. Mask them as negatives,
    # but do not add them to the graph, positive loss or probe game.
    out=replace(d)
    out.__dict__["train"]=(d.train+d.val).tocsr()
    if np.any(np.diff(out.train.indptr)>=d.shape[1]):raise ValueError("no unseen training negatives for a user")
    return out

def baseline_kind(kind):return kind in ("reference","continuation") or kind.startswith("baseline:")

class AdaptiveModel(ProtectedModel):
    def __init__(self,d,device,dim,cfg,ablation="none"):
        super().__init__(d,device,dim,cfg.get("layers",3),"none" if ablation=="uniform_transfer_gate" else ablation,"topk",
                         0. if ablation=="no_local_pool" else cfg["local_scale"],True,cfg["residual_cap"],True,"both",cold_prior=cfg["cold_prior"])
        if ablation=="uniform_transfer_gate":self.residual_gate.requires_grad_(False)
        self.cfg=cfg.copy();self.live_emb=False;self.live_intent=False;self._intent_kl=None
        p=np.log1p(np.asarray(d.core.sum(0)).ravel().astype(np.float64))
        p=(p-p.mean())/max(p.std(),1e-8)
        self.register_buffer("tail_bias",torch.tensor(p*cfg["tail"],dtype=torch.float32,device=device))
    def clear_cache(self):
        self._base_cache=None;self._dyn_cache=None;self._cold_cache=None
    def phase(self,epoch):
        mode=self.cfg["mode"];start=self.cfg["unfreeze"]
        emb=mode=="joint" or (mode in ("embeddings","progressive") and epoch>start)
        intent=mode=="joint" or (mode=="progressive" and epoch>start+3)
        if (emb,intent)!=(self.live_emb,self.live_intent):self.clear_cache()
        self._cold_cache=None
        self.live_emb=emb;self.live_intent=intent
        self.emb.requires_grad_(emb);self.intent_encoder.requires_grad_(intent)
        return emb,intent
    def reference_features(self):
        self._intent_kl=None
        if not (self.live_emb or self.live_intent):return super().reference_features()
        e=self.cf();a,b,kl=self.intent_encoder(self.emb,False);self._intent_kl=kl
        h=self.h1 if self.ablation=="no_dynamic" else self.dyn
        dyn=hyper(h,e)
        if self.ablation not in ("no_hierarchy","no_hyper"):dyn=.5*(dyn+hyper(h,dyn))
        self._dyn_cache=dyn
        return e,a,b
    def forward(self,train_views=True):
        z,aux=super().forward(train_views)
        if self._intent_kl is not None:aux["ib"]=aux["ib"]+self._intent_kl
        if self.live_emb or self.live_intent:self._dyn_cache=None
        self._intent_kl=None
        return z,aux
    def score(self,z,u,i):return super().score(z,u,i)-self.tail_bias[i]
    def score_all(self,z,users):return super().score_all(z,users)-self.tail_bias
    def query_margin(self,z,aux,u,p,n,edge_index):
        return super().query_margin(z,aux,u,p,n,edge_index)-self.tail_bias[p]+self.tail_bias[n]

def make_model(d,device,dim,cfg,seed,kind,reference,ablation="none"):
    seed_everything(seed)
    if baseline_kind(kind):
        name=kind.split(":",1)[1] if kind.startswith("baseline:") else "ihgcl_rebuilt"
        m=Model(d,device,name,dim,cfg.get("layers",3),intent_mode="metapath",view_mode="topk").to(device)
    else:m=AdaptiveModel(d,device,dim,cfg,ablation).to(device)
    if reference is not None:
        with torch.no_grad():
            for k,v in m.named_parameters():
                if k=="emb" or k.startswith("intent_encoder."):v.copy_(reference[k].to(device))
    return m

def optimizer(m,cfg,kind):
    if baseline_kind(kind):return torch.optim.Adam(m.parameters(),lr=cfg["lr"])
    emb=[m.emb];intent=list(m.intent_encoder.parameters());skip={id(p) for p in emb+intent}
    rest=[p for p in m.parameters() if id(p) not in skip and p.requires_grad]
    return torch.optim.Adam([dict(params=rest,lr=cfg["lr"]),dict(params=emb,lr=cfg["backbone_lr"]),
                             dict(params=intent,lr=cfg["backbone_lr"]*cfg["intent_ratio"])])

def score_key(metrics,anchor,adaptive):
    if not adaptive:return (float(metrics["ndcg"]),)
    diversity="ild" if anchor["ild"] is not None else "latent_ild"
    ild=max(0.,anchor[diversity]-metrics[diversity])
    rc=max(0.,anchor["recall"]-.002-metrics["recall"]);cv=max(0.,anchor["coverage"]-metrics["coverage"])
    violation=2*rc+.25*cv+.5*ild
    return (int(violation<1e-12),float(metrics["ndcg"]-violation),float(metrics["ndcg"]))

def train_to(a,d,device,folder,cfg,kind,policy,placement,reference,teacher,budget,maximum,anchor=None,credit="uniform",ablation="none"):
    folder.mkdir(parents=True,exist_ok=True)
    adaptive=kind=="adaptive"
    decl=dict(cfg=cfg,kind=kind,policy=policy,placement=placement,maximum=maximum,credit=credit,ablation=ablation,split=d.fingerprint,known_mask=digest(d.train),seed=a.seed,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reference_hash=getattr(a,"reference_hash",None),batch=a.batch,cl_samples=a.cl_samples,torch=str(torch.__version__),device=str(device))
    p=folder/"config.json"
    if p.exists() and json.loads(p.read_text())!=decl:raise RuntimeError("Trial declaration mismatch")
    if not p.exists():write(p,decl)
    latest=folder/"latest.pt";rung=folder/f"rung_{budget}.json"
    if rung.exists():
        result=json.loads(rung.read_text())
        if not latest.exists():raise RuntimeError("Missing checkpoint")
        return result
    check_session(a)
    train_data=known_view(d)
    m=make_model(train_data,device,a.dim,cfg,a.seed,kind,reference,ablation);opt=optimizer(m,cfg,kind)
    history=[];start=1;best=None;chosen=None
    if latest.exists():
        ck=torch.load(latest,map_location="cpu",weights_only=False)
        restore(m,ck["parameters"],ck["weights"]);opt.load_state_dict(ck["optimizer"])
        history=ck["history"];start=ck["epoch"]+1;best=ck["best"];chosen=ck["selected"]
        if chosen is not None:save_torch(folder/"selected.pt",chosen)
    if start>budget:
        if start!=budget+1:raise RuntimeError("Missing earlier rung record")
        write(rung,best);return best
    fixed_w=np.ones(d.core.nnz,np.float32) if policy is None else (1-cfg["strength"]*(1-teacher[policy])).astype(np.float32)
    assert np.all((fixed_w>0)&(fixed_w<=1))
    keys=np.repeat(np.arange(d.shape[0],dtype=np.int64),np.diff(d.core.indptr))*d.shape[1]+d.core.indices
    anchor_cf=None
    if reference is not None:
        with torch.no_grad():
            original=m.emb.detach().clone();m.emb.copy_(reference["emb"].to(device))
            anchor_cf=m.cf().detach().clone();m.emb.copy_(original)
        if isinstance(m,AdaptiveModel):m.clear_cache()
    for epoch in range(start,budget+1):
        tick=time.perf_counter();rng_epoch=epoch+(0 if kind=="reference" else a.reference_epochs)
        seed_everything(a.seed*100000+rng_epoch)
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,rng_epoch,1]))
        loss_rng=np.random.default_rng(np.random.SeedSequence([a.seed,rng_epoch,2]))
        progress=(epoch-1)/max(1,maximum-1)
        lr_scale=.25+.75*.5*(1+math.cos(math.pi*progress)) if adaptive else 1.
        credit_log=None
        if isinstance(m,AdaptiveModel):
            phase=m.phase(epoch)
            ramp=min(1.,max(.25,(epoch-cfg["unfreeze"])/3)) if cfg["mode"]!="joint" else 1.
            for group,rate in zip(opt.param_groups,(cfg["lr"],cfg["backbone_lr"]*ramp,cfg["backbone_lr"]*cfg["intent_ratio"]*ramp)):
                group["lr"]=rate*lr_scale
            if epoch==3 and policy is not None and placement in ("graph","both"):m.set_weights(fixed_w)
            if credit!="uniform" and not cfg.get("refresh_batches",0) and epoch>2 and (epoch-3)%(3 if adaptive else 2)==0:
                credit_tick=time.perf_counter()
                credit_log,phi,se=refresh(m,train_data,credit,a.seed,rng_epoch,50,8,cfg["kappa"],.35)
                credit_log["seconds"]=time.perf_counter()-credit_tick
                np.savez_compressed(folder/f"credit_{epoch:03d}.npz",phi=phi,se=se,weights=m.weight.detach().cpu().numpy())
        else:phase=(True,True);opt.param_groups[0]["lr"]=cfg["lr"]
        m.train();u,p,n=triples(train_data,rng);pos=np.searchsorted(keys,u*d.shape[1]+p)
        assert np.array_equal(keys[pos],u*d.shape[1]+p)
        cand=sample_negatives(train_data,u,n,cfg["hard_negatives"],np.random.default_rng(np.random.SeedSequence([a.seed,rng_epoch,3]))) if cfg["hard_negatives"]>1 and epoch>2 else None
        sums=[];grad=0.;batch_refresh=[]
        for ix in range(0,len(u),a.batch):
            step=ix//a.batch+1;every=cfg.get("refresh_batches",0)
            if isinstance(m,AdaptiveModel) and credit!="uniform" and every and epoch>2 and step%every==0:
                rid=rng_epoch*100000+step
                rr=np.random.default_rng(np.random.SeedSequence([a.seed,rid,99]))
                users=rr.choice(m.nu,min(m.nu,cfg.get("refresh_users",64)),replace=False)
                t=time.perf_counter();log,phi,se=refresh(m,train_data,credit,a.seed,rid,50,8,cfg["kappa"],.35,users)
                log["seconds"]=time.perf_counter()-t;log["batch"]=step;batch_refresh.append(log)
                ids=np.flatnonzero(np.isfinite(phi))
                np.savez_compressed(folder/f"credit_{epoch:03d}_{step:05d}.npz",edge=ids,phi=phi[ids],se=se[ids],weights=m.weight.detach().cpu().numpy()[ids])
                m.train()
            sl=slice(ix,ix+a.batch);uu,pp,nn=[torch.as_tensor(x[sl],device=device,dtype=torch.long) for x in (u,p,n)]
            opt.zero_grad(set_to_none=True);z,aux=m()
            if cand is not None:
                with torch.no_grad():
                    cc=torch.as_tensor(cand[sl],device=device);r=anchor_cf if anchor_cf is not None else z.detach()
                    nn=cc.gather(1,(r[uu,None]*r[m.nu+cc]).sum(-1).argmax(1,keepdim=True)).squeeze(1)
            if isinstance(m,AdaptiveModel):
                edge=torch.as_tensor(pos[sl],device=device)
                margin=m.query_margin(z,aux,uu,pp,nn,edge) if adaptive else m.score(z,uu,pp)-m.score(z,uu,nn)
                refmargin=(anchor_cf[uu]*(anchor_cf[m.nu+pp]-anchor_cf[m.nu+nn])).sum(-1)
                importance=1+torch.exp(-refmargin.abs())
                if policy is not None and placement in ("rank","both") and epoch>2:importance=importance*torch.as_tensor(fixed_w[pos[sl]],device=device)
                rank=(importance*F.softplus(-margin)).sum()/importance.sum()
                ids=torch.unique(torch.cat((uu,m.nu+pp,m.nu+nn)))
                ids=ids[torch.as_tensor(loss_rng.choice(len(ids),min(a.cl_samples,len(ids)),replace=False),device=device)]
                cl=m.contrast(ids,z,aux);h=aux["hyper"]
                hr=.1*F.softplus(-(h[uu]*(h[m.nu+pp]-h[m.nu+nn])).sum(-1)).mean() if ablation!="no_hyper" else z.new_zeros(())
                ctx=.005*(1-F.cosine_similarity(aux["views"][1][uu],aux["views"][1][m.nu+pp])).mean() if ablation!="no_context" else z.new_zeros(())
                div=cfg["diversity"]*div_loss(m,z,uu[:256],pp[:256],nn[:256],loss_rng) if ablation!="no_diversity" else z.new_zeros(())
                ib=.001*aux["ib"] if ablation!="no_ib" else z.new_zeros(())
                loss=rank+cfg["distill"]*F.smooth_l1_loss(margin,refmargin)+cfg["aux"]*(.25+.75*(1-progress))*(cl+.01*aux["rec"]+ib+hr+ctx)+div
            else:
                margin=m.score(z,uu,pp)-m.score(z,uu,nn)
                sub=torch.as_tensor(loss_rng.choice(len(uu),min(a.cl_samples,len(uu)),replace=False),device=device)
                loss=F.softplus(-margin).mean()
                if m.name=="ihgcl_rebuilt":
                    loss=loss+m.contrast_pairs(uu[sub],pp[sub],z,aux,intra=.001,inter=.02)+.001*aux["ib"]
                else:
                    ids=torch.unique(torch.cat((uu[sub],m.nu+pp[sub],m.nu+nn[sub])))
                    loss=loss+cfg.get("baseline_cl",.05)*m.contrast(ids,z,aux)
            loss=loss+cfg.get("reg",.0001)*(m.emb[uu].square().sum(-1).mean()+m.emb[m.nu+pp].square().sum(-1).mean()+m.emb[m.nu+nn].square().sum(-1).mean())
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite trial objective")
            loss.backward()
            if m.emb.grad is not None:grad+=float(m.emb.grad.norm().detach())
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();sums.append(float(loss.detach()))
        if isinstance(m,AdaptiveModel):m._cold_cache=None
        met,_=evaluate(m,d,"val",20,cutoffs=(5,10,20))
        row=dict(epoch=epoch,seconds=time.perf_counter()-tick,pairs=int(len(u)),batches=int(len(sums)),loss=float(np.mean(sums)),embedding_grad=grad,phase=list(phase),credit=credit_log,batch_refresh=batch_refresh,**met)
        history.append(clean(row))
        eligible_epoch=min(3,maximum,a.rungs[0]) if adaptive else min(3,maximum)
        if epoch>=eligible_epoch:
            k=score_key(met,anchor,adaptive)
            if best is None or k>tuple(best["key"]):
                best=dict(epoch=epoch,metrics=met,key=list(k),phase=list(phase))
                chosen=dict(parameters=parameters(m),weights=m.weight.detach().cpu().numpy().copy(),best=best)
                save_torch(folder/"selected.pt",chosen)
        save_torch(latest,dict(parameters=parameters(m),weights=m.weight.detach().cpu().numpy().copy(),
                               optimizer=opt.state_dict(),epoch=epoch,history=history,best=best,selected=chosen))
        write(folder/"history.json",history)
        print(json.dumps(clean(dict(trial=str(folder),**row))),flush=True)
        if epoch<budget:check_session(a)
    if best is None:raise RuntimeError("No eligible checkpoint at rung")
    write(rung,best);return best
