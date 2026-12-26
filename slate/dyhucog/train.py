import argparse
import math
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .data import movielens,movielens10m,amazon,synthetic,triples
from .models import Model,MODELS,ABLATIONS
from .game import refresh,CREDITS
from .evaluate import evaluate
from .download import ensure_dataset

def save_json(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)

def save_torch(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+".tmp");torch.save(x,tmp);tmp.replace(p)

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def dataset(a):
    if a.dataset=="synthetic":return synthetic(a.seed)
    if a.data is None:raise ValueError("--data required for real datasets")
    if a.dataset=="amazon":return amazon(a.data,a.seed)
    if a.dataset=="ihgcl":
        from .released import load_released
        return load_released(a.data,fixed=a.protocol=="released-fixed",split_seed=getattr(a,"split_seed",20261205),view_mode=getattr(a,"view_mode","factorized") if a.model=="ihgcl_rebuilt" or (a.model=="dyhucog" and getattr(a,"aligned_fixed",False)) else "factorized",dense=a.protocol=="released-dense")
    if a.dataset=="ml10m":return movielens10m(a.data,a.seed,a.min_rating,a.protocol)
    return movielens(a.data,a.seed,a.min_rating,a.protocol)

def model_for(a,d,device):
    if getattr(a,"fusion","residual")=="protected" and a.model=="dyhucog":
        from .protected import ProtectedModel,load_reference
        model_class=ProtectedModel
        extra={}
        if getattr(a,"representation_learning",False):
            from .representation import CooperativeRepresentation
            model_class=CooperativeRepresentation
            extra["interest_cap"]=a.interest_cap
        model=model_class(d,device,a.dim,a.layers,a.ablation,a.view_mode,a.local_scale,
                             not a.no_metadata,a.residual_cap,a.repair,a.transfer,paired=getattr(a,"paired_transfer",False),cold_prior=getattr(a,"cold_prior",False),**extra).to(device)
        load_reference(model,a,d)
        model.mask_policy=a.mask
        return model
    model=Model(d,device,a.model,a.dim,a.layers,a.ablation,
                version=getattr(a,"version","v1"),fusion=getattr(a,"fusion","residual"),
                local_scale=getattr(a,"local_scale",.3),metadata=not getattr(a,"no_metadata",False),
                separate_cl=not getattr(a,"joint_cl",False),intent_mode=getattr(a,"intent_mode","legacy"),
                view_mode=getattr(a,"view_mode","factorized")).to(device)
    if getattr(a,"backbone_checkpoint",None):
        from .protected import load_reference
        load_reference(model,a,d)
    model.mask_policy=a.mask
    return model

def pack(model,opt,epoch,best,selected):
    return dict(parameters={k:v.detach().cpu().clone() for k,v in model.named_parameters()},
                weights=model.weight.cpu().numpy(),optimizer=opt.state_dict(),
                epoch=epoch,best=best,selected=selected)

def unpack(model,checkpoint,opt=None):
    with torch.no_grad():
        for k,v in model.named_parameters():v.copy_(checkpoint["parameters"][k].to(v.device))
    model.set_weights(checkpoint["weights"])
    if opt is not None:opt.load_state_dict(checkpoint["optimizer"])

def div_loss(model,z,u,p,n,rng):
    # Differentiable expected dissimilarity of a small training candidate slate.
    # No validation/test positives are consulted.
    extra=torch.as_tensor(rng.integers(model.ni,size=(len(u),4)),device=z.device)
    ids=torch.cat((p[:,None],n[:,None],extra),dim=1)
    # Remove duplicate and other known training items from sampled candidate slate.
    raw=ids.detach().cpu().numpy(); us=u.cpu().numpy()
    keep=~(np.asarray(model.data.train[np.repeat(us,raw.shape[1]),raw.ravel()]).reshape(raw.shape)>0)
    keep[:,0]=True
    for k in range(1,raw.shape[1]):
        keep[:,k]&=~(raw[:,k:k+1]==raw[:,:k]).any(axis=1)
    scores=model.score(z,u[:,None].expand_as(ids),ids)
    probs=torch.softmax(scores.masked_fill(~torch.as_tensor(keep,device=z.device),-torch.inf),dim=1)
    item=F.normalize(z[model.nu+ids],dim=-1); sim=item@item.transpose(1,2)
    dist=(1-sim).clamp_min(0)
    if model.version=="v2" and model.data.item_meta.shape[1]:
        # Genuine metadata dissimilarity, with latent regularizer retained.
        features=model.data.item_meta[raw.ravel()].toarray().reshape(*raw.shape,-1)
        feat=F.normalize(torch.as_tensor(features,dtype=z.dtype,device=z.device),dim=-1)
        sem=(1-feat@feat.transpose(1,2)).clamp_min(0)
        valid=feat.norm(dim=-1)>0
        valid_pair=valid[:,:,None]&valid[:,None,:]
        sem=torch.where(valid_pair,sem,dist)
        dist=.5*dist+.5*sem
    return -(probs[:,:,None]*probs[:,None,:]*dist).sum((1,2)).mean()

def sample_negatives(d,users,first,count,rng):
    result=np.empty((len(users),count),np.int64);result[:,0]=first
    if count==1:return result
    result[:,1:]=rng.integers(d.shape[1],size=(len(users),count-1))
    # Vectorized CSR membership checks; never consult val/test.
    tail=result[:,1:]
    uu=np.repeat(users,count-1)
    flat=tail.copy().ravel()
    bad=np.asarray(d.train[uu,flat]).ravel()>0
    while bad.any():
        flat[bad]=rng.integers(d.shape[1],size=int(bad.sum()))
        ix=np.flatnonzero(bad)
        bad[ix]=np.asarray(d.train[uu[ix],flat[ix]]).ravel()>0
    tail[:]=flat.reshape(tail.shape)
    return result

@torch.no_grad()
def choose_hard_negatives(model,z,u,candidates,reference=None):
    # When a shared reference exists, all continuation arms rank the same
    # sampled training-unseen candidates with the original frozen embeddings.
    scorer=z if reference is None else reference
    return candidates.gather(1,model.score(scorer,u[:,None].expand_as(candidates),candidates).argmax(1,keepdim=True)).squeeze(1)

def fit(a):
    if not 0<=a.ema<1 or not 0<=a.kappa<=2:raise ValueError("invalid credit strength/EMA")
    if a.fusion=="protected" and (a.model!="dyhucog" or not a.backbone_checkpoint):
        raise ValueError("Protected DyHuCoG needs a completed IHGCL-rebuilt reference")
    if a.backbone_checkpoint and a.model not in ("dyhucog","ihgcl_rebuilt"):
        raise ValueError("Backbone initialization only for the matched continuation arms")
    if a.backbone_checkpoint and a.model=="dyhucog" and a.fusion!="protected":
        raise ValueError("Use protected fusion with a reference")
    if a.epoch_offset<0 or a.distill<0:raise ValueError("invalid epoch offset or distillation strength")
    if a.cl_samples<2 or a.layers<1:raise ValueError("invalid contrastive budget or depth")
    fixed=a.protocol=="released-fixed" or a.fixed_epoch
    if a.validation_only and a.final_test:raise ValueError("Validation-only campaign cannot evaluate test")
    representation=getattr(a,"representation_learning",False)
    dv=getattr(a,"dv_credit",None)
    confidence=getattr(a,"confidence_file",None)
    if confidence and (a.model!="dyhucog" or a.fusion!="protected" or not a.repair or a.credit!="uniform" or a.transfer!="both" or a.paired_transfer or representation or dv is not None or not a.validation_only or fixed or a.mask!="none"):
        raise ValueError("Confidence requires validation-only protected both-transfer DyHuCoG; no legacy credit refresh or DV")
    if dv is not None:
        from .data_valuation import CONTROLS as DV_CONTROLS
        if a.dv_version=="trajectory":
            from .trajectory import PRUNE_CONTROLS
            DV_CONTROLS=DV_CONTROLS+PRUNE_CONTROLS
            if a.dv_steps<1 or not 0<a.dv_inner_lr<=.01:raise ValueError("Invalid trajectory budget")
        if dv not in DV_CONTROLS or fixed or not a.validation_only or a.fusion!="protected" or not a.repair or a.transfer!="both" or a.credit!="shapley" or a.paired_transfer or representation or a.mask!="none" or a.ablation!="none":
            raise ValueError("DV needs unablated validation-only repaired protected DyHuCoG with original Shapley graph refresh")
        if a.dv_episodes<1 or not 0<a.dv_radius<=.1 or not 0<a.dv_beta<=.5:raise ValueError("Invalid DV budget")
    if representation:
        from .representation import CONTROLS
        if fixed or not a.validation_only or a.fusion!="protected" or not a.repair or a.paired_transfer or a.transfer!="both" or a.mask!="none" or a.credit not in CONTROLS:
            raise ValueError("Representation learning requires repaired validation-only protected both-transfer model")
        if not 0<a.interest_cap<=.5 or min(a.probe_loss,a.guide_loss,a.attention_loss)<0:
            raise ValueError("Invalid cooperative objective coefficients")
    elif a.ablation=="no_cooperative":raise ValueError("no_cooperative requires representation learning")
    if a.paired_transfer and (fixed or not a.validation_only or a.fusion!="protected" or not a.repair or a.transfer!="local" or a.mask!="none" or a.ablation in ("no_attention","no_dynamic")):
        raise ValueError("Paired transfer requires local repaired validation-only protected model with active unmasked attention")
    if a.cold_prior and not a.validation_only:raise ValueError("Cold prior is validation-only during development")
    if a.aligned_fixed and (not fixed or a.model!="dyhucog" or not a.repair or a.fusion!="protected" or a.protocol not in ("released-fixed","temporal")):
        raise ValueError("Aligned fixed requires repaired protected DyHuCoG and fixed budget")
    if fixed and (a.patience or (a.model=="dyhucog" and not a.aligned_fixed)):
        raise ValueError("Fixed-budget requires patience=0; cooperative runs require --aligned-fixed")
    if a.aligned_fixed and (a.mask!="none" or a.ablation!="none"):
        raise ValueError("Aligned query exclusion requires unmasked, nonablated pooling")
    if a.aligned_fixed and a.dataset not in ("ihgcl","synthetic"):
        raise ValueError("Aligned fixed is restricted to released ML1M or synthetic tests")
    if a.view_mode=="released" and a.protocol!="released-fixed":raise ValueError("Released views only allowed after full-train provenance audit")
    if a.dataset=="ihgcl" and a.protocol not in ("released","released-fixed","released-dense"):raise ValueError("Choose released or released-fixed for IHGCL")
    if a.dataset!="ihgcl" and a.protocol in ("released","released-fixed","released-dense"):raise ValueError("Released protocol requires IHGCL dataset")
    if a.hard_negatives<1 or not 0<=a.local_scale<=1:raise ValueError("invalid V2 settings")
    if a.epochs<1 or a.batch<1 or a.refresh<1 or a.permutations<2 or a.max_players<2 or a.warm<0 or a.warm>=a.epochs:raise ValueError("invalid training budget")
    if a.model!="dyhucog" and (a.credit!="uniform" or a.ablation!="none" or a.mask!="none"):raise ValueError("controls apply to DyHuCoG only")
    torch.set_num_threads(a.threads)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    seed_everything(a.seed)
    if a.dataset=="ihgcl":
        from .released import ensure_released
        a.data=str(ensure_released(a.data))
    elif a.dataset!="synthetic" and (a.data is None or not Path(a.data).exists()):
        a.data=str(ensure_dataset(a.dataset,a.data))
    d=dataset(a);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    ref=None
    if a.backbone_checkpoint:
        from .protected import checkpoint_info
        a.backbone_checkpoint=str(Path(a.backbone_checkpoint).resolve())
        ref=checkpoint_info(a,d)
    confidence_weights=None;confidence_meta=None
    if confidence:
        from .confidence import read_weights
        a.confidence_file=str(Path(confidence).resolve())
        confidence_weights,confidence_meta=read_weights(d,a.confidence_file,a.confidence_policy)
    cfg={k:v for k,v in vars(a).items() if k not in ("resume","final_test","out")}
    # Explicitly bind source and split, including attribution probe and metadata.
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    manifest=dict(config=cfg,source=source,split_sha=d.fingerprint,protocol=d.protocol,
                  users=d.shape[0],items=d.shape[1],core=d.core.nnz,probe=d.probe.nnz,
                  train=d.train.nnz,val=d.val.nnz,test=d.test.nnz,
                  mean_test_items=float(d.test.nnz/max(1,(np.diff(d.test.indptr)>0).sum())),
                  torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),device=str(device),
                  scope="independent implementations; no upstream parity claim",backbone_reference=ref,confidence_reference=confidence_meta,selection="fixed-final-epoch" if fixed else "validation-ndcg")
    mp=out/"manifest.json"
    if mp.exists():
        if json.loads(mp.read_text())!=manifest:raise RuntimeError("manifest mismatch; choose a new run directory")
        if not a.resume and not a.final_test:raise RuntimeError("run exists; use --resume")
    else:
        if a.final_test or a.resume:raise RuntimeError("no run manifest")
        save_json(mp,manifest)
    model=model_for(a,d,device);opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=a.lr)
    negative_reference=None
    if a.backbone_checkpoint:
        # Capture before any resume/selected checkpoint unpacking. Even an
        # unfrozen continuation cannot change the reference used for negatives.
        with torch.no_grad():negative_reference=model.cf().detach().clone()
    latest=out/"latest.pt";bestfile=out/"selected.pt"
    if a.final_test:
        if not (out/"complete.json").exists() or not bestfile.exists():raise RuntimeError("finish validation training first")
        if (out/"test.json").exists():raise RuntimeError("test already evaluated; do not retune")
        ck=torch.load(bestfile,map_location="cpu",weights_only=False);unpack(model,ck)
        metrics,rows=evaluate(model,d,"test",a.k,cutoffs=(5,10,20) if a.k==20 else (a.k,));np.savez_compressed(out/"test_users.npz",**rows)
        save_json(out/"test.json",dict(epoch=ck["epoch"],metrics=metrics));print(metrics,flush=True)
        return
    start=1;best=-1.;selected=0;history=[]
    if a.resume:
        if not latest.exists():raise RuntimeError("no checkpoint to resume")
        ck=torch.load(latest,map_location="cpu",weights_only=False);unpack(model,ck,opt)
        start=ck["epoch"]+1;best=ck["best"];selected=ck["selected"]
        history=[r for r in json.loads((out/"history.json").read_text()) if r["epoch"]<start]
        if (out/"complete.json").exists():print("Already complete",flush=True);return
    core_keys=np.repeat(np.arange(d.shape[0],dtype=np.int64),np.diff(d.core.indptr))*d.shape[1]+d.core.indices if a.aligned_fixed or dv is not None or confidence else None
    visited=np.zeros(d.core.nnz,dtype=np.int32)
    if a.resume and (out/"credit_visits.npy").exists():visited=np.load(out/"credit_visits.npy")
    for epoch in range(start,a.epochs+1):
        # Analytic scheduler: deterministic on resume and independent of test.
        progress=(epoch-1)/max(1,a.epochs-1)
        lr=a.lr*(.15+.85*.5*(1+math.cos(math.pi*progress))) if a.schedule=="cosine" else a.lr
        for group in opt.param_groups:group["lr"]=lr
        rng_epoch=epoch+a.epoch_offset
        seed_everything(a.seed*100000+rng_epoch)
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,rng_epoch,1])); loss_rng=np.random.default_rng(np.random.SeedSequence([a.seed,rng_epoch,2]))
        t=time.perf_counter();credit_log=None;refresh_seconds=0.
        if confidence and epoch>a.warm and a.confidence_placement in ("both","graph") and epoch==a.warm+1:
            # Static teacher weights replace the legacy graph-credit refresh, not
            # the dynamic hypergraph, preference pooling or learned attention.
            model.set_weights(confidence_weights)
        if a.model=="dyhucog" and not confidence and epoch>a.warm and (epoch-a.warm-1)%a.refresh==0:
            refresh_start=time.perf_counter()
            strength=a.kappa
            if a.credit_schedule=="ramp":
                strength*=.35+.65*min(1.,(epoch-a.warm)/max(1.,.25*(a.epochs-a.warm)))
            if representation:
                # Same graph adaptation algorithm in every arm, not Shapley edge reweighting.
                credit_log,phi,se=refresh(model,d,"attention",a.seed,rng_epoch,a.permutations,a.max_players,strength,a.ema)
                credit_log["graph_credit"]="shared-attention"
            elif a.paired_transfer:
                from .transfer import refresh_transfer
                credit_log,phi,se=refresh_transfer(model,d,a.credit,a.seed,rng_epoch,a.max_players,strength,a.ema)
            else:
                credit_log,phi,se=refresh(model,d,a.credit,a.seed,rng_epoch,a.permutations,a.max_players,strength,a.ema,training_query=a.aligned_fixed)
            credit_log["kappa"]=strength
            visited+=np.isfinite(phi);np.save(out/"credit_visits.npy",visited)
            np.savez_compressed(out/f"credit_{epoch:04d}.npz",phi=phi,se=se,weights=model.weight.cpu().numpy())
            credit_log["cumulative_coverage"]=float((visited>0).mean())
            refresh_seconds=time.perf_counter()-refresh_start
        teacher_state=None;teacher_stats=None;teacher_seconds=0.
        if representation:
            from .representation import teacher,cooperative_loss
            ts=time.perf_counter()
            teacher_state,teacher_stats=teacher(model,d,a.credit,a.seed,rng_epoch,warm=epoch<=a.warm)
            np.savez_compressed(out/f"teacher_{epoch:04d}.npz",**{k:v.detach().cpu().numpy() for k,v in teacher_state.items()})
            teacher_seconds=time.perf_counter()-ts
        training_start=time.perf_counter()
        model.train();model.mask_policy=a.mask if epoch>a.warm else "none"
        users,pos,neg=triples(d,rng);total=0.;steps=0;gn={};sums={}
        edge_indices=np.searchsorted(core_keys,users*d.shape[1]+pos) if a.aligned_fixed else None
        if a.aligned_fixed and not np.array_equal(core_keys[edge_indices],users*d.shape[1]+pos):
            raise AssertionError("Training pair is not in graph")
        # Same training-only candidate draws in every matched arm.
        candidates=sample_negatives(d,users,neg,a.hard_negatives,np.random.default_rng(np.random.SeedSequence([a.seed,rng_epoch,3]))) if a.hard_negatives>1 and epoch>a.warm else None
        dv_log=None;dv_seconds=0.;dv_weights=None
        if confidence and epoch>a.warm and a.confidence_placement in ("both","rank"):
            ordered=np.searchsorted(core_keys,users*d.shape[1]+pos)
            if not np.array_equal(core_keys[ordered],users*d.shape[1]+pos):raise AssertionError("Confidence edge mapping")
            dv_weights=confidence_weights[ordered]
        if dv is not None and dv!="off" and epoch>a.warm:
            from .data_valuation import refresh as refresh_dv
            ts=time.perf_counter()
            ordered=np.searchsorted(core_keys,users*d.shape[1]+pos)
            if not np.array_equal(core_keys[ordered],users*d.shape[1]+pos):raise AssertionError("DV core mapping")
            # Exactly the same negatives as the subsequent rank updates, frozen-CF hard selection.
            actual=neg.copy()
            if candidates is not None:
                with torch.no_grad():
                    for st in range(0,len(users),a.batch):
                        uu=torch.as_tensor(users[st:st+a.batch],device=device)
                        cc=torch.as_tensor(candidates[st:st+a.batch],device=device)
                        actual[st:st+a.batch]=choose_hard_negatives(model,negative_reference,uu,cc,negative_reference).cpu().numpy()
            by_edge=np.empty(d.core.nnz,np.int64);by_edge[ordered]=actual
            if a.dv_version=="trajectory":
                from .trajectory import refresh_trajectory
                w,dv_log=refresh_trajectory(model,d,dv,a.seed,rng_epoch,a.dv_episodes,a.dv_steps,a.dv_inner_lr,a.dv_beta,by_edge)
            else:w,dv_log=refresh_dv(model,d,dv,a.seed,rng_epoch,a.dv_episodes,a.dv_radius,a.dv_beta,by_edge)
            dv_weights=w[ordered]
            np.save(out/f"dv_weights_{epoch:04d}.npy",w)
            dv_seconds=time.perf_counter()-ts
        for ix in range(0,len(users),a.batch):
            u,p,n=[torch.as_tensor(x[ix:ix+a.batch],dtype=torch.long,device=device) for x in (users,pos,neg)]
            opt.zero_grad(set_to_none=True);z,aux=model()
            if candidates is not None:
                with torch.no_grad():
                    cand=torch.as_tensor(candidates[ix:ix+a.batch],device=device)
                    n=choose_hard_negatives(model,z,u,cand,negative_reference)
            if a.aligned_fixed:
                edge_ix=torch.as_tensor(edge_indices[ix:ix+a.batch],device=device)
                current_margin=model.query_margin(z,aux,u,p,n,edge_ix)
            else:current_margin=model.score(z,u,p)-model.score(z,u,n)
            rank=F.softplus(-current_margin).mean()
            reg=(.5 if a.model=="ihgcl_rebuilt" else 1.)*a.reg*(model.emb[u].square().sum(-1).mean()+model.emb[model.nu+p].square().sum(-1).mean()+model.emb[model.nu+n].square().sum(-1).mean())
            ids=torch.unique(torch.cat((u,model.nu+p,model.nu+n)))
            # Limit InfoNCE quadratic memory while matching node draws across arms.
            if a.model=="ihgcl_rebuilt":
                # Full paper-size contrast is available; bridge defaults to 512.
                sub=torch.as_tensor(loss_rng.choice(len(u),min(a.cl_samples,len(u)),replace=False),device=device)
                cl=model.contrast_pairs(u[sub],p[sub],z,aux,intra=.001 if a.paper_loss else .01,inter=.02 if a.paper_loss else .05)
            else:
                idx=loss_rng.choice(len(ids),min(a.cl_samples,len(ids)),replace=False);ids=ids[torch.as_tensor(idx,device=device)]
                cl=model.contrast(ids,z,aux)
            if a.model in ("sgl","simgcl","lightgcl","recdcl"):cl=.05*cl
            rec=.01*aux["rec"];ib=.001*aux["ib"] if a.ablation!="no_ib" else z.new_zeros(())
            hr=z.new_zeros(());div=z.new_zeros(());ctx=z.new_zeros(())
            if a.model=="dyhucog":
                if a.ablation!="no_hyper":
                    hz=aux["hyper"];hr=.1*F.softplus(-((hz[u]*(hz[model.nu+p]-hz[model.nu+n])).sum(-1))).mean()
                if a.ablation!="no_diversity":div=a.diversity*div_loss(model,z,u[:256],p[:256],n[:256],loss_rng)
                if a.ablation!="no_context":
                    v=aux["views"][1];ctx=.005*(1-F.cosine_similarity(v[u],v[model.nu+p])).mean()
            aux_scale=1.
            backbone=z.new_zeros(())
            if a.model=="dyhucog" and a.version=="v2" and a.fusion!="protected":
                cf=aux["cf"]
                backbone=a.backbone_loss*F.softplus(-(cf[u]*(cf[model.nu+p]-cf[model.nu+n])).sum(-1)).mean()
                if a.loss_schedule=="decay":
                    aux_scale=.25+.75*(1-progress)
            distill=z.new_zeros(())
            if a.fusion=="protected":
                cf=aux["cf"]
                base_margin=(cf[u]*(cf[model.nu+p]-cf[model.nu+n])).sum(-1)
                distill=a.distill*F.smooth_l1_loss(current_margin,base_margin.detach())
                if a.loss_schedule=="decay":aux_scale=.25+.75*(1-progress)
            if a.repair and a.fusion=="protected":
                aux_scale*=.1
                # Focus on difficult but not already inverted reference margins.
                importance=1+torch.exp(-base_margin.detach().abs())
                if dv_weights is not None:
                    importance=importance*torch.as_tensor(dv_weights[ix:ix+a.batch],device=device,dtype=importance.dtype)
                rank=(importance*F.softplus(-current_margin)).mean()/importance.mean()
            # In validation development, do not attenuate the explicit diversity objective with unrelated auxiliary losses.
            diversity_extra=(1-aux_scale)*div if a.direct_diversity else z.new_zeros(())
            probe_rank=guide_rank=guide_kl=z.new_zeros(())
            if representation:
                probe_rank,guide_rank,guide_kl=cooperative_loss(model,z,aux,u,teacher_state,guide=epoch>a.warm and a.ablation!="no_cooperative")
            loss=rank+reg+backbone+distill+aux_scale*(cl+rec+ib+hr+div+ctx)+diversity_extra
            loss=loss+a.probe_loss*probe_rank+a.guide_loss*guide_rank+a.attention_loss*guide_kl
            if not torch.isfinite(loss):raise FloatingPointError("non-finite training loss")
            loss.backward()
            for name,param in model.named_parameters():
                if param.grad is not None:gn[name]=gn.get(name,0.)+param.grad.norm().detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();total+=loss.detach();steps+=1
            for key,value in dict(rank=rank,reg=reg,backbone=backbone,distill=distill,contrast=cl,reconstruction=rec,bottleneck=ib,hyper_rank=hr,diversity=div,context=ctx,probe_rank=probe_rank,cooperative_rank=guide_rank,cooperative_kl=guide_kl).items():
                sums[key]=sums.get(key,0.)+value.detach()
        if device.type=="cuda":torch.cuda.synchronize(device)
        total=float(total);gn={k:float(v) for k,v in gn.items()};sums={k:float(v) for k,v in sums.items()}
        training_seconds=time.perf_counter()-training_start
        eval_start=time.perf_counter()
        metrics,rows=({},None) if fixed else evaluate(model,d,"val",a.k)
        model.eval()
        with torch.no_grad():
            _,diag=model(False)
            fusion=diag["fusion"].mean(0).cpu().tolist() if "fusion" in diag else None
            gate=float(diag["edge_gate"].mean()) if "edge_gate" in diag else None
        record=dict(epoch=epoch,seconds=time.perf_counter()-t,refresh_seconds=refresh_seconds,training_seconds=training_seconds,evaluation_seconds=time.perf_counter()-eval_start,steps=steps,pairs=len(users),
                    lr=lr,aux_scale=aux_scale,loss=total/steps,losses={k:v/steps for k,v in sums.items()},metrics=metrics,
                    gradients={k:v/steps for k,v in gn.items()},fusion=fusion,edge_gate_mean=gate,credit=credit_log,teacher=teacher_stats,teacher_seconds=teacher_seconds,dv=dv_log,dv_seconds=dv_seconds)
        history.append(record)
        if fixed and epoch==a.epochs:
            selected=epoch;save_torch(bestfile,pack(model,opt,epoch,best,selected))
        elif not fixed and epoch>a.warm and metrics["ndcg"]>best:
            best=metrics["ndcg"];selected=epoch
            save_torch(bestfile,pack(model,opt,epoch,best,selected));np.savez_compressed(out/"validation_users.npz",**rows)
            save_json(out/"validation.json",dict(epoch=epoch,metrics=metrics))
        save_json(out/"history.json",history)
        save_torch(latest,pack(model,opt,epoch,best,selected))
        print(json.dumps(dict(epoch=epoch,pairs=len(users),loss=total/steps,seconds=record["seconds"],lr=lr,refresh_seconds=refresh_seconds,fusion=fusion,edge_gate_mean=gate,credit_weight_std=credit_log.get("weight_std") if credit_log else None,teacher=teacher_stats,teacher_seconds=teacher_seconds,dv=dv_log,dv_seconds=dv_seconds,cooperative_kl=sums["cooperative_kl"]/steps,cooperative_rank=sums["cooperative_rank"]/steps,probe_rank=sums["probe_rank"]/steps,**metrics)),flush=True)
        if a.patience and selected and epoch-selected>=a.patience:break
    save_json(out/"complete.json",dict(epochs=history[-1]["epoch"],selected_epoch=selected,best_val_ndcg=None if fixed else best,checkpoint_sha256=hashlib.sha256(bestfile.read_bytes()).hexdigest()))

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["synthetic","ml100k","ml1m","ml10m","amazon","ihgcl"],default="synthetic")
    p.add_argument("--data");p.add_argument("--protocol",choices=["temporal","random","released","released-fixed","released-dense"],default="temporal")
    p.add_argument("--min-rating",type=int,default=4);p.add_argument("--model",choices=MODELS,default="dyhucog")
    p.add_argument("--credit",choices=CREDITS,default="uniform");p.add_argument("--ablation",choices=ABLATIONS,default="none")
    p.add_argument("--mask",choices=["none","random","credit"],default="none")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--epochs",type=int,default=200)
    p.add_argument("--warm",type=int,default=5);p.add_argument("--patience",type=int,default=20)
    p.add_argument("--dim",type=int,default=64);p.add_argument("--layers",type=int,default=2)
    p.add_argument("--batch",type=int,default=4096);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--reg",type=float,default=.0001);p.add_argument("--diversity",type=float,default=.005)
    p.add_argument("--refresh",type=int,default=2);p.add_argument("--permutations",type=int,default=50)
    p.add_argument("--max-players",type=int,default=12);p.add_argument("--kappa",type=float,default=.4);p.add_argument("--ema",type=float,default=.5)
    p.add_argument("--k",type=int,default=20);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--version",choices=["v1","v2"],default="v2")
    p.add_argument("--fusion",choices=["residual","normalized","protected"],default="residual")
    p.add_argument("--validation-only",action="store_true")
    p.add_argument("--paired-transfer",action="store_true")
    p.add_argument("--representation-learning",action="store_true")
    p.add_argument("--dv-credit",choices=["off","uniform","shapley","gradient","singleton","banzhaf","loo","loss","random","shuffle","inverse","prune_shapley","prune_random","prune_loss"])
    p.add_argument("--dv-version",choices=["conditional","trajectory"],default="conditional")
    p.add_argument("--dv-steps",type=int,default=3)
    p.add_argument("--dv-inner-lr",type=float,default=.0005)
    p.add_argument("--dv-episodes",type=int,default=512)
    p.add_argument("--dv-radius",type=float,default=.02)
    p.add_argument("--dv-beta",type=float,default=.5)
    p.add_argument("--interest-cap",type=float,default=.20)
    p.add_argument("--probe-loss",type=float,default=.20)
    p.add_argument("--guide-loss",type=float,default=.10)
    p.add_argument("--attention-loss",type=float,default=.10)
    p.add_argument("--confidence-file")
    p.add_argument("--confidence-policy",choices=["base","uniform","random","singleton","loss","knn","ease"],default="base")
    p.add_argument("--confidence-placement",choices=["both","graph","rank"],default="both")
    p.add_argument("--cold-prior",action="store_true")
    p.add_argument("--direct-diversity",action="store_true")
    p.add_argument("--aligned-fixed",action="store_true")
    p.add_argument("--paper-loss",action="store_true")
    p.add_argument("--repair",action="store_true")
    p.add_argument("--transfer",choices=["both","local","global"],default="both")
    p.add_argument("--backbone-checkpoint")
    p.add_argument("--residual-cap",type=float,default=.20)
    p.add_argument("--distill",type=float,default=.05)
    p.add_argument("--epoch-offset",type=int,default=0)
    p.add_argument("--local-scale",type=float,default=.3);p.add_argument("--no-metadata",action="store_true")
    p.add_argument("--joint-cl",action="store_true")
    p.add_argument("--schedule",choices=["constant","cosine"],default="constant")
    p.add_argument("--credit-schedule",choices=["constant","ramp"],default="constant")
    p.add_argument("--loss-schedule",choices=["constant","decay"],default="constant")
    p.add_argument("--hard-negatives",type=int,default=1);p.add_argument("--backbone-loss",type=float,default=.2)
    p.add_argument("--split-seed",type=int,default=20261205)
    p.add_argument("--fixed-epoch",action="store_true")
    p.add_argument("--intent-mode",choices=["legacy","metapath"],default="legacy")
    p.add_argument("--view-mode",choices=["factorized","binary","released","topk"],default="factorized")
    p.add_argument("--cl-samples",type=int,default=512)
    p.add_argument("--out",required=True);p.add_argument("--resume",action="store_true");p.add_argument("--final-test",action="store_true")
    return p
if __name__=="__main__":fit(parser().parse_args())
