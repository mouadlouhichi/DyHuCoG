"""One real-data forward/backward smoke, not a ranking experiment."""
import argparse
import json
import time
import torch
from .released import load_released
from .models import Model

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/ihgcl-ml1m")
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=2);a=p.parse_args()
    torch.set_num_threads(a.threads);device=torch.device(a.device)
    for fixed,mode,name in ((True,"released","ihgcl_rebuilt"),(False,"factorized","dyhucog")):
        d=load_released(a.data,fixed=fixed,view_mode=mode)
        model=Model(d,device,name,dim=16,intent_mode="metapath",view_mode=mode).to(device)
        model.train();start=time.perf_counter()
        z,aux=model();u=torch.arange(16,device=device);p=torch.as_tensor([int(d.core[int(j)].indices[0]) for j in range(16)],device=device)
        n=torch.as_tensor([next(i for i in range(d.shape[1]) if i not in set(d.train[j].indices)) for j in range(16)],device=device)
        loss=torch.nn.functional.softplus(-(model.score(z,u,p)-model.score(z,u,n))).mean()
        loss+=model.contrast_pairs(u,p,z,aux) if name=="ihgcl_rebuilt" else model.contrast(torch.cat((u,model.nu+p)),z,aux)
        loss+=.001*aux["ib"]+.01*aux["rec"]
        loss.backward()
        assert torch.isfinite(loss) and model.emb.grad is not None and torch.isfinite(model.emb.grad).all()
        print(json.dumps(dict(model=name,mode=mode,shape=list(d.shape),core=d.core.nnz,probe=d.probe.nnz,val=d.val.nnz,
                              test=d.test.nnz,loss=float(loss.detach()),seconds=time.perf_counter()-start,scope="one training forward/backward; no held-out ranking")),flush=True)
        del model,z,aux,d
    from .protected import ProtectedModel
    from .game import refresh
    d=load_released(a.data,fixed=True,view_mode="released")
    model=ProtectedModel(d,device,dim=16,view_mode="released",repair=True).to(device)
    model.eval()
    with torch.no_grad():
        z,aux=model(False)
        torch.testing.assert_close(z,model.cf(),rtol=0,atol=0)
    model.train()
    z,aux=model();u=torch.arange(16,device=device)
    ix=torch.as_tensor(d.core.indptr[:16],device=device,dtype=torch.long)
    pos=torch.as_tensor(d.core.indices[d.core.indptr[:16]],device=device,dtype=torch.long)
    neg=torch.as_tensor([next(i for i in range(d.shape[1]) if i not in set(d.train[j].indices)) for j in range(16)],device=device)
    loss=torch.nn.functional.softplus(-model.query_margin(z,aux,u,pos,neg,ix)).mean()
    loss.backward()
    assert torch.isfinite(loss) and model.pref.weight.grad is not None and torch.isfinite(model.pref.weight.grad).all()
    assert model.emb.grad is None
    with torch.no_grad():
        model.pref.weight.add_(-.001*model.pref.weight.grad)
    stats,phi,se=refresh(model,d,"shapley",2024,3,8,5,training_query=True)
    assert stats["visited"]>0
    assert stats["query_scope"]=="training-in-sample-local-exclusion"
    print(json.dumps(dict(model="dyhucog_aligned",core=d.core.nnz,loss=float(loss.detach()),credit_visits=stats["visited"],query_scope=stats["query_scope"],scope="real-data forward/backward and credit refresh; no test ranking")),flush=True)
    del model,z,aux,d
    from .transfer import refresh_transfer
    d=load_released(a.data,fixed=False,split_seed=20261206,view_mode="factorized")
    model=ProtectedModel(d,device,dim=16,view_mode="factorized",repair=True,transfer="local",paired=True,cold_prior=True).to(device)
    with torch.no_grad():
        model.pref.weight.copy_(torch.eye(16,device=device))
    start=time.perf_counter()
    stats,phi,se=refresh_transfer(model,d,"shapley",3101,3)
    assert stats["visited"]>0 and stats["efficiency_max"]<1e-8
    model.train();z,aux=model()
    loss=torch.nn.functional.softplus(-model.score(z,torch.arange(16,device=device),torch.as_tensor(d.core.indices[d.core.indptr[:16]],device=device))).mean()
    loss.backward()
    assert model.pref.weight.grad is not None and torch.isfinite(model.pref.weight.grad).all()
    print(json.dumps(dict(model="dyhucog_exact_transfer",core=d.core.nnz,probe=d.probe.nnz,seconds=time.perf_counter()-start,**stats)),flush=True)
    del model,z,aux,d
    from .representation import CooperativeRepresentation,teacher,cooperative_loss
    d=load_released(a.data,fixed=False,split_seed=20261207,view_mode="factorized")
    model=CooperativeRepresentation(d,device,dim=16,view_mode="factorized",repair=True,transfer="both").to(device)
    with torch.no_grad():
        model.interest_projection.weight.normal_(std=.1)
    start=time.perf_counter()
    state,stats=teacher(model,d,"shapley",4101,3)
    assert stats["eligible_users"]>0 and stats["efficiency_max"]<1e-6
    model.train();z,aux=model()
    loss=sum(cooperative_loss(model,z,aux,torch.arange(min(128,model.nu),device=device),state))
    loss.backward()
    assert model.interest_projection.weight.grad is not None and torch.isfinite(model.interest_projection.weight.grad).all()
    assert model.interest_projection.weight.grad.abs().sum()>0 and model.emb.grad is None
    print(json.dumps(dict(model="dyhucog_representation",core=d.core.nnz,probe=d.probe.nnz,seconds=time.perf_counter()-start,loss=float(loss.detach()),**stats)),flush=True)
    del model,z,aux,d
    from .data_valuation import episode,user_vectors,refresh as dv_refresh
    import numpy as np
    d=load_released(a.data,fixed=False,split_seed=20261208,view_mode="factorized")
    model=ProtectedModel(d,device,dim=16,view_mode="factorized",repair=True,transfer="both").to(device)
    with torch.no_grad():
        model.pref.weight.normal_(std=.1);model.eval();z,aux=model(False)
    eligible=np.flatnonzero((np.diff(d.core.indptr)>=4)&(np.diff(d.probe.indptr)>=2))
    ids=eligible[:8];ctx,x,edges,held,v,c,g,w,step=episode(model,z,aux,ids,np.random.default_rng(4))
    torch.testing.assert_close(user_vectors(x,ctx,model.local_scale),z[ids].double(),rtol=1e-5,atol=1e-6)
    assert float((c["shapley"].sum()-v[-1]+v[0]).abs())<1e-6
    weights,stats=dv_refresh(model,d,"shapley",5101,3,episodes=2)
    assert stats["visited"]>0 and abs(float(weights.mean())-1)<1e-6
    print(json.dumps(dict(model="dyhucog_dv",virtual_step=step,**stats)),flush=True)
    from .trajectory import make_episode,exact_game,snapshot
    model.eval();before=snapshot(model)
    groups,reward,_,_=make_episode(model,d,ids,np.random.default_rng(6201))
    x,v,c,rows=exact_game(model,groups,reward,steps=2)
    assert x.shape==(4,9) and torch.isfinite(v).all()
    assert float((c["shapley"].sum()-v[-1]+v[0]).abs())<1e-6
    for k,param in model.named_parameters():
        if k in before:torch.testing.assert_close(param,before[k],rtol=0,atol=0)
    print(json.dumps(dict(model="dyhucog_dv2",utility=v.tolist(),shapley=c["shapley"].tolist())),flush=True)
if __name__=="__main__":main()
