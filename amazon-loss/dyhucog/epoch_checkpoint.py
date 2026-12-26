"""Atomic epoch boundary checkpoint (no pickle). Source/config identity is enforced by run declaration."""
import json
from pathlib import Path
import numpy as np

def load(path):
    if path is None or not Path(path).is_file():return None,None
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z["meta"].item())
        arrays={k:z[k] for k in z.files if k!="meta"}
    return meta,arrays

def elapsed(path):
    m,_=load(path)
    return float(m.get("elapsed_seconds",0.)) if m else 0.

def save(path,meta,arrays):
    if path is None:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    with tmp.open("wb") as f:
        np.savez(f,meta=np.asarray(json.dumps(meta,allow_nan=False)),**arrays)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)

def clear(path):
    if path is not None:Path(path).unlink(missing_ok=True)

def pack_variables(vars,values):
    return {f"v{i}":v for i,v in enumerate(values)}

def restore_values(vars,meta,arrays):
    names=[str(v.name) for v in vars]
    if names!=meta["variable_names"]:raise ValueError("Checkpoint variable schema mismatch")
    out=[]
    for i,v in enumerate(vars):
        a=arrays[f"v{i}"]
        if tuple(a.shape)!=tuple(v.shape):raise ValueError("Checkpoint tensor shape mismatch")
        out.append(a)
    return out

def sampler_metadata(sampler):
    alg,keys,pos,has_gauss,cached=sampler.rng.get_state()
    return dict(ledger=sampler.ledger(),rng=[alg,keys.tolist(),pos,has_gauss,cached])

def restore_sampler(sampler,meta):
    a,k,p,g,c=meta["rng"];sampler.rng.set_state((a,np.asarray(k,dtype=np.uint32),p,g,c))
    sampler._audit=list(meta["ledger"]);sampler._hash=None
    sampler._pairs=0;sampler._updates=0

def eager_variables(model_vars,opt,extra=()):
    # Adam slots are constructed before restoration; iterations and LR included.
    opt.build(model_vars)
    ov=opt.variables
    if callable(ov):ov=ov()
    return list(model_vars)+list(extra)+list(ov)

def eager_restore(variables,meta,arrays):
    # Keras auto-generated names depend on preceding fits; positions are fixed by
    # the model/optimizer construction and the run declaration.
    if len(variables)!=meta["variable_count"]:raise ValueError("Eager checkpoint variable count mismatch")
    for i,v in enumerate(variables):
        a=arrays[f"v{i}"]
        if tuple(v.shape)!=tuple(a.shape):raise ValueError("Eager checkpoint tensor shape mismatch")
        v.assign(a)
