"""Frozen loss-only replication; no model selection on the new partition."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1] / "ml1m-loss"
SEEDS = tuple(range(7201, 7209))
SPLIT_SEED = 2026122601
ARMS = ("shapley", "uniform", "matched_shuffle", "graph_shapley", "graph_matched_shuffle")
EPOCHS = tuple(range(0, 120, 20))

def split(full):
    """One predetermined per-user split; input was used in earlier studies."""
    train, test = [], []
    rng = np.random.default_rng(SPLIT_SEED)
    for u in range(full.shape[0]):
        items = full.indices[full.indptr[u]:full.indptr[u+1]]
        order = rng.permutation(items)
        n = max(1, len(items)//5) if len(items) >= 5 else 0
        test.extend((u, int(i)) for i in order[:n])
        train.extend((u, int(i)) for i in order[n:])
    def matrix(pairs):
        p = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        return sparse.csr_matrix((np.ones(len(p), np.float32), (p[:,0], p[:,1])), shape=full.shape)
    return matrix(train), matrix(test)

def permute(delivered, active, priorities):
    out = delivered.copy()
    for idx in active.values():
        idx = np.asarray(idx)
        out[idx] = delivered[idx[np.argsort(priorities[idx], kind="stable")]]
        if not np.array_equal(np.sort(out[idx]), np.sort(delivered[idx])):
            raise ValueError("Unmatched weight values")
    return out

def exact_p(delta):
    delta = np.asarray(delta)
    null = [abs(np.mean(delta * signs)) for signs in itertools.product((-1,1), repeat=len(delta))]
    return float(np.mean(np.asarray(null) >= abs(delta.mean())-1e-15))

def holm(values):
    out = {}; prev = 0.
    for i, key in enumerate(sorted(values, key=values.get)):
        prev = max(prev, min(1., (len(values)-i)*values[key]))
        out[key] = prev
    return out

def atom_save(path, **kw):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--assignments", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, choices=SEEDS)
    group.add_argument("--aggregate", action="store_true")
    a=p.parse_args()
    a.data=a.data.resolve(); a.assignments=a.assignments.resolve(); a.output=a.output.resolve()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from run_loss import CFG, POLICY, REF, fit_route, require
    from verify_source import verify
    from dyhucog.experiment import tr, ec, reviewer_data, fingerprint, expected_ledger, digest, write, evaluate
    from dataclasses import replace, asdict
    from time import perf_counter
    verify(REF)
    # Reconstruct the eligible positive corpus; retain no old assignment for evaluation.
    old_train, val, old_test, ctx, lock = reviewer_data(a.data, "ml1m", "campaign", a.assignments)
    require(val.nnz==0 and old_train.nnz==460126 and old_test.nnz==115146, "Unexpected source corpus")
    train,test=split(old_train.maximum(old_test))
    require(train.multiply(test).nnz==0 and train.nnz+test.nnz==575272,"Invalid partition")
    empty=sparse.csr_matrix(train.shape,dtype=np.float32)
    spec=dict(source=REF,runner=digest(__file__),corpus=digest(a.data),partition=fingerprint(train,empty,test,ctx),
              split_seed=SPLIT_SEED, seeds=list(SEEDS), arms=list(ARMS),config=asdict(CFG),refresh=asdict(POLICY),
              scope="Prospectively reserved partition of previously studied corpus; no external independence claimed.",
              primary="Loss-only and graph-only Shapley each against uniform and matched shuffle; two-sided paired exact sign-flip, Holm across all four; report +0.002 separately.",
              shuffle="Yoked replay of actual post-EMA Shapley weights; fixed per-edge random priorities within current user support.")
    a.output.mkdir(parents=True,exist_ok=True)
    # Each seed records an identical frozen declaration, so parallel fits need no shared writes.
    if not a.aggregate:
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        devices=tf.config.list_physical_devices("GPU")
        require(devices,"GPU required")
        for gpu in devices:tf.config.experimental.set_memory_growth(gpu,True)
        folder=a.output/str(a.seed)
        folder.mkdir(exist_ok=True)
        declaration=folder/"declaration.json"
        if declaration.exists():require(json.loads(declaration.read_text())==spec,"Resume declaration mismatch")
        else:write(declaration,spec)
        cfg=replace(CFG,seed=a.seed)
        expected=expected_ledger(train,cfg)
        priorities=np.random.default_rng([a.seed,913]).random(train.nnz)
        class Replay(tr.EdgeRefresher):
            def update(self, factors, weights, control, seed, epoch):
                self.prepare(epoch//self.cfg.every_epochs)
                bank=folder/f"{self.route}-weights-{epoch}.npy"
                if self.arm in ("shapley","graph_shapley"):
                    super().update(factors,weights,control,seed,epoch)
                    tmp=bank.with_suffix(".tmp.npy");np.save(tmp,weights);tmp.replace(bank)
                elif self.arm in ("matched_shuffle","graph_matched_shuffle"):
                    delivered=np.load(bank,allow_pickle=False)
                    require(delivered.shape==weights.shape and np.isfinite(delivered).all(),"Bad weight bank")
                    weights[:]=permute(delivered,self.upos,priorities)
                    self._last_raw_cache_hit=False
                    require(np.array_equal(np.sort(weights),np.sort(delivered)),"Unmatched global dose")
                else:super().update(factors,weights,control,seed,epoch)
                return weights
            def convergence(self,*args):return iter(())
        ref=Replay(train,ctx,POLICY)
        for arm in ARMS:
            path=folder/f"{arm}.npz"; receipt=folder/f"{arm}.json"
            if path.exists() and receipt.exists():
                record=json.loads(receipt.read_text());require(record["sha256"]==digest(path) and record["audit"]==expected,"Invalid cached fit")
                continue
            ref.arm=arm
            ref.route="graph" if arm.startswith("graph_") else "loss"
            audit=[]; ep=folder/f"{arm}-epoch.npz"
            prior_seconds=ec.elapsed(ep); started=perf_counter()
            model,h,counts,_,_,weighted=fit_route(train,cfg,ref,"uniform" if arm=="uniform" else "shapley",audit=audit,resume_path=ep,route=ref.route)
            require(audit==expected and tuple(v[0] for v in h)==EPOCHS,"Unmatched workload")
            if arm!="uniform":
                require(all((folder/f"{ref.route}-weights-{e}.npy").is_file() for e in EPOCHS),"Incomplete weight bank")
            if arm in ("matched_shuffle","graph_matched_shuffle"):
                original=json.loads((folder/("graph_shapley.json" if ref.route=="graph" else "shapley.json")).read_text())["refresh"]
                for (_,_,current), prior in zip(h,original):
                    for key in ("weight_rms","mean_abs_deviation","active_edges"):
                        require(np.isclose(current[key],prior[key],rtol=1e-6,atol=1e-7),"Dose mismatch")
            atom_save(path,users=model.users,items=model.items)
            write(receipt,dict(sha256=digest(path),audit=audit,counts=counts,weighted=weighted,fit_seconds=prior_seconds+perf_counter()-started,refresh=[v[2] for v in h]))
            ec.clear(ep)
        print("Fits complete; no test scoring performed.",flush=True)
        return
    records=[]; fit_seconds=[]
    for seed in SEEDS:
        folder=a.output/str(seed)
        require(json.loads((folder/"declaration.json").read_text())==spec,"Declaration mismatch")
        rec={}; costs={}
        for arm in ARMS:
            path=folder/f"{arm}.npz"
            r=json.loads((folder/f"{arm}.json").read_text())
            require(r["sha256"]==digest(path),"Missing or altered fit")
            costs[arm]=r["fit_seconds"]
            with np.load(path,allow_pickle=False) as z:
                rec[arm]=tr.Factors(z["users"],z["items"])
        records.append(rec);fit_seconds.append(costs)
    metrics=[{k:evaluate(v,train,empty,test,context=ctx) for k,v in r.items()} for r in records]
    contrasts={}
    for treatment,arm in (("shapley","uniform"),("shapley","matched_shuffle"),("graph_shapley","uniform"),("graph_shapley","graph_matched_shuffle")):
        key=treatment+"_vs_"+arm
        d=np.array([r[treatment]["ndcg"]-r[arm]["ndcg"] for r in metrics])
        half=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        contrasts[key]=dict(differences=d.tolist(),mean=float(d.mean()),ci95=[float(d.mean()-half),float(d.mean()+half)],p=exact_p(d))
    adjusted=holm({k:v["p"] for k,v in contrasts.items()})
    for k,v in contrasts.items():v["holm_p"]=adjusted[k]
    summary=dict(declaration=spec,train_interactions=train.nnz,test_interactions=test.nnz,
                 metrics=metrics,fit_seconds=fit_seconds,contrasts=contrasts,positive_specificity={t:all(contrasts[t+"_vs_"+c]["mean"]>0 and contrasts[t+"_vs_"+c]["holm_p"]<.05 for c in cs) for t,cs in (("shapley",("uniform","matched_shuffle")),("graph_shapley",("uniform","graph_matched_shuffle")))},
                 target_met={t:contrasts[t+"_vs_uniform"]["mean"]>=.002 for t in ("shapley","graph_shapley")})
    write(a.output/"summary.json",summary)
    print(json.dumps(contrasts,indent=2))

if __name__=="__main__":
    main()
