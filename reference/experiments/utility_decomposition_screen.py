"""Exploratory Amazon validation screen; does not alter the locked Stage C runner."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json
import pickletools
import subprocess
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from dyhucog.data import AMAZON_SHA256, AMAZON_PAYLOADS, REFERENCE_COUNTS, fingerprint
from dyhucog.experiment import digest, expected_ledger, write
from dyhucog.native import training as tr
from dyhucog.native.catalogue import EncoderConfig
from dyhucog.native.evaluate import evaluate
from dyhucog import epoch_checkpoint as ec

BASE = "c973b8ff810982ef19ac74754b9701a938c810ac"
ARMS = ("uniform", "full_shapley", "full_fixed_shuffle", "without_preference",
        "ranking_only", "ranking_fixed_shuffle", "ranking_neutral")
SEED = 2024
EPOCHS = 40
LR = .0005  # previously committed Amazon Stage C V2 validation tuning, not reselected
STOP_RULE = "Stop exploratory search if no non-shuffle Shapley arm strictly exceeds uniform; any positive screen is hypothesis-generating only."


def validation_data(archive):
    """Read only the hash-pinned training/validation members; never deserialize pickle or extract test."""
    archive = Path(archive).resolve()
    if digest(archive) != AMAZON_SHA256:
        raise ValueError("Wrong Amazon archive")
    mats = []
    shape = REFERENCE_COUNTS["amazon"][:2]
    for name in ("trnMat.pkl", "valMat.pkl"):
        raw = subprocess.check_output(["unrar", "p", "-inul", str(archive), name])
        if hashlib.sha256(raw).hexdigest() != AMAZON_PAYLOADS[name]:
            raise ValueError("Wrong payload: " + name)
        r, c, w = [v for op, v, _ in pickletools.genops(raw) if op.name == "BINBYTES"]
        m = sparse.csr_matrix((np.frombuffer(w, dtype="<f8").astype("f"),
              (np.frombuffer(r, dtype="<i4"), np.frombuffer(c, dtype="<i4"))), shape=shape)
        m.sum_duplicates(); m.eliminate_zeros(); m.sort_indices()
        if not np.isfinite(m.data).all() or (m.data < 0).any():
            raise ValueError("Invalid interactions")
        m.data[:] = 1
        mats.append(m)
    train, val = mats
    if (train.nnz, val.nnz) != REFERENCE_COUNTS["amazon"][2:4] or train.multiply(val).nnz:
        raise ValueError("Invalid train/validation partition")
    degree = train.getnnz(axis=0)
    ctx = np.eye(16, dtype=np.float32)[np.minimum(np.floor(np.log2(degree + 1)).astype(int), 15)]
    ctx[degree == 0] = 0
    return train, val, ctx


def fixed_permutation(train, user, indices, seed):
    """One random ordering of all user edges per fit, restricted to current support.

    Map from canonical (edge-ID sorted) support to its fixed random ordering;
    indices may be in any order. Rotation changes support, never the RNG key.
    """
    lo, hi = train.indptr[user:user+2]
    priorities = np.random.default_rng([seed, int(user), 17041]).permutation(hi-lo)
    return np.argsort(priorities[indices-lo], kind="stable")[np.argsort(np.argsort(indices, kind="stable"), kind="stable")]


class UtilityRefresher(tr.EdgeRefresher):
    def __init__(self, train, context, settings, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        super().__init__(train, context, settings)

    def convergence(self, factors, seed, epoch):
        # The screen measures validation outcomes, not estimator convergence.
        # Avoid reporting convergence for the wrong utility in ablated arms.
        return iter(())

    def update(self, factors, weights, control, seed, epoch):
        if self.arm == "uniform":
            return super().update(factors, weights, control, seed, epoch)
        if control != "shapley":
            raise ValueError("All utility arms retain the original joint architecture")
        cfg = self.cfg
        prev_pref = tr.PREFERENCE_LAMBDA
        ranking = self.arm.startswith("ranking")
        shuffled = self.arm.endswith("shuffle")
        neutral = self.arm == "ranking_neutral"
        self.prepare(epoch//cfg.every_epochs)
        # Recover the unshuffled EMA shadow from the persisted delivered array.
        # No extra state is required on checkpoint resume.
        shadow = weights.copy()
        if shuffled and epoch:
            prior_phase = (epoch//cfg.every_epochs-1) % 2
            prior_positions = self._episode_cache[prior_phase][4]
            for u, idx in prior_positions.items():
                p = fixed_permutation(self.train, u, idx, seed)
                shadow[idx[p]] = weights[idx]
        try:
            if ranking or self.arm == "without_preference":
                tr.PREFERENCE_LAMBDA = 0.
            if ranking:
                self.cfg = replace(cfg, context=0., diversity=0.)
            if neutral:
                self.cfg = replace(self.cfg, ema=0.)
                fresh = np.ones(weights.shape, dtype=np.float64)
                super().update(factors, fresh, control, seed, epoch)
                # Constant ranking credit implies uniform mapped targets. The neutral
                # arm additionally discards carried-over EMA when the current game
                # provides no variation. Nonconstant games use the original EMA.
                for u, idx in self.upos.items():
                    target = fresh[idx].astype(np.float64)
                    if epoch and np.any(np.abs(target-1.) > 1e-7):
                        target = cfg.ema * shadow[idx] + (1-cfg.ema)*target
                    delta = target-target.mean()
                    peak = np.max(np.abs(delta), initial=0.)
                    if peak > .8: delta *= .8/peak
                    shadow[self.train.indptr[u]:self.train.indptr[u+1]] = 1.
                    shadow[idx] = 1.+delta
            else:
                super().update(factors, shadow, control, seed, epoch)
        finally:
            self.cfg = cfg
            tr.PREFERENCE_LAMBDA = prev_pref
        weights[:] = shadow
        if shuffled:
            for u, idx in self.upos.items():
                p = fixed_permutation(self.train, u, idx, seed)
                weights[idx] = shadow[idx[p]]
                # Exact multiset after normalization, clipping AND EMA on same state.
                np.testing.assert_array_equal(np.sort(weights[idx]), np.sort(shadow[idx]))
        return weights


def decision(rows):
    baseline = rows["uniform"]["ndcg"]
    contrasts = {a: float(rows[a]["ndcg"]-baseline) for a in ARMS[1:]}
    for a,b in (("full_shapley","full_fixed_shuffle"),("ranking_only","ranking_fixed_shuffle"),
                ("ranking_neutral","ranking_only"),("without_preference","full_shapley")):
        contrasts[a+"__minus__"+b] = float(rows[a]["ndcg"]-rows[b]["ndcg"])
    positive = [a for a in ARMS[1:] if not a.endswith("shuffle") and contrasts[a]>0.]
    return dict(delta_ndcg=contrasts, nonshuffle_positive=positive, stop=not positive,
                reaches_historical_002=[a for a in positive if contrasts[a]>=.002],
                rule=STOP_RULE, confirmatory=False)


def run(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    train, val, ctx = validation_data(args.data)
    empty = sparse.csr_matrix(train.shape, dtype=np.float32)
    settings = tr.RefreshConfig(credit_workers=min(args.threads,4))
    cfg = EncoderConfig(seed=SEED, epochs=EPOCHS, learning_rate=LR)
    root = Path(__file__).resolve().parents[1]
    declaration = dict(base=BASE, source={str(p.relative_to(root)):digest(p)
        for p in sorted((root/"dyhucog").rglob("*.py"))},
        runner=digest(__file__), mode="utility_screen", metric_split="validation",
        official_test_evaluated=False, archive_sha256=AMAZON_SHA256,
        split=fingerprint(train,val,ctx), encoder=asdict(cfg), refresh=asdict(settings),
        seed=SEED, arms=list(ARMS), threads=args.threads, stop_rule=STOP_RULE,
        tensorflow=tf.__version__, numpy=np.__version__,
        gpu=[tf.config.experimental.get_device_details(g).get("device_name",g.name)
            for g in tf.config.list_physical_devices("GPU")])
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    manifest = out/"declaration.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != declaration: raise ValueError("Resume declaration differs")
    elif any(out.iterdir()): raise ValueError("Use empty output directory")
    else: write(manifest,declaration)
    expected = expected_ledger(train,cfg)
    write(out/"expected_workload.json",expected)
    rows = {}
    for arm in ARMS:
        path=out/(arm+".json"); checkpoint=out/(arm+"_epoch.npz")
        if path.exists():
            row=json.loads(path.read_text())
        else:
            print("UTILITY ARM",arm,flush=True)
            audit=[]; start=perf_counter(); prior=ec.elapsed(checkpoint)
            ref=UtilityRefresher(train,ctx,settings,arm)
            model,hist,pairs,_,_,weighted=tr.train_weighted(train,cfg,ref,
                "uniform" if arm=="uniform" else "shapley",audit=audit,resume_path=checkpoint)
            fit_seconds=prior+perf_counter()-start
            start=perf_counter()
            row=evaluate(model,train,empty,val,context=ctx)
            row.update(arm=arm,metric_split="validation",audit=audit,
                fit_seconds=fit_seconds,evaluation_seconds=perf_counter()-start,
                refresh_stats=[dict(epoch=e,**s) for e,_,s in hist],
                pairs=pairs,weighted_pairs=weighted, weighted_pair_fraction=sum(weighted)/sum(pairs))
        stats=row["refresh_stats"]
        if (row["arm"]!=arm or row["metric_split"]!="validation" or row["audit"]!=expected
            or [s["epoch"] for s in stats]!=list(range(0,EPOCHS,settings.every_epochs))
            or not all(np.isfinite(row[m]) for m in ("ndcg","recall","coverage","diversity"))):
            raise ValueError("Invalid receipt: "+arm)
        if not path.exists(): write(path,row)
        ec.clear(checkpoint)
        rows[arm]=row
        print(arm,row["ndcg"],flush=True)
    result=dict(complete=True, metric_split="validation",official_test_evaluated=False,
        declaration_sha256=digest(manifest), metrics={a:{k:r[k] for k in
        ("ndcg","recall","coverage","diversity","contextual_relevance","weighted_pair_fraction",
         "fit_seconds","evaluation_seconds","refresh_stats")} for a,r in rows.items()},
        **decision(rows))
    write(out/"summary.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        run(a)
