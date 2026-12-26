"""Attention-weighted DyHuCoG plus an exact slate-Shapley reranker.

screen : tune every model and every credit rule on validation for one split,
         freeze all choices, refit, and score that split's development test.
confirm: apply the frozen choices to one fresh split; nothing is tuned.
summary: aggregate the confirmation splits and apply the declared gates.

See ATTENTION_SHAPLEY_SLATE_PROTOCOL.md, written before any run.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy import sparse, stats

from dyhucog.data import ML1M_SHA256, fingerprint
from experiments import combined_rerank as rr

ROOT = Path(__file__).resolve().parents[1]
SCREEN_SPLIT = 9301
CONFIRM_SPLITS = (9311, 9312, 9313, 9314, 9315)
MAX_EPOCHS = 240
SCHEDULE = tuple(range(20, MAX_EPOCHS + 1, 20))
MODEL = "dyhucog_attention"
NATIVE = (MODEL, "dyhucog_uniform")
# Regularization and contrastive weight: Stage C validation choices. Learning
# rate is re-searched: BPR baselines had selected the top of the old grid
# (.003), so theirs extends upward; the hinge models had selected .001/.002.
BPR_LR = (.003, .01, .03)
HINGE_LR = (.001, .002, .004)
BASELINES = {
    "mf": dict(regularization=1e-4), "ncf": dict(regularization=1e-3),
    "lightgcn": dict(regularization=1e-4),
    "sgl": dict(regularization=1e-4, contrast_weight=.01),
    "simgcl": dict(regularization=1e-4, contrast_weight=.001),
    "lightgcl": dict(regularization=1e-4, contrast_weight=.01),
    "hpcf": dict(regularization=1e-3),
    "recdcl": dict(regularization=1e-4, contrast_weight=.01),
    "hccf": dict(regularization=1e-4, contrast_weight=.01),
    "genremf": dict(regularization=1e-3)}
ARMS = NATIVE + tuple(BASELINES)
MARGIN = .002                       # Shapley minus no-credit slate, as in V17
# ild = genre diversity (V17); history_ild = the repository/thesis diversity metric.
QUALITY = dict(recall=.002, coverage=.002, ild=.005, history_ild=.005)
TEST_TRAIN_RATIO = .25              # 20% test / 80% refit


def learning_rates(arm):
    return HINGE_LR if arm in NATIVE or arm == "hpcf" else BPR_LR


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def save_arrays(path, arrays, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, **{"_" + k: np.asarray(v) for k, v in extra.items()})
    tmp.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return ({k: z[k] for k in z.files if not k.startswith("_")},
                {k[1:]: z[k].item() for k in z.files if k.startswith("_")})


# ---------------------------------------------------------------- data
def positives(archive):
    if digest(archive) != ML1M_SHA256:
        raise ValueError("Use the original ml-1m.zip")
    with ZipFile(archive) as z:
        with z.open("ml-1m/ratings.dat") as f:
            rows = np.array([line.split(b"::") for line in f], np.int64)
        with z.open("ml-1m/movies.dat") as f:
            movies = {int(i): g.split("|") for i, _, g in
                      (line.decode("latin1").strip().split("::") for line in f)}
    items = np.unique(rows[:, 1])
    rows = rows[rows[:, 2] >= 4]
    users, count = np.unique(rows[:, 0], return_counts=True)
    users = users[count >= 5]
    rows = rows[np.isin(rows[:, 0], users)]
    x = sparse.csr_matrix((np.ones(len(rows), np.float32),
                           (np.searchsorted(users, rows[:, 0]), np.searchsorted(items, rows[:, 1]))),
                          shape=(len(users), len(items)))
    x.sort_indices()
    names = sorted({g for j in items for g in movies.get(int(j), [])})
    ctx = np.asarray([[g in movies.get(int(j), []) for g in names] for j in items], np.float32)
    return x, ctx


def split(x, seed):
    """Per-user random 70/10/20 partition of the positives."""
    rng = np.random.default_rng([20261224, seed])
    part = np.zeros(x.nnz, np.int8)
    for u in range(x.shape[0]):
        lo, hi = x.indptr[u:u + 2]
        n = hi - lo
        order = lo + rng.permutation(n)
        t, v = max(1, int(.2 * n)), max(1, int(.1 * n))
        part[order[:t]] = 2
        part[order[t:t + v]] = 1
    out = []
    for p in range(3):
        keep = part == p
        rows = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))[keep]
        m = sparse.csr_matrix((x.data[keep], (rows, x.indices[keep])), shape=x.shape)
        m.sort_indices()
        out.append(m)
    return tuple(out)


def load(args, seed):
    if args.synthetic:
        x, ctx = synthetic()
    else:
        x, ctx = positives(args.data)
    train, val, test = split(x, seed)
    full = (train + val).tocsr()
    full.sort_indices()
    return train, val, full, test, ctx


def synthetic():
    """Small planted-preference data for wiring tests. Never a result."""
    rng = np.random.default_rng(5)
    nu, ni = 240, 400
    genre = rng.integers(0, 6, ni)
    taste = rng.dirichlet(np.ones(6) * .4, nu)
    pop = rng.pareto(1.5, ni) + .2
    rr_, cc = [], []
    for u in range(nu):
        p = pop * (taste[u, genre] + .02)
        chosen = rng.choice(ni, rng.integers(20, 60), replace=False, p=p / p.sum())
        rr_.extend([u] * len(chosen))
        cc.extend(chosen)
    x = sparse.csr_matrix((np.ones(len(rr_), np.float32), (rr_, cc)), shape=(nu, ni))
    x.sort_indices()
    return x, np.eye(6, dtype=np.float32)[genre]


# ---------------------------------------------------------------- training (one process per fit)
def fit(arm, lr, epochs, train, val, ctx, seed, out, settings):
    """Train one model. With `val`, keep the best validation epoch; else keep the last."""
    from dyhucog import epoch_checkpoint as ec
    from dyhucog.native import curve as schedule, training as tr
    from dyhucog.native.baselines import _fit_single, freeze_baseline
    from dyhucog.native.catalogue import EncoderConfig
    receipt = out / "fit.json"
    factors, resume = out / "factors.npz", out / "epoch.npz"
    if receipt.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg = EncoderConfig(seed=seed, epochs=epochs, users_per_epoch=settings["users_per_epoch"])
    curve = []
    start, prior = perf_counter(), ec.elapsed(resume)
    users = rr.eligible_users(train, val) if val is not None else None

    def score(epoch, arrays):
        top, _ = rr.candidates(arrays, train, users, width=rr.K)
        hit = np.asarray(val[np.repeat(users, rr.K), top.ravel()]).reshape(top.shape) > 0
        disc = 1 / np.log2(np.arange(2, rr.K + 2))
        ideal = np.cumsum(disc)[np.minimum(val.getnnz(1)[users], rr.K) - 1]
        value = float((hit @ disc / ideal).mean())
        if value > max((c["ndcg"] for c in curve), default=-1.):
            save_arrays(factors, arrays, epoch=epoch)
        print(f"{arm} lr={lr} epoch={epoch} validation NDCG@20={value:.5f}", flush=True)
        return dict(epoch=epoch, ndcg=value)

    schedule.EPOCHS = settings["schedule"] if val is not None else ()
    if arm in NATIVE:
        refresh = tr.RefreshConfig(credit_workers=min(4, os.cpu_count() or 1))
        ref = tr.EdgeRefresher(train, ctx, refresh)
        audit = []
        model, *_ = tr.train_weighted(
            train, replace(cfg, learning_rate=lr), ref, arm.split("_")[1], audit=audit, resume_path=resume,
            curve=curve, curve_fn=lambda e, f: score(e, dict(U=f.users, I=f.items)))
        arrays = dict(U=model.users, I=model.items)
    else:
        def hook(epoch, model):
            curve.append(score(epoch, freeze_baseline(model, arm).arrays))
        hook.curve = curve
        params = dict(BASELINES[arm], learning_rate=lr)
        model, _, audit = _fit_single(arm, cfg, train, params, ctx, hook if val is not None else None,
                                      resume_path=resume)
        arrays = freeze_baseline(model, arm).arrays
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite factors: " + arm)
    if val is None:
        save_arrays(factors, arrays, epoch=epochs)
        best = dict(epoch=epochs, ndcg=None)
    else:
        best = max(curve, key=lambda c: (c["ndcg"], -c["epoch"]))
        if load_arrays(factors)[1]["epoch"] != best["epoch"]:
            raise ValueError("Best-epoch factors missing")
    write(receipt, dict(arm=arm, learning_rate=lr, epochs=epochs, best=best, curve=curve,
                        pair_audit=[a["sha256"] for a in audit], factor_sha256=digest(factors),
                        seconds=prior + perf_counter() - start))
    ec.clear(resume)


def isolated_fit(args, split_seed, stage, arm, lr, epochs, out):
    """A diverged learning rate is recorded as a failed trial, never silently retried."""
    if not (out / "fit.json").exists() and not (out / "diverged.json").exists():
        cmd = [sys.executable, "-u", "-m", "experiments.attention_shapley_slate", "fit",
               "--split", str(split_seed), "--fit-stage", stage, "--arm", arm, "--lr", repr(lr),
               "--epochs", str(epochs), "--out", str(out)]
        cmd += ["--synthetic"] if args.synthetic else ["--data", str(args.data)]
        done = subprocess.run(cmd, cwd=ROOT, stdout=sys.stdout, stderr=subprocess.PIPE, text=True)
        if done.returncode:
            tail = done.stderr[-4000:]
            print(tail, flush=True)
            if stage == "tune" and any(s in tail for s in ("Nonfinite", "nonfinite", "check_numerics", "Tensor had")):
                write(out / "diverged.json", dict(arm=arm, learning_rate=lr, error=tail[-600:]))
            else:
                raise RuntimeError(f"Fit failed: {arm} lr={lr}")
    if (out / "diverged.json").exists():
        return None
    row = read(out / "fit.json")
    if digest(out / "factors.npz") != row["factor_sha256"]:
        raise ValueError("Factor hash mismatch")
    return row


def same_workload(rows):
    """Every model must have consumed the same sampled pairs, epoch by epoch."""
    longest = max((r["pair_audit"] for r in rows), key=len)
    for r in rows:
        if r["pair_audit"] != longest[:len(r["pair_audit"])]:
            raise ValueError("Training workload differs: " + r["arm"])


# ---------------------------------------------------------------- stages
def identity(args):
    files = sorted((ROOT / "dyhucog").rglob("*.py")) + [ROOT / "experiments" / n for n in (
        "attention_shapley_slate.py", "combined_rerank.py", "slate_v17.py",
        "historical_fusion_ease.py", "historical_fusion_ease.cpp")]
    source = {str(p.relative_to(ROOT)): digest(p) for p in files}
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def declare(args, out, stage, seed, data):
    row = dict(stage=stage, split=seed, synthetic=args.synthetic, source=identity(args),
               data=fingerprint(*data), schedule=list(args.schedule), users_per_epoch=args.users_per_epoch,
               baselines=BASELINES, rates={a: learning_rates(a) for a in ARMS},
               pools=rr.POOLS, games=rr.GAMES, strengths=rr.STRENGTHS, margin=MARGIN, quality=QUALITY)
    row = json.loads(json.dumps(row))
    path = out / "declaration.json"
    if path.exists():
        if read(path) != row:
            raise ValueError("This output directory belongs to different code or data")
    else:
        write(path, row)


_JOB = {}


def _cell(cell):
    return rr.tune_cell(_JOB["slates"], _JOB["val"], _JOB["train"], _JOB["ctx"], _JOB["sim"], *cell, _JOB["rules"])


def tune_rules(slates, val, train, ctx, sim, workers, rules=rr.RULES):
    _JOB.update(slates=slates, val=val, train=train, ctx=ctx, sim=sim, rules=rules)
    for p in rr.POOLS:
        slates.view(p)
    cells = [(p, g) for p in rr.POOLS for g in rr.GAMES]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            parts = list(pool.map(_cell, cells))
    else:
        parts = [_cell(c) for c in cells]
    base, _ = rr.metrics(slates.base(), slates.users, train, val, ctx, sim)
    rows = [r for part, _ in parts for r in part]
    return dict(base=base, rows=rows, credit_checks=[q for _, q in parts], chosen=rr.select(rows, base, rules))


def evaluate_split(args, out, seed, choice, data, bank):
    """Refit on train+validation with frozen choices, lock all slates, then score test once."""
    result_path = out / "result.json"
    if result_path.exists():
        return read(result_path)
    _, _, full, test, ctx = data
    fits = {a: isolated_fit(args, seed, "refit", a, choice["models"][a]["learning_rate"],
                            choice["models"][a]["epoch"], out / "refit" / a) for a in ARMS}
    same_workload(fits.values())
    users = np.flatnonzero(full.shape[1] - full.getnnz(1) >= max(rr.POOLS))
    policies = choice["policies"]
    orders, checks = {}, []
    for arm in ARMS:
        arrays, _ = load_arrays(out / "refit" / arm / "factors.npz")
        s = rr.Slates(arrays, full, users, ctx, seed)
        orders[f"{arm}/raw"] = s.base()
        if arm == MODEL:
            for rule in rr.RULES:                      # each rule at its own tuned policy
                orders[f"{arm}/tuned_{rule}"] = s.slate(rule, policies[rule])
                for r in ("shapley",):                 # and at Shapley's exact setting
                    if rule != r and policies[r]["lam"] > 0:
                        orders[f"{arm}/matched_{rule}"] = s.slate(rule, policies[r])
                if policies[rule]["lam"] > 0:
                    checks.append(s.credits(policies[rule]["pool"], policies[rule]["game"])[2])
        else:                                          # same reranker, same grid, own validation-tuned policy
            own = choice["rerank_policies"][arm]
            orders[f"{arm}/tuned_shapley"] = s.slate("shapley", own, ("shapley",))
            if own["lam"] > 0:
                checks.append(dict(s.credits(own["pool"], own["game"], ("shapley",))[2], arm=arm))
        s = rr.Slates(arrays, full, users, ctx, seed, bank=bank)
        orders[f"{arm}/bank"] = s.base()
        orders[f"{arm}/bank_shapley"] = s.slate("shapley", rr.V17_POLICY, ("shapley",))
        print("Ranked", arm, flush=True)
    save_arrays(out / "slates.npz", dict(orders, users=users))
    write(out / "lock.json", dict(sha256=digest(out / "slates.npz"), choice=choice))
    # Held-out labels are read only below this line.
    keep = np.isin(users, rr.eligible_users(full, test))
    sim = rr.profile_similarity(full)
    table, per_user = {}, {}
    for name, top in orders.items():
        table[name], per_user[name] = rr.metrics(top[keep], users[keep], full, test, ctx, sim)
    save_arrays(out / "per_user_ndcg.npz", dict(per_user, users=users[keep]))
    row = dict(split=seed, metrics=table, credit_checks=checks,
               fit_seconds={a: fits[a]["seconds"] for a in ARMS}, slates_sha256=digest(out / "slates.npz"))
    write(result_path, row)
    return row


def make_bank(args, full):
    from experiments.historical_fusion_ease import inverse_spd  # noqa: F401  (compiler checked early)
    return rr.RetrievalBank(full, threads=args.threads)


def screen(args):
    out = args.output
    data = load(args, SCREEN_SPLIT)
    train, val, full, test, ctx = data
    declare(args, out, "screen", SCREEN_SPLIT, data)
    choice_path = out / "choice.json"
    if not choice_path.exists():
        models, rows = {}, []
        for arm in ARMS:
            trials = [isolated_fit(args, SCREEN_SPLIT, "tune", arm, lr, args.schedule[-1],
                                   out / "tune" / f"{arm}_{k}") for k, lr in enumerate(learning_rates(arm))]
            done = [t for t in trials if t is not None]
            if not done:
                raise RuntimeError("Every learning rate diverged: " + arm)
            rows += done
            best = max(done, key=lambda t: t["best"]["ndcg"])
            k = trials.index(best)
            models[arm] = dict(learning_rate=best["learning_rate"], epoch=best["best"]["epoch"],
                               validation_ndcg=best["best"]["ndcg"], trial=k,
                               rate_at_grid_edge=k in (0, len(trials) - 1),
                               epoch_at_limit=best["best"]["epoch"] == args.schedule[-1],
                               diverged=sum(t is None for t in trials))
            print("Selected", arm, models[arm], flush=True)
        same_workload(rows)
        sim, users = rr.profile_similarity(train), rr.eligible_users(train, val)
        tuning, own = {}, {}
        for arm in ARMS:                               # every model tunes the reranker on the same grid
            arrays, _ = load_arrays(out / "tune" / f"{arm}_{models[arm]['trial']}" / "factors.npz")
            slates = rr.Slates(arrays, train, users, ctx, SCREEN_SPLIT)
            tuning[arm] = tune_rules(slates, val, train, ctx, sim, args.threads,
                                     rr.RULES if arm == MODEL else ("shapley",))
            own[arm] = tuning[arm]["chosen"]["shapley"]
            print("Tuned reranker", arm, own[arm], flush=True)
        write(out / "rule_tuning.json", tuning)
        write(choice_path, dict(models=models, policies=tuning[MODEL]["chosen"], rerank_policies=own, source=identity(args),
                                synthetic=args.synthetic))
    choice = read(choice_path)
    row = evaluate_split(args, out, SCREEN_SPLIT, choice, data, make_bank(args, full))
    m = {k: v["ndcg"] for k, v in row["metrics"].items()}
    shap = m[f"{MODEL}/tuned_shapley"]
    raw_wins = [b for b in BASELINES if m[f"{MODEL}/raw"] > m[f"{b}/raw"]]
    reranked_wins = [b for b in BASELINES if shap > m[f"{b}/tuned_shapley"]]
    rivals = control_names(row)
    lost = [c for c in rivals if shap <= m[c]]
    gain = shap - m[f"{MODEL}/raw"]
    full, raw = (row["metrics"][f"{MODEL}/{k}"] for k in ("tuned_shapley", "raw"))
    drops = {k: full[k] - raw[k] for k in QUALITY}
    checks = dict(backbone_beats_10_of_10=len(raw_wins) == len(BASELINES),
                  method_beats_10_of_10=all(shap > m[f"{b}/raw"] for b in BASELINES),
                  shapley_beats_every_control=not lost, margin=gain >= MARGIN,
                  quality_kept=all(drops[k] >= -tol for k, tol in QUALITY.items()))
    summary = dict(stage="screen", split=SCREEN_SPLIT, scope="development only; never report as confirmation",
                   choice=choice, baseline_wins=len(raw_wins), baselines_lost=sorted(set(BASELINES) - set(raw_wins)),
                   shapley_gain_over_no_credit=gain, controls_beaten=len(rivals) - len(lost), controls_total=len(rivals),
                   controls_lost=lost, checks=checks, go=all(checks.values()),
                   quality_change=drops, reranked_baseline_wins=len(reranked_wins),
                   reranked_baselines_lost=sorted(set(BASELINES) - set(reranked_wins)),
                   metrics=row["metrics"], synthetic=args.synthetic)
    write(out / "summary.json", summary)
    return summary


def control_names(row):
    """Credit controls on the DyHuCoG slate. A rule tuned to zero equals the no-credit slate."""
    return [k for k in row["metrics"] if k.startswith(MODEL + "/") and
            k.split("/")[1] not in ("raw", "bank", "bank_shapley", "tuned_shapley")]


def confirm(args):
    if args.split not in CONFIRM_SPLITS:
        raise ValueError(f"Confirmation splits are fixed: {CONFIRM_SPLITS}")
    screened = read(args.screen / "summary.json")
    if screened["choice"]["source"] != identity(args) or screened["synthetic"] != args.synthetic:
        raise ValueError("Screen was run with different code; rerun the screen")
    if not screened["go"] and not args.synthetic:
        raise SystemExit("Declared stop rule: the screen did not pass, so confirmation does not run.")
    data = load(args, args.split)
    declare(args, args.output, "confirm", args.split, data)
    row = evaluate_split(args, args.output, args.split, screened["choice"], data, make_bank(args, data[2]))
    return dict(stage="confirm", split=args.split, complete=True, slates_sha256=row["slates_sha256"])


def corrected(values):
    """Paired t over random re-splits with the Nadeau-Bengio variance correction.

    Splits reuse the same ratings, so the ordinary t interval would be too narrow.
    """
    x = np.asarray(values, float)
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1) * np.sqrt(1 / n + TEST_TRAIN_RATIO))
    if se == 0:
        return dict(mean=mean, ci95=[mean, mean], p=1. if mean == 0 else 0., positive=int((x > 0).sum()), n=n,
                    values=x.tolist())
    half = float(stats.t.ppf(.975, n - 1) * se)
    return dict(mean=mean, ci95=[mean - half, mean + half], p=float(2 * stats.t.sf(abs(mean / se), n - 1)),
                positive=int((x > 0).sum()), n=n, values=x.tolist())


def holm(rows):
    names = sorted(rows, key=lambda k: rows[k]["p"])
    running = 0.
    for i, k in enumerate(names):
        running = max(running, min(1., rows[k]["p"] * (len(names) - i)))
        rows[k]["p_holm"] = running
    return rows


def wins(rows):
    return [k for k, r in rows.items() if r["mean"] > 0 and r["positive"] == r["n"] and
            r["ci95"][0] > 0 and r["p_holm"] < .05]


def summarize(results):
    """Gates A (baselines), B (independent Shapley) and C (list quality)."""
    if sorted(r["split"] for r in results) != list(CONFIRM_SPLITS):
        raise ValueError("Every declared confirmation split is required")
    results = sorted(results, key=lambda r: r["split"])
    names = list(results[0]["metrics"])
    if any(list(r["metrics"]) != names for r in results):
        raise ValueError("Arms differ between splits")

    def delta(a, b, key="ndcg"):
        return corrected([r["metrics"][a][key] - r["metrics"][b][key] for r in results])
    full, raw = f"{MODEL}/tuned_shapley", f"{MODEL}/raw"
    backbone = holm({b: delta(raw, f"{b}/raw") for b in BASELINES})
    method = holm({b: delta(full, f"{b}/raw") for b in BASELINES})
    equal = holm({b: delta(full, f"{b}/tuned_shapley") for b in BASELINES})
    bank = holm({b: delta(f"{MODEL}/bank_shapley", f"{b}/bank_shapley") for b in BASELINES})
    controls = holm({"no_credit": delta(full, raw), **{c.split("/")[1]: delta(full, c) for c in control_names(results[0])}})
    quality = {k: delta(full, raw, k) for k in QUALITY}
    n = len(BASELINES)
    gate = dict(
        A_backbone_beats_10_of_10=len(wins(backbone)) == n,
        A_method_beats_10_of_10=len(wins(method)) == n,
        A_method_beats_10_of_10_reranked=len(wins(equal)) == n,
        B_shapley_beats_every_control=len(wins(controls)) == len(controls),
        B_margin_over_no_credit=controls["no_credit"]["mean"] >= MARGIN,
        C_quality_kept=all(quality[k]["mean"] >= -tol for k, tol in QUALITY.items()))
    return dict(stage="confirmation", splits=list(CONFIRM_SPLITS), gates=gate, all_gates=all(gate.values()),
                baseline_wins=dict(backbone=len(wins(backbone)), method=len(wins(method)),
                                   baselines_given_same_reranker=len(wins(equal)),
                                   everyone_given_bank_and_reranker=len(wins(bank)), total=n),
                controls_beaten=len(wins(controls)), controls_total=len(controls),
                backbone_vs_baselines=backbone, method_vs_baselines=method,
                method_vs_reranked_baselines=equal, bank_vs_bank=bank, shapley_vs_controls=controls,
                quality_vs_no_credit=quality,
                mean_metrics={a: {k: float(np.mean([r["metrics"][a][k] for r in results]))
                                  for k in results[0]["metrics"][a]} for a in names},
                note="Splits are fresh partitions of the same public ratings, not new data. "
                     "Intervals use the Nadeau-Bengio correction.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "confirm", "summary", "fit"))
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--screen", type=Path)
    p.add_argument("--split", type=int)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--synthetic", action="store_true", help="wiring test on planted data; never a result")
    p.add_argument("--fit-stage", choices=("tune", "refit"))
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    args.schedule = (2, 4) if args.synthetic else SCHEDULE
    args.users_per_epoch = 10_000
    if args.stage == "fit":
        # TensorFlow enters only this process.
        if not args.synthetic:
            from experiments.historical_fusion_worker import initialize
            initialize(args.threads)
        train, val, full, _, ctx = load(args, args.split)
        tune = args.fit_stage == "tune"
        fit(args.arm, args.lr, args.epochs, train if tune else full, val if tune else None, ctx, args.split,
            args.out, dict(schedule=args.schedule, users_per_epoch=args.users_per_epoch))
        return
    if args.stage == "summary":
        result = summarize([read(args.output / str(s) / "result.json") for s in CONFIRM_SPLITS])
        result["synthetic"] = args.synthetic
        write(args.output / "summary.json", result)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        result = screen(args) if args.stage == "screen" else confirm(args)
    print(json.dumps({k: v for k, v in result.items() if k in (
        "stage", "go", "gates", "all_gates", "baseline_wins", "baselines_lost", "controls_beaten", "controls_total",
        "controls_lost", "checks", "reranked_baseline_wins", "reranked_baselines_lost", "quality_change", "shapley_gain_over_no_credit", "split", "complete")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
