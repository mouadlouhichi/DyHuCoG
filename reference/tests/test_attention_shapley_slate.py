from itertools import combinations
from math import factorial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from dyhucog.native import curve
from experiments import attention_shapley_slate as ex, combined_rerank as rr, slate_v17 as v17


def coverage(a, w, s):
    return float(((1 - np.prod(1 - a[list(s)], axis=0)) * w).sum()) if s else 0.


def enumerate_values(a, w, kind, k=3):
    n = len(a)
    out = np.zeros(n)
    for i in range(n):
        rest = [j for j in range(n) if j != i]
        for size in range(n):
            sets = list(combinations(rest, size))
            for s in sets:
                d = coverage(a, w, s + (i,)) - coverage(a, w, s)
                if kind == "shapley":
                    out[i] += d * factorial(size) * factorial(n - size - 1) / factorial(n)
                elif kind == "banzhaf":
                    out[i] += d / 2 ** (n - 1)
                elif kind == "fixed_size" and size == k - 1:
                    out[i] += d / len(sets)
    return out


@pytest.mark.parametrize("signed", [False, True])
def test_credits_equal_full_enumeration(signed):
    rng = np.random.default_rng(3)
    a = rng.uniform(0, .85, (2, 7, 4))
    w = rng.random((2, 4))
    if signed:
        w[:, 0] *= -1
    got, _ = v17.signed_credit(a, w, k=3)
    for u in range(2):
        for kind in ("shapley", "banzhaf", "fixed_size"):
            np.testing.assert_allclose(got[kind][u], enumerate_values(a[u], w[u], kind), atol=1e-12)
    np.testing.assert_allclose(rr.exact_shapley(a, w)[0], got["shapley"], atol=0)


@pytest.fixture(scope="module")
def world():
    x, ctx = ex.synthetic()
    train, val, test = ex.split(x, 9301)
    rng = np.random.default_rng(8)
    arrays = dict(U=rng.normal(size=(x.shape[0], 8)).astype(np.float32),
                  I=rng.normal(size=(x.shape[1], 8)).astype(np.float32))
    return x, ctx, train, val, test, arrays


def test_split_is_a_deterministic_partition(world):
    x, _, train, val, test, _ = world
    assert (train + val + test != x).nnz == 0
    assert train.multiply(val).nnz == train.multiply(test).nnz == val.multiply(test).nnz == 0
    assert (ex.split(x, 9301)[2] != test).nnz == 0
    assert (ex.split(x, 9311)[2] != test).nnz > 0
    assert ex.SCREEN_SPLIT not in ex.CONFIRM_SPLITS


def test_slates_are_valid_and_controls_share_strength(world):
    _, ctx, train, val, _, arrays = world
    users = rr.eligible_users(train, val)
    s = rr.Slates(arrays, train, users, ctx, 1)
    credit, dose, quality = s.credits(100, "complement25")
    assert quality["efficiency"] < 1e-9 and quality["match"] < 1e-10
    for c in credit.values():
        np.testing.assert_allclose(np.sqrt((c ** 2).mean(1)), dose, atol=1e-10)
    np.testing.assert_allclose(np.sort(credit["shuffle"], 1), np.sort(credit["shapley"], 1), atol=1e-10)
    sim = rr.profile_similarity(train)
    base, _ = rr.metrics(s.base(), users, train, val, ctx, sim)
    for rule in rr.RULES:
        top = s.slate(rule, dict(pool=100, game="full", lam=3.))
        m, _ = rr.metrics(top, users, train, val, ctx, sim)      # raises on seen/duplicate items
        assert m["ild"] >= base["ild"] - rr.ILD_BUDGET - 1e-9
    np.testing.assert_array_equal(s.slate("shapley", dict(pool=60, game="full", lam=0.)), s.base())
    # The Shapley-only path used for baselines equals the full path.
    p = rr.V17_POLICY
    np.testing.assert_array_equal(rr.Slates(arrays, train, users, ctx, 1).slate("shapley", p, ("shapley",)),
                                  s.slate("shapley", p))


def test_flat_control_does_not_disable_other_rules():
    rng = np.random.default_rng(2)
    shap = rng.random((3, 30))
    flat = rng.random((3, 30))
    flat[1] = .5
    both, _, q = rr.match_strength(dict(shapley=shap, loo=flat), shap)
    alone, _, _ = rr.match_strength(dict(shapley=shap), shap)
    np.testing.assert_array_equal(both["shapley"], alone["shapley"])
    assert not both["loo"][1].any() and q["flat_user_share"]["loo"] == pytest.approx(1 / 3)
    # Where nothing is flat, this is exactly V17's matching.
    old = v17.match(dict(shapley=shap, loo=rng.random((3, 30))), shap)[0]["shapley"]
    np.testing.assert_allclose(alone["shapley"], old, atol=1e-12)


def test_metrics_equal_repository_evaluator(world):
    from dyhucog.native.baselines import FrozenBaseline
    from dyhucog.native.evaluate import evaluate
    _, ctx, train, val, _, arrays = world
    old = evaluate(FrozenBaseline(arrays), train, sparse.csr_matrix(train.shape, dtype=np.float32), val, context=ctx)
    users = rr.eligible_users(train, val)
    top, _ = rr.candidates(arrays, train, users)
    new, per_user = rr.metrics(top[:, :20], users, train, val, ctx, rr.profile_similarity(train))
    for a, b in (("ndcg", "ndcg"), ("recall", "recall"), ("coverage", "coverage"), ("diversity", "history_ild")):
        assert old[a] == pytest.approx(new[b], abs=1e-6)
    np.testing.assert_allclose(per_user, [r[2] for r in old["per_user"]], atol=1e-6)


def test_metrics_reject_training_items(world):
    _, ctx, train, val, _, _ = world
    top = np.tile(np.arange(20), (1, 1))
    user = int(np.flatnonzero(np.asarray(train[:, :20].sum(1)).ravel())[0])
    with pytest.raises(ValueError, match="Training item"):
        rr.metrics(top, np.array([user]), train, val, ctx, rr.profile_similarity(train))


def test_default_schedule_is_unchanged():
    assert curve.EPOCHS is None
    assert [e for e in range(1, 130) if curve.due(e, (2, 10, 40))] == [2, 10, 40]


def fake(seed, shapley=.303, control=.300, baseline=.29):
    rows = {}
    def put(name, v):
        rows[name] = dict(ndcg=v + seed * 1e-6, recall=.2, coverage=.4, ild=.7, history_ild=.9, users=10)
    for a in ex.ARMS:
        put(a + "/raw", control if a in ex.NATIVE else baseline)
        put(a + "/tuned_shapley", shapley if a == ex.MODEL else baseline)
        put(a + "/bank", .3)
        put(a + "/bank_shapley", .31 if a == ex.MODEL else .3)
    for r in rr.CONTROLS:
        put(f"{ex.MODEL}/tuned_{r}", control)
    return dict(split=seed, metrics=rows)


def test_gates_pass_only_on_a_real_win():
    good = ex.summarize([fake(s) for s in ex.CONFIRM_SPLITS])
    assert good["all_gates"] and good["baseline_wins"]["method"] == 10
    tie = ex.summarize([fake(s, shapley=.300) for s in ex.CONFIRM_SPLITS])
    assert not tie["gates"]["B_shapley_beats_every_control"] and not tie["all_gates"]
    reranked = [fake(s) for s in ex.CONFIRM_SPLITS]
    for r in reranked:
        r["metrics"]["sgl/tuned_shapley"]["ndcg"] = .33
    out = ex.summarize(reranked)["gates"]
    assert out["A_method_beats_10_of_10"] and not out["A_method_beats_10_of_10_reranked"]
    narrow = [fake(s) for s in ex.CONFIRM_SPLITS]
    for r in narrow:
        r["metrics"][ex.MODEL + "/tuned_shapley"]["history_ild"] = .89
    assert not ex.summarize(narrow)["gates"]["C_quality_kept"]
    small = ex.summarize([fake(s, shapley=.3015) for s in ex.CONFIRM_SPLITS])
    assert not small["gates"]["B_margin_over_no_credit"]
    mixed = [fake(s) for s in ex.CONFIRM_SPLITS]
    mixed[2]["metrics"]["sgl/raw"]["ndcg"] = .4
    assert not ex.summarize(mixed)["gates"]["A_method_beats_10_of_10"]
    with pytest.raises(ValueError, match="Every declared"):
        ex.summarize(mixed[:4])


def test_failed_screen_blocks_confirmation(tmp_path):
    ex.write(tmp_path / "summary.json", dict(go=False, synthetic=False, choice=dict(source=ex.identity(None))))
    args = SimpleNamespace(split=9311, screen=tmp_path, synthetic=False)
    with pytest.raises(SystemExit, match="stop rule"):
        ex.confirm(args)
    args.split = 1
    with pytest.raises(ValueError, match="fixed"):
        ex.confirm(args)
