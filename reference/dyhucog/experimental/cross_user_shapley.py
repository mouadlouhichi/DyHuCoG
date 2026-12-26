"""Cooperative allocations and matched downstream weighting for CU games."""

import numpy as np


ARMS = ("uniform", "degree", "random", "attention", "gradient_initial",
        "gradient_pathwise", "banzhaf", "singleton", "native_v4",
        "within", "random_cross", "hyperedge", "shuffle", "exact")


def prefix_masks(orders):
    return np.bitwise_or.accumulate(1 << orders, axis=1)


def monte_carlo(table, orders):
    prefixes = prefix_masks(orders)
    values = np.asarray(table)[prefixes]
    marginal = np.diff(values, axis=1, prepend=table[0])
    if not np.isfinite(marginal).all():
        raise ValueError("Missing or nonfinite permutation-prefix utility")
    return np.bincount(orders.ravel(), weights=marginal.ravel(), minlength=orders.shape[1]) / len(orders)


def allocations(table, n):
    """Use a subset Möbius transform for exact Shapley and raw Banzhaf."""
    d = np.asarray(table, dtype=np.float64).copy()
    if len(d) != 1 << n or not np.isfinite(d).all():
        raise ValueError("Exact allocations require a complete finite table")
    masks = np.arange(len(d))
    present = (masks[:, None] & (1 << np.arange(n))) != 0
    for i in range(n):
        j = masks[present[:, i]]
        d[j] -= d[j ^ (1 << i)]
    orders = present.sum(axis=1)
    exact = (d / np.maximum(orders, 1)) @ present
    banzhaf = (d / np.exp2(np.maximum(orders - 1, 0))) @ present
    return exact, banzhaf, d


def matched_weights(priorities, episodes, pairs, seed, spread=.20):
    """Equal mass and common weight multiset; uniform has zero RMS.

    All nonuniform priorities use the same seeded tie-break (including flat
    priorities). The shuffle permutes realized CU weights *within* episodes.
    """
    rng = np.random.default_rng(seed)
    players = [tuple(x) for x in pairs[:, :2].tolist()]
    ids = {p: j for j, p in enumerate(players)}
    if len(ids) != len(players):
        raise ValueError("Repeated matched training interaction")
    weights = {"uniform": np.ones(len(players), np.float32)}
    source = np.linspace(1-spread, 1+spread, len(players), dtype=np.float32)
    ties = rng.permutation(len(players))
    for name, signals in priorities.items():
        if set(signals) != set(ids):
            raise ValueError(f"{name} priority workload differs from other arms")
        x = np.asarray([signals[p] for p in players])
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite priority for {name}")
        w = np.empty_like(source)
        w[np.lexsort((ties, x))] = source
        weights[name] = w
    w = weights["hyperedge"].copy()
    for ep in episodes:
        ix = [ids[p] for p in ep.players]
        w[ix] = w[rng.permutation(ix)]
    weights["shuffle"] = w
    if set(weights) != set(ARMS) or any(
        not np.array_equal(np.sort(w), source) for k, w in weights.items() if k != "uniform"
    ):
        raise ValueError("Unmatched weight distribution")
    return weights
