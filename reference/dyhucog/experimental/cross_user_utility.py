"""Fixed smooth rank approximation; independent exact catalogue scoring."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RankPanel:
    users: np.ndarray
    targets: np.ndarray
    items: np.ndarray
    masses: np.ndarray
    temperatures: np.ndarray


def beneficiaries(edge, membership, targets, count):
    ranked = sorted(targets, key=lambda u: (-float(membership[u, edge]), u))
    if len(ranked) < count:
        raise ValueError("Insufficient independent utility users")
    return {u: targets[u] for u in ranked[:count]}


def smooth_panel(factors, train, targets, seed):
    """Keep the first 128 competitors and stratify the remaining catalogue.

    Every sampled comparison estimates a sum over its stratum via |stratum|/n.
    The resulting nonlinear smooth NDCG proxy is not an unbiased NDCG estimate.
    """
    rows = []
    for u, t in sorted(targets.items()):
        scores = factors.items @ factors.users[u]
        eligible = np.ones(len(scores), dtype=bool)
        eligible[train[u].indices] = False
        ids = np.flatnonzero(eligible)
        ranked = ids[np.lexsort((ids, -scores[ids]))]
        rng = np.random.default_rng([seed, u, 819])
        bounds = (0, 128, 512, 2048, 8192, len(ids))
        chosen, weight = [], []
        for lo, hi in zip(bounds, bounds[1:]):
            part = ranked[lo:hi]
            take = min(len(part), 128 if lo == 0 else 64)
            if take:
                chosen.extend(part if take == len(part) else np.sort(rng.choice(part, take, replace=False)))
                weight.extend([len(part) / take] * take)
        if not np.isclose(sum(weight), len(ids)) or t not in train[u].indices:
            raise ValueError("Invalid training-only smooth panel")
        temp = max(1e-6, .25 * float(scores[eligible | (np.arange(len(scores)) == t)].std()))
        rows.append((u, t, chosen, weight, temp))
    width = max(len(row[2]) for row in rows)
    items = np.zeros((len(rows), width), dtype=np.int32)
    masses = np.zeros(items.shape, dtype=np.float32)
    for j, (_, _, ids, w, _) in enumerate(rows):
        items[j, :len(ids)], masses[j, :len(w)] = ids, w
    return RankPanel(np.asarray([x[0] for x in rows], np.int32),
                     np.asarray([x[1] for x in rows], np.int32),
                     items, masses, np.asarray([x[4] for x in rows], np.float32))


def exact_catalogue(factors, train, targets, k=20, batch=32):
    """Single held target per user, exact ranks with ascending item-ID ties."""
    users = list(sorted(targets))
    items = np.asarray(factors.items, dtype=np.float64)
    itemids = np.arange(len(items))
    out = []
    for start in range(0, len(users), batch):
        ids = users[start:start+batch]
        scores = np.asarray(factors.users[ids], dtype=np.float64) @ items.T
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite full-catalogue scores")
        for u, row in zip(ids, scores):
            target = targets[u]
            score = row[target]
            row[train[u].indices] = -np.inf
            row[target] = score
            rank = np.count_nonzero((row > score) | ((row == score) & (itemids < target)))
            out.append((1. / np.log2(2. + rank), 1.) if rank < k else (0., 0.))
    return np.asarray(out, dtype=np.float64)
