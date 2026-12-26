"""Training-only partitions and matched interaction regroupings for DyHuCoG-CU."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Fold:
    donors: dict
    native_targets: dict
    utility: dict
    outcome: dict


@dataclass(frozen=True)
class Episode:
    edge: int
    players: tuple


def partition(train, seed, panel_users=3072, donor_pool=192, utility_users=96):
    """Split disjoint user roles twice; remove all their assigned labels from core."""
    rng = np.random.default_rng(seed)
    degree = train.getnnz(axis=1)
    users = rng.permutation(np.flatnonzero((degree >= 2) & (degree < train.shape[1])))
    held_u, held_i, folds = [], [], []

    def hold(u, count):
        i = rng.choice(train[u].indices, count, replace=False).tolist()
        held_u.extend([u] * count)
        held_i.extend(i)
        return i

    for half in range(2):
        pool = users[half::2].tolist()
        donors = [u for u in pool if degree[u] >= 10][:donor_pool]
        donor_set = set(donors)
        remaining = [u for u in pool if u not in donor_set]
        if len(donors) != donor_pool or len(remaining) < utility_users + panel_users // 2:
            raise ValueError("Too few eligible training users for disjoint CU roles")
        players, native = {}, {}
        for u in donors:
            held = hold(u, 9)
            players[u], native[u] = tuple(sorted(held[:8])), held[8]
        utility = {u: hold(u, 1)[0] for u in remaining[:utility_users]}
        outcome = {u: hold(u, 1)[0] for u in remaining[utility_users:utility_users + panel_users // 2]}
        folds.append(Fold(players, native, utility, outcome))

    removed = sparse.csr_matrix((np.ones(len(held_u), dtype=train.dtype), (held_u, held_i)), shape=train.shape)
    core = (train - removed).tocsr()
    core.eliminate_zeros()
    core.sort_indices()
    if removed.multiply(core).nnz or (core + removed != train).nnz or np.any(core.data <= 0):
        raise ValueError("CU training partition does not reconstruct the original training matrix")
    return core, folds


def build_groups(donors, user_membership, item_membership, blocks, seed, top=3):
    """Use user top-k eligibility; item logits rank eligible donor blocks.

    Native user and item hyperedge projections are separate. The same index is
    a grouping hypothesis, not proof that both learned axes are aligned.
    """
    top = min(top, user_membership.shape[1])
    ids = sorted(donors)
    candidates = {}
    for u in ids:
        user = user_membership[u]
        item = item_membership[list(donors[u])].mean(axis=0)
        edges = np.argsort(-user, kind="stable")[:top]
        for h in edges.tolist():
            score = (user[h] - user.mean()) / max(user.std(), 1e-12)
            score += (item[h] - item.mean()) / max(item.std(), 1e-12)
            candidates.setdefault(h, []).append((float(score), u))
    available = set(ids)
    chosen = []
    for _ in range(blocks):
        options = []
        for h, entries in candidates.items():
            ranked = sorted(((-s, u) for s, u in entries if u in available))[:4]
            if len(ranked) == 4:
                options.append((sum(x[0] for x in ranked), h, tuple(x[1] for x in ranked)))
        if not options:
            raise ValueError("Cannot construct the declared number of distinct hyperedge blocks")
        _, h, us = min(options)
        chosen.append((h, us))
        available.difference_update(us)
        del candidates[h]
    if blocks < 2:
        raise ValueError("Random cross-user control needs at least two blocks")

    rng = np.random.default_rng(seed)
    # Keep four donors and two players per donor in both cross-user designs.
    # Exchange two randomly selected donor slots across distinct hyperedges;
    # the partial mixing also works when exactly two blocks fit the L4 budget.
    slots = [list(rng.permutation(us).tolist()) for _, us in chosen]
    offsets = {int(j): int(rng.integers(1, blocks)) for j in rng.choice(4, 2, replace=False)}
    randomized = [
        [slots[(b + offsets.get(j, 0)) % blocks][j] for j in range(4)]
        for b in range(blocks)
    ]

    def cross(h, us):
        return [Episode(h, tuple((u, i) for u in us for i in donors[u][2*j:2*j+2])) for j in range(4)]

    groups = {"hyperedge": [], "random_cross": [], "within": []}
    for b, (h, us) in enumerate(chosen):
        groups["hyperedge"].extend(cross(h, slots[b]))
        groups["random_cross"].extend(cross(h, randomized[b]))
        groups["within"].extend(Episode(h, tuple((u, i) for i in donors[u])) for u in us)
    expected = sorted((u, i) for _, us in chosen for u in us for i in donors[u])
    if any(sorted(p for e in episodes for p in e.players) != expected for episodes in groups.values()):
        raise ValueError("Regrouping changed the interaction workload")
    return groups


def triplets(players, train, seed):
    """Draw one uniform unseen item per player, fixed across grouping and arms."""
    rows = []
    for u, i in sorted(players):
        known = train[u].indices
        rng = np.random.default_rng([seed, u, i, 671])
        rank = rng.integers(train.shape[1] - len(known))
        n = rank + np.searchsorted(known - np.arange(len(known)), rank, side="right")
        rows.append((u, i, n))
    return np.asarray(rows, dtype=np.int32)
