import numpy as np
from .propagation import K, POOL, best

DESIGN_SEED = 20261124
LIMIT = 1000
PLAYERS = 8
PERMUTATIONS = 50

def partition_players(players, max_size=PLAYERS):
    """Split a user's player items into disjoint chunks of size 2..max_size."""
    n = len(players)
    if n <= max_size:
        return [players] if n else []
    chunks = [players[i:i + max_size] for i in range(0, n, max_size)]
    if len(chunks[-1]) == 1 and len(chunks) >= 2:
        merged = np.concatenate((chunks[-2], chunks[-1]))
        split = len(merged) - 2
        chunks[-2], chunks[-1] = merged[:split], merged[split:]
    return chunks


def plan(train, users, full_history=False, phase=0):
    reduced = train.copy()
    episodes = {}
    for user in users:
        lo, hi = train.indptr[user:user + 2]
        if hi - lo < 3:
            continue
        rng = np.random.default_rng([DESIGN_SEED, int(user)])
        order = rng.permutation(np.arange(lo, hi))
        count = min(5, max(1, (hi - lo) // 5))
        order=np.roll(order,-((phase*count)%len(order)))
        held = order[:count]
        players = order[count:] if full_history else order[count:count + PLAYERS]
        reduced.data[held] = 0
        episodes[user] = (train.indices[held], train.indices[players])
    reduced.eliminate_zeros()
    return reduced, episodes

def game(graph, players, held, known):
    votes = graph[players].tocoo()
    keep = ~np.isin(votes.col, known)
    ids, cols = np.unique(votes.col[keep], return_inverse=True)
    matrix = np.zeros((len(players), len(ids)))
    matrix[votes.row[keep], cols] = votes.data[keep]
    hits = np.isin(ids, held)
    discounts = 1 / np.log2(np.arange(2, K + 2))
    ideal = discounts[:min(K, len(held))].sum()
    cache = {0: 0.}
    def utility(mask):
        if mask not in cache:
            subset = [i for i in range(len(players)) if mask & (1 << i)]
            scores = matrix[subset].sum(axis=0)
            eligible = np.flatnonzero(scores > 0)
            top = eligible[best(ids[eligible], scores[eligible], K)]
            cache[mask] = float(discounts[:len(top)] @ hits[top] / ideal)
        return cache[mask]
    return utility

def marginal_values(utility, orders, size):
    totals = np.zeros(size)
    count = 0
    for order in orders:
        mask, before = 0, utility(0)
        for index in order:
            mask |= 1 << int(index)
            after = utility(mask)
            totals[index] += after - before
            before = after
        count += 1
    return totals / count

def weights(credit):
    positive = np.exp(4 * (credit - max(credit)))
    return positive / positive.mean()

def votes_to_pool(row, seen):
    keep = ~np.isin(row.indices, seen)
    ids, values = row.indices[keep], row.data[keep]
    return ids[best(ids, values, POOL)]

def preference_credit(relevance, affinity, coefficient):
    # Eq. 2 adds a sum of fixed player affinities to the coalition value.
    # Every permutation therefore adds exactly this bonus to each marginal.
    return relevance + coefficient * affinity

def table_marginals(table,orders,size):
    """Same sampled permutations and ordered accumulation, no Python coalition loop."""
    orders=np.asarray(list(orders),dtype=np.int64)
    if not len(orders):raise ValueError("No permutations")
    masks=np.bitwise_or.accumulate(1<<orders,axis=1)
    before=np.concatenate([np.zeros((len(orders),1),np.int64),masks[:,:-1]],axis=1)
    delta=table[masks]-table[before]
    totals=np.zeros(size)
    np.add.at(totals,orders.ravel(),delta.ravel())
    return totals/len(orders)
