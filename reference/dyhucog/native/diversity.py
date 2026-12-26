"""Preference-aware greedy top-20 selection and validation calibration."""
from dataclasses import dataclass

import numpy as np

from .metrics import ranking_totals
from .propagation import K


@dataclass(frozen=True)
class RankingPolicy:
    protected: int
    diversity: float
    novelty: float
    swaps: int = 0
    start_diversified: bool = False


ORIGINAL = RankingPolicy(K, 0., 0.)
DEFAULT_POLICY = RankingPolicy(16, .80, .40)
POLICIES = (
    ORIGINAL,
    RankingPolicy(12, .30, .15),
    RankingPolicy(12, .80, .40),
    DEFAULT_POLICY,
    RankingPolicy(16, .80, .80),
    RankingPolicy(16, 1.60, .80),
    RankingPolicy(18, 1.60, .80),
)
MIN_ACCURACY_RETENTION = .95
INCUMBENT_ACCURACY_RETENTION = .98
CANDIDATE_LIMIT = 48


def item_profiles(train):
    """Unit-normalized item histories in the training-user feature space."""
    profiles = train.T.tocsr()
    degree = profiles.getnnz(axis=1)
    return profiles.multiply(1 / np.sqrt(np.maximum(1, degree))[:, None]).tocsr()


def item_novelty(degree):
    return 1 - np.log1p(degree) / np.log1p(max(1, int(degree.max(initial=0))))


def intra_list_diversity(similarity):
    return float(1 - (similarity.sum() - similarity.diagonal().sum()) / (K * (K - 1)))


# Swap policies keep a short prefix and a bounded number of replacements.
# They start from the original top 20 or the default diversified list.
SWAP_POLICIES = tuple(RankingPolicy(6, weight, .4, budget, diversified)
                      for diversified in (False, True) for weight in (1.6, 3.2)
                      for budget in (2, 4, 6)) + tuple(
    RankingPolicy(prefix, weight, .4, 1, True)
    for prefix in (14, 16) for weight in (1.6, 3.2)
)


def exchange_slate(relevance, similarity, novelty, policy):
    initial = DEFAULT_POLICY if policy.start_diversified else ORIGINAL
    selected = choose_slate(relevance, similarity, novelty, initial)
    outsiders = np.setdiff1d(np.arange(len(relevance)), selected)
    utility = relevance + policy.novelty * novelty
    for _ in range(min(policy.swaps, len(outsiders))):
        removable = selected[policy.protected:]
        # Compare old and new pairwise similarity against the same K-1 survivors.
        existing = similarity[np.ix_(removable, selected)].sum(axis=1) - similarity[removable, removable]
        incoming = similarity[np.ix_(outsiders, selected)].sum(axis=1)
        reduction = existing[None, :] - incoming[:, None] + similarity[np.ix_(outsiders, removable)]
        gain = utility[outsiders, None] - utility[removable] + policy.diversity * reduction / (K - 1)
        gain[reduction <= 0] = -np.inf
        add, drop = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[add, drop] <= 0:
            break
        # Preserve the ordering of survivors. New items enter at the tail.
        selected = np.append(np.delete(selected, policy.protected + drop), outsiders[add])
        outsiders = np.delete(outsiders, add)
    return selected


def choose_slate(relevance, similarity, novelty, policy):
    """Add the candidate with the highest marginal slate utility at each rank."""
    if policy.swaps:
        return exchange_slate(relevance, similarity, novelty, policy)
    # Keep the original policies reproducible when sharing a larger candidate pool.
    relevance = relevance[:CANDIDATE_LIMIT]
    similarity = similarity[:CANDIDATE_LIMIT, :CANDIDATE_LIMIT]
    novelty = novelty[:CANDIDATE_LIMIT]
    prefix = policy.protected
    if prefix == K:
        return np.arange(K)
    cost = policy.diversity / (K - 1)
    scores = relevance + policy.novelty * novelty - cost * similarity[:, :prefix].sum(axis=1)
    selected = list(range(prefix))
    scores[:prefix] = -np.inf
    while len(selected) < K:
        index = int(np.argmax(scores))  # ties follow candidate order
        selected.append(index)
        scores -= cost * similarity[:, index]
        scores[index] = -np.inf
    return np.asarray(selected)


def calibration_results(model, validation):
    """Select on validation only, using the original DyHuCoG ranking as the reference."""
    users = np.flatnonzero((validation.getnnz(axis=1) > 0) &
                           (model.train.shape[1] - model.train.getnnz(axis=1) >= K))
    if not len(users):
        raise ValueError("No eligible validation users")
    policies = POLICIES + SWAP_POLICIES
    totals = np.zeros((len(policies), 3))
    exposure = np.zeros((len(policies), model.train.shape[1]), dtype=bool)
    for start in range(0, len(users), 128):
        if start % 1024 == 0:
            print(f"Calibrating top-20 policies: {start}/{len(users)} users", flush=True)
        batch = users[start:start + 128]
        scores = model.user_factors[batch] @ model.item_factors.T
        for user, row in zip(batch, scores):
            history = model.train[user]
            ranked, catalogue = model._rank_candidates(user, history, history.indices, row)
            ids, relevance, similarity = model._slate_inputs(history, ranked, catalogue)
            novelty = model.novelty[ids]
            targets = {user: validation[user].indices}
            for index, policy in enumerate(policies):
                positions = choose_slate(relevance, similarity, novelty, policy)
                items = ids[positions]
                recall, ndcg = ranking_totals(items[None, :], [user], targets)
                ild = intra_list_diversity(similarity[np.ix_(positions, positions)])
                totals[index] += (recall, ndcg, ild)
                exposure[index, items] = True
    scores = np.column_stack((totals / len(users), exposure.mean(axis=1)))
    legacy, selected = select_policies(scores)
    return legacy, selected, scores


def select_policies(scores):
    policies = POLICIES + SWAP_POLICIES
    original = scores[0]
    qualified = []
    for index, score in enumerate(scores[1:len(POLICIES)], start=1):
        if np.all(score[:2] >= MIN_ACCURACY_RETENTION * original[:2]) and np.all(score[2:] > original[2:]):
            gains = (score[2:] - original[2:]) / np.maximum(original[2:], 1e-12)
            qualified.append((gains.min(), gains.sum(), score[1], -index))
    incumbent = -max(qualified)[3] if qualified else 0
    accuracy_floor = np.maximum(original[:2] * MIN_ACCURACY_RETENTION,
                                scores[incumbent, :2] * INCUMBENT_ACCURACY_RETENTION)
    best = incumbent
    for i in range(len(POLICIES), len(policies)):
        if (np.all(scores[i, :2] >= accuracy_floor)
                and scores[i, 3] >= scores[incumbent, 3]
                and scores[i, 2] > scores[best, 2]):
            best = i
    return policies[incumbent], policies[best]


def calibrate(model, validation):
    if not np.any((validation.getnnz(axis=1) > 0) &
                  (model.train.shape[1] - model.train.getnnz(axis=1) >= K)):
        return ORIGINAL
    incumbent, selected, measurements = calibration_results(model, validation)
    model.validation_policies = [
        dict(**{f"policy_{key}": value for key, value in vars(policy).items()},
             recall=float(row[0]), ndcg=float(row[1]),
             diversity=float(row[2]), coverage=float(row[3]),
             incumbent=policy == incumbent, selected=policy == selected)
        for policy, row in zip(POLICIES + SWAP_POLICIES, measurements)
    ]
    return selected
