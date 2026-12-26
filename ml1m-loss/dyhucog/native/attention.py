"""Train a sigmoid gate from differences between positive and negative candidate features."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def context_features(graph, history, candidates, degrees):
    links = graph[history][:, candidates]
    count = links.getnnz(axis=0)
    votes = np.asarray(links.sum(axis=0)).ravel()
    size = len(history)
    share = count / max(1, size)
    return np.column_stack((np.log1p(degrees[candidates]), np.log1p(votes),
                            share, votes / np.maximum(count, 1), share*np.log1p(size)))


def train_gate(graph, reduced, train, episodes, limit, seed):
    rng = np.random.default_rng(seed)
    degrees = reduced.getnnz(axis=0)
    positive, negative = [], []
    for u in rng.permutation(list(episodes))[:limit]:
        held, _ = episodes[u]
        history = reduced[u].indices
        votes = reduced[u] @ graph
        available = np.setdiff1d(votes.indices, train[u].indices)
        if not available.size:
            continue
        negatives = rng.choice(available, len(held), replace=len(available)<len(held))
        positive.append(context_features(graph, history, held, degrees))
        negative.append(context_features(graph, history, negatives, degrees))
    if not positive:
        return np.zeros(5), np.ones(5), np.zeros(5), 0
    pos, neg = np.vstack(positive), np.vstack(negative)
    both = np.concatenate((pos, neg))
    mean, scale = both.mean(axis=0), np.maximum(both.std(axis=0), 1e-6)
    diff = (pos-neg)/scale
    def objective(w):
        margin = diff @ w
        loss = np.logaddexp(0, -margin).mean() + .01*(w @ w)
        gradient = -(diff.T @ expit(-margin))/len(diff) + .02*w
        return loss, gradient
    result = minimize(objective, np.zeros(5), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return mean, scale, result.x, len(diff)
