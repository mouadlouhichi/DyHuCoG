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
    return mean, scale, solve_gate(diff), len(diff)


def _objective(diff, w):
    margin = diff @ w
    loss = np.logaddexp(0, -margin).mean() + .01*(w @ w)
    gradient = -(diff.T @ expit(-margin))/len(diff) + .02*w
    return loss, gradient


def _solve_gate(diff):
    result = minimize(lambda w: _objective(diff, w), np.zeros(5),
                      jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def solve_gate(diff):
    """Keep the objective, initialization and L-BFGS-B settings identical."""
    import os
    backend = os.environ.get("DYHUCOG_GATE_SOLVER", "inprocess_lbfgsb")
    if backend == "inprocess_lbfgsb":
        return _solve_gate(diff)
    if backend != "isolated_lbfgsb":
        raise ValueError("Unknown gate solver: " + backend)
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix="dyhucog-gate-") as tmp:
        inp, out = Path(tmp)/"diff.npy", Path(tmp)/"weights.npy"
        np.save(inp, diff, allow_pickle=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONFAULTHANDLER="1")
        p = subprocess.run([sys.executable, "-m", "dyhucog.native.attention", str(inp), str(out)],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=600)
        if p.returncode:
            raise RuntimeError(f"Isolated L-BFGS-B failed ({p.returncode}):\n{p.stdout}")
        w = np.load(out, allow_pickle=False)
    if w.shape != (5,) or not np.isfinite(w).all():
        raise ValueError("Invalid isolated gate coefficients")
    loss, grad = _objective(diff, w)
    if not np.isfinite(loss) or not np.isfinite(grad).all() or loss > np.log(2)+1e-10:
        raise ValueError("Invalid isolated gate objective")
    print(f"Gate isolated L-BFGS-B: rows={len(diff)} loss={loss:.12g} gradient_inf={np.max(np.abs(grad)):.3g}", flush=True)
    return w


if __name__ == "__main__":
    import sys
    diff = np.load(sys.argv[1], allow_pickle=False)
    np.save(sys.argv[2], _solve_gate(diff), allow_pickle=False)
