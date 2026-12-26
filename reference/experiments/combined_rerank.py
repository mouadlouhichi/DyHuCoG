"""Slate-Shapley reranking on top of any fitted factor model (NumPy, CPU only).

The credit functions come unchanged from experiments.slate_v17. This module
adds candidate generation, the matched controls, and full-catalogue metrics.
No function here receives test interactions except `metrics`.
"""
import numpy as np
from scipy import sparse

from experiments import slate_v17 as v17

K = 20
STATIC = ("shapley", "banzhaf", "fixed_size", "singleton", "loo", "order2",
          "beta_small", "beta_large", "random", "shuffle")
DYNAMIC = ("greedy", "mmr")
RULES = STATIC + DYNAMIC
CONTROLS = RULES[1:]
POOLS = (60, 100, 150)
GAMES = ("full", "complement25")
STRENGTHS = (1., 1.5, 2., 3.)
CLUSTERS = 8
ILD_BUDGET = .004
CREDIT_BATCH = 96
# V17/R80 retrieval weights and policies, used only for the secondary "bank" arm.
BANK_WEIGHTS = dict(ease=.35, tail=.15, rp6=.15)
V17_POLICY = dict(pool=150, game="full", lam=3.)


def score_factors(arrays, users):
    """Exact scoring of a frozen factor model, including the NCF head."""
    u, i = arrays["U"][users], arrays["I"]
    raw = u @ i.T
    if "w1" in arrays:
        d = u.shape[1]
        ip = i @ arrays["w1"][d:] + arrays["b1"]
        for j, vec in enumerate(u):
            raw[j] += (np.maximum(0., ip + vec @ arrays["w1"][:d]) @ arrays["w2"] + arrays["b2"]).ravel()
    return raw


def match_strength(raw, anchor):
    """Centre each credit per user and scale it to the RMS of full-game Shapley.

    Each rule is scaled on its own. (v17.match switches a user off for every rule
    when any one rule is flat, so a rule's effect would depend on which other rules
    were computed.) A flat rule keeps zero credit and its share of users is reported.
    """
    dose = np.sqrt((v17.centered(anchor) ** 2).mean(1))
    dose = np.where(dose > 1e-12, dose, 0.)
    out, flat, gap = {}, {}, 0.
    for rule, credit in raw.items():
        c = v17.centered(credit)
        rms = np.sqrt((c ** 2).mean(1))
        on = (rms > 1e-12) & (dose > 0)
        out[rule] = c * np.where(on, dose / np.maximum(rms, 1e-12), 0.)[:, None]
        flat[rule] = float(1 - on.mean())
        gap = max(gap, float(np.abs(np.sqrt((out[rule] ** 2).mean(1)) - dose * on).max(initial=0)))
    if gap > 1e-10:
        raise ArithmeticError("Unmatched credit strength")
    return out, dose, dict(match=gap, flat_user_share=flat)


def unseen(train, users):
    mask = np.ones((len(users), train.shape[1]), bool)
    r, c = train[users].nonzero()
    mask[r, c] = False
    return mask


def standardize(x, mask):
    x = np.asarray(x, np.float64)
    n = mask.sum(1, keepdims=True)
    mean = np.where(mask, x, 0.).sum(1, keepdims=True) / n
    sd = np.sqrt(np.where(mask, (x - mean) ** 2, 0.).sum(1, keepdims=True) / n)
    return (x - mean) / np.maximum(sd, 1e-6)


class RetrievalBank:
    """EASE + long-tail + RP3beta scores from training interactions only.

    It is a separate recommender. It is given to every model equally and its
    gain is never attributed to Shapley.
    """
    def __init__(self, train, threads=4):
        from experiments.historical_fusion_ease import inverse_spd
        self.train = train.astype(np.float32)
        n = train.shape[1]
        gram = (train.T @ train).toarray().astype(np.float64)
        gram.flat[::n + 1] += 300.
        inv, self.residual = inverse_spd(gram, threads=threads)
        self.ease = (-inv / np.diag(inv)[None, :]).astype(np.float32)
        np.fill_diagonal(self.ease, 0.)
        u = np.asarray(train.sum(1)).ravel().astype(float)
        i = np.asarray(train.sum(0)).ravel().astype(float)
        self.pop = np.log1p(i)
        walk = (sparse.diags(1 / np.maximum(i, 1)) @ train.T @ sparse.diags(1 / np.maximum(u, 1)) @ train).tocsr()
        walk.setdiag(0)
        walk.eliminate_zeros()
        penalty = np.maximum(i, 1) ** -.6
        rr, cc, vv = [], [], []
        for j in range(n):
            lo, hi = walk.indptr[j:j + 2]
            idx = walk.indices[lo:hi]
            v = walk.data[lo:hi] * penalty[idx]
            order = np.lexsort((idx, -v))[:100]
            rr.extend([j] * len(order))
            cc.extend(idx[order])
            vv.extend(v[order])
        self.rp6 = sparse.csr_matrix((np.asarray(vv, np.float32), (rr, cc)), shape=(n, n))

    def fuse(self, raw, users, mask):
        x = self.train[users]
        parts = dict(ease=x @ self.ease, tail=np.broadcast_to(-self.pop, mask.shape), rp6=(x @ self.rp6).toarray())
        out = standardize(raw, mask)
        for name, w in BANK_WEIGHTS.items():
            out = out + w * standardize(parts[name], mask)
        return out


def candidates(arrays, train, users, width=max(POOLS), bank=None, chunk=256):
    """Top `width` training-unseen items per user, highest score first, ties by item id."""
    ids, scores = [], []
    for start in range(0, len(users), chunk):
        batch = users[start:start + chunk]
        mask = unseen(train, batch)
        if mask.sum(1).min() < width:
            raise ValueError("Candidate pool exceeds the unseen catalogue")
        raw = np.asarray(score_factors(arrays, batch), np.float64)
        if bank is not None:
            raw = bank.fuse(raw, batch, mask)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite scores")
        raw = np.where(mask, raw, -np.inf)
        order = np.argsort(-raw, axis=1, kind="stable")[:, :width]
        ids.append(order)
        scores.append(np.take_along_axis(raw, order, 1))
    return np.concatenate(ids), np.concatenate(scores)


class Slates:
    """All rerankings of one fitted model for a fixed user list."""
    def __init__(self, arrays, train, users, meta, seed, bank=None):
        self.users = np.asarray(users)
        self.meta = sparse.csr_matrix(meta)
        self.seed = seed
        self.ids, self.scores = candidates(arrays, train, self.users, bank=bank)
        self.facets, pref, self.items = v17.make_facets(arrays["I"], self.meta, train, seed + 1001, CLUSTERS)
        self.pref = pref[self.users]
        self.pairs = v17.pair_preferences(self.facets, self.pref, self.meta.shape[1])
        self._views = {}
        self._credits = {}

    def view(self, pool):
        if pool not in self._views:
            ids = self.ids[:, :pool]
            rel = v17.relevance(self.scores[:, :pool])
            base = np.argsort(-rel, 1, kind="stable")[:, :K]
            self._views[pool] = dict(ids=ids, rel=rel, base=base,
                                     ild=v17.slate_ild(v17.take(ids, base), self.meta))
        return self._views[pool]

    def base(self):
        return self.ids[:, :K].copy()

    def _raw(self, pool, game, rules):
        q = self.view(pool)
        n, m = q["ids"].shape
        rng = np.random.default_rng([self.seed, 41, pool])
        perm = np.argsort(rng.random((n, m)), 1)       # one fixed within-user permutation
        noise = rng.normal(size=(n, m))
        out = {r: [] for r in rules}
        worst = 0.
        for lo in range(0, n, CREDIT_BATCH):
            sl = slice(lo, lo + CREDIT_BATCH)
            a, w = v17.terms(q["ids"][sl], q["rel"][sl], self.facets, self.pref[sl],
                             tuple(p[sl] for p in self.pairs), game)
            if set(rules) == {"shapley"}:
                c, err = exact_shapley(a, w)
                c = dict(shapley=c)
            else:
                c, err = v17.signed_credit(a, w, K)
                c["beta_small"] = v17.product_beta(a, w, 1, 4)
                c["beta_large"] = v17.product_beta(a, w, 4, 1)
                s = c["shapley"]
                c["random"] = noise[sl] * s.std(1, keepdims=True) / np.maximum(noise[sl].std(1, keepdims=True), 1e-12)
                c["shuffle"] = np.take_along_axis(s, perm[sl], 1)
            worst = max(worst, float(err.max(initial=0)))
            for r in rules:
                out[r].append(c[r])
        return {r: np.concatenate(v) for r, v in out.items()}, worst

    def credits(self, pool, game, rules=STATIC):
        """Credits centred per user and rescaled to the RMS of full-game Shapley."""
        key = (pool, game, tuple(rules))
        if key not in self._credits:
            raw, err = self._raw(pool, game, rules)
            anchor = raw["shapley"] if game == "full" else self._raw(pool, "full", ("shapley",))[0]["shapley"]
            matched, dose, quality = match_strength(raw, anchor)
            self._credits[key] = (matched, dose, dict(quality, efficiency=err))
        return self._credits[key]

    def clear(self):
        self._credits.clear()

    def slate(self, rule, policy, rules=STATIC):
        q = self.view(policy["pool"])
        if policy["lam"] == 0:
            return v17.take(q["ids"], q["base"])
        credit, dose, _ = self.credits(policy["pool"], policy["game"], rules)
        if rule in STATIC:
            ix = np.argsort(-(q["rel"] + K * policy["lam"] * credit[rule]), 1, kind="stable")[:, :K]
        else:
            ix = v17.dynamic(q["ids"], q["rel"], self.facets, self.pref, self.items, self.pairs,
                             dose, policy["lam"], K, rule, policy["game"], matched=True)
        ix, _ = v17.repair(q["ids"], ix, q["base"], q["ild"], self.meta, q["rel"], ILD_BUDGET)
        return v17.take(q["ids"], ix)


def exact_shapley(a, w):
    """Shapley part of v17.signed_credit, for arms that need no other rule."""
    p = np.zeros(a.shape[:2])
    for t, q in zip(*v17.nodes(a.shape[1])):
        z = 1 - t * a
        p += q * np.einsum("bnf,bf->bn", a / z, np.prod(z, 1) * w)
    full = np.einsum("bf,bf->b", 1 - np.prod(1 - a, 1), w)
    err = np.abs(p.sum(1) - full)
    if err.max(initial=0) > 1e-9:
        raise ArithmeticError("Shapley efficiency")
    return p, err


def eligible_users(train, held):
    return np.flatnonzero((held.getnnz(1) > 0) & (train.shape[1] - train.getnnz(1) >= max(POOLS)))


def profile_similarity(train):
    x = train.T.tocsr().astype(np.float64)
    x = sparse.diags(1 / np.sqrt(np.maximum(x.getnnz(1), 1))) @ x
    return (x @ x.T).toarray()


def metrics(top, users, train, held, meta, sim):
    """Full-catalogue NDCG@20 and Recall@20 against held-out items."""
    n = len(users)
    if top.shape != (n, K) or np.any(np.diff(np.sort(top, 1), axis=1) == 0):
        raise ValueError("Invalid slate")
    if np.asarray(train[np.repeat(users, K), top.ravel()]).any():
        raise ValueError("Training item recommended")
    hits = np.asarray(held[np.repeat(users, K), top.ravel()]).reshape(n, K) > 0
    disc = 1 / np.log2(np.arange(2, K + 2))
    count = held.getnnz(1)[users]
    ndcg = hits @ disc / np.cumsum(disc)[np.minimum(count, K) - 1]
    recall = hits.sum(1) / count
    pair = np.concatenate([1 - (s.sum((1, 2)) - np.trace(s, axis1=1, axis2=2)) / (K * (K - 1))
                           for s in (sim[t[:, :, None], t[:, None, :]]
                                     for t in np.array_split(top, max(1, n // 512)))])
    row = dict(ndcg=float(ndcg.mean()), recall=float(recall.mean()),
               coverage=float(len(np.unique(top)) / train.shape[1]),
               ild=float(v17.slate_ild(top, sparse.csr_matrix(meta)).mean()),
               history_ild=float(pair.mean()), users=int(n))
    return row, ndcg


def tune_cell(slates, held, train, meta, sim, pool, game, rules=RULES):
    """Every rule at every strength for one (pool, game) cell; validation labels only."""
    rows = []
    static = STATIC if tuple(rules) != ("shapley",) else ("shapley",)
    for rule in rules:
        for lam in STRENGTHS:
            policy = dict(pool=pool, game=game, lam=lam)
            m, _ = metrics(slates.slate(rule, policy, static), slates.users, train, held, meta, sim)
            rows.append(dict(rule=rule, **policy, metrics=m))
    quality = slates.credits(pool, game, static)[2]
    slates.clear()
    return rows, quality


def feasible(m, base):
    """V17 tolerances, plus the repository's interaction-history diversity."""
    return v17.feasible(m, base) and m["history_ild"] >= base["history_ild"] - .005


def select(rows, base, rules=RULES):
    """Same selection rule and same grid for Shapley and every control."""
    ident = dict(pool=POOLS[0], game="full", lam=0., metrics=base)
    chosen = {}
    for rule in rules:
        pool = [ident] + [r for r in rows if r["rule"] == rule and feasible(r["metrics"], base)]
        best = max(pool, key=lambda r: (v17.objective(r["metrics"]), -r["lam"], -r["pool"]))
        chosen[rule] = {k: best[k] for k in ("pool", "game", "lam")}
    return chosen
