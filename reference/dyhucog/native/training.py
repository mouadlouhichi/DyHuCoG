"""Matched in-training edge-weight experiments on the projection encoder."""
from dataclasses import dataclass
from time import perf_counter
from . import curve as curve_schedule
from .. import epoch_checkpoint as ec

import numpy as np
from scipy.special import expit

from .params import ATTENTION_USERS, PREFERENCE_LAMBDA
from .attention import context_features, train_gate
from .catalogue import PairSampler, ProjectionEncoder, normalized_edges, shortlist
from .propagation import K, best, propagation_graph
from .shapley import PERMUTATIONS, PLAYERS, marginal_values, table_marginals, partition_players, plan


@dataclass(frozen=True)
class RefreshConfig:
    every_epochs: int = 20
    episode_users: int | None = None
    full_history: bool = True
    permutations: int = PERMUTATIONS
    ema: float = .5
    clip: float = 1.
    weight_spread: float = .4
    loss_weighting: bool = True
    diversity: float = .1
    context: float = .1
    stability_sample_users: int = 256
    credit_workers: int = 1


CONTROLS = ('shapley', 'uniform', 'degree', 'attention', 'random', 'shapley_no_aux', 'banzhaf', 'leave_one_out', 'shuffled_shapley', 'frozen_shapley')
# Controls whose credits come from the same cooperative game (leave_one_out is the first-order
# counterpart of a gradient: the top-K NDCG game is piecewise constant, so its gradient is zero).
COOPERATIVE = ('shapley', 'shapley_no_aux', 'banzhaf', 'leave_one_out', 'shuffled_shapley', 'frozen_shapley')


def row_normalize(array):
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-8)


def _normalize_target(raw, spread, max_dev=.8):
    """Map raw per-user credits to mean-1, RMS-matched weights in [1-max_dev, 1+max_dev]."""
    x = np.asarray(raw, dtype=np.float64)
    if len(x) < 2:
        return np.ones(len(x), dtype=np.float64)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x * x)))
    if rms <= 1e-12:
        return np.ones(len(x), dtype=np.float64)
    delta = (x / rms) * spread
    peak = float(np.max(np.abs(delta)))
    if peak > max_dev:
        delta = delta * (max_dev / peak)
    return 1.0 + delta


def episode_game(graph, players, held, known, item_factors, context, profile, auxiliary):
    votes = graph[players].tocoo()
    keep = ~np.isin(votes.col, known)
    ids, cols = np.unique(votes.col[keep], return_inverse=True)
    n_players = len(players)
    matrix = np.zeros((n_players, len(ids)), dtype=np.float64)
    if len(ids):
        candidate_factors = row_normalize(item_factors[ids])
        affinity = row_normalize(item_factors[players]) @ candidate_factors.T
        matrix[votes.row[keep], cols] = votes.data[keep] * (1. + affinity[votes.row[keep], cols])
    hits = np.isin(ids, held)
    discounts = 1 / np.log2(np.arange(2, K + 2))
    ideal = discounts[:min(K, len(held))].sum()
    ctx_align = context[ids] @ profile if (auxiliary and len(ids)) else None
    ctx_sim = context[ids] @ context[ids].T if (auxiliary and len(ids)) else None
    player_pref = PREFERENCE_LAMBDA * (context[players] @ profile) if auxiliary else None
    cache = {0: 0.}

    def value(mask):
        if mask not in cache:
            subset = [j for j in range(n_players) if mask & (1 << j)]
            if not subset or not len(ids):
                total = float(player_pref[subset].sum()) if (auxiliary and subset) else 0.
            else:
                scores = matrix[subset].sum(axis=0)
                live = np.flatnonzero(scores > 0)
                top = live[best(ids[live], scores[live], K)]
                total = float(discounts[:len(top)] @ hits[top] / ideal) if len(top) else 0.
                if auxiliary and len(top):
                    total += auxiliary.context * float(np.mean(ctx_align[top]))
                    if len(top) > 1:
                        pair = ctx_sim[np.ix_(top, top)]
                        total += auxiliary.diversity * (1. - float(pair.sum() - pair.trace()) / (len(top) * (len(top) - 1)))
                    total += float(player_pref[subset].sum())
            cache[mask] = total
        return cache[mask]
    return value


def _top_positions(key, limit):
    """Per row, the `limit` smallest keys ordered by (key, column), i.e. a stable argsort prefix."""
    width = key.shape[1]
    if width <= limit:
        return np.argsort(key, axis=1, kind='stable')
    part = np.sort(np.argpartition(key, limit - 1, axis=1)[:, :limit], axis=1)
    kth = np.take_along_axis(key, part, axis=1).max(axis=1)
    # Ties at the cut-off may straddle the partition; those rows take the full stable sort.
    straddle = np.isfinite(kth) & ((key <= kth[:, None]).sum(axis=1) > limit)
    picked = np.take_along_axis(part, np.argsort(np.take_along_axis(key, part, axis=1), axis=1, kind='stable'), axis=1)
    if straddle.any():
        picked[straddle] = np.argsort(key[straddle], axis=1, kind='stable')[:, :limit]
    return picked


def episode_table_reference(graph, players, held, known, item_factors, context, profile, auxiliary):
    """Values of episode_game for all mask indices; reference NumPy implementation."""
    n_players = len(players)
    size = 1 << n_players
    values = np.zeros(size, dtype=np.float64)
    votes = graph[players].tocoo()
    keep = ~np.isin(votes.col, known)
    ids, cols = np.unique(votes.col[keep], return_inverse=True)
    player_pref = PREFERENCE_LAMBDA * (context[players] @ profile) if auxiliary else np.zeros(n_players)
    pref = np.zeros(size)
    scores = np.zeros((size, len(ids)), dtype=np.float64)
    matrix = np.zeros((n_players, len(ids)), dtype=np.float64)
    if len(ids):
        candidate_factors = row_normalize(item_factors[ids])
        affinity = row_normalize(item_factors[players]) @ candidate_factors.T
        matrix[votes.row[keep], cols] = votes.data[keep] * (1. + affinity[votes.row[keep], cols])
    # Rows are added in ascending player order, matching matrix[subset].sum(axis=0).
    for bit in range(n_players):
        low = 1 << bit
        scores[low:2 * low] = scores[:low] + matrix[bit]
        pref[low:2 * low] = pref[:low] + player_pref[bit]
    if not len(ids):
        if auxiliary:
            values[1:] = pref[1:]
        return values
    hits = np.isin(ids, held)
    discounts = 1 / np.log2(np.arange(2, K + 2))
    ideal = discounts[:min(K, len(held))].sum()
    order = _top_positions(np.where(scores > 0, -scores, np.inf), K)
    live = np.take_along_axis(scores, order, axis=1) > 0
    count = live.sum(axis=1)
    values[:] = (hits[order] & live) @ discounts[:order.shape[1]] / ideal
    if auxiliary:
        ctx = context[ids]
        align = ((ctx @ profile)[order] * live).sum(axis=1) / np.maximum(count, 1)
        chosen = ctx[order] * live[..., None]
        total = chosen.sum(axis=1)
        trace = (chosen * chosen).sum(axis=(1, 2))
        pairs = np.maximum(count * (count - 1), 1)
        diversity = np.where(count > 1, 1. - ((total * total).sum(axis=1) - trace) / pairs, 0.)
        values += np.where(count > 0, auxiliary.context * align + auxiliary.diversity * diversity + pref, 0.)
    values[0] = 0.
    return values



def episode_table(graph, players, held, known, item_factors, context, profile, auxiliary, masks=None, *, normalized_factors=None, known_mask=None):
    """Exact values on requested masks; other slots are unspecified (not used by MC)."""
    n_players = len(players)
    size = 1 << n_players
    values = np.zeros(size, dtype=np.float64)
    masks = np.arange(size) if masks is None else np.unique(masks)
    if not len(masks): return values
    # Direct CSR row gathering, same order/content as graph[players].tocoo().
    starts, stops = graph.indptr[players], graph.indptr[players+1]
    lengths = stops - starts
    rows = np.repeat(np.arange(n_players), lengths)
    offsets = np.arange(len(rows)) + np.repeat(starts - np.r_[0, np.cumsum(lengths[:-1])], lengths)
    vote_cols = graph.indices[offsets]
    keep = ~np.isin(vote_cols, known) if known_mask is None else ~known_mask[vote_cols]
    ids, cols = np.unique(vote_cols[keep], return_inverse=True)
    rows = rows[keep]
    player_pref = PREFERENCE_LAMBDA * (context[players] @ profile) if auxiliary else np.zeros(n_players)
    pref = np.zeros(size)
    matrix = np.zeros((n_players, len(ids)), dtype=np.float64)
    if len(ids):
        candidate_factors = row_normalize(item_factors[ids]) if normalized_factors is None else normalized_factors[ids]
        player_factors = row_normalize(item_factors[players]) if normalized_factors is None else normalized_factors[players]
        affinity = player_factors @ candidate_factors.T
        matrix[rows, cols] = graph.data[offsets[keep]] * (1. + affinity[rows, cols])
    # Rows are added in ascending player order, matching matrix[subset].sum(axis=0).
    for bit in range(n_players):
        low = 1 << bit
        pref[low:2 * low] = pref[:low] + player_pref[bit]
    if not len(ids):
        if auxiliary:
            values[1:] = pref[1:]
        return values
    hits = np.isin(ids, held)
    discounts = 1 / np.log2(np.arange(2, K + 2))
    ideal = discounts[:min(K, len(held))].sum()
    from .credit_kernel import rank_coalitions
    pref = pref[masks]
    order, live = rank_coalitions(matrix, masks, K)
    count = live.sum(axis=1)
    values[masks] = (hits[order] & live) @ discounts[:order.shape[1]] / ideal
    if auxiliary:
        ctx = context[ids]
        align = ((ctx @ profile)[order] * live).sum(axis=1) / np.maximum(count, 1)
        chosen = ctx[order] * live[..., None]
        total = chosen.sum(axis=1)
        trace = (chosen * chosen).sum(axis=(1, 2))
        pairs = np.maximum(count * (count - 1), 1)
        diversity = np.where(count > 1, 1. - ((total * total).sum(axis=1) - trace) / pairs, 0.)
        values[masks] += np.where(count > 0, auxiliary.context * align + auxiliary.diversity * diversity + pref, 0.)
    values[0] = 0.
    return values


def banzhaf_values(table, size):
    """Exact Banzhaf index from a full coalition value table."""
    masks = np.arange(1 << size)
    member = (masks[:, None] >> np.arange(size)) & 1
    return (np.where(member, 1., -1.) * table[:, None]).sum(axis=0) / (1 << (size - 1))


def leave_one_out_values(table, size):
    full = (1 << size) - 1
    return np.array([table[full] - table[full ^ (1 << i)] for i in range(size)])


def _cooperative_raw(graph, chunks, held, known, factors, context, profile, cfg, control, seed, u, epoch, normalized_factors=None):
    config = None if control == 'shapley_no_aux' else cfg
    parts = []
    # One exclusion bitmap per user, reused by every disjoint episode.
    known_mask = np.zeros(graph.shape[1], dtype=bool)
    known_mask[known] = True
    for chunk_id, chunk in enumerate(chunks):
        orders = None
        masks = None
        if control not in ('banzhaf', 'leave_one_out'):
            crng = np.random.default_rng([seed, int(u), epoch, chunk_id])
            orders = np.asarray([crng.permutation(len(chunk)) for _ in range(cfg.permutations)])
            masks = np.unique(np.r_[0, np.bitwise_or.accumulate(1 << orders, axis=1).ravel()])
        table = episode_table(graph, chunk, held, known, factors, context, profile, config, masks=masks, normalized_factors=normalized_factors, known_mask=known_mask)
        if control == 'banzhaf':
            parts.append(banzhaf_values(table, len(chunk)))
        elif control == 'leave_one_out':
            parts.append(leave_one_out_values(table, len(chunk)))
        else:
            parts.append(table_marginals(table, orders, len(chunk)))
    return np.concatenate(parts) if parts else np.ones(0)


# Spawn instead of forking an active TensorFlow/CUDA process. Each worker owns read-only
# model/graph snapshots; independent per-user RNG seeds and ordered results preserve semantics.
_CREDIT_STATE = None
_CREDIT_LIMIT = None

def _credit_init(graph, factors, context, profiles, cfg, control, seed, epoch, library=None, preference_strength=None):
    global _CREDIT_STATE, _CREDIT_LIMIT, PREFERENCE_LAMBDA
    from threadpoolctl import threadpool_limits
    _CREDIT_LIMIT = threadpool_limits(limits=1)
    if library is not None:
        from .credit_kernel import use_parent_library
        use_parent_library(library)
    if preference_strength is not None:
        PREFERENCE_LAMBDA=preference_strength
    _CREDIT_STATE = graph, factors, context, profiles, cfg, control, seed, epoch, row_normalize(factors)

def _credit_task(job):
    u, held, known, chunks = job
    graph, factors, context, profiles, cfg, control, seed, epoch, normalized_factors = _CREDIT_STATE
    return _cooperative_raw(graph, chunks, held, known, factors, context, profiles[u], cfg, control, seed, u, epoch, normalized_factors)


class EdgeRefresher:
    def __init__(self, train, context, settings):
        self.train=train
        self.context=row_normalize(context)
        self.cfg=settings
        self.degrees=train.getnnz(axis=0)
        self.all_users=list(range(train.shape[0]))
        if settings.episode_users is not None:
            _,eligible=plan(train,self.all_users)
            self.all_users=sorted(np.random.default_rng(42).choice(list(eligible),min(settings.episode_users,len(eligible)),replace=False).tolist())
        self.phase=-1
        self._episode_cache={}
        # Only epoch-zero raw credits can be reused across independent fits.
        # This cache is scoped to the immutable train/context/phase data of
        # this refresher and never caches mapped weights or later trajectories.
        self._initial_credit_cache={}
        self._static_raw_cache={}
        self._frozen_raw_cache={}
        self._frozen_factors=None
        self.prepare(0)
        self.encoder_profiles=self.profiles.copy()
        sample_keys=sorted(self.upos)
        if len(sample_keys)>settings.stability_sample_users:
            sample_keys=sorted(np.random.default_rng(42).choice(sample_keys,settings.stability_sample_users,replace=False).tolist())
        self.stability_users=sample_keys
        self.sample_positions={u:np.arange(train.indptr[u],train.indptr[u+1]) for u in sample_keys}
        self.eligible_edges=int(np.diff(train.indptr)[self.all_users][np.diff(train.indptr)[self.all_users]>=3].sum())

    def prepare(self,phase):
        phase=phase%2
        if phase==self.phase:return
        if phase in self._episode_cache:
            self.episodes,self.graph,self.profiles,self.gate,self.upos,self.chunks,self.covered_edges=self._episode_cache[phase]
            self.phase=phase;return
        train=self.train
        reduced,self.episodes=plan(train,self.all_users,full_history=self.cfg.full_history,phase=phase)
        self.graph=propagation_graph(reduced)
        self.profiles=row_normalize(reduced @ self.context)
        self.gate=train_gate(self.graph,reduced,train,self.episodes,ATTENTION_USERS,42)
        self.upos={u:train.indptr[u]+np.searchsorted(train[u].indices,p) for u,(_,p) in self.episodes.items()}
        self.chunks={u:partition_players(p,PLAYERS) for u,(_,p) in self.episodes.items()}
        self.covered_edges=int(sum(len(idx) for idx in self.upos.values()))
        self.phase=phase
        self._episode_cache[phase]=(self.episodes,self.graph,self.profiles,self.gate,self.upos,self.chunks,self.covered_edges)

    def convergence(self, factors, seed, epoch):
        from .exact import exact

        for u in sorted(np.random.default_rng(2024).choice(list(self.episodes),min(8,len(self.episodes)),replace=False)):
            held, _ = self.episodes[u]
            players = self.chunks[u][0]
            known = np.setdiff1d(self.train[u].indices, held)
            size = len(players)
            table = episode_table(self.graph, players, held, known, factors,
                                  self.context, self.profiles[u], self.cfg)
            tick=perf_counter()
            reference = exact(table.__getitem__, size)
            exact_seconds=perf_counter()-tick
            for budget in sorted({10, 25, self.cfg.permutations, 100, 200}):
                for trial in range(8):
                    rng = np.random.default_rng([seed, int(u), epoch, trial, budget, 99])
                    start = perf_counter()
                    estimate = table_marginals(table,
                                (rng.permutation(size) for _ in range(budget)), size)
                    yield dict(epoch=epoch, user=int(u), permutations=budget, trial=trial,
                               mse=float(np.mean((estimate-reference)**2)), exact_seconds=exact_seconds, players=size, seconds=perf_counter()-start)

    def bind_frozen(self, factors):
        """One immutable epoch-zero reference per fit, including resume."""
        self._frozen_factors=np.array(factors,copy=True)
        self._frozen_factors.setflags(write=False)
        self._frozen_raw_cache={}

    def update(self, factors, weights, control, seed, epoch):
        self.prepare(epoch//self.cfg.every_epochs)
        if control=="uniform":
            self._last_raw_cache_hit=False
            weights.fill(1.)
            return weights
        from hashlib import sha256
        raw_control = "shapley" if control in ("shuffled_shapley","frozen_shapley") else control
        credit_epoch = epoch
        frozen_key = None
        if control == "frozen_shapley":
            if self._frozen_factors is None:
                raise ValueError("Frozen credit requires epoch-zero item factors")
            factors = self._frozen_factors
            # Keep both rotating player phases, but fix each phase's game
            # snapshot and permutation stream for the entire fit.
            credit_epoch = self.phase * self.cfg.every_epochs
            frozen_key = (seed,self.phase)
        self._last_raw_cache_hit=False
        cache_key=None
        if control in COOPERATIVE and epoch==0 and frozen_key is None:
            snapshot=np.ascontiguousarray(factors)
            cache_key=(seed,raw_control,self.phase,self.cfg.permutations,self.cfg.credit_workers,
                       self.cfg.context,self.cfg.diversity,PREFERENCE_LAMBDA,
                       snapshot.dtype.str,snapshot.shape,sha256(snapshot.tobytes()).digest())
        static_key=(self.phase,control) if control in ("degree","attention") else None
        raw_by_user=self._initial_credit_cache.get(cache_key) if cache_key is not None else self._static_raw_cache.get(static_key)
        if frozen_key is not None:
            raw_by_user=self._frozen_raw_cache.get(frozen_key)
        if raw_by_user is not None:
            self._last_raw_cache_hit=True
        elif control in COOPERATIVE and self.cfg.credit_workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing as mp
            from .credit_kernel import kernel_library
            library=kernel_library()
            jobs = ((u, held, np.setdiff1d(self.train.indices[self.train.indptr[u]:self.train.indptr[u+1]], held), self.chunks[u])
                    for u, (held, _) in self.episodes.items())
            with ProcessPoolExecutor(max_workers=self.cfg.credit_workers,
                    mp_context=mp.get_context("spawn"), initializer=_credit_init,
                    initargs=(self.graph, factors, self.context, self.profiles, self.cfg, raw_control, seed, credit_epoch, library, PREFERENCE_LAMBDA)) as pool:
                raw_by_user = dict(zip(self.episodes, pool.map(_credit_task, jobs, chunksize=16)))
        else:
            raw_by_user = None
        normalized_factors = row_normalize(factors) if control in COOPERATIVE and raw_by_user is None else None
        new_raw={} if (cache_key is not None or static_key is not None or frozen_key is not None) and raw_by_user is None else None
        for u, (held, players) in self.episodes.items():
            if raw_by_user is not None:
                raw = raw_by_user[u]
            elif control in COOPERATIVE:
                known = np.setdiff1d(self.train.indices[self.train.indptr[u]:self.train.indptr[u+1]], held)
                raw = _cooperative_raw(self.graph, self.chunks[u], held, known, factors,
                                       self.context, self.profiles[u], self.cfg, raw_control, seed, u, credit_epoch, normalized_factors)
            else:
                known = np.setdiff1d(self.train.indices[self.train.indptr[u]:self.train.indptr[u+1]], held)
                rng = np.random.default_rng([seed, int(u), epoch])
                if control == 'degree':
                    raw = 1 / np.sqrt(np.maximum(1, self.degrees[players]))
                elif control == 'attention':
                    mean, scale, theta, _ = self.gate
                    x = context_features(self.graph, known, players, self.degrees)
                    raw = expit(((x - mean) / scale) @ theta)
                elif control == 'random':
                    raw = rng.uniform(-self.cfg.clip, self.cfg.clip, len(players))
                else:
                    raw = np.ones(len(players))
            if new_raw is not None:new_raw[u]=raw
            target = np.ones(len(players), dtype=np.float64) if control == 'uniform' else _normalize_target(raw, self.cfg.weight_spread)
            if control == "shuffled_shapley":
                # First map to original V4 dose; then permute within user.
                # This matches target distributions on the same state, not
                # realized weights across independently trained trajectories.
                perm=np.random.default_rng([seed,int(u),epoch,17041]).permutation(len(target))
                target=target[perm]
            indices = self.upos[u]
            if epoch == 0:
                blended=target
            else:
                blended=self.cfg.ema * weights[indices] + (1 - self.cfg.ema) * target
            delta=blended-blended.mean();peak=np.max(np.abs(delta),initial=0.)
            if peak>.8:delta*=.8/peak
            weights[self.train.indptr[u]:self.train.indptr[u+1]]=1.
            weights[indices]=1.+delta
        if frozen_key is not None and not self._last_raw_cache_hit:
            self._frozen_raw_cache[frozen_key]=raw_by_user if raw_by_user is not None else new_raw
        if static_key is not None and new_raw is not None:
            self._static_raw_cache[static_key]=new_raw
        if cache_key is not None and not self._last_raw_cache_hit:
            # Two entries bound memory; a miss always computes the complete game.
            if len(self._initial_credit_cache)>=2:self._initial_credit_cache.pop(next(iter(self._initial_credit_cache)))
            self._initial_credit_cache[cache_key]=raw_by_user if raw_by_user is not None else new_raw
        return weights


@dataclass(frozen=True)
class BackboneOptimization:
    """Opt-in exploratory training changes; None preserves published objective."""
    rank: str = "hinge"
    sampled_regularization: bool = False
    contrast_weight: float = 0.
    contrast_noise: float = .1
    contrast_temperature: float = .2

    def __post_init__(self):
        if self.rank not in ("hinge","bpr") or self.contrast_weight<0 or self.contrast_noise<=0 or self.contrast_temperature<=0:
            raise ValueError("Invalid backbone optimization")

def _representation_contrast(tf, factors, ids, seed, step, stream, options):
    """Two stateless sign-aligned perturbations of final hypergraph factors."""
    unique,_=tf.unique(ids)
    z=tf.gather(factors,unique[:256])
    def view(k):
        noise=tf.random.stateless_uniform(tf.shape(z),tf.stack([tf.constant(seed,tf.int32),step*32+k]))
        return tf.math.l2_normalize(z+options.contrast_noise*tf.math.l2_normalize(noise,axis=1)*tf.sign(z),axis=1)
    a,b=view(stream),view(stream+1)
    logits=tf.matmul(a,b,transpose_b=True)/options.contrast_temperature
    labels=tf.range(tf.shape(logits)[0])
    return .5*(tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels,logits=logits))
               +tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels,logits=tf.transpose(logits))))

class TrainingProjection(ProjectionEncoder):
    def __init__(self, tf, train, config, features, profiles, auxiliary, loss_weighting=True, optimization=None):
        self.features = features
        self.profiles = profiles
        self.edge_values = tf.placeholder(tf.float32, [train.nnz], name='weighted_user_edges')
        self.reverse_values = tf.placeholder(tf.float32, [train.nnz], name='weighted_item_edges')
        self.pair_weights = tf.placeholder(tf.float32, [None], name='pair_weights')
        super().__init__(tf, train, config)
        if loss_weighting:
            users, items = self.factors
            user_batch = tf.nn.embedding_lookup(users, self.users)
            item_batch = tf.nn.embedding_lookup(items, self.items)
            pair_scores = tf.reduce_sum(user_batch * item_batch, axis=-1)
            pair_count = tf.shape(self.users)[0] // 2
            positive = tf.slice(pair_scores, [0], [pair_count])
            negative = tf.slice(pair_scores, [pair_count], [-1])
            hinge = tf.maximum(0.0, 1.0 - (positive - negative))
            penalty=tf.nn.softplus(negative-positive) if optimization is not None and optimization.rank=="bpr" else hinge
            self.ranking_loss = tf.reduce_sum(self.pair_weights * penalty) / config.batch_size
            if optimization is not None and optimization.sampled_regularization:
                # Replace only global embedding-table penalty; keep other original L2 terms.
                raw_u=next(w for w in self.regularized if w.name.split(":")[0]=="user_embedding")
                raw_i=next(w for w in self.regularized if w.name.split(":")[0]=="item_embedding")
                u=tf.gather(raw_u,self.users[:pair_count])
                p=tf.gather(raw_i,self.items[:pair_count]);q=tf.gather(raw_i,self.items[pair_count:])
                squared=(tf.reduce_sum(tf.square(u))+tf.reduce_sum(tf.square(p))+tf.reduce_sum(tf.square(q)))/config.batch_size
                squared+=sum(tf.reduce_sum(tf.square(w)) for w in self.regularized if w is not raw_u and w is not raw_i)
            else:
                squared = sum(tf.reduce_sum(tf.square(weight)) for weight in self.regularized)
            self.loss = self.ranking_loss + config.regularization * squared
        if auxiliary:
            users, items = self.factors
            user = tf.gather(users, self.users)
            item = tf.gather(items, self.items)
            size = tf.shape(self.users)[0] // 2
            score = tf.reduce_sum(user * item, axis=1)
            p = tf.sigmoid(score[:size] - score[size:])
            feat = tf.gather(features, self.items)
            dissimilarity = 1 - tf.reduce_sum(feat[:size] * feat[size:], axis=1)
            soft_diversity = tf.reduce_mean(2 * p * (1-p) * dissimilarity)
            profile = tf.gather(profiles, self.users)
            agreement = tf.reduce_sum(feat * profile, axis=1)
            soft_context = tf.reduce_mean(p * agreement[:size] + (1-p) * agreement[size:])
            self.loss = self.loss - auxiliary.diversity * soft_diversity - auxiliary.context * soft_context
        if optimization is not None and optimization.contrast_weight:
            if not loss_weighting:raise ValueError("Contrast requires weighted loss")
            users,items=self.factors
            size=tf.shape(self.users)[0]//2
            term=_representation_contrast(tf,users,self.users[:size],config.seed,self.rng_step,18,optimization)
            term+=_representation_contrast(tf,items,self.items[:size],config.seed,self.rng_step,20,optimization)
            # Pairwise objective is sum / batch size, so scale this mean auxiliary
            # loss by the same average number of sampled pairs per batch user.
            self.loss+=optimization.contrast_weight*tf.cast(size,tf.float32)/config.batch_size*term
        if loss_weighting or auxiliary:
            step = tf.train.get_or_create_global_step()
            rate = tf.train.exponential_decay(config.learning_rate, step,
                        max(1, config.users_per_epoch // config.batch_size), config.decay, staircase=True)
            self.update = tf.train.AdamOptimizer(rate, name='auxiliary_adam').minimize(self.loss, global_step=step)

    def _representations(self, user_graph, item_graph, shape):
        tf = self.tf
        base = super()._representations(
            tf.SparseTensor(user_graph.indices, self.edge_values, user_graph.dense_shape),
            tf.SparseTensor(item_graph.indices, self.reverse_values, item_graph.dense_shape), shape)
        if self.features is None:
            return base
        transform = self._weight('context_projection', (self.features.shape[1], self.config.embedding_size),
                                 regularize=True)
        return base[0] + self.profiles @ transform, base[1] + self.features @ transform


class Factors:
    def __init__(self, users, items):
        self.users, self.items = users, items

    def recommend_batch(self, users, seen):
        scores = self.users[users] @ self.items.T
        return [shortlist(row, seen[u].indices)[:K] for u, row in zip(users, scores)]


def snapshot(model, session, feed):
    return Factors(*session.run(model.factors, {**feed, model.keep: 1.}))


def delivered_graph(base, weights, route="joint"):
    if route not in ("joint","loss"):raise ValueError("Unknown weighting route")
    return base * weights if route=="joint" else base


def train_weighted(train, config, refresher, control, with_deletions=False, audit=None, resume_path=None, curve=None, curve_fn=None, *, route="joint", optimization=None):
    if route not in ("joint","loss"):raise ValueError("Unknown weighting route")
    from tensorflow import compat
    tf = compat.v1
    sampler = PairSampler(train, config.seed)
    begin=perf_counter();meta,arrays=ec.load(resume_path);prior=0. if meta is None else meta["elapsed_seconds"]
    if meta is not None and meta.get("route","joint")!=route:raise ValueError("Checkpoint route mismatch")
    edge_index, base, _ = normalized_edges(train)
    reverse = np.lexsort((edge_index[:, 0], edge_index[:, 1]))
    edge_keys = (np.repeat(np.arange(train.shape[0], dtype=np.int64), np.diff(train.indptr)) * train.shape[1]
                 + train.indices.astype(np.int64))
    weights = np.ones(train.nnz, dtype=np.float32)
    ever_changed = np.zeros(train.nnz, dtype=bool)
    ever_credited = np.zeros(train.nnz,dtype=bool)
    refresher.prepare(0)
    checkpoints, counts, convergence, weighted_counts = [], [], [], []
    with tf.Graph().as_default():
        tf.set_random_seed(config.seed)
        context = control != 'shapley_no_aux'
        features = tf.constant(refresher.context) if context else None
        profiles = tf.constant(refresher.encoder_profiles) if context else None
        model = TrainingProjection(tf, train, config, features, profiles,
                                   refresher.cfg if context else None,
                                   loss_weighting=refresher.cfg.loss_weighting,optimization=optimization)
        def feed():
            values=delivered_graph(base,weights,route)
            return {model.edge_values: values, model.reverse_values: values[reverse]}

        variables=tf.global_variables()
        placeholders=[tf.placeholder(v.dtype.base_dtype,v.shape) for v in variables]
        assigns=[tf.assign(v,p) for v,p in zip(variables,placeholders)]
        with tf.Session() as session:
            session.run(tf.global_variables_initializer())
            start_epoch=0
            if control == "frozen_shapley":
                reference=arrays["frozen_factors"] if meta else snapshot(model,session,feed()).items
                refresher.bind_frozen(reference)
            if meta:
                session.run(assigns,dict(zip(placeholders,ec.restore_values(variables,meta,arrays))))
                ec.restore_sampler(sampler,meta);start_epoch=meta["epoch"]
                if start_epoch>config.epochs:raise ValueError("Invalid resume epoch")
                weights[:]=arrays["weights"];ever_changed[:]=arrays["ever_changed"];ever_credited[:]=arrays["ever_credited"]
                checkpoints=[(e,{int(u):np.asarray(w,np.float32) for u,w in sample.items()},st) for e,sample,st in meta["refresh_history"]]
                counts=meta["counts"];weighted_counts=meta["weighted_counts"];convergence=meta["convergence"]
                if curve is not None:curve.extend(meta.get("learning_curve",[]))
                refresher.prepare(max(0,start_epoch-1)//refresher.cfg.every_epochs)
                print("Resuming",control,start_epoch,flush=True)
            for epoch in range(start_epoch,config.epochs):
                if epoch % refresher.cfg.every_epochs == 0:
                    factors = snapshot(model, session, feed()) if control in COOPERATIVE and control != "frozen_shapley" else None
                    tick = perf_counter()
                    refresher.prepare(epoch//refresher.cfg.every_epochs)
                    episode_seconds=perf_counter()-tick
                    tick=perf_counter()
                    if control == 'shapley' and (
                        epoch == 0 or epoch + refresher.cfg.every_epochs >= config.epochs
                    ):
                        convergence.extend(refresher.convergence(factors.items, config.seed, epoch))
                    convergence_seconds = perf_counter() - tick
                    previous = weights.copy()
                    tick = perf_counter()
                    refresher.update(factors.items if factors is not None else None, weights, control, config.seed, epoch)
                    credit_seconds = perf_counter() - tick
                    changed_now = np.abs(weights - 1.0) > 1e-7
                    ever_changed |= changed_now
                    users_changed=np.bincount(edge_index[changed_now,0],minlength=train.shape[0])>0
                    for idx in refresher.upos.values():ever_credited[idx]=True
                    deviation = np.abs(weights - 1.0)
                    stats = dict(active_edges=int(changed_now.sum()),
                                 distinct_active_edges=int(ever_changed.sum()),
                                 total_edges=int(train.nnz),
                                 active_users=int(users_changed.sum()),
                                 mean_abs_deviation=float(deviation.mean()),
                                 max_abs_deviation=float(deviation.max()),
                                 nonuniform_fraction=float(changed_now.mean()),
                                 weight_rms=float(np.sqrt(np.mean((weights-1)**2))),
                                 graph_weight_rms=float(np.sqrt(np.mean((weights-1)**2))) if route=="joint" else 0.,
                                 refresh_change_rms=float(np.sqrt(np.mean((weights - previous) ** 2))),
                                 credited_edges=int(ever_credited.sum()), eligible_edges=refresher.eligible_edges,
                                 episode_seconds=episode_seconds,credit_seconds=credit_seconds,
                                 raw_credit_cache_hit=bool(getattr(refresher,"_last_raw_cache_hit",False)),
                                 convergence_seconds=convergence_seconds)
                    stats.update(getattr(refresher,"delivery_stats",{}))
                    sample = {u: weights[refresher.sample_positions[u]].copy() for u in refresher.stability_users}
                    checkpoints.append((epoch, sample, stats))
                train_tick=perf_counter()
                current = feed()
                batch_losses = []
                users = sampler.epoch_users(config.users_per_epoch)
                processed = weighted = 0
                for start in range(0, len(users), config.batch_size):
                    uids, items = sampler.pairs(users[start:start+config.batch_size], config.samples_per_user)
                    if uids:
                        half = len(uids) // 2
                        pos_keys = (np.asarray(uids[:half], dtype=np.int64) * train.shape[1]
                                    + np.asarray(items[:half], dtype=np.int64))
                        pw = weights[np.searchsorted(edge_keys, pos_keys)]
                        _, value = session.run((model.update, model.loss), {**current, model.users: uids, model.items: items,
                                                   model.pair_weights: pw, model.keep: config.keep_probability,model.rng_step: epoch*10000+start//config.batch_size})
                        batch_losses.append(float(value))
                        processed += half
                        weighted += int(np.sum(np.abs(pw - 1.0) > 1e-7))
                counts.append(processed)
                weighted_counts.append(weighted)
                loss_text = f'{np.mean(batch_losses):.6f}' if batch_losses else 'n/a'
                print(f'{control} epoch {epoch+1}/{config.epochs} loss={loss_text} batches={len(batch_losses)} train_seconds={perf_counter()-train_tick:.3f}', flush=True)
                if curve_fn is not None and curve is not None and curve_schedule.due(epoch+1,(2,10,20,40,80,120)):
                    curve.append(curve_fn(epoch+1,snapshot(model,session,feed())))
                if resume_path is not None:
                    state=dict(route=route,epoch=epoch+1,elapsed_seconds=prior+perf_counter()-begin,variable_names=[v.name for v in variables],
                        counts=counts,weighted_counts=weighted_counts,convergence=convergence,
                        learning_curve=curve if curve is not None else [],refresh_history=[(e,{str(u):w.tolist() for u,w in sample.items()},st) for e,sample,st in checkpoints],**ec.sampler_metadata(sampler))
                    payload=dict(**ec.pack_variables(variables,session.run(variables)),weights=weights,ever_changed=ever_changed,ever_credited=ever_credited)
                    if control == "frozen_shapley":payload["frozen_factors"]=refresher._frozen_factors
                    ec.save(resume_path,state,payload)
            fitted = snapshot(model, session, feed())
            if not all(np.isfinite(x).all() for x in (fitted.users, fitted.items)):
                raise ValueError('Nonfinite weighted training factors')
            interventions = {}
            deletion_start=perf_counter()
            if control == 'shapley' and with_deletions:
                for label in ('highest', 'lowest', 'random'):
                    perturbed = weights.copy() if route=="joint" else np.ones_like(weights)
                    for u in refresher.all_users:
                        lo,hi=train.indptr[u:u+2];indices=np.arange(lo,hi)
                        if len(indices)<3:continue
                        # Joint graph intervention across all reweighted users.
                        count = max(1, len(indices) // 4)
                        order = np.argsort(-weights[indices], kind='stable')
                        rng = np.random.default_rng([config.seed, int(u), 17])
                        selected = order[:count] if label == 'highest' else order[-count:] if label == 'lowest' else rng.choice(len(indices), count, replace=False)
                        perturbed[indices[selected]] = 0.
                    values = base * perturbed
                    interventions[label] = snapshot(model, session, {model.edge_values: values,
                                                     model.reverse_values: values[reverse]})
            if checkpoints:checkpoints[-1][2]["deletion_seconds"]=perf_counter()-deletion_start if with_deletions else 0.
            if audit is not None:audit.extend(sampler.ledger())
            return fitted, checkpoints, counts, interventions, convergence, weighted_counts
