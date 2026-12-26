"""Learn catalogue retrieval factors directly from the training interactions."""
from dataclasses import dataclass

import numpy as np
import hashlib
from time import perf_counter
from .. import epoch_checkpoint as ec

from .propagation import K, POOL, best
from . import curve as curve_schedule


@dataclass(frozen=True)
class EncoderConfig:
    seed: int = 45
    epochs: int = 120
    batch_size: int = 256
    users_per_epoch: int = 10_000
    samples_per_user: int = 40
    embedding_size: int = 32
    hyperedges: int = 128
    propagation_layers: int = 2
    hypergraph_steps: int = 3
    learning_rate: float = .001
    decay: float = .96
    regularization: float = .001
    keep_probability: float = 1.
    leaky_slope: float = .5


def normalized_edges(matrix):
    """Return COO indices and weights for symmetric degree normalization."""
    coo = matrix.tocoo()
    row_degree = np.asarray(matrix.sum(axis=1)).ravel()
    col_degree = np.asarray(matrix.sum(axis=0)).ravel()
    row_scale = 1 / (np.sqrt(row_degree + 1e-8) + 1e-8)
    col_scale = 1 / (np.sqrt(col_degree + 1e-8) + 1e-8)
    indices = np.column_stack((coo.row, coo.col)).astype(np.int64, copy=False)
    weights = coo.data * row_scale[coo.row] * col_scale[coo.col]
    return indices, weights, matrix.shape


class PairSampler:
    """Sample the released hinge-loss training pairs using one seeded RNG."""

    def __init__(self, train, seed):
        self.train = train
        self.rng = np.random.RandomState(seed)
        self._audit=[];self._hash=None;self._pairs=0;self._updates=0

    def epoch_users(self, limit):
        if self._hash is not None:self._audit.append(self._record())
        self._hash=hashlib.sha256();self._pairs=0;self._updates=0
        return self.rng.permutation(self.train.shape[0])[:limit]

    def pairs(self, batch, limit):
        users, positives, negatives = [], [], []
        n_items = self.train.shape[1]
        for user in batch:
            start, end = self.train.indptr[user:user + 2]
            seen = self.train.indices[start:end]
            count = min(limit, len(seen))
            if not count:
                # The reference consumes one draw even when this user contributes no pairs.
                self.rng.choice(n_items)
                continue
            if len(seen) == n_items:
                continue
            positive = self.rng.choice(seen, count, replace=True)
            excluded = set(seen)
            negative = []
            # RandomState.choice(integer, size=m) consumes exactly the same
            # bounded integer draws as m scalar calls. Draw at most the number
            # still needed: the rejection loop never overshoots the reference
            # RNG stream, including for dense histories and small catalogues.
            while len(negative) < count:
                candidates = self.rng.choice(n_items, count - len(negative))
                negative.extend(candidate for candidate in candidates if candidate not in excluded)
            users.extend([user] * count)
            positives.extend(positive)
            negatives.extend(negative)
        if self._hash is not None and users:
            self._hash.update(np.asarray([users,positives,negatives],dtype="<i8").tobytes())
            self._updates+=1;self._pairs+=len(users)
        return users + users, positives + negatives

    def _record(self):
        return dict(pairs=self._pairs,updates=self._updates,sha256=self._hash.hexdigest())

    def ledger(self):
        return self._audit+([self._record()] if self._hash is not None else [])


class ProjectionEncoder:
    def __init__(self, tf, train, config):
        self.tf = tf
        self.config = config
        self.regularized = []
        self.keep = tf.placeholder(tf.float32, shape=(), name='keep_probability')
        self.rng_step=tf.placeholder_with_default(tf.constant(-1,tf.int32),shape=(),name='rng_step')
        self._dropout_stream=0
        user_graph = tf.SparseTensor(*normalized_edges(train))
        item_graph = tf.SparseTensor(*normalized_edges(train.T.tocsr()))
        self.users = tf.placeholder(tf.int32, shape=[None], name='user_ids')
        self.items = tf.placeholder(tf.int32, shape=[None], name='item_ids')
        user_factors, item_factors = self._representations(user_graph, item_graph, train.shape)

        self.factors = (user_factors, item_factors)
        user_batch = tf.nn.embedding_lookup(user_factors, self.users)
        item_batch = tf.nn.embedding_lookup(item_factors, self.items)
        pair_scores = tf.reduce_sum(user_batch * item_batch, axis=-1)
        pair_count = tf.shape(self.users)[0] // 2
        positive = tf.slice(pair_scores, [0], [pair_count])
        negative = tf.slice(pair_scores, [pair_count], [-1])
        hinge = tf.maximum(0.0, 1.0 - (positive - negative))
        self.ranking_loss = tf.reduce_sum(hinge) / config.batch_size
        squared = sum(tf.reduce_sum(tf.square(weight)) for weight in self.regularized)
        self.loss = self.ranking_loss + config.regularization * squared
        step = tf.Variable(0, trainable=False, name='optimizer_step')
        rate = tf.train.exponential_decay(config.learning_rate, step, config.users_per_epoch // config.batch_size,
                                          config.decay, staircase=True)
        self.update = tf.train.AdamOptimizer(rate).minimize(self.loss, global_step=step)

    def _weight(self, name, shape, *, regularize=False):
        tf = self.tf
        weight = tf.get_variable(name, shape=shape, dtype=tf.float32, initializer=tf.glorot_uniform_initializer())
        if regularize:
            self.regularized.append(weight)
        return weight

    def _leaky(self, value):
        return self.tf.maximum(self.config.leaky_slope * value, value)

    def _dropout(self,x):
        tf=self.tf;stream=self._dropout_stream;self._dropout_stream+=1
        seed=tf.stack([tf.constant(self.config.seed,tf.int32),self.rng_step*32+stream])
        return tf.cond(self.keep>=1.,lambda:x,lambda:tf.where(tf.random.stateless_uniform(tf.shape(x),seed)<self.keep,x/self.keep,tf.zeros_like(x)))

    def _local(self, opposite, graph):
        tf = self.tf
        active_graph = tf.SparseTensor(graph.indices, self._dropout(graph.values),
                                       graph.dense_shape)
        return self._leaky(tf.sparse.sparse_dense_matmul(active_graph, opposite))

    def _global(self, factors, membership, name):
        tf = self.tf
        assignment = self._dropout(membership)
        pooled = self._leaky(tf.transpose(assignment) @ factors)
        for index in range(self.config.hypergraph_steps):
            weight = self._weight(f'{name}_step_{index}', (self.config.hyperedges, self.config.hyperedges))
            pooled = tf.transpose(self._leaky(tf.transpose(pooled) @ weight)) + pooled
        return self._leaky(assignment @ pooled)

    def _decompose(self, source, direction):
        tf = self.tf
        along = tf.expand_dims(tf.reduce_sum(tf.multiply(source, direction), axis=1), -1) * direction
        length = tf.norm(direction, axis=1)
        projected = along / tf.expand_dims(length * length + 1e-12, -1)
        return projected, source - projected

    def _transfer(self, shared, residual, local, name):
        tf = self.tf
        weight = self._weight(name, (self.config.embedding_size, 2), regularize=True)
        bias = tf.get_variable(f'{name}_bias', shape=(2,), dtype=tf.float32, initializer=tf.zeros_initializer())
        logits = local @ weight + bias
        gates = tf.nn.softmax(logits, axis=-1)
        return tf.einsum('abc,ba->bc', tf.stack([shared, residual]), gates)

    def _representations(self, user_graph, item_graph, shape):
        tf = self.tf
        dim, width = self.config.embedding_size, self.config.hyperedges
        users = [self._weight('user_embedding', (shape[0], dim), regularize=True)]
        items = [self._weight('item_embedding', (shape[1], dim), regularize=True)]
        user_membership = users[0] @ self._weight('user_membership', (dim, width), regularize=True)
        item_membership = items[0] @ self._weight('item_membership', (dim, width), regularize=True)

        for layer in range(self.config.propagation_layers):
            local_user = self._local(items[-1], user_graph)
            local_item = self._local(users[-1], item_graph)
            global_user = self._global(users[-1], user_membership, f'user_hyper_{layer}')
            global_item = self._global(items[-1], item_membership, f'item_hyper_{layer}')
            shared_user, _ = self._decompose(global_user, local_user)
            shared_item, _ = self._decompose(global_item, local_item)
            previous_user = self._decompose(users[-1], local_user)
            previous_item = self._decompose(items[-1], local_item)
            gate_user = self._transfer(*previous_user, local_user, f'user_transfer_{layer}')
            gate_item = self._transfer(*previous_item, local_item, f'item_transfer_{layer}')
            users.append(local_user + shared_user + gate_user)
            items.append(local_item + shared_item + gate_item)
        return tf.add_n(users), tf.add_n(items)


def train_factors(train, config, audit=None, checkpoint=None, resume_path=None):
    from tensorflow import compat
    tf = compat.v1
    sampler = PairSampler(train, config.seed)
    begin=perf_counter();meta,arrays=ec.load(resume_path);prior=0. if meta is None else meta["elapsed_seconds"]
    with tf.Graph().as_default():
        tf.set_random_seed(config.seed)
        model = ProjectionEncoder(tf, train, config)
        variables=tf.global_variables()
        placeholders=[tf.placeholder(v.dtype.base_dtype,v.shape) for v in variables]
        assigns=[tf.assign(v,p) for v,p in zip(variables,placeholders)]
        with tf.Session() as session:
            session.run(tf.global_variables_initializer())
            start_epoch=0
            if meta:
                session.run(assigns,dict(zip(placeholders,ec.restore_values(variables,meta,arrays))))
                ec.restore_sampler(sampler,meta);start_epoch=meta["epoch"]
                if checkpoint is not None:checkpoint.curve.extend(meta.get("learning_curve",[]))
                if start_epoch>config.epochs:raise ValueError("Invalid resume epoch")
                print("Resuming HPCF",start_epoch,flush=True)
            for epoch in range(start_epoch,config.epochs):
                train_tick=perf_counter()
                batch_losses = []
                users = sampler.epoch_users(config.users_per_epoch)
                for start in range(0, len(users), config.batch_size):
                    batch = users[start:start + config.batch_size]
                    uids, items = sampler.pairs(batch, config.samples_per_user)
                    if uids:
                        _, value = session.run((model.update, model.loss), {model.users: uids, model.items: items,
                                                   model.keep: config.keep_probability,model.rng_step: epoch*10000+start//config.batch_size})
                        batch_losses.append(float(value))
                loss_text = f'{np.mean(batch_losses):.6f}' if batch_losses else 'n/a'
                print(f'Catalogue training epoch {epoch + 1}/{config.epochs} loss={loss_text} batches={len(batch_losses)} train_seconds={perf_counter()-train_tick:.3f}', flush=True)
                if checkpoint is not None and curve_schedule.due(epoch+1,(2,10,20,40)):
                    checkpoint(epoch+1,session.run(model.factors,{model.keep:1.}))
                if resume_path is not None:ec.save(resume_path,dict(epoch=epoch+1,elapsed_seconds=prior+perf_counter()-begin,variable_names=[v.name for v in variables],learning_curve=checkpoint.curve if checkpoint else [],**ec.sampler_metadata(sampler)),ec.pack_variables(variables,session.run(variables)))
            factors = session.run(model.factors, {model.keep: 1.})
    if not all(np.isfinite(table).all() for table in factors):
        raise ValueError('Catalogue training produced nonfinite factors.')
    if audit is not None:audit.extend(sampler.ledger())
    return factors


def shortlist(scores, seen):
    size = min(POOL, len(scores) - len(seen))
    if size < K:
        raise ValueError(f'Need at least {K} unseen items.')
    scores[seen] = -np.inf
    return best(np.arange(len(scores)), scores, size)


def fused_top(catalogue, graph):
    ids, inverse = np.unique(np.concatenate((catalogue, graph)), return_inverse=True)
    scores = np.zeros(len(ids))
    split = len(catalogue)
    scores[inverse[:split]] = .60 / (11 + np.arange(split))
    scores[inverse[split:]] += .40 / (11 + np.arange(len(graph)))
    return ids[best(ids, scores, K)]

