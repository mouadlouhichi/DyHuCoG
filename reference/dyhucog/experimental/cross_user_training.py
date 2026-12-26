"""V4 reference fit and isolated shared-parameter CU counterfactuals."""

import numpy as np

from dyhucog import epoch_checkpoint as ec
from dyhucog.native import training as tr


def factor_parity(restored, fitted):
    """Verify finite forward parity separately from exact weight restoration."""
    audit = {}
    for k in ("users", "items"):
        rebuilt = np.asarray(getattr(restored, k), dtype=np.float64)
        original = np.asarray(getattr(fitted, k), dtype=np.float64)
        error = rebuilt - original
        max_abs = float(np.max(np.abs(error)))
        relative_l2 = float(np.linalg.norm(error) / max(np.linalg.norm(original), 1e-12))
        # Sparse GPU reductions can round differently across equivalent graphs.
        # Bound both local and aggregate drift rather than dividing by each
        # individual latent component, some of which are arbitrarily near zero.
        if not (np.isfinite(rebuilt).all() and np.isfinite(original).all()
                and max_abs <= 5e-4 and relative_l2 <= 1e-5):
            raise ValueError(f"V4 restored {k} factors differ: max_abs={max_abs}, relative_l2={relative_l2}")
        audit[k] = dict(max_absolute=max_abs, relative_l2=relative_l2)
    return audit


def shadow_context(core):
    degree = core.getnnz(axis=0)
    ctx = np.eye(16, dtype=np.float32)[np.minimum(np.floor(np.log2(degree+1)).astype(int), 15)]
    ctx[degree == 0] = 0
    return ctx


class SharedEncoder:
    """Run actual V4 forward/backward passes; freeze embeddings and context.

    Only the learned memberships, shared hypergraph and transfer variables
    are assigned. Each mask/arm resets all of them to the same checkpoint.
    """

    def __init__(self, tf, core, config, refresher, checkpoint):
        self.tf = tf
        tf.set_random_seed(config.seed)
        self.model = model = tr.TrainingProjection(
            tf, core, config, tf.constant(refresher.context),
            tf.constant(refresher.encoder_profiles), refresher.cfg, loss_weighting=True,
        )
        variables = tf.global_variables()
        named = {v.name.split(":")[0]: v for v in tf.trainable_variables()}
        self.shared = [
            v for k, v in named.items()
            if k in ("user_membership", "item_membership")
            or k.startswith(("user_hyper_", "item_hyper_", "user_transfer_", "item_transfer_"))
        ]
        if not self.shared or set(named) - {v.name.split(":")[0] for v in self.shared} != {
            "user_embedding", "item_embedding", "context_projection"
        }:
            raise ValueError("Unexpected V4 shared-parameter schema")
        self.state = [tf.placeholder(v.dtype.base_dtype, v.shape) for v in self.shared]
        self.assign = [tf.assign(v, p) for v, p in zip(self.shared, self.state)]
        restore_ph = [tf.placeholder(v.dtype.base_dtype, v.shape) for v in variables]
        restore = [tf.assign(v, p) for v, p in zip(variables, restore_ph)]
        indices, values, _ = tr.normalized_edges(core)
        reverse = np.lexsort((indices[:, 0], indices[:, 1]))
        self.feed = {model.edge_values: values, model.reverse_values: values[reverse], model.keep: 1.}
        self.rate = tf.placeholder(tf.float32, ())
        loss = model.ranking_loss * (config.batch_size / tf.cast(tf.size(model.pair_weights), tf.float32))
        self.grads = tf.gradients(loss, self.shared, unconnected_gradients="zero")
        # All gradient components must read the same pre-update state.
        with tf.control_dependencies(self.grads):
            self.step = [tf.assign_sub(v, self.rate * g, use_locking=True)
                         for v, g in zip(self.shared, self.grads)]
        self.ru = tf.placeholder(tf.int32, [None])
        self.rt = tf.placeholder(tf.int32, [None])
        self.ri = tf.placeholder(tf.int32, [None, None])
        self.rw = tf.placeholder(tf.float32, [None, None])
        self.tau = tf.placeholder(tf.float32, [None])
        users, items = model.factors
        u = tf.gather(users, self.ru)
        target = tf.reduce_sum(u * tf.gather(items, self.rt), axis=-1)
        score = tf.einsum("bd,bnd->bn", u, tf.gather(items, self.ri))
        rank = 1. + tf.reduce_sum(self.rw * tf.sigmoid((score - target[:, None]) / self.tau[:, None]), axis=1)
        self.value = tf.reduce_mean(20. / (20. + rank) * np.log(2.) / tf.log1p(rank))
        self.utility_grads = tf.gradients(self.value, self.shared, unconnected_gradients="zero")
        self.memberships = [named[f"{k}_embedding"] @ named[f"{k}_membership"] for k in ("user", "item")]
        meta, arrays = ec.load(checkpoint)
        if meta is None or meta["epoch"] != config.epochs:
            raise ValueError("Complete training-only reference checkpoint required")
        options = tf.ConfigProto()
        options.gpu_options.allow_growth = True
        self.session = tf.Session(config=options)
        try:
            expected = ec.restore_values(variables, meta, arrays)
            self.session.run(restore, dict(zip(restore_ph, expected)))
            for var, actual, value in zip(variables, self.session.run(variables), expected):
                if not np.array_equal(actual, value):
                    raise ValueError(f"Checkpoint value did not restore exactly: {var.name}")
            self.base = self.session.run(self.shared)
        except BaseException:
            self.session.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.session.close()

    def reset(self):
        self.session.run(self.assign, dict(zip(self.state, self.base)))

    def factors(self):
        return tr.snapshot(self.model, self.session, self.feed)

    def membership(self):
        return self.session.run(self.memberships)

    def pair_feed(self, pairs, weights):
        u, pos, neg = pairs.T
        return {**self.feed, self.model.users: np.tile(u, 2),
                self.model.items: np.r_[pos, neg], self.model.pair_weights: weights}

    def rank_feed(self, panel):
        return {**self.feed, self.ru: panel.users, self.rt: panel.targets,
                self.ri: panel.items, self.rw: panel.masses, self.tau: panel.temperatures}

    def update(self, pairs, weights, eta):
        self.session.run(self.step, {**self.pair_feed(pairs, weights), self.rate: eta})

    def utility(self, panel):
        return float(self.session.run(self.value, self.rank_feed(panel)))

    def trajectory(self, pairs, weights, eta, steps):
        self.reset()
        for _ in range(steps):
            self.update(pairs, weights, eta)

    def gradient_controls(self, pairs, panel, eta, steps):
        """Metric-aligned first-order scores, on the full coalition path.

        This sums local first-order effects (no differentiation through the
        trajectory), using the same smooth utility and fixed denominator.
        """
        self.reset()
        path = []
        n = len(pairs)
        for _ in range(steps):
            q = self.session.run(self.utility_grads, self.rank_feed(panel))
            scores = []
            # One player/one-pair gradient; divide by episode size afterwards.
            for row in pairs:
                g = self.session.run(self.grads, self.pair_feed(row[None, :], np.ones(1, np.float32)))
                scores.append(-eta * sum(float(np.vdot(a, b)) for a, b in zip(q, g)) / n)
            path.append(scores)
            self.update(pairs, np.ones(n, np.float32), eta)
        return steps * np.asarray(path[0]), np.sum(path, axis=0)

    def displacement(self):
        return float(np.sqrt(sum(np.linalg.norm(x.astype(np.float64)-y)**2
                                 for x, y in zip(self.session.run(self.shared), self.base))))
