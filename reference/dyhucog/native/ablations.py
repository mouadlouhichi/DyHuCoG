from dataclasses import replace
from unittest.mock import patch
from time import perf_counter

def fit_arm(tr, train, valid, test, encoder, refresh, context, arm, audit=None, resume_path=None, shared_refresher=None):
    """Keep the weight rule, sampler, dimensions, optimizer and training schedule.
    The context arm retains metadata for the separate diversity objective.
    The hypergraph arm removes the encoder's global hypergraph contribution,
    retaining the fixed co-occurrence graph used by the cooperative game.
    The gate arm replaces learned transfer gates by equal 1/2 coefficients.
    """
    class AblatedProjection(tr.TrainingProjection):
        def _weight(self, name, shape, *, regularize=False):
            value = super()._weight(name, shape, regularize=regularize)
            if arm in ("no_context","no_context_diversity") and name == "context_projection":
                return self.tf.zeros_like(value)
            return value

        def _global(self, factors, membership, name):
            value = super()._global(factors, membership, name)
            return self.tf.zeros_like(value) if arm == "no_global_hypergraph" else value

        def _transfer(self, shared, residual, local, name):
            learned = super()._transfer(shared, residual, local, name)
            if arm == "uniform_transfer_gate":
                return .5 * (shared + residual)
            return learned

    settings = refresh
    if arm in ("no_context","no_context_diversity"):
        settings = replace(refresh, context=0.)
    if arm in ("no_diversity","no_context_diversity"):
        settings = replace(refresh, diversity=0.)
    setup_start=perf_counter()
    refresher = shared_refresher if shared_refresher is not None else tr.EdgeRefresher(train, context, settings)
    refresher.prepare(1);refresher.prepare(0)
    setup_seconds=perf_counter()-setup_start
    # Existing convergence and deletion evidence is not repeated. The independent
    # convergence RNG does not participate in training or weight refresh.
    with patch.object(refresher,"cfg",settings), patch.object(refresher, "convergence", return_value=[]), \
         patch.object(tr, "TrainingProjection", AblatedProjection), \
         patch.object(tr, "PREFERENCE_LAMBDA", 0. if arm in ("no_context","no_context_diversity") else tr.PREFERENCE_LAMBDA):
        start = perf_counter()
        model, checkpoints, pairs, _, _, weighted_pairs = tr.train_weighted(train, encoder, refresher, "shapley", with_deletions=False,audit=audit,resume_path=resume_path)
        fitted = perf_counter()
        from .evaluate import evaluate
        result = evaluate(model, train, valid, test,context=context)
        result.update(setup_cost={"wall_seconds":setup_seconds},weighted_pairs=weighted_pairs,refresh_stats=[dict(epoch=e,**st) for e,_,st in checkpoints])
        result["credit_seconds"] = float(sum(stats["credit_seconds"] for _, _, stats in checkpoints))
        return result, pairs, fitted-start, perf_counter()-fitted
