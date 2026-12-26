import unittest
import numpy as np
from scipy import sparse

from dyhucog.native.exact import exact
from dyhucog.native.training import (RefreshConfig, _top_positions, banzhaf_values, episode_game,
                                     episode_table, leave_one_out_values)


def _random_case(seed, n_players):
    rng = np.random.default_rng(seed)
    n_items = 60
    graph = sparse.random(n_items, n_items, density=.2, random_state=seed, format='csr', dtype=np.float64)
    players = np.sort(rng.choice(n_items, n_players, replace=False))
    rest = np.setdiff1d(np.arange(n_items), players)
    held = rng.choice(rest, 3, replace=False)
    known = np.concatenate((players, rng.choice(np.setdiff1d(rest, held), 4, replace=False)))
    factors = rng.normal(size=(n_items, 8))
    context = rng.random((n_items, 5))
    context /= np.linalg.norm(context, axis=1, keepdims=True)
    profile = context[rng.choice(n_items, 6)].mean(0)
    return graph, players, held, known, factors, context, profile


class NativeGameTableTests(unittest.TestCase):
    def test_table_matches_scalar_game(self):
        for seed in range(12):
            for n in (2, 5, 8):
                case = _random_case(seed, n)
                for aux in (RefreshConfig(), None):
                    game = episode_game(*case, aux)
                    table = episode_table(*case, aux)
                    scalar = np.array([game(m) for m in range(1 << n)])
                    self.assertTrue(np.allclose(table, scalar, rtol=0, atol=1e-10), (seed, n, aux is None))

    def test_compiled_sampled_masks_and_ties(self):
        from dyhucog.native.credit_kernel import rank_scores
        from dyhucog.native.training import episode_table_reference
        from dyhucog.native.shapley import table_marginals
        rng=np.random.default_rng(2024)
        score=rng.integers(-2,5,(200,512)).astype(np.float64)
        expected=np.argsort(np.where(score>0,-score,np.inf),axis=1,kind='stable')[:,:20]
        np.testing.assert_array_equal(rank_scores(score,20),expected)
        for seed in range(8):
            for n in (2,5,8):
                case=_random_case(seed,n)
                for dtype in (np.float32,np.float64):
                    graph,p,h,k,f,c,profile=case
                    case2=(graph.astype(dtype),p,h,k,f.astype(dtype),c.astype(dtype),profile.astype(dtype))
                    orders=np.array([rng.permutation(n) for _ in range(50)])
                    masks=np.unique(np.r_[0,np.bitwise_or.accumulate(1<<orders,axis=1).ravel()])
                    for aux in (RefreshConfig(),None):
                        ref=episode_table_reference(*case2,aux)
                        got=episode_table(*case2,aux,masks=masks)
                        np.testing.assert_allclose(got[masks],ref[masks],atol=1e-12,rtol=0)
                        np.testing.assert_allclose(table_marginals(got,orders,n),table_marginals(ref,orders,n),atol=1e-12,rtol=0)

    def test_coalition_pruning_preserves_live_ranking(self):
        from dyhucog.native.credit_kernel import rank_coalitions, rank_scores
        rng=np.random.default_rng(99)
        for n in (1,2,5,8):
            for width in (4,20,80,512):
                matrix=rng.integers(-2,5,(n,width)).astype(np.float64)
                matrix[rng.random(matrix.shape)<.76]=0
                # Deliberate singleton ties at the cutoff.
                matrix[:,:min(50,width)]=0
                matrix[0,:min(50,width)]=2
                scores=np.zeros((1<<n,width))
                for bit in range(n):
                    low=1<<bit
                    scores[low:2*low]=scores[:low]+matrix[bit]
                masks=np.arange(1<<n,dtype=np.int32)
                order,live=rank_coalitions(matrix,masks,20)
                reference=rank_scores(scores,20)
                reference_live=np.take_along_axis(scores,reference,1)>0
                np.testing.assert_array_equal(live,reference_live)
                np.testing.assert_array_equal(order[live],reference[live])

    def test_normalized_snapshot_and_user_bitmap_parity(self):
        from dyhucog.native.training import row_normalize, episode_table_reference
        for seed in range(8):
            graph,p,h,k,f,c,profile=_random_case(seed,8)
            f=f.astype(np.float32);c=c.astype(np.float32);profile=profile.astype(np.float32)
            known_mask=np.zeros(graph.shape[1],bool);known_mask[k]=True
            args=(graph.astype(np.float32),p,h,k,f,c,profile,RefreshConfig())
            np.testing.assert_array_equal(row_normalize(f)[p],row_normalize(f[p]))
            np.testing.assert_allclose(episode_table(*args,normalized_factors=row_normalize(f),known_mask=known_mask),
                                       episode_table_reference(*args),atol=1e-12,rtol=0)

    def test_spawned_refresh_matches_reference(self):
        from dataclasses import replace
        from unittest.mock import patch
        from threadpoolctl import threadpool_limits
        from dyhucog.native import training as tr
        rng=np.random.default_rng(84)
        train=sparse.csr_matrix((np.ones(8*12,np.float32),(np.repeat(np.arange(8),12),np.concatenate([rng.choice(40,12,False) for _ in range(8)]))),shape=(8,40))
        context=rng.random((40,5)).astype('f')
        ref=tr.EdgeRefresher(train,context,RefreshConfig(every_epochs=1))
        old=np.ones(train.nnz,'f');new=old.copy()
        def full(*args,masks=None,**kwargs):return tr.episode_table_reference(*args)
        with threadpool_limits(limits=1):
            for epoch in (0,1):
                factors=rng.normal(size=(40,8)).astype('f')
                ref.cfg=replace(ref.cfg,credit_workers=1)
                with patch.object(tr,'episode_table',full):
                    ref.update(factors,old,'shapley',2024,epoch)
                ref.cfg=replace(ref.cfg,credit_workers=2)
                ref.update(factors,new,'shapley',2024,epoch)
                np.testing.assert_allclose(old,new,rtol=0,atol=1e-7)

    def test_top_positions_is_stable_argsort_prefix(self):
        rng = np.random.default_rng(1)
        key = rng.integers(0, 4, size=(200, 50)).astype(float)
        key[rng.random(key.shape) < .3] = np.inf
        expected = np.argsort(key, axis=1, kind='stable')[:, :20]
        finite = np.isfinite(np.take_along_axis(key, expected, axis=1))
        got = _top_positions(key, 20)
        self.assertTrue(np.all((got == expected) | ~finite))

    def test_banzhaf_and_leave_one_out(self):
        weights = np.array([.5, -1., 2., .25])
        additive = np.array([sum(weights[i] for i in range(4) if m >> i & 1) for m in range(16)])
        self.assertTrue(np.allclose(banzhaf_values(additive, 4), weights))
        self.assertTrue(np.allclose(leave_one_out_values(additive, 4), weights))
        # Unanimity game on {0,1}: Banzhaf 1/2 each, Shapley 1/2 each, leave-one-out 1 each.
        unanimity = np.array([float(m & 3 == 3) for m in range(16)])
        self.assertTrue(np.allclose(banzhaf_values(unanimity, 4), [.5, .5, 0, 0]))
        self.assertTrue(np.allclose(leave_one_out_values(unanimity, 4), [1, 1, 0, 0]))
        self.assertTrue(np.allclose(exact(unanimity.__getitem__, 4), [.5, .5, 0, 0]))


if __name__ == "__main__":
    unittest.main()

