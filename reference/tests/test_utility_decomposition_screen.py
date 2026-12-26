import unittest
from dataclasses import replace
import numpy as np
from scipy import sparse
from experiments.utility_decomposition_screen import UtilityRefresher, fixed_permutation, decision, ARMS
from dyhucog.native import training as tr


class UtilityScreen(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.train=sparse.csr_matrix((np.ones(8*12,np.float32),
          (np.repeat(np.arange(8),12),np.concatenate([rng.choice(40,12,False) for _ in range(8)]))),shape=(8,40))
        self.ctx=rng.random((40,5)).astype("f")
        self.factors=[rng.normal(size=(40,8)).astype("f") for _ in range(4)]
        self.cfg=tr.RefreshConfig(every_epochs=1,credit_workers=1,permutations=10)

    def ref(self,arm):
        return UtilityRefresher(self.train,self.ctx,self.cfg,arm)

    def test_full_original_identity(self):
        original=tr.EdgeRefresher(self.train,self.ctx,self.cfg)
        new=self.ref("full_shapley")
        a=np.ones(self.train.nnz,"f");b=a.copy()
        for epoch,f in enumerate(self.factors):
            original.update(f,a,"shapley",2024,epoch)
            new.update(f,b,"shapley",2024,epoch)
            np.testing.assert_array_equal(a,b)

    def test_shuffle_matches_same_state_post_ema_and_resume(self):
        for full,shuffle in (("full_shapley","full_fixed_shuffle"),("ranking_only","ranking_fixed_shuffle")):
            plain=self.ref(full); permuted=self.ref(shuffle)
            a=np.ones(self.train.nnz,"f");b=a.copy()
            for epoch,f in enumerate(self.factors):
                if epoch==2:
                    # Like train_weighted checkpoint resume, prepare previous phase.
                    permuted=self.ref(shuffle);permuted.prepare(1)
                plain.update(f,a,"shapley",2024,epoch)
                permuted.update(f,b,"shapley",2024,epoch)
                for u,idx in permuted.upos.items():
                    order=fixed_permutation(self.train,u,idx,2024)
                    np.testing.assert_array_equal(a[idx][order],b[idx])
                    np.testing.assert_array_equal(np.sort(a[idx]),np.sort(b[idx]))
                    self.assertAlmostEqual(float(b[idx].mean()),1.,places=6)
                outside=np.ones(len(b),bool)
                outside[np.concatenate(list(permuted.upos.values()))]=False
                np.testing.assert_array_equal(b[outside],1.)
                self.assertTrue(np.all((b>=.2-1e-6)&(b<=1.8+1e-6)))

    def test_rank_only_retains_encoder_settings_and_preference_restored(self):
        ref=self.ref("ranking_only")
        old=tr.PREFERENCE_LAMBDA
        w=ref.update(self.factors[0],np.ones(self.train.nnz,"f"),"shapley",2024,0)
        self.assertEqual(ref.cfg,self.cfg)
        self.assertEqual(tr.PREFERENCE_LAMBDA,old)
        for u,(held,players) in ref.episodes.items():
            raw=tr._cooperative_raw(ref.graph,ref.chunks[u],held,np.setdiff1d(self.train[u].indices,held),
                self.factors[0],ref.context,ref.profiles[u],self.cfg,"shapley_no_aux",2024,u,0)
            np.testing.assert_allclose(w[ref.upos[u]],tr._normalize_target(raw,self.cfg.weight_spread),atol=2e-7)

    def test_neutral_resets_ema_for_flat_targets(self):
        from unittest.mock import patch
        ref=self.ref("ranking_neutral")
        weights=np.linspace(.6,1.4,self.train.nnz,dtype="f")
        def flat(self,factors,weights,control,seed,epoch):
            weights.fill(1.)
            return weights
        with patch.object(tr.EdgeRefresher,"update",flat):
            ref.update(self.factors[0],weights,"shapley",2024,1)
        np.testing.assert_array_equal(weights,1.)

    def test_stop_rule(self):
        rows={a:{"ndcg":.1} for a in ARMS}
        rows["full_fixed_shuffle"]["ndcg"]=.2
        self.assertTrue(decision(rows)["stop"])
        rows["ranking_only"]["ndcg"]=.101
        self.assertFalse(decision(rows)["stop"])
        self.assertFalse(decision(rows)["confirmatory"])


if __name__=="__main__":
    unittest.main()
