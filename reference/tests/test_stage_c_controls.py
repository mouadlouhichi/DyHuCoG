import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from scipy import sparse
from dyhucog.native import training as tr


class MatchedControls(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.train=sparse.csr_matrix((np.ones(8*12,np.float32),
            (np.repeat(np.arange(8),12),np.concatenate([rng.choice(40,12,False) for _ in range(8)]))),shape=(8,40))
        self.ctx=rng.random((40,5)).astype("f")
        self.f=rng.normal(size=(40,8)).astype("f")
        self.g=rng.normal(size=(40,8)).astype("f")
        self.cfg=tr.RefreshConfig(every_epochs=1,credit_workers=1)
    def ref(self):
        return tr.EdgeRefresher(self.train,self.ctx,self.cfg)
    def check_weights(self,w):
        self.assertTrue(np.all((w>=.2-1e-6)&(w<=1.8+1e-6)))
        for u in range(self.train.shape[0]):
            self.assertAlmostEqual(float(w[self.train.indptr[u]:self.train.indptr[u+1]].mean()),1.,places=6)
    def test_shuffle_same_state_target_and_ema(self):
        r=self.ref();plain=self.ref()
        w=np.ones(self.train.nnz,dtype="f")
        for epoch in range(4):
            prev=w.copy()
            with patch.object(plain,"cfg",replace(self.cfg,ema=0.)):
                fresh=plain.update(self.f,np.ones(self.train.nnz,dtype=np.float64),"shapley",2024,epoch)
            r.update(self.f,w,"shuffled_shapley",2024,epoch)
            for u,idx in r.upos.items():
                target=fresh[idx][np.random.default_rng([2024,u,epoch,17041]).permutation(len(idx))]
                blend=target if epoch==0 else .5*prev[idx]+.5*target
                delta=blend-blend.mean()
                if np.max(abs(delta))>.8:delta*=.8/np.max(abs(delta))
                np.testing.assert_allclose(w[idx],1+delta,atol=2e-7,rtol=0)
            self.check_weights(w)
    def test_frozen_two_phases_and_restart(self):
        r=self.ref();r.bind_frozen(self.f)
        w=np.ones(self.train.nnz,"f")
        original=self.ref()
        expected=original.update(self.f,w.copy(),"shapley",2024,0)
        r.update(self.g,w,"frozen_shapley",2024,0)
        np.testing.assert_array_equal(w,expected)
        r.update(self.g,w,"frozen_shapley",2024,1)
        self.assertEqual(len(r._frozen_raw_cache),2)
        resumed=self.ref();resumed.bind_frozen(self.f.copy());other=w.copy()
        for epoch in range(2,6):
            r.update(self.g,w,"frozen_shapley",2024,epoch)
            resumed.update(-self.g,other,"frozen_shapley",2024,epoch)
            np.testing.assert_array_equal(w,other)
            self.assertTrue(r._last_raw_cache_hit)
            self.check_weights(w)
    def test_banzhaf_same_mapping(self):
        r=self.ref();w=np.ones(self.train.nnz,"f")
        r.update(self.f,w,"banzhaf",2024,0)
        self.check_weights(w)
        self.assertTrue(np.any(w!=1))
        for u,(held,players) in r.episodes.items():
            raw=tr._cooperative_raw(r.graph,r.chunks[u],held,np.setdiff1d(self.train[u].indices,held),
                  self.f,r.context,r.profiles[u],r.cfg,"banzhaf",2024,u,0)
            expected=tr._normalize_target(raw,self.cfg.weight_spread)
            delta=expected-expected.mean()
            if np.max(abs(delta))>.8:delta*=.8/np.max(abs(delta))
            np.testing.assert_allclose(w[r.upos[u]],1+delta,atol=2e-7,rtol=0)


@unittest.skipUnless(__import__("importlib").util.find_spec("tensorflow"),"TensorFlow required")
class FrozenCheckpoint(unittest.TestCase):
    def test_interrupted_frozen_fit(self):
        import tempfile
        from pathlib import Path
        from dyhucog import epoch_checkpoint as ec
        from dyhucog.native.catalogue import EncoderConfig
        rng=np.random.default_rng(42)
        train=sparse.csr_matrix((np.ones(8*6,np.float32),
            (np.repeat(np.arange(8),6),np.concatenate([rng.choice(30,6,False) for _ in range(8)]))),shape=(8,30))
        ctx=rng.random((30,4)).astype("f")
        cfg=EncoderConfig(seed=42,epochs=3,batch_size=4,users_per_epoch=8,samples_per_user=4,
                          embedding_size=4,hyperedges=4,propagation_layers=1,hypergraph_steps=1,keep_probability=.5)
        refresh=tr.RefreshConfig(every_epochs=1,permutations=4)
        def fit(path):
            audit=[]
            model,hist,*_=tr.train_weighted(train,cfg,tr.EdgeRefresher(train,ctx,refresh),
                                            "frozen_shapley",audit=audit,resume_path=path)
            return model,hist,audit
        expected,eh,ea=fit(None)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"epoch.npz";original=ec.save
            def stop(path,meta,arrays):
                original(path,meta,arrays)
                if meta["epoch"]==1:raise RuntimeError("interrupted")
            with patch.object(ec,"save",side_effect=stop):
                with self.assertRaisesRegex(RuntimeError,"interrupted"):fit(p)
            _,arrays=ec.load(p)
            self.assertIn("frozen_factors",arrays)
            resumed,rh,ra=fit(p)
        self.assertEqual(ea,ra)
        np.testing.assert_allclose(resumed.items,expected.items,atol=1e-4,rtol=1e-3)
        for a,b in zip(eh,rh):
            for u in a[1]:np.testing.assert_allclose(a[1][u],b[1][u],atol=1e-6)
