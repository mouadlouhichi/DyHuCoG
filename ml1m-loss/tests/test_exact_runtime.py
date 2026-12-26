"""Algorithmic parity tests for runtime-only changes."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from scipy import sparse
from dyhucog.native.catalogue import PairSampler
from dyhucog.native import training as tr
from dyhucog.native.diversity import item_profiles,intra_list_diversity
from dyhucog.native.evaluate import exact_ild_rows
from dyhucog import epoch_checkpoint as ec

class ScalarSampler(PairSampler):
    """Reference V4 scalar rejection, including empty and full histories."""
    def pairs(self,batch,limit):
        users,positives,negatives=[],[],[]
        n=self.train.shape[1]
        for u in batch:
            seen=self.train.indices[self.train.indptr[u]:self.train.indptr[u+1]]
            count=min(limit,len(seen))
            if not count:self.rng.choice(n);continue
            if len(seen)==n:continue
            pos=self.rng.choice(seen,count,replace=True)
            excluded=set(seen);neg=[]
            while len(neg)<count:
                candidate=self.rng.choice(n)
                if candidate not in excluded:neg.append(candidate)
            users.extend([u]*count);positives.extend(pos);negatives.extend(neg)
        if self._hash is not None and users:
            self._hash.update(np.asarray([users,positives,negatives],dtype="<i8").tobytes())
            self._updates+=1;self._pairs+=len(users)
        return users+users,positives+negatives

class ExactRuntimeTests(unittest.TestCase):
    def test_sampler_and_resume(self):
        rng=np.random.default_rng(9)
        for n in (7,17,3706,77801):
            data=np.zeros((14,n),np.float32);data[1,:]=1
            for i in range(2,14):data[i,rng.choice(n,min(n-1,i*3),False)]=1
            a,b=ScalarSampler(sparse.csr_matrix(data),42),PairSampler(sparse.csr_matrix(data),42)
            for e in range(4):
                ua,ub=a.epoch_users(14),b.epoch_users(14)
                np.testing.assert_array_equal(ua,ub)
                for j in range(0,14,3):self.assertEqual(a.pairs(ua[j:j+3],40),b.pairs(ub[j:j+3],40))
                self.assertEqual(ec.sampler_metadata(a),ec.sampler_metadata(b))
                if e==1:
                    state=ec.sampler_metadata(b);b=PairSampler(b.train,42);ec.restore_sampler(b,state)
            self.assertEqual(a.ledger(),b.ledger())

    def test_raw_credit_reuse_and_invalidation(self):
        rng=np.random.default_rng(44)
        train=sparse.csr_matrix(np.array([[1,1,1,1,0,0],[1,1,0,0,1,1],[0,1,1,0,1,1]],np.float32))
        ctx=rng.random((6,5)).astype('f');f=rng.normal(size=(6,8)).astype('f')
        a=tr.EdgeRefresher(train,ctx,tr.RefreshConfig(every_epochs=1))
        a.update(f,np.ones(train.nnz,'f'),'shapley',42,0)
        self.assertFalse(a._last_raw_cache_hit)
        a.cfg=replace(a.cfg,weight_spread=.6,ema=.25)
        fresh=tr.EdgeRefresher(train,ctx,a.cfg)
        want=fresh.update(f,np.ones(train.nnz,'f'),'shapley',42,0)
        with patch.object(tr,'_cooperative_raw',side_effect=AssertionError("exact hit should not recompute")):
            got=a.update(f,np.ones(train.nnz,'f'),'shapley',42,0)
        self.assertTrue(a._last_raw_cache_hit);np.testing.assert_array_equal(got,want)
        a.update(f+np.float32(.1),np.ones(train.nnz,'f'),'shapley',42,0);self.assertFalse(a._last_raw_cache_hit)
        a.update(f,np.ones(train.nnz,'f'),'shapley',42,1);self.assertFalse(a._last_raw_cache_hit)
        a.cfg=replace(a.cfg,context=0.)
        a.update(f,np.ones(train.nnz,'f'),'shapley',42,0);self.assertFalse(a._last_raw_cache_hit)

    def test_static_controls(self):
        rng=np.random.default_rng(44)
        train=sparse.csr_matrix(np.array([[1,1,1,1,0,0],[1,1,0,0,1,1],[0,1,1,0,1,1]],np.float32))
        ctx=rng.random((6,5)).astype('f')
        for rule in ("degree","attention"):
            a=tr.EdgeRefresher(train,ctx,tr.RefreshConfig(every_epochs=1))
            b=tr.EdgeRefresher(train,ctx,a.cfg)
            w=np.ones(train.nnz,'f');v=w.copy()
            for e in range(5):
                a.update(None,w,rule,42,e)
                b._static_raw_cache.clear()
                b.update(None,v,rule,42,e)
                np.testing.assert_array_equal(w,v)
                self.assertEqual(a._last_raw_cache_hit,e>=2)
            self.assertEqual(len(a._static_raw_cache),2)

    def test_ild(self):
        rng=np.random.default_rng(1)
        p=item_profiles(sparse.csr_matrix(rng.random((80,50))<.2))
        for _ in range(50):
            rows=p[rng.choice(50,20,False)]
            self.assertAlmostEqual(exact_ild_rows(rows),intra_list_diversity(rows@rows.T),places=13)

if __name__=='__main__':unittest.main()
