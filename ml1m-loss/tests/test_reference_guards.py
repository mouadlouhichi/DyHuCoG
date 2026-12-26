import tempfile,unittest
from pathlib import Path
import numpy as np
from scipy import sparse
from dyhucog.data import reference_data
from dyhucog.native.catalogue import PairSampler,EncoderConfig
from dyhucog.native.shapley import plan,partition_players
from dyhucog.native.training import EdgeRefresher,RefreshConfig
from dyhucog.experiment import expected_ledger,comparisons

class ReferenceGuards(unittest.TestCase):
    def test_exact_archive_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'wrong.rar';p.write_bytes(b'wrong data')
            for dataset in ('ml1m','amazon'):
                with self.assertRaisesRegex(ValueError,'Wrong reference archive'):
                    reference_data(p,dataset)
    def test_rotating_full_history(self):
        histories=np.arange(3,1000)
        m=sparse.csr_matrix((np.ones(histories.sum(),np.float32),
             (np.repeat(np.arange(len(histories)),histories),np.concatenate([np.arange(n) for n in histories]))),shape=(len(histories),1000))
        _,a=plan(m,range(m.shape[0]),True,0);_,b=plan(m,range(m.shape[0]),True,1)
        for u in a:
            h,p=a[u];h2,p2=b[u]
            self.assertEqual(len(np.intersect1d(h,h2)),0)
            self.assertEqual(len(np.union1d(p,p2)),m[u].nnz)
            self.assertTrue(all(2<=len(c)<=8 for c in partition_players(p)))
    def test_actual_epoch_pair_hash(self):
        rng=np.random.default_rng(3)
        m=sparse.csr_matrix((np.ones(80,np.float32),(np.repeat(np.arange(16),5),
                         np.concatenate([rng.choice(30,5,replace=False) for _ in range(16)]))),shape=(17,30))
        cfg=EncoderConfig(seed=42,epochs=3,batch_size=4,users_per_epoch=10,samples_per_user=4)
        x=expected_ledger(m,cfg)
        self.assertEqual(x,expected_ledger(m,cfg))
        from dataclasses import replace
        self.assertNotEqual(x,expected_ledger(m,replace(cfg,seed=43)))
        self.assertTrue(all(r['updates']>0 and len(r['sha256'])==64 for r in x))
    def test_rotation_weights_neutral_on_hold(self):
        rng=np.random.default_rng(11);n=12;m=30
        a=sparse.csr_matrix((np.ones(n*8,np.float32),(np.repeat(np.arange(n),8),
                     np.concatenate([rng.choice(m,8,replace=False) for _ in range(n)]))),shape=(n+1,m))
        ctx=rng.random((m,5)).astype('f');weights=np.ones(a.nnz,np.float32)
        r=EdgeRefresher(a,ctx,RefreshConfig(every_epochs=1,permutations=5))
        for ep in (0,1):
            r.update(rng.normal(size=(m,8)),weights,'shapley',42,ep)
            for u,(held,players) in r.episodes.items():
                lo,hi=a.indptr[u:u+2];idx=lo+np.searchsorted(a[u].indices,held)
                self.assertTrue(np.all(weights[idx]==1))
                self.assertAlmostEqual(float(weights[lo:hi].mean()),1,places=6)
if __name__=='__main__':unittest.main()
