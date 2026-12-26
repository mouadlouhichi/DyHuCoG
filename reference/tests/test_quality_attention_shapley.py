import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from dyhucog import epoch_checkpoint as ec
import numpy as np
from scipy import sparse
from dyhucog.native import training as tr
from experiments import quality_attention_shapley as q

class QualityHybrid(unittest.TestCase):
    def test_anchor(self):
        a=np.array([.8,.9,1.1,1.2,1.],np.float32)
        s=np.array([1.,-2.,1.,-1.,1.])
        t,active=q.quality_anchor(a,s)
        self.assertTrue(active)
        self.assertAlmostEqual(q.rms(a),q.rms(t),places=7)
        self.assertAlmostEqual(t.mean(dtype=float),1.,places=7)
        self.assertGreater(np.dot(t-a,s),0)
        np.testing.assert_array_equal(q.quality_anchor(a,np.ones(5))[0],a)
        np.testing.assert_array_equal(q.quality_anchor(a,a)[0],a)

    def test_matching_and_resume(self):
        rng=np.random.default_rng(42)
        train=sparse.csr_matrix((np.ones(8*12,np.float32),
          (np.repeat(np.arange(8),12),np.concatenate([rng.choice(40,12,False) for _ in range(8)]))),shape=(8,40))
        ctx=rng.random((40,5)).astype("f")
        cfg=tr.RefreshConfig(every_epochs=1,credit_workers=1,permutations=10,weight_spread=.2)
        arms=("quality_attention","quality_hybrid_shapley","quality_hybrid_fixed_shuffle","quality_hybrid_banzhaf")
        refs={arm:q.QualityRefresher(train,ctx,cfg,arm) for arm in arms}
        weights={arm:np.ones(train.nnz,np.float32) for arm in arms}
        plain=tr.EdgeRefresher(train,ctx,cfg)
        a=np.ones(train.nnz,np.float32)
        for epoch in range(4):
            f=rng.normal(size=(40,8)).astype("f")
            plain.update(None,a,"attention",2031,epoch)
            for arm in arms:
                ref=refs[arm]; w=weights[arm]
                ref.update(f,w,q.NATIVE[arm],2031,epoch)
                np.testing.assert_allclose(q.rms(a),q.rms(w),rtol=0,atol=1e-6)
                self.assertTrue(np.all((w>=.2-1e-6)&(w<=1.8+1e-6)))
                self.assertGreater(ref.delivery_stats["quality_effective_edges"],0)
                for idx in ref.upos.values():
                    self.assertAlmostEqual(q.rms(a[idx]),q.rms(w[idx]),places=6)
                    self.assertAlmostEqual(w[idx].mean(dtype=float),1,places=6)
            self.assertFalse(np.allclose(weights[arms[1]],weights[arms[2]]))
            if epoch==2:
                for arm in arms:
                    r=q.QualityRefresher(train,ctx,cfg,arm);w=np.ones_like(a)
                    r.update(f,w,q.NATIVE[arm],2031,epoch)
                    np.testing.assert_array_equal(w,weights[arm])

    def test_cumulative_coverage_and_verified_migration(self):
        rng=np.random.default_rng(42)
        train=sparse.csr_matrix((np.ones(8*12,np.float32),
          (np.repeat(np.arange(8),12),np.concatenate([rng.choice(40,12,False) for _ in range(8)]))),shape=(8,40))
        ctx=rng.random((40,5)).astype("f")
        cfg=tr.RefreshConfig(every_epochs=20,credit_workers=1,permutations=10,weight_spread=.2)
        schedule,masks=q.coverage_plan(train,cfg)
        self.assertLess(schedule[0][0],schedule[0][1])
        self.assertEqual(schedule[20][0],schedule[20][1])
        ref=q.QualityRefresher(train,ctx,cfg,"quality_attention")
        w=np.ones(train.nnz,np.float32);seen=np.zeros(train.nnz,bool);hist=[]
        for e in schedule:
            ref.update(None,w,"attention",q.SEED,e)
            for idx in ref.upos.values():seen[idx]=True
            stats=dict(credited_edges=int(seen.sum()),eligible_edges=ref.eligible_edges,
                       graph_weight_rms=0.,weight_rms=q.rms(w),max_abs_deviation=float(np.max(np.abs(w-1))),
                       **ref.delivery_stats)
            q.validate_refresh(dict(epoch=e,**stats),"quality_attention",schedule)
            hist.append((e,{},stats))
        bad=dict(epoch=0,**hist[0][2]);bad["credited_edges"]=schedule[0][1]
        with self.assertRaisesRegex(ValueError,"credited_edges"):
            q.validate_refresh(bad,"quality_attention",schedule)
        bad=dict(epoch=0,**hist[0][2]);bad["quality_max_user_rms_error"]=.001
        with self.assertRaisesRegex(ValueError,"quality_max_user_rms_error"):
            q.validate_refresh(bad,"quality_attention",schedule)
        with TemporaryDirectory() as td:
            old=Path(td)/"old";out=Path(td)/"out";old.mkdir();out.mkdir()
            d=dict(source={"experiments/quality_attention_shapley.py":"new"},refresh={"every_epochs":20})
            d_old=dict(d,source={"experiments/quality_attention_shapley.py":q.V1_RUNNER_SHA256})
            q.write(old/"declaration.json",d_old);q.write(out/"declaration.json",d)
            ledger=[{"pairs":1}]*120
            q.write(old/"expected_workload.json",ledger)
            ep=old/"quality_attention_epoch.npz"
            ec.save(ep,dict(epoch=120,route="loss",ledger=ledger,counts=[1]*120,weighted_counts=[1]*120,refresh_history=hist),
                    dict(weights=w,ever_credited=seen,ever_changed=seen))
            report=q.recover_v1(old,out,d,ledger,schedule,masks)
            self.assertEqual(report["checkpoints"]["quality_attention"]["epoch"],120)
            self.assertEqual(q.digest(ep),q.digest(out/ep.name))
            self.assertEqual(report,q.recover_v1(old,out,d,ledger,schedule,masks))
            with self.assertRaisesRegex(ValueError,"declaration mismatch"):
                q.recover_v1(old,out,dict(d,seed=0),ledger,schedule,masks)

    def test_gate(self):
        rows={k:{"metrics":dict(ndcg=.15,recall=.23,coverage=.60,diversity=.79)} for k in q.NATIVE}
        h=rows["quality_hybrid_shapley"]["metrics"];h["ndcg"]=.153
        self.assertTrue(q.gate(rows)["advance"])
        for metric,value in (("ndcg",.151),("coverage",.57),("diversity",.77),("recall",.22)):
            old=h[metric];h[metric]=value
            self.assertFalse(q.gate(rows)["advance"]);h[metric]=old
        for arm in ("quality_attention","quality_hybrid_fixed_shuffle"):
            rows[arm]["metrics"]["ndcg"]=.154
            self.assertFalse(q.gate(rows)["advance"])
            rows[arm]["metrics"]["ndcg"]=.15

if __name__=="__main__":unittest.main()
