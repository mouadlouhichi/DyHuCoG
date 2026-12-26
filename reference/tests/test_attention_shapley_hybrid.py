import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from dyhucog import epoch_checkpoint as ec
import numpy as np
from scipy import sparse
from experiments import attention_shapley_hybrid as h
from dyhucog.native import training as tr


class Hybrid(unittest.TestCase):
    def test_pair_exact_dose_and_angular_residual(self):
        a=np.array([.8,.9,1.1,1.2,1.],np.float32)
        c=np.array([.9,1.2,.8,1.05,1.05])
        p=np.array([2,0,4,1,3])
        left,right,active=h.matched_pair(a,c,p)
        self.assertTrue(active)
        self.assertFalse(np.allclose(left,right))
        aa=a.astype(float)-a.mean(dtype=float)
        for v in (left,right):
            self.assertAlmostEqual(float(v.mean()),1.,places=6)
            self.assertAlmostEqual(np.linalg.norm(v-1),np.linalg.norm(aa),places=6)
            self.assertAlmostEqual(float(np.dot(v-1,aa)/np.dot(aa,aa)),np.sqrt(1-h.RHO**2),places=6)
        l,r,active=h.matched_pair(a,np.ones(len(a)),p)
        self.assertFalse(active);np.testing.assert_array_equal(l,a);np.testing.assert_array_equal(r,a)

    def test_near_collinear_repair_preserves_guards(self):
        a=np.array([0.7337261438369751,1.2385339736938477,0.9834622740745544,0.9463884234428406,0.8100938200950623,1.3330730199813843,0.9547224044799805],np.float32)
        credit=np.array([0.7337261437941424,1.2385339736586343,0.9834622741277853,0.946388423479385,0.8100938201363355,1.3330730200244665,0.9547224046941453])
        order=np.array([0,5,4,1,2,6,3])
        p,q,_=h.matched_pair(a,credit,order)
        self.assertFalse(h.delivery_error(a,p,q,False)[2])
        p,q,active,repaired,error,mean=h.checked_pair(a,credit,order,False)
        self.assertTrue(repaired);self.assertFalse(active)
        self.assertLessEqual(error,1e-6);self.assertLessEqual(mean,1e-6)
        np.testing.assert_array_equal(p,a);np.testing.assert_array_equal(q,a)

    def test_valid_legacy_delivery_is_bit_identical(self):
        rng=np.random.default_rng(55)
        for _ in range(50):
            v=rng.normal(size=20);v-=v.mean();v*=.2/np.sqrt(np.mean(v*v))
            a=(1+v).astype(np.float32);c=rng.normal(size=20);order=rng.permutation(20)
            p,q,_=h.matched_pair(a,c,order)
            for shuffled in (False,True):
                if h.delivery_error(a,p,q,shuffled)[2]:
                    x,y,active,repaired,_,_=h.checked_pair(a,c,order,shuffled)
                    self.assertFalse(repaired)
                    np.testing.assert_array_equal(x,p);np.testing.assert_array_equal(y,q)

    def test_migrate_old_receipts_and_epoch(self):
        with TemporaryDirectory() as tmp:
            old=Path(tmp)/"old";new=Path(tmp)/"new";old.mkdir();new.mkdir()
            expected=[{"pairs":1} for _ in range(120)]
            old_d={"source":{"experiments/attention_shapley_hybrid.py":h.V1_RUNNER_SHA256},"seed":2030}
            h.write(old/"declaration.json",old_d)
            d={"source":{"experiments/attention_shapley_hybrid.py":"new"},"seed":2030}
            old_token=h.recovery_declaration(old,d)
            with self.assertRaises(ValueError):h.recovery_declaration(old,dict(d,seed=42))
            h.write(old/"expected_workload.json",expected)
            row=dict(arm="uniform",declaration_sha256=old_token,audit=expected,metric_split="inner_validation",
                metrics=dict(ndcg=.15,recall=.2,coverage=.5,diversity=.7,contextual_relevance=.6),
                route="loss",weighted_pair_fraction=0,refresh_stats=[dict(epoch=e,graph_weight_rms=0,weight_rms=0) for e in range(0,120,20)])
            h.write(old/"uniform.json",row)
            hist=[[e,{},dict(graph_weight_rms=0,hybrid_max_user_rms_error=1e-9,hybrid_max_mean_error=1e-9,hybrid_rho=.25)] for e in (0,20,40)]
            ec.save(old/"hybrid_banzhaf_epoch.npz",dict(epoch=60,route="loss",ledger=expected[:60],
                counts=[1]*60,weighted_counts=[1]*60,refresh_history=hist),dict(weights=np.ones(3,np.float32)))
            result=h.recover_v1(old,new,old_token,"new",expected,3)
            self.assertEqual(result["banzhaf_checkpoint"]["epoch"],60)
            copied=json.loads((new/"uniform.json").read_text())
            self.assertEqual(copied["declaration_sha256"],"new")
            self.assertEqual(copied["reused_v1_sha256"],h.digest(old/"uniform.json"))
            self.assertEqual(h.digest(old/"hybrid_banzhaf_epoch.npz"),h.digest(new/"hybrid_banzhaf_epoch.npz"))
            self.assertEqual(result,h.recover_v1(old,new,old_token,"new",expected,3))
            self.assertEqual(json.loads((old/"uniform.json").read_text())["declaration_sha256"],old_token)

    def test_full_refresher_match_and_resume(self):
        rng=np.random.default_rng(42)
        train=sparse.csr_matrix((np.ones(8*12,np.float32),
          (np.repeat(np.arange(8),12),np.concatenate([rng.choice(40,12,False) for _ in range(8)]))),shape=(8,40))
        ctx=rng.random((40,5)).astype("f")
        cfg=tr.RefreshConfig(every_epochs=1,credit_workers=1,permutations=10,weight_spread=.2)
        plain=tr.EdgeRefresher(train,ctx,cfg)
        left=h.HybridRefresher(train,ctx,cfg,"hybrid_shapley")
        right=h.HybridRefresher(train,ctx,cfg,"hybrid_fixed_shuffle")
        a=np.ones(train.nnz,np.float32);b=a.copy();c=a.copy()
        for epoch in range(4):
            factors=rng.normal(size=(40,8)).astype("f")
            plain.update(None,a,"attention",2030,epoch)
            left.update(factors,b,"shapley",2030,epoch)
            right.update(factors,c,"shapley",2030,epoch)
            for u,idx in left.upos.items():
                self.assertAlmostEqual(float(np.linalg.norm(a[idx]-1)),float(np.linalg.norm(b[idx]-1)),places=6)
                self.assertAlmostEqual(float(np.linalg.norm(a[idx]-1)),float(np.linalg.norm(c[idx]-1)),places=6)
            self.assertEqual(left.delivery_stats["hybrid_position_difference_edges"],right.delivery_stats["hybrid_position_difference_edges"])
            self.assertGreater(left.delivery_stats["hybrid_position_difference_edges"],0)
            self.assertFalse(np.allclose(b,c))
            if epoch==2:
                restored=h.HybridRefresher(train,ctx,cfg,"hybrid_shapley")
                z=np.ones_like(b);restored.update(factors,z,"shapley",2030,epoch)
                np.testing.assert_array_equal(b,z)

    def test_gate(self):
        def row(n,c=.6):return {"metrics":dict(ndcg=n,recall=.25,coverage=c,diversity=.75)}
        rows={arm:row(.15) for arm in h.NATIVE}
        rows["hybrid_shapley"]=row(.153)
        self.assertTrue(h.gate(rows)["advance"])
        rows["hybrid_fixed_shuffle"]=row(.154)
        self.assertFalse(h.gate(rows)["advance"])
        rows["hybrid_fixed_shuffle"]=row(.15)
        rows["loss_attention"]=row(.152)
        self.assertFalse(h.gate(rows)["advance"])
        rows["loss_attention"]=row(.15)
        rows["hybrid_shapley"]=row(.153,.55)
        self.assertFalse(h.gate(rows)["advance"])

    def test_cross_arm_rms_gate(self):
        rows={arm:{"refresh_stats":[{"weight_rms":.18}]} for arm in h.NATIVE}
        self.assertEqual(h.matched_between_arms(rows),0)
        rows["hybrid_fixed_shuffle"]["refresh_stats"][0]["weight_rms"]=.19
        with self.assertRaises(ValueError):h.matched_between_arms(rows)


if __name__=="__main__":unittest.main()
