import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import numpy as np
from scipy import sparse
from experiments import historical_fusion_recovery as f
from dyhucog.native.training import Factors
from dyhucog.native.evaluate import evaluate


class FusionScreen(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        rows=[rng.choice(40,8,False) for _ in range(6)]
        self.train=sparse.csr_matrix((np.ones(36,np.float32),(np.repeat(np.arange(6),6),np.concatenate([r[:6] for r in rows]))),shape=(6,40))
        self.val=sparse.csr_matrix((np.ones(12,np.float32),(np.repeat(np.arange(6),2),np.concatenate([r[6:] for r in rows]))),shape=(6,40))
        self.ctx=rng.random((40,5)).astype("f")
        self.arrays=dict(U=rng.normal(size=(6,8)).astype("f"),I=rng.normal(size=(40,8)).astype("f"))
        self.bank=f.Bank(self.train,self.ctx)
    def test_user_split_and_mask(self):
        a,b=f.split_users(self.train,self.val)
        self.assertEqual(len(set(a)&set(b)),0)
        self.assertEqual(sorted([*a,*b]),list(range(6)))
        mask=f.eligible_mask(self.train,a)
        r=f.rank_top20(np.ones(mask.shape),mask)
        for j,u in enumerate(a):
            np.testing.assert_array_equal(r[j],np.flatnonzero(mask[j])[:20])
    def test_raw_metrics_match_native_evaluator(self):
        raw=f.panel_scores(self.bank,self.val,np.arange(6),self.arrays,[f.GRID[0]])[0]
        ref=evaluate(Factors(self.arrays["U"],self.arrays["I"]),self.train,sparse.csr_matrix(self.train.shape),self.val,context=self.ctx)
        for k in ("ndcg","recall","coverage","diversity"):
            self.assertAlmostEqual(raw[k],ref[k],places=6)
    def test_score_normalization(self):
        mask=f.eligible_mask(self.train,np.arange(6))
        a=f.score_factors(self.arrays,np.arange(6))
        np.testing.assert_allclose(f.normalize(a,mask),f.normalize(a*3+2,mask),atol=1e-6)
        rows=f.panel_scores(self.bank,self.val,np.arange(6),self.arrays,f.GRID)
        self.assertEqual(len(rows),len(f.GRID))
        self.assertTrue(all(0<=r["ndcg"]<=1 and 0<=r["coverage"]<=1 for r in rows))
    def test_selection_and_gate(self):
        def row(ndcg,coverage=.6):
            return dict(ndcg=ndcg,recall=.5,coverage=coverage,diversity=.7)
        self.assertEqual(f.choose([row(.3),row(.4,.4),row(.31)]),2)
        results={k:dict(selected_index=1,assessment={0:row(.3),1:row(.34 if k=="shapley" else .31)}) for k in (*f.NATIVE,"baseline_mf")}
        self.assertTrue(f.summarize(results,1,.32)["advance"])
        self.assertFalse(f.summarize(results,1,.35)["advance"])
        results["fixed_shuffle"]["assessment"][1]=row(.35)
        self.assertFalse(f.summarize(results,1,.32)["advance"])

    def test_ease_matches_reference_inverse(self):
        gram=(self.train.T@self.train).toarray().astype(np.float64)
        gram.flat[::len(gram)+1]+=300.
        ref=np.linalg.inv(gram)
        expected=(-ref/np.diag(ref)[None,:]).astype(np.float32)
        np.fill_diagonal(expected,0.)
        np.testing.assert_allclose(self.bank.ease,expected,rtol=1e-6,atol=1e-9)
        self.assertLess(self.bank.ease_residual,1e-7)

    def test_ease_rejects_non_spd_and_asymmetry(self):
        from experiments.historical_fusion_ease import inverse_spd
        with self.assertRaisesRegex(ValueError,"symmetric"):
            inverse_spd(np.array([[1.,2.],[3.,1.]]),threads=1)
        with self.assertRaises(subprocess.CalledProcessError):
            inverse_spd(np.array([[1.,2.],[2.,1.]]),threads=1)

    def test_worker_isolation_receipt_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            args=SimpleNamespace(output=out,threads=4,data=out/"archive",assignment_dir=out/"assignments")
            expected=[{"pairs":12}]
            def fit(command,check):
                self.assertIn("experiments.historical_fusion_worker",command)
                self.assertIn("uniform",command)
                self.assertTrue(check)
                path=out/"uniform_factors.npz"
                np.savez_compressed(path,**self.arrays)
                f.write(out/"uniform_fit.json",dict(arm="uniform",audit=expected,
                       factor_sha256=f.digest(path)))
            with patch.object(f.subprocess,"run",side_effect=fit) as sub:
                arrays,_=f.isolated_fit("uniform",args,expected)
                np.testing.assert_array_equal(arrays["U"],self.arrays["U"])
                f.isolated_fit("uniform",args,expected)
                self.assertEqual(sub.call_count,1)
            with (out/"uniform_factors.npz").open("ab") as stream:stream.write(b"bad")
            with self.assertRaisesRegex(ValueError,"Invalid fit receipt"):
                f.isolated_fit("uniform",args,expected)

    def test_failed_worker_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),threads=4,data="data",assignment_dir="assignments")
            with patch.object(f.subprocess,"run",side_effect=subprocess.CalledProcessError(-11,["worker"])):
                with self.assertRaises(subprocess.CalledProcessError):
                    f.isolated_fit("uniform",args,[])
            self.assertFalse((args.output/"uniform_fit.json").exists())
            with patch.object(f.subprocess,"run"):
                with self.assertRaisesRegex(ValueError,"without a fit receipt"):
                    f.isolated_fit("uniform",args,[])

    def test_gpu_probe_requires_one_device(self):
        with patch.object(f.subprocess,"check_output",return_value='{"tf":"2.18.0","gpu":["NVIDIA A10"]}\n'):
            self.assertEqual(f.gpu_probe(4)["gpu"],["NVIDIA A10"])
        with patch.object(f.subprocess,"check_output",return_value='{"tf":"2.18.0","gpu":[]}\n'):
            with self.assertRaisesRegex(ValueError,"Expected one GPU"):
                f.gpu_probe(4)


if __name__=="__main__":unittest.main()
