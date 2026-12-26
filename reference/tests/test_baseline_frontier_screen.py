import unittest
from types import SimpleNamespace
import numpy as np
from experiments import baseline_frontier_screen as x
from experiments import combined_rerank as rr
from experiments import attention_shapley_slate as ex


def m(n):
    return dict(ndcg=n,recall=.25,coverage=.50,ild=.70,history_ild=.80)


def result(n, gain=.003):
    return dict(raw=m(n),shapley=m(n+gain))


class Frontier(unittest.TestCase):
    def test_budget_and_baseline_set(self):
        self.assertEqual(set(x.ARMS[1:]),set(ex.BASELINES))
        self.assertEqual(len(x.ARMS),11)
        self.assertEqual(len(x.FRONTIER),3)
        self.assertEqual(len(x.REMAINING),7)
        self.assertEqual(x.SCHEDULE,tuple(range(20,241,20)))
        for arm in x.ARMS:
            self.assertEqual(len(x.RECIPES[arm]),4)
            for i,r in enumerate(x.RECIPES[arm]):
                c=x.config(arm,i,240)
                self.assertEqual((c.seed,c.epochs,c.learning_rate,c.decay),
                                 (x.SEED,240,r["lr"],r["decay"]))
        self.assertEqual(x.POLICY,rr.V17_POLICY)
        self.assertNotEqual(x.SPLIT,9321)

    def test_partition_disjoint_and_deterministic(self):
        args=SimpleNamespace(synthetic=True)
        a,b,c=x.data(args)
        self.assertEqual(a.multiply(b).nnz,0)
        np.testing.assert_array_equal(x.data(args)[0].indices,a.indices)

    def test_partial_cannot_claim_ten(self):
        rows={x.MODEL:result(.2),**{b:result(.17) for b in x.FRONTIER}}
        controls={r:m(.201) for r in rr.CONTROLS}
        d=x.gate(rows,controls)
        self.assertTrue(d["frontier_pass"])
        self.assertEqual(d["baseline_evaluated"],3)
        self.assertEqual(len(d["not_evaluated"]),7)
        self.assertFalse(d["advance"])
        rows["simgcl"]=result(.199,.01)
        self.assertFalse(x.gate(rows,controls)["frontier_pass"])

    def test_ten_and_shapley_independent_gates(self):
        rows={x.MODEL:result(.2),**{b:result(.17) for b in ex.BASELINES}}
        controls={r:m(.201) for r in rr.CONTROLS}
        self.assertTrue(x.gate(rows,controls)["advance"])
        controls.pop("shuffle")
        self.assertFalse(x.gate(rows,controls)["advance"])
        controls["shuffle"]=m(.204)
        self.assertFalse(x.gate(rows,controls)["checks"]["shapley_specific"])
        controls["shuffle"]=m(.201)
        rows[x.MODEL]["shapley"]["history_ild"]=.79
        self.assertFalse(x.gate(rows,controls)["checks"]["quality_retained"])
        rows[x.MODEL]=result(.2,.0009)
        self.assertFalse(x.gate(rows,controls)["checks"]["shapley_margin"])

if __name__=="__main__":unittest.main()
