import unittest
import numpy as np
from experiments import native_loss_recovery as r
from dyhucog.native import training as tr


class NativeLossRecovery(unittest.TestCase):
    def test_graph_routes(self):
        base=np.array([.2,.3,.7],np.float32)
        w=np.array([.6,1.4,.8],np.float32)
        np.testing.assert_array_equal(tr.delivered_graph(base,w),base*w)
        np.testing.assert_array_equal(tr.delivered_graph(base,w,"loss"),base)
        np.testing.assert_array_equal(tr.delivered_graph(base,np.ones_like(w),"joint"),base)
        with self.assertRaises(ValueError):tr.delivered_graph(base,w,"unknown")

    def test_frozen_config(self):
        cfg,refresh=r.configuration()
        self.assertEqual((cfg.seed,cfg.epochs,cfg.learning_rate),(2027,120,.004))
        self.assertEqual((refresh.every_epochs,refresh.permutations,refresh.weight_spread,refresh.ema),(20,50,.2,.5))
        self.assertTrue(refresh.loss_weighting)
        self.assertTrue(refresh.full_history)

    def test_gate(self):
        def row(n,coverage=.6):
            return {"metrics":dict(ndcg=n,recall=.3,coverage=coverage,diversity=.75)}
        rows={k:row(.15) for k in r.NATIVE}
        rows["loss_shapley"]=row(.153)
        self.assertTrue(r.gate(rows)["advance"])
        rows["loss_fixed_shuffle"]=row(.154)
        self.assertFalse(r.gate(rows)["advance"])
        rows["loss_fixed_shuffle"]=row(.15)
        rows["loss_shapley"]=row(.153,.55)
        self.assertFalse(r.gate(rows)["advance"])

    def test_receipt_rejects_non_neutral_graph(self):
        row=dict(arm="loss_shapley",declaration_sha256="a",audit=[],metric_split="inner_validation",
            metrics=dict(ndcg=.15,recall=.2,coverage=.5,diversity=.7,contextual_relevance=.6),
            route="loss",weighted_pair_fraction=.5,refresh_stats=[
                dict(epoch=e,graph_weight_rms=0.,weight_rms=.2,credited_edges=10,eligible_edges=10) for e in range(0,120,20)
            ])
        r.validate(row,"loss_shapley",[],"a")
        row["refresh_stats"][0]["graph_weight_rms"]=.2
        with self.assertRaisesRegex(ValueError,"graph was changed"):r.validate(row,"loss_shapley",[],"a")


if __name__=="__main__":unittest.main()
