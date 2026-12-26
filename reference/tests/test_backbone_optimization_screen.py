import unittest
import importlib.util
from types import SimpleNamespace
import numpy as np
from experiments import backbone_optimization_screen as x
from experiments import combined_rerank as rr
from dyhucog.native import training as tr

class Optimization(unittest.TestCase):
    def test_configuration_isolation(self):
        c,o=x.config("attention",.002,120)
        self.assertEqual((c.decay,o.rank,o.sampled_regularization,o.contrast_weight),(.96,"hinge",False,0))
        c,o=x.config("constant",.002,120)
        self.assertEqual(c.decay,1)
        self.assertEqual(o.rank,"hinge")
        c,o=x.config("combined",.004,120)
        self.assertEqual((c.decay,o.rank,o.sampled_regularization,o.contrast_weight),(1,"bpr",True,.001))
        self.assertEqual(x.POLICY,rr.V17_POLICY)
        self.assertTrue(all(len(r)==2 for r in x.RATES.values()))
        with self.assertRaises(ValueError):tr.BackboneOptimization(rank="unknown")

    def test_validation_only_partition(self):
        a,b,c=x.data(SimpleNamespace(synthetic=True))
        self.assertEqual((a.multiply(b)).nnz,0)
        np.testing.assert_array_equal(x.data(SimpleNamespace(synthetic=True))[0].indices,a.indices)

    def test_gate(self):
        def m(n):return dict(ndcg=n,recall=.20,coverage=.45,ild=.7,history_ild=.8)
        rows={"attention":dict(raw=m(.15),shapley=m(.152)),
              "simgcl":dict(raw=m(.155),shapley=m(.157)),
              "combined":dict(raw=m(.16),shapley=m(.163))}
        controls={r:m(.161) for r in rr.CONTROLS}
        self.assertTrue(x.gate(rows,"combined",controls)["advance"])
        rows["combined"]["shapley"]["history_ild"]=.79
        self.assertFalse(x.gate(rows,"combined",controls)["advance"])
        rows["combined"]["shapley"]["history_ild"]=.8
        controls["shuffle"]["ndcg"]=.17
        self.assertFalse(x.gate(rows,"combined",controls)["advance"])

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"),"TensorFlow not installed")
    def test_real_graph_update_all_objectives(self):
        from scipy import sparse
        from tensorflow import compat
        tf=compat.v1
        rng=np.random.default_rng(33)
        train=sparse.csr_matrix((np.ones(6*8,np.float32),(np.repeat(np.arange(6),8),
              np.concatenate([rng.choice(32,8,replace=False) for _ in range(6)]))),shape=(6,32))
        for arm in x.NATIVE:
            cfg,opts=x.config(arm,.002,4)
            from dataclasses import replace
            cfg=replace(cfg,embedding_size=8,hyperedges=8,propagation_layers=1,hypergraph_steps=1,batch_size=4)
            with tf.Graph().as_default():
                tf.set_random_seed(cfg.seed)
                raw=rng.random((32,3)).astype("f")
                features=tf.constant(tr.row_normalize(raw))
                profiles=tf.constant(tr.row_normalize(train@raw))
                model=tr.TrainingProjection(tf,train,cfg,features,profiles,tr.RefreshConfig(),
                    optimization=None if arm=="attention" else opts)
                from dyhucog.native.catalogue import normalized_edges
                idx,base,_=normalized_edges(train);rev=np.lexsort((idx[:,0],idx[:,1]))
                with tf.Session() as sess:
                    sess.run(tf.global_variables_initializer())
                    feed={model.edge_values:base,model.reverse_values:base[rev],
                        model.users:[0,1,0,1],model.items:[0,1,2,3],
                        model.keep:1.,model.pair_weights:[1.,1.],model.rng_step:1}
                    loss,_=sess.run([model.loss,model.update],feed)
                    self.assertTrue(np.isfinite(loss),arm)

if __name__=="__main__":unittest.main()
