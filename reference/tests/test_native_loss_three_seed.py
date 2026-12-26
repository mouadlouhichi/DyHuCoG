import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments import native_loss_recovery as r
from experiments import native_loss_three_seed as e


def rows(gain=.003,shuffle=.0015,joint=.002,coverage=.6):
    def row(ndcg,c=.6):
        return {"metrics":dict(ndcg=ndcg,recall=.3,coverage=c,diversity=.7,contextual_relevance=.6)}
    data={arm:row(.15) for arm in r.NATIVE}
    data["loss_shapley"]=row(.15+gain,coverage)
    data["loss_fixed_shuffle"]=row(.15+gain-shuffle)
    data["joint_shapley"]=row(.15+gain-joint)
    return data


class Extension(unittest.TestCase):
    def test_seed_freezing(self):
        for seed in e.ALL_SEEDS:
            cfg,settings=r.configuration(seed)
            self.assertEqual((cfg.seed,cfg.epochs,cfg.learning_rate),(seed,120,.004))
            self.assertEqual((settings.every_epochs,settings.weight_spread,settings.ema),(20,.2,.5))
        with self.assertRaises(ValueError):r.configuration(2030)

    def test_selected_pilot_cannot_rescue_new_failure(self):
        rec={2027:rows(.02),2028:rows(.001),2029:rows(.001)}
        s=e.summarize(rec)
        self.assertGreater(s["all_seed_contrasts"]["uniform"]["ndcg"]["mean"],.002)
        self.assertFalse(s["advance"])
        self.assertEqual(s["new_seed_contrasts"]["uniform"]["ndcg"]["n"],2)
        self.assertEqual(s["all_seed_contrasts"]["uniform"]["ndcg"]["n"],3)

    def test_gate_requires_two_positive_replicates(self):
        rec={2027:rows(),2028:rows(.0035),2029:rows(.0025)}
        self.assertTrue(e.summarize(rec)["advance"])
        rec[2029]=rows(.0025,shuffle=-.001)
        self.assertFalse(e.summarize(rec)["advance"])
        rec[2029]=rows(.0025,coverage=.55)
        self.assertFalse(e.summarize(rec)["advance"])

    def test_missing_seed_or_arm_fails(self):
        rec={2027:rows(),2028:rows()}
        with self.assertRaises(ValueError):e.summarize(rec)
        rec[2029]=rows()
        rec[2029].pop("loss_fixed_shuffle")
        with self.assertRaises(ValueError):e.summarize(rec)

    def test_pilot_blob_hash_and_rejection(self):
        self.assertEqual(e.git_blob_sha(b""),"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"pilot.json";p.write_text("{}")
            with self.assertRaisesRegex(ValueError,"report was changed"):e.checked_pilot(p,None)


if __name__=="__main__":unittest.main()
