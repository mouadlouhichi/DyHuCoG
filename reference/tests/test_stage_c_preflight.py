import tempfile
import unittest
from pathlib import Path
from experiments.stage_c_preflight import (command,expected_models,inspect,prepare_approval,check_approval,
    project,write,digest,ORDER,STAGES,MATCHED)


class StageCWorkflow(unittest.TestCase):
    def test_locked_commands(self):
        for dataset,assignment in (("ml1m","assign"),("amazon",None)):
            for stage in ORDER:
                args=command("python",dataset,stage,"archive","out",assignment)
                self.assertIn("--stage-c",args)
                self.assertEqual(args[args.index("--epochs")+1],str(STAGES[stage][0]))
                self.assertEqual(args[args.index("--seeds")+1],"42" if stage=="campaign" else "2024")
            self.assertEqual(len(expected_models(dataset,"preflight")),23 if dataset=="ml1m" else 22)
        with self.assertRaises(ValueError):command("python","amazon","confirmation","archive","out")
        with self.assertRaises(ValueError):command("python","ml1m","preflight","archive","out")
    def fixture(self,root,stage):
        out=root/stage;out.mkdir()
        names=expected_models("amazon",stage)
        epochs,refresh=STAGES[stage]
        decl=dict(dataset="amazon",mode=stage,metric_split="validation",seeds=[2024],epochs=epochs,
             refresh_every=refresh,split="split",protocol_lock={"tuning_split":"split","reference_counts":[1,1,1]},
             source={"x":"y"},environment={"gpu":"A10"},stage_c_matched_controls={"frozen":"initial"},
             protocol_statistics={"test_users":1,"validation_users":1},
             native=[k for k in names if not k.startswith("baseline_")],components=[],
             baseline=[k[9:] for k in names if k.startswith("baseline_")])
        if stage=="validation120":
            decl.update(diagnostic_sha256=digest(root/"diagnostic"/"summary.json"),frozen={"native_lr":.001})
        write(out/"declaration.json",decl)
        folder=out/"2024";folder.mkdir()
        ledger=[{"epoch":x} for x in range(epochs)]
        write(folder/"expected_workload.json",ledger)
        for k in names:
            row=dict(metric_split="validation",audit=ledger,ndcg=.1,recall=.2,coverage=.3,diversity=.4,
                     fit_seconds=2.,evaluation_seconds=1.)
            if k in MATCHED:row.update(refresh_stats=[dict(epoch=e,credited_edges=2,eligible_edges=2)
                     for e in range(0,epochs,refresh)],weighted_pairs=[1]*epochs)
            write(folder/(k+".json"),row)
        summary=dict(mode=stage,metric_split="validation",complete=True)
        if stage=="diagnostic":
            write(out/"frozen_config.json",{"native_lr":.001})
            summary["frozen_sha256"]=digest(out/"frozen_config.json")
        write(out/"summary.json",summary)
        write(root/(stage+"_elapsed.json"),{"seconds":60})
        return out
    def test_receipt_guards_and_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertFalse(inspect(root/"baseline_check","amazon","baseline_check")["complete"])
            for stage in ORDER[:-1]:self.fixture(root,stage)
            self.assertTrue(project(root,"amazon")["within_budget"])
            d=digest(root/"diagnostic"/"summary.json")
            v=digest(root/"validation120"/"summary.json")
            with self.assertRaises(ValueError):prepare_approval(root,"amazon","",d,v)
            with self.assertRaises(ValueError):prepare_approval(root,"amazon","review","wrong",v)
            approval=prepare_approval(root,"amazon","reviewed all curves",d,v)
            check_approval(root,"amazon",approval)
            write(root/"validation120_elapsed.json",{"seconds":50*3600})
            with self.assertRaises(ValueError):check_approval(root,"amazon",approval)
    def test_no_false_completion_or_test_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=self.fixture(root,"preflight")
            self.assertTrue(inspect(out,"amazon","preflight")["complete"])
            (out/"2024/frozen_shapley.json").unlink()
            with self.assertRaises(ValueError):inspect(out,"amazon","preflight")
