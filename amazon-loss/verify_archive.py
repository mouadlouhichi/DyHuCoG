"""Verify the archived Amazon loss-only experiment; never export user-level rows."""
import argparse
import hashlib
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(archive):
    root = Path(__file__).resolve().parent
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, "Corrupt ZIP"
        prefix = "amazon_loss_confirm_v1/"
        raw = lambda n: z.read(prefix + n)
        read = lambda n: json.loads(raw(n))
        d = read("declaration.json")
        assert raw("declaration.json") == (root.parent/"results/amazon-loss/declaration.json").read_bytes()
        assert d["seeds"] == list(range(42, 47)) and d["epochs"] == 120 and d["metric_split"] == "test"
        assert d["route"] == "loss only, unweighted normalized graph, no history transform"
        arms = list(d["arms"])
        assert set(arms) == {"uniform", "shapley", "shuffled_shapley", "attention", "degree", "random"}
        assert d["protocol_lock"]["reference_counts"] == [78578, 77801, 2240156, 320023, 640045, 77259]
        assert sha(raw("amazon_frozen_loss_confirm.py")) == d["runner"]
        assert all(sha((root/"dyhucog"/k).read_bytes()) == h for k,h in d["source"].items())
        assert all(sha(raw("tuning_"+k+".json")) == h for k,h in d["pilot"].items())
        modal = read("modal_check.json")
        assert modal["runner"] == d["runner"]
        env = json.dumps(modal["hardware"], sort_keys=True).encode()
        assert sha(env) == d["l4"], "Original environment fingerprint mismatch"
        manifest = sha(raw("declaration.json"))
        rows = {}
        receipt_hashes = {}
        users = None
        for seed in d["seeds"]:
            rows[seed] = {}
            end = read(f"{seed}/completed.json")
            exp = read(f"{seed}/expected_workload.json")
            assert end["seed"] == seed and len(exp) == 120 and set(end["hashes"]) == set(arms)
            receipt_hashes[str(seed)] = end["hashes"]
            for a in arms:
                b = raw(f"{seed}/{a}.json")
                assert sha(b) == end["hashes"][a]
                r = json.loads(b)
                assert (r["seed"], r["arm"], r["manifest"], r["metric_split"]) == (seed, a, manifest, "test")
                assert r["audit"] == exp and r["pairs"] == [v["pairs"] for v in exp]
                assert len(r["weighted_pairs"]) == 120
                assert [v["epoch"] for v in r["refresh_stats"]] == list(range(0, 120, 20))
                x = np.asarray(r["per_user"])
                assert x.shape == (77259, 4) and len(np.unique(x[:,0])) == 77259 and np.isfinite(x).all()
                np.testing.assert_allclose(x[:,1:].mean(axis=0), [r["recall"],r["ndcg"],r["diversity"]], rtol=0, atol=1e-12)
                if users is None: users = x[:,0].copy()
                else: np.testing.assert_array_equal(x[:,0],users)
                if a == "uniform":
                    assert sum(r["weighted_pairs"]) == 0
                else: assert sum(r["weighted_pairs"]) > 0
                if a == "shapley":
                    assert r["refresh_stats"][-1]["credited_edges"] == r["refresh_stats"][-1]["eligible_edges"] == 2240150
                rows[seed][a] = {m: r[m] for m in ("ndcg","recall","coverage","diversity","contextual_relevance","fit_seconds","evaluation_seconds","credit_seconds")}
        saved = read("summary.json")
        assert saved["complete"] and saved["seeds"] == d["seeds"]
        means = {a:{m:float(np.mean([rows[i][a][m] for i in d["seeds"]])) for m in rows[42][a]} for a in arms}
        for a in arms:
            for m in ("ndcg","recall","coverage","diversity","contextual_relevance"):
                np.testing.assert_allclose(means[a][m],saved["mean_sd"][a][m]["mean"],rtol=0,atol=1e-12)
        contrasts = {}
        for m in ("ndcg","recall"):
            tests = {}
            for a in arms:
                if a == "shapley": continue
                x = np.array([rows[i]["shapley"][m] for i in d["seeds"]])
                y = np.array([rows[i][a][m] for i in d["seeds"]])
                delta = x-y
                ci = list(map(float,t.interval(.95,4,loc=delta.mean(),scale=delta.std(ddof=1)/np.sqrt(5))))
                p = float(ttest_rel(x,y).pvalue)
                flip = sum(abs(np.mean(delta*np.array(s)))>=abs(delta.mean())-1e-15 for s in itertools.product([-1,1],repeat=5))/32
                tests[a] = dict(mean=float(delta.mean()),ci95=ci,p=p,positive=int(sum(delta>0)),exact_sign_flip_p=flip,deltas=delta.tolist())
            prev=0.
            for i,a in enumerate(sorted(tests,key=lambda a:tests[a]["p"])):
                prev=max(prev,min(1.,(len(tests)-i)*tests[a]["p"]))
                tests[a]["holm_p"]=prev
            for a,v in tests.items():
                old=saved["native_comparisons"][a][m]["seed"]
                for k in ("mean","ci95","p","holm_p","positive","exact_sign_flip_p"):
                    np.testing.assert_allclose(v[k],old[k],rtol=1e-9,atol=1e-12)
            contrasts[m]=tests
        return dict(scope="Archived Amazon loss-only five-seed test audit; no retraining", declaration_sha256=manifest, source_hashes_verified=len(d["source"]), runner_sha256=d["runner"], original_environment_sha256=sha(env), original_environment_recovery="Exact serialized modal_check hardware record", lightning_environment_sha256=sha(raw("lightning/l4_environment.json")), diagnostic_receipts_verified=len(d["pilot"]), fit_records_verified=len(arms)*len(d["seeds"]), evaluated_users=len(users), epochs_per_fit=120, fit_hashes=receipt_hashes, means=means, contrasts=contrasts, session=read("sessions.jsonl"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=verify(args.archive)
    text=json.dumps(result,indent=2)+"\n"
    if args.output: args.output.write_text(text)
    print(text)
