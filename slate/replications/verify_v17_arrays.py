"""Verify archived V17 arrays without model training or releasing user-level data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrays", type=Path, help="Directory containing the two original NPZ files")
    parser.add_argument("--metadata", type=Path, default=Path(__file__).resolve().parents[2] / "results/v17/replay")
    args = parser.parse_args()
    lock = json.loads((args.metadata / "lock.json").read_text())
    result = json.loads((args.metadata / "result.json").read_text())
    receipt = json.loads((args.metadata.parent / "array_audit.json").read_text())
    slates = args.arrays / "locked_slates.npz"
    paired = args.arrays / "paired_ndcg.npz"
    if sha(slates) != lock["sha256"] or sha(paired) != receipt["paired_ndcg_sha256"]:
        raise ValueError("Archived array hash mismatch")
    with np.load(slates, allow_pickle=False) as s, np.load(paired, allow_pickle=False) as p:
        methods = set(s.files)
        if methods != set(p.files) - {"users"} or methods != set(result["metrics"]):
            raise ValueError("Method mismatch")
        users = p["users"]
        if users.ndim != 1 or len(np.unique(users)) != len(users):
            raise ValueError("User IDs are not unique")
        for k in methods:
            if s[k].shape != (len(users), 20) or p[k].shape != users.shape:
                raise ValueError("Array shape mismatch: " + k)
            if not (np.issubdtype(s[k].dtype, np.integer) and np.all(s[k] >= 0)
                    and np.all(np.diff(np.sort(s[k], axis=1), axis=1) > 0)
                    and np.isfinite(p[k]).all() and np.all((p[k] >= 0) & (p[k] <= 1))):
                raise ValueError("Invalid data: " + k)
            if not np.isclose(p[k].mean(), result["metrics"][k]["ndcg"], rtol=0, atol=1e-12):
                raise ValueError("NDCG mean mismatch: " + k)
        contrasts = {}
        for k in ("uniform", "matched_tuned_banzhaf", "transfer_banzhaf"):
            d = p["shapley"] - p[k]
            ci = stats.t.interval(.95, len(d)-1, loc=d.mean(), scale=stats.sem(d))
            contrasts[k] = {"mean": float(d.mean()), "ci95": list(map(float, ci)),
                            "paired_t_p": float(stats.ttest_1samp(d, 0).pvalue)}
        print(json.dumps({"verified_methods": len(methods), "users": len(users),
                          "contrasts": contrasts, "scope": "historical validation, not training replay"}, indent=2))


if __name__ == "__main__":
    main()
