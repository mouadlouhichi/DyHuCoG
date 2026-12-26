"""Import completed seed-2024 validation fits from the audited exact-runtime release."""
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

OLD = "6222cad6292302168e9183b64ae9c8abb94ea0ae"
RETRAIN = ("lightgcn", "hccf")
STAGES = {"baseline_check": 10, "preflight": 2, "diagnostic": 40}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, detail):
    if not condition:
        raise ValueError("Selective reuse rejected: " + detail)


def old_declaration(current):
    d = json.loads(json.dumps(current))
    require(d["mode"] in STAGES and d["epochs"] == STAGES[d["mode"]]
            and d["seeds"] == [2024] and d["metric_split"] == "validation", "stage")
    d["source"].pop("reuse.py", None)
    d["source"].update({"experiment.py": "21e062b730ba612b6072459bbec0a901e6b73a8fd40241efe8f8c97b49911a90",
                        "native/baselines.py": "de7f4a9a74b5b76c344d8da69642d3eb0a0141eb2bd49370a1c60b0c2d4827ad"})
    if d["mode"] == "baseline_check":
        d["baseline"] = [b for b in d["baseline"] if b not in RETRAIN]
        for key in ("baseline_grids", "full_tuning_grids"):
            for b in RETRAIN:
                del d[key][b]
    else:
        grid = [dict(learning_rate=lr, regularization=.0001, contrast_weight=w)
                for lr in (.001,.003) for w in (.05,.20)]
        d["full_tuning_grids"]["hccf"] = grid
        d["baseline_grids"]["hccf"] = grid if d["mode"] == "diagnostic" else grid[:1]
    return d


def migrate(old, out, current, ledger):
    stage = current["mode"]
    expected = old_declaration(current)
    dest = out/"2024"
    receipt = out/"reuse_receipt.json"
    # The seed directory is published in one rename, including its recovery receipt.
    if (dest/"reuse_manifest.json").exists():
        info = read(dest/"reuse_manifest.json")
        require(info["declaration_sha256"] == sha(out/"declaration.json"), "changed destination")
        for name, checksum in info["files"].items():
            require(sha(dest/name) == checksum, "changed imported file " + name)
        if receipt.exists():
            require(read(receipt) == info, "receipt mismatch")
        else:
            publish(receipt, info)
        return
    if old is None:
        require(not receipt.exists(), "missing imported files")
        return
    require(not dest.exists() and not receipt.exists(), "use an empty stage or resume existing fits")
    old = Path(old)
    require(not (old/"reuse_receipt.json").exists(), "nested imports")
    prior = read(old/"declaration.json")
    require(prior == expected, "incompatible " + ", ".join(k for k in sorted(set(prior)|set(expected))
            if prior.get(k) != expected.get(k)))
    summary = read(old/"summary.json")
    require(summary["complete"] and summary["mode"] == stage and summary["metric_split"] == "validation",
            "incomplete validation")
    src = old/"2024"
    require(read(src/"expected_workload.json") == ledger and len(ledger) == STAGES[stage], "pair ledger")
    timing = old.parent/(stage+"_session_timings.json")
    sessions = read(timing)
    require(sessions and all(t["mode"] == stage and math.isfinite(t["seconds"]) and t["seconds"] >= 0
                             for t in sessions), "timing")
    files = {}
    def add(name):
        p = src/name
        require(p.is_file() and not p.is_symlink(), "missing " + name)
        files[name] = sha(p)
    def row(name):
        add(name+".json")
        r = read(src/(name+".json"))
        require(r["metric_split"] == "validation" and r["audit"] == ledger and
                all(0 <= r[k] <= 1 for k in ("ndcg","recall")), name)
        return r
    metrics = summary["seed_metrics"][0]
    methods = current["native"] + current["components"] + [
        "baseline_"+b for b in current["baseline"] if b not in RETRAIN]
    if current["native"]:
        add("native_setup.json")
        scores = {}
        for arm in ("uniform","shapley"):
            scores[arm] = []
            for k, lr in enumerate(current["native_lrs"]):
                name = f"{arm}_lr{k}"
                r = row(name)
                fp = name+"_factors.npz"
                add(fp)
                require(files[fp] == r["factor_sha256"] and r["learning_rate"] == lr, name)
                scores[arm].append(r["ndcg"])
        best = max(range(len(scores["uniform"])), key=scores["uniform"].__getitem__)
    for name in methods:
        r = row(name)
        require(all(metrics[name][k] == r[k] for k in ("ndcg","recall")), "summary " + name)
        if name.startswith("baseline_"):
            trials = r["trials"]
            grid = current["baseline_grids"][name[9:]]
            require([t["params"] for t in trials] == grid and all(t["audit"] == ledger for t in trials), name)
            winner = max(range(len(grid)), key=lambda i: trials[i]["val_ndcg"])
            require(winner == r["selected_trial"] and grid[winner] == r["selected_hyperparameters"]
                    and trials[winner]["val_ndcg"] == r["ndcg"], "selection " + name)
        else:
            require(r["learning_rate"] == current["native_lrs"][best], "shared LR")
            if name in scores:
                require(r["selected_trial"] == best and scores[name][best] == r["ndcg"], name)
    info = dict(prior_revision=OLD, prior_source=prior["source"], prior_declaration_sha256=sha(old/"declaration.json"),
                prior_summary_sha256=sha(old/"summary.json"), declaration_sha256=sha(out/"declaration.json"),
                prior_sessions=sessions, prior_seconds=sum(t["seconds"] for t in sessions),
                imported=methods, retrained=list(RETRAIN), files=files)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        folder = Path(temp)/"2024"
        folder.mkdir()
        for name, checksum in files.items():
            shutil.copyfile(src/name,folder/name)
            require(sha(folder/name) == checksum, "copy " + name)
        publish(folder/"reuse_manifest.json", info)
        folder.rename(dest)
    publish(receipt,info)
    print("Verified and imported", methods, "Refitting", RETRAIN, flush=True)


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)
