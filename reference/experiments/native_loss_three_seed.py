"""Fixed two-seed extension of a selected pilot. Validation only, no new tuning."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from dyhucog.data import fingerprint
from dyhucog.experiment import digest, expected_ledger, paired, write
from experiments import native_loss_recovery as r

PILOT_COMMIT="f0bb5d382376c60de0cc35c076958b23f9a867de"
PILOT_BLOB="ad46d024cda52df9d4e482e0dc077c77313f5ece"
PILOT_DECLARATION="2d22bb0ae759bc097ede017aff61b179c5aaeb502574b6604142091395daa0f4"
PILOT_SEED=2027
NEW_SEEDS=(2028,2029)
ALL_SEEDS=(PILOT_SEED,*NEW_SEEDS)
METRICS=("ndcg","recall","coverage","diversity","contextual_relevance")
PRIMARY=("uniform","loss_fixed_shuffle","joint_shapley")
STOP=("Further study only if both newly run seeds are individually positive against Uniform, fixed Shuffle and joint Shapley, "
      "their mean Uniform delta is >=0.002, and every new seed retains Recall, coverage and ILD within the original tolerances. "
      "The selected pilot is descriptive, not independent replication. No automatic further campaign.")


def git_blob_sha(data):
    return hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest()


def checked_pilot(path,train):
    payload=path.read_bytes()
    if git_blob_sha(payload)!=PILOT_BLOB:raise ValueError("Committed pilot report was changed")
    d=json.loads(payload)
    if (d["seed"],d["epochs"],d["metric_split"],d["official_test_evaluated"],d["complete"],d["declaration_sha256"])!=(PILOT_SEED,r.EPOCHS,"inner_validation",False,True,PILOT_DECLARATION):
        raise ValueError("Pilot identity mismatch")
    cfg,_=r.configuration(PILOT_SEED)
    expected=expected_ledger(train,cfg)
    rows={arm:d["results"][arm] for arm in r.NATIVE}
    for arm,row in rows.items():r.validate(row,arm,expected,PILOT_DECLARATION)
    if not r.gate(rows)["advance"]:raise ValueError("Pilot no longer passes recorded criteria")
    return rows


def summarize(records):
    if set(records)!=set(ALL_SEEDS):raise ValueError("Must complete every declared seed")
    for seed in ALL_SEEDS:
        if set(records[seed])!=set(r.NATIVE):raise ValueError("Incomplete native arms")
    def stats(seeds):
        out={}
        for arm in r.NATIVE:
            if arm=="loss_shapley":continue
            out[arm]={}
            for metric in METRICS:
                delta=[records[seed]["loss_shapley"]["metrics"][metric]-records[seed][arm]["metrics"][metric] for seed in seeds]
                out[arm][metric]=dict(values=delta,**paired(delta))
        return out
    new=stats(NEW_SEEDS);all_rows=stats(ALL_SEEDS)
    mean_metrics={arm:{m:float(np.mean([records[s][arm]["metrics"][m] for s in ALL_SEEDS])) for m in METRICS}
        for arm in r.NATIVE}
    new_quality={str(s):r.gate(records[s])["quality_retained"] for s in NEW_SEEDS}
    positive=all(all(v>0 for v in new[arm]["ndcg"]["values"]) for arm in PRIMARY)
    advance=bool(positive and new["uniform"]["ndcg"]["mean"]>=.002 and all(new_quality.values()))
    return dict(pilot_seed=PILOT_SEED,new_seeds=list(NEW_SEEDS),new_seed_contrasts=new,
                all_seed_contrasts=all_rows,all_seed_mean_metrics=mean_metrics,new_seed_quality=new_quality,
                advance=advance,stop_rule=STOP,confirmatory=False,
                scope="Seed replication on a previously used validation split. Selected pilot included for description only; n=2 new and n=3 combined are too small for reliable inference.")


def coordinator(args):
    identity=r.gpu_probe(4)
    train,val,ctx=r.prepare_data(args)
    pilot=checked_pilot(args.pilot,train)
    root=Path(__file__).resolve().parents[1]
    source={str(p.relative_to(root)):digest(p) for p in sorted((root/"dyhucog").rglob("*.py"))}
    for name in ("native_loss_three_seed.py","native_loss_recovery.py","native_loss_worker.py","historical_fusion_worker.py","historical_fusion_recovery.py","utility_decomposition_screen.py","candidate_a_confirmation.py"):
        source["experiments/"+name]=digest(root/"experiments"/name)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    d=dict(source=source,split=fingerprint(train,val,ctx),pilot_commit=PILOT_COMMIT,pilot_blob=PILOT_BLOB,
           pilot_declaration=PILOT_DECLARATION,seeds=list(ALL_SEEDS),new_seeds=list(NEW_SEEDS),
           epochs=r.EPOCHS,arms={k:list(v) for k,v in r.NATIVE.items()},stop_rule=STOP,tolerance=r.TOL,
           official_test_evaluated=False,threads=4,**identity)
    manifest=out/"extension_declaration.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=d:raise ValueError("Extension source or protocol mismatch")
    elif any(out.iterdir()):raise ValueError("Expected empty extension directory")
    else:write(manifest,d)
    records={PILOT_SEED:pilot}
    for seed in NEW_SEEDS:
        cfg,settings=r.configuration(seed)
        folder=out/str(seed);folder.mkdir(exist_ok=True)
        desc=dict(d,seed=seed,config=asdict(cfg),refresh=asdict(settings))
        p=folder/"declaration.json"
        if p.exists():
            if json.loads(p.read_text())!=desc:raise ValueError("Seed declaration mismatch")
        elif any(folder.iterdir()):raise ValueError("Expected empty seed directory")
        else:write(p,desc)
        token=digest(p);expected=expected_ledger(train,cfg)
        write(folder/"expected_workload.json",expected)
        rows={}
        for arm in r.NATIVE:
            path=folder/(arm+".json")
            print("Extension",seed,arm,"cached" if path.exists() else "starting",flush=True)
            if not path.exists():
                subprocess.run([sys.executable,"-u","-m","experiments.native_loss_worker","--arm",arm,
                    "--data",str(args.data),"--assignment-dir",str(args.assignment_dir),
                    "--output",str(folder),"--threads","4"],check=True)
            row=json.loads(path.read_text());r.validate(row,arm,expected,token);rows[arm]=row
        records[seed]=rows
        write(folder/"seed_summary.json",dict(seed=seed,complete=True,gate=r.gate(rows),metrics={k:v["metrics"] for k,v in rows.items()}))
        print("Completed seed",seed,flush=True)
    summary=summarize(records)
    summary.update(complete=True,official_test_evaluated=False,metric_split="inner_validation",external_baselines_run=0,
                   results={str(s):records[s] for s in ALL_SEEDS},
                   declaration_sha256=digest(manifest),new_fit_seconds=sum(v["fit_seconds"] for s in NEW_SEEDS for v in records[s].values()),
                   new_evaluation_seconds=sum(v["evaluation_seconds"] for s in NEW_SEEDS for v in records[s].values()))
    write(out/"summary.json",summary)
    print("Completed fixed two-seed extension. Advancement:",summary["advance"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("data","assignment-dir","output","pilot"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.threads!=4:p.error("Frozen screen uses 4 threads")
    coordinator(args)
