"""Locked Stage C receipts, validation workflow and campaign budget guard."""
import hashlib
import json
import math
from pathlib import Path

STAGES = {"baseline_check": (10, 20), "preflight": (2, 1),
          "diagnostic": (40, 20), "validation120": (120, 20), "campaign": (120, 20)}
ORDER = tuple(STAGES)
NATIVE = ("shapley", "uniform", "degree", "attention", "random")
MATCHED = ("shuffled_shapley", "banzhaf", "frozen_shapley")
COMPONENTS = ("no_context", "no_diversity", "no_global_hypergraph",
              "uniform_transfer_gate", "no_context_diversity")
BASELINES = ("mf", "ncf", "lightgcn", "sgl", "simgcl", "lightgcl", "hpcf", "recdcl", "hccf")
REPAIRED = ("sgl", "simgcl", "lightgcl", "recdcl", "lightgcn", "hccf")
STRESS = ("lightgcn", "hccf", "hpcf")
METRICS = ("ndcg", "recall", "coverage", "diversity")
BUDGET = {"ml1m": 20., "amazon": 40.}
SEEDS = (42,43,44,45,46)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def command(python, dataset, stage, archive, out, assignments=None):
    if dataset not in BUDGET or stage not in STAGES:
        raise ValueError("Unknown locked Stage C stage")
    if (dataset == "ml1m") != (assignments is not None):
        raise ValueError("Candidate A requires exact assignment directory; Amazon does not")
    epochs, refresh = STAGES[stage]
    seeds=SEEDS if stage=="campaign" else (2024,)
    args = [python, "-u", "-m", "dyhucog.experiment", "run", "--dataset", dataset,
            "--mode", stage, "--data", str(archive), "--output", str(out),
            "--seeds", *map(str,seeds), "--epochs", str(epochs), "--refresh-every", str(refresh),
            "--threads", "4", "--resume", "--stage-c"]
    if assignments is not None:
        args += ["--assignment-dir", str(assignments)]
    return args


def expected_models(dataset, stage):
    if dataset not in BUDGET or stage not in STAGES:
        raise ValueError("Unknown dataset or stage")
    if stage == "baseline_check":
        return tuple("baseline_" + b for b in REPAIRED)
    bas=BASELINES+(("genremf",) if dataset=="ml1m" else ())
    if stage=="validation120":bas=STRESS
    methods=("shapley","uniform")+MATCHED if stage in ("diagnostic","validation120") else NATIVE+MATCHED+COMPONENTS
    return methods+tuple("baseline_"+b for b in bas)


def inspect(out, dataset, stage):
    """Validate matching receipts and export metrics; partial runs are never complete."""
    out=Path(out)
    names=expected_models(dataset,stage)
    seeds=SEEDS if stage=="campaign" else (2024,)
    split="test" if stage=="campaign" else "validation"
    report=dict(dataset=dataset,stage=stage,diagnostic_only=stage!="campaign",
                official_test_evaluated=None if stage=="campaign" else False,complete=False,
                expected_models=list(names),completed_models=[],timings={},metrics={},seed_results={})
    decl_path=out/"declaration.json"
    if not decl_path.exists():return report
    decl=read(decl_path)
    epochs,refresh=STAGES[stage]
    if (decl["dataset"],decl["mode"],decl["metric_split"],decl["seeds"],decl["epochs"],decl["refresh_every"]) != (dataset,stage,split,list(seeds),epochs,refresh):
        raise ValueError("Unexpected declaration")
    if not decl.get("stage_c_matched_controls"):
        raise ValueError("Old engineering receipt cannot certify the new controls")
    key="reference_split" if stage=="campaign" else "tuning_split"
    if decl["split"]!=decl["protocol_lock"][key]:raise ValueError("Split fingerprint mismatch")
    declared=tuple(decl["native"])+tuple(decl["components"])+tuple("baseline_"+b for b in decl["baseline"])
    if set(declared)!=set(names):raise ValueError("Declared methods mismatch")
    receipts={"declaration":digest(decl_path)}
    for seed in seeds:
        folder=out/str(seed)
        expected=folder/"expected_workload.json"
        if not expected.exists():continue
        ledger=read(expected)
        receipts[str(seed)+"/expected_workload"]=digest(expected)
        if len(ledger)!=epochs:raise ValueError("Incomplete workload ledger")
        results={}
        for name in names:
            path=folder/(name+".json")
            if not path.exists():continue
            row=read(path)
            receipts[str(seed)+"/"+name]=digest(path)
            if row["metric_split"]!=split or row["audit"]!=ledger:raise ValueError("Invalid metric split or workload: "+name)
            metrics={metric:float(row[metric]) for metric in METRICS}
            if not all(math.isfinite(v) and 0<=v<=1 for v in metrics.values()):raise ValueError("Invalid metrics: "+name)
            times={}
            for k in ("fit_seconds","evaluation_seconds","credit_seconds","episode_seconds","convergence_seconds",
                      "deletion_seconds","selected_fit_seconds","all_trial_fit_seconds","tuning_seconds","wall_seconds",
                      "sampled_process_peak_rss_mib","gpu_allocator_peak_mib"):
                if row.get(k) is not None:
                    v=float(row[k])
                    if not math.isfinite(v) or v<0:raise ValueError("Invalid runtime/resource: "+name+"/"+k)
                    times[k]=v
            if name in MATCHED:
                refreshes=row["refresh_stats"]
                if [x["epoch"] for x in refreshes]!=list(range(0,epochs,refresh)):raise ValueError("Refresh ledger")
                if refreshes[-1]["credited_edges"]!=refreshes[-1]["eligible_edges"] or not sum(row["weighted_pairs"]):
                    raise ValueError("Matched control did not reach eligible edges and pairs: "+name)
            results[name]=dict(metrics=metrics,timings=times,selected_trial=row.get("selected_trial"),
                               trials=[{k:v for k,v in t.items() if k not in ("audit","pairs")} for t in row.get("trials",[])],
                               learning_curve=row.get("learning_curve",[]),refresh_stats=row.get("refresh_stats",[]))
        report["seed_results"][str(seed)]=results
    if seeds==(2024,):
        result=report["seed_results"].get("2024",{})
        report["completed_models"]=list(result)
        report["timings"]={k:v["timings"] for k,v in result.items()}
        report["metrics"]={k:v["metrics"] for k,v in result.items()}
    else:
        report["completed_models"]=[n for n in names if all(n in report["seed_results"].get(str(s),{}) for s in seeds)]
    summary=out/"summary.json"
    if summary.exists():
        s=read(summary)
        if s.get("metric_split")!=split or s.get("mode")!=stage:raise ValueError("Unexpected summary")
        if s.get("complete"):
            if set(report["completed_models"])!=set(names):raise ValueError("Incomplete model receipts")
            report["complete"]=True
            report["official_test_evaluated"]=stage=="campaign"
            report["summary_sha256"]=digest(summary)
            receipts["summary"]=report["summary_sha256"]
            if "seed_metrics" in s:
                for seed,record in zip(seeds,s["seed_metrics"]):
                    for name,v in report["seed_results"][str(seed)].items():
                        if any(v["metrics"][m]!=record[name][m] for m in METRICS):raise ValueError("Summary metric mismatch")
            for key in ("mean_sd","matched_control_deltas","matched_control_seed_statistics","diagnostic_review","monte_carlo","frozen_sha256"):
                if key in s:report[key]=s[key]
    report["declaration_sha256"]=digest(decl_path)
    report["source"]=decl["source"]
    report["protocol_lock"]=decl["protocol_lock"]
    if stage=="diagnostic" and report["complete"]:
        if digest(out/"frozen_config.json")!=report["frozen_sha256"]:raise ValueError("Frozen config hash mismatch")
        report["frozen_config"]=read(out/"frozen_config.json")
    report["receipt_sha256"]=hashlib.sha256(json.dumps(receipts,sort_keys=True).encode()).hexdigest()
    return report


def checked_stage(root,dataset,stage):
    report=inspect(Path(root)/stage,dataset,stage)
    if not report["complete"]:raise ValueError("Complete "+stage+" under this source first")
    return report


def check_tuning(root,dataset):
    root=Path(root)
    reports=[checked_stage(root,dataset,s) for s in ORDER[:3]]
    declarations=[read(root/s/"declaration.json") for s in ORDER[:3]]
    for d in declarations[1:]:
        for k in ("source","protocol_lock","environment","stage_c_matched_controls"):
            if d[k]!=declarations[0][k]:raise ValueError("Mismatched validation declarations: "+k)
    return reports[-1]


def project(root,dataset):
    """Conservative 120-epoch fit forecast using completed validation-only receipts."""
    root=Path(root)
    diagnostic=check_tuning(root,dataset)
    stress=checked_stage(root,dataset,"validation120")
    pre=checked_stage(root,dataset,"preflight")
    decl=read(root/"diagnostic"/"declaration.json")
    vd=read(root/"validation120"/"declaration.json")
    for k in ("source","protocol_lock","environment","stage_c_matched_controls"):
        if vd[k]!=decl[k]:raise ValueError("Validation120 source mismatch: "+k)
    if vd["diagnostic_sha256"]!=diagnostic["summary_sha256"] or vd["frozen"]!=diagnostic["frozen_config"]:
        raise ValueError("Validation120 tuning receipt mismatch")
    lock=decl["protocol_lock"]
    scale=max(1.,lock["reference_counts"][2]/lock.get("tuning_counts",lock["reference_counts"])[2])
    evscale=max(1.,decl["protocol_statistics"]["test_users"]/max(1,decl["protocol_statistics"]["validation_users"]))
    forecasts={}
    for k in expected_models(dataset,"campaign"):
        if k in stress["timings"]:
            r=stress["timings"][k]
            fit=r["fit_seconds"]
        else:
            report=diagnostic if k in diagnostic["timings"] else pre
            r=report["timings"][k]
            epochs=STAGES[report["stage"]][0]
            credit=r.get("credit_seconds",0)+r.get("episode_seconds",0)
            extra=r.get("convergence_seconds",0)+r.get("deletion_seconds",0)
            fit=max(0.,r["fit_seconds"]-credit-extra)*120/epochs+credit*6/2+extra
        forecasts[k]=5*1.2*(scale*fit+evscale*r["evaluation_seconds"])/3600
    elapsed={}
    for stage in ORDER[:-1]:
        path=root/(stage+"_elapsed.json")
        data=read(path)
        v=float(data["seconds"])
        if not math.isfinite(v) or v<0:raise ValueError("Invalid stage wall-time")
        elapsed[stage]=v/3600
    spent=sum(elapsed.values())
    future=sum(forecasts.values())
    return dict(measured_validation_hours=spent,by_stage=elapsed,projected_primary_hours=future,
                per_method_projected_hours=forecasts,projected_total_hours=spent+future,
                budget_hours=BUDGET[dataset],within_budget=spent+future<=BUDGET[dataset],
                note="20% reserve; scales for full train/test users, no additional old-dose supplemental fits. Persisted invocation wall time may exclude interrupted work since last commit.")


def prepare_approval(root,dataset,review,diagnostic_sha,validation_sha):
    root=Path(root)
    tuning=check_tuning(root,dataset)
    stress=checked_stage(root,dataset,"validation120")
    if not review.strip() or diagnostic_sha!=tuning["summary_sha256"] or validation_sha!=stress["summary_sha256"]:
        raise ValueError("Explicit review and exact diagnostic/validation120 summary hashes required")
    forecast=project(root,dataset)
    if not forecast["within_budget"]:raise ValueError("Campaign budget exceeded: "+json.dumps(forecast))
    return dict(dataset=dataset,review=review.strip(),diagnostic_sha256=diagnostic_sha,
                validation120_sha256=validation_sha,preflight_sha256=digest(root/"preflight"/"summary.json"),
                frozen_sha256=tuning["frozen_sha256"],receipt_sha256={s:checked_stage(root,dataset,s)["receipt_sha256"] for s in ORDER[:-1]},forecast=forecast)


def check_approval(root,dataset,approval):
    expected=prepare_approval(root,dataset,approval["review"],approval["diagnostic_sha256"],approval["validation120_sha256"])
    if approval!=expected:raise ValueError("Campaign approval or budget receipt mismatch")
