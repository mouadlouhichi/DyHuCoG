"""R80 independent clean V17 confirmation (no dropout gate dependency)."""
import sys,subprocess,time,json
from pathlib import Path
import numpy as np
from common75 import read,sha,write,bind,stop,R
from clean78 import replay,EXPECTED
SEEDS=(9521,9522,9523,9524,9525)
SPLIT=20264211
def run(cmd,src,deadline):
    stop(deadline);subprocess.run([sys.executable,"-u","-m",*map(str,cmd)],cwd=src,check=True,timeout=max(1.,deadline-time.monotonic()))
def confirm(z,src,deadline):
    original=z.clean_archive
    policy=original/"policy.json";root=z.out/"clean_confirmation";root.mkdir(parents=True,exist_ok=True)
    # Verify the exact archived historical policy, independently of the
    # R78 dropout gate. No silent historical refit or substitute policy.
    needed=[original/k for k in ("result.json","lock.json","manifest.json","policy.json","locked_slates.npz","paired_ndcg.npz")]
    if any(not p.is_file() for p in needed):raise FileNotFoundError("Restore exact historical V17 archive before confirmation: "+str(original))
    r=read(original/"result.json");lock=read(original/"lock.json");m=read(original/"manifest.json");p=read(policy)
    if not r["pass_gate"] or not r["enhancement_pass"] or p["primary"]["fallback"]:raise ValueError("Original V17 policy is not active/pass")
    if lock["policy"]!=p or lock["manifest"]!=m or r["manifest"]!=m or lock["sha256"]!=sha(original/"locked_slates.npz"):raise ValueError("Historical V17 lock mismatch")
    if any(abs(r["metrics"][k]["ndcg"]-v)>1e-10 for k,v in EXPECTED.items()):raise ValueError("Wrong V17 historical reference")
    if p["settings"]!=dict(pools=[60,100,150],clusters=8,ild_budget=.004):raise ValueError("Unexpected original settings")
    bind(root/"frozen.json",dict(source="98904b62bc8265a9e9b38530f2d7e4e7e80268d6",archive={x.name:sha(x) for x in needed},policy_sha=sha(policy),seeds=list(SEEDS),split=SPLIT,reference_epochs=60,adapt_epochs=20,weights=p["weights"],source_hashes=p["sources"],scope="new clean ML1M validation split; fixed historical V17 policy"))
    # Preflight verified exact original coefficient/source lock; fresh V17
    # defaults are the same documented V9 coefficients. No new fusion tuning.
    train=root/"training";rows=[];quality=[];original_gates=[];summaries=[];locks={};splits=set();outer=set()
    for seed in SEEDS:
        stop(deadline);d=train/f"seed_{seed}";dst=root/f"seed_{seed}"
        def valid():
            try:
                e=read(d/"locked_candidates.json")["entries"]["graph_uniform"];cp=Path(e["path"])/"selected.pt"
                return (d/"declaration.json").is_file() and e["credit"]=="uniform" and sha(cp)==e["sha256"]
            except (OSError,KeyError,ValueError):return False
        if not valid():
            run(["tools.reproduction_campaign_v4","--dataset","ml1m","--data",z.data,"--out",train,"--profile","pilot","--stage","prepare","--seeds",seed,"--split-seed",SPLIT,"--device",z.device,"--threads",z.threads,"--reference-epochs",60,"--adapt-epochs",20],src,deadline)
        if not valid():raise ValueError("Fresh checkpoint integrity")
        run(["tools.slate_reranking_v17","--run",d,"--out",dst,"--policy",policy,"--device",z.device,"--threads",z.threads,"--pools","60","100","150","--clusters",8,"--ild-budget",.004],src,deadline)
        v=read(dst/"result.json");lk=read(dst/"lock.json");mm=v["manifest"]
        if mm["policy_sha"]!=sha(policy) or mm["split"]==m["split"] or mm["outer"]==m["outer"] or lk["sha256"]!=sha(dst/"locked_slates.npz") or lk["manifest"]!=mm:raise ValueError("Fresh V17 policy/split/slate lock mismatch")
        if mm["seed"]!=seed:raise ValueError("Fresh V17 seed mismatch")
        splits.add(mm["split"]);outer.add(mm["outer"])
        controls=v["controls"];met=v["metrics"];primary=met["shapley"]
        rows.append({k:primary["ndcg"]-met[k]["ndcg"] for k in controls})
        q=all(R.quality_detail(primary,met[k])["passed"] for k in controls)
        quality.append(q);original_gates.append(bool(v["pass_gate"] and v["enhancement_pass"]))
        locks[str(seed)]={k:sha(dst/k) for k in ("result.json","locked_slates.npz","paired_ndcg.npz","lock.json")}
        summaries.append(dict(seed=seed,metrics=primary,uniform_delta=primary["ndcg"]-met["uniform"]["ndcg"],worst_delta=min(rows[-1].values()),all_original_gates=original_gates[-1],all_quality=q))
        print("R80 CLEAN SEED",json.dumps(summaries[-1]),flush=True)
    if len(splits)!=1 or len(outer)!=1:raise ValueError("Unequal fresh splits across seeds")
    gate=R.seed_gate(rows);gate["all_quality"]=all(quality);gate["all_original_gates"]=all(original_gates);gate["passed"]=bool(gate["passed"] and all(quality) and all(original_gates))
    report=dict(status="complete",seeds=list(SEEDS),split=SPLIT,split_fingerprint=next(iter(splits)),outer_fingerprint=next(iter(outer)),seed_locks=locks,summary=summaries,gate=gate,scope="five model seeds, same fresh clean validation split; no test/native parity/external data claim")
    bind(root/"summary.json",report);print("R80 CLEAN GATE",json.dumps(report),flush=True)
