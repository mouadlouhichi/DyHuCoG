"""Independent protected clean V17 replay. Never mix with dropout R78."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
from common75 import read,sha,bind,write,stop
EXPECTED={"shapley":.2467142377969599,"uniform":.243235822715988,"transfer_fixed_size":.24503736468720097,"transfer_banzhaf":.2445567810021061}
def replay(z,source,deadline):
    out=z.out/"clean_v17";out.mkdir(parents=True,exist_ok=True)
    repo=z.repo
    v4=repo/"runs/reproduction-v4/ml1m-pilot-shared-u0-r0/seed_7521"
    v9=repo/"runs/reproduction-v9/reuse-a52a25b643a0"
    original=repo/"runs/reproduction-v17/reuse-6c77cbe8e0ba"
    # Explicit original paths, never choose a run by its observed metric.
    needed=[v4/"declaration.json",v4/"locked_candidates.json",v9/"lock.json",original/"manifest.json",original/"result.json",original/"lock.json",original/"policy.json",original/"locked_slates.npz",original/"paired_ndcg.npz"]
    missing=[str(p) for p in needed if not p.is_file()]
    if missing:
        r=dict(status="archive_unavailable",missing=missing,scope="clean historical replay only; no automatic retraining")
        write(out/"audit.json",r);print("R78 CLEAN",json.dumps(r),flush=True);return
    a=read(original/"result.json");lk=read(original/"lock.json");pol=read(original/"policy.json");mf=read(original/"manifest.json")
    if lk["sha256"]!=sha(original/"locked_slates.npz") or lk["manifest"]!=mf or a["manifest"]!=mf or lk["policy"]!=pol:raise ValueError("Original V17 archive lock mismatch")
    for k,v in EXPECTED.items():
        if abs(a["metrics"][k]["ndcg"]-v)>1e-10:raise ValueError("V17 expected archived metric mismatch: "+k)
    e=read(v4/"locked_candidates.json")["entries"]["graph_uniform"];cp=Path(e["path"])/"selected.pt"
    if not cp.is_file() or sha(cp)!=e["sha256"] or e["sha256"]!=mf["checkpoint"] or e["credit"]!="uniform":raise ValueError("Original V4 checkpoint unavailable/hash mismatch")
    bind(out/"input.json",dict(original={p.name:sha(p) for p in needed if p.parent==original},checkpoint=sha(cp),v9=sha(v9/"lock.json"),v4=sha(v4/"declaration.json"),scope="original clean V17 same split, no new training"))
    stop(deadline)
    dst=out/"replay"
    cmd=[sys.executable,"-u","-m","tools.slate_reranking_v17","--run",str(v4),"--v9",str(v9),"--out",str(dst),"--threads",str(z.threads),"--device",z.device,"--pools","60","100","150","--clusters","8","--ild-budget",".004"]
    # Original deterministic inner selection on same historical split;
    # --policy intentionally omitted: V17 rejects same-split policy use.
    import time
    subprocess.run(cmd,cwd=source,check=True,timeout=max(1.,deadline-time.monotonic()))
    b=read(dst/"result.json");lock=read(dst/"lock.json")
    if lock["sha256"]!=sha(dst/"locked_slates.npz") or b["manifest"]!=mf:raise ValueError("Replayed source/split/weights differ")
    with np.load(original/"locked_slates.npz",allow_pickle=False) as x,np.load(dst/"locked_slates.npz",allow_pickle=False) as y:
        if set(x.files)!=set(y.files):raise ValueError("V17 control family mismatch")
        for k in x.files:np.testing.assert_array_equal(x[k],y[k])
        n=len(x.files)
    with np.load(original/"paired_ndcg.npz",allow_pickle=False) as x,np.load(dst/"paired_ndcg.npz",allow_pickle=False) as y:
        if set(x.files)!=set(y.files):raise ValueError("V17 paired family mismatch")
        for k in x.files:np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1e-12)
    if set(a["metrics"])!=set(b["metrics"]) or a["checks"]!=b["checks"] or a["extra_checks"]!=b["extra_checks"]:raise ValueError("V17 metrics/gates family differs")
    for k in a["metrics"]:
        for m,v in a["metrics"][k].items():
            if isinstance(v,(int,float)) and abs(v-b["metrics"][k][m])>1e-10:raise ValueError("V17 metric mismatch: "+k+":"+m)
    r=dict(status="exact_historical_clean_replay",verified_slates=n,metrics={k:b["metrics"][k] for k in EXPECTED},checks=b["checks"],extra_checks=b["extra_checks"],pass_gate=b["pass_gate"],paper_parity=False,fresh_confirmation=False,scope="V17 clean candidate reranking, historical reused split, not native graph-training superiority")
    write(out/"audit.json",r);print("R78 CLEAN",json.dumps(r),flush=True)
