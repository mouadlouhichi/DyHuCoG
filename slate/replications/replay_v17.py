"""Original V17 replay and frozen five-model confirmation; never substitute new data silently."""
import argparse,hashlib,json,subprocess,sys,time,os
from pathlib import Path
import numpy as np
from scipy import stats
PIN="98904b62bc8265a9e9b38530f2d7e4e7e80268d6"
TARGET=.246714
SEEDS=(9121,9122,9123,9124,9125)
SPLIT=20263121
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def valid(run):
    e=read(run/"locked_candidates.json")["entries"]["graph_uniform"]
    p=Path(e["path"])/"selected.pt"
    if not p.is_file() or sha(p)!=e["sha256"] or e["credit"]!="uniform":raise RuntimeError("Original checkpoint missing or hash mismatch")
    return e

def git(repo,*args):
    return subprocess.run(["git","-C",str(repo),*map(str,args)],check=True,text=True,stdout=subprocess.PIPE).stdout.strip()

def isolated_source(repo,worktree):
    """Portable release: verify the vendored V17 source against its manifest."""
    source=Path(__file__).resolve().parents[1]
    lock=read(source/"source-lock.json")
    actual={str(p.relative_to(source)):sha(p) for folder in ("dyhucog","tools")
            for p in (source/folder).rglob("*.py")}
    if lock["source_commit"]!=PIN or actual!=lock["files"]:
        raise RuntimeError("V17 source mismatch")
    return source

def relocated(run,output,data=None,checkpoint=None):
    """Copy metadata only, keep original artifacts immutable; verify checkpoint digest."""
    run=run.resolve();d=read(run/"declaration.json");l=read(run/"locked_candidates.json")
    e=l["entries"]["graph_uniform"]
    p=checkpoint.resolve() if checkpoint else Path(e["path"])/"selected.pt"
    if not p.is_file():
        matches=[x for x in run.rglob("selected.pt") if sha(x)==e["sha256"]]
        if len(matches)!=1:raise RuntimeError("Original checkpoint unavailable; provide --checkpoint")
        p=matches[0].resolve()
    if p.name!="selected.pt" or sha(p)!=e["sha256"] or e["credit"]!="uniform":
        raise RuntimeError("Original checkpoint hash/credit mismatch")
    e["path"]=str(p.parent.resolve())
    if data:d["config"]["data"]=str(data.resolve())
    else:
        original=Path(d["config"]["data"]).expanduser()
        if not original.is_absolute():raise RuntimeError("Provide --data to resolve original data path")
        d["config"]["data"]=str(original)
    output.mkdir(parents=True,exist_ok=True)
    manifest=dict(original_declaration=sha(run/"declaration.json"),original_lock=sha(run/"locked_candidates.json"),checkpoint=e["sha256"],source=PIN)
    for name,obj in (("declaration.json",d),("locked_candidates.json",l),("relocation.json",manifest)):
        target=output/name
        if target.exists() and read(target)!=obj:raise RuntimeError("Existing replay metadata differs; use new output directory")
        target.write_text(json.dumps(obj,indent=2))
    valid(output);return output

def checked_result(folder):
    r=read(folder/"result.json");l=read(folder/"lock.json")
    if sha(folder/"locked_slates.npz")!=l["sha256"] or read(folder/"policy.json")!=l["policy"] or r["manifest"]!=l["manifest"]:
        raise RuntimeError("Replay output integrity mismatch")
    return r
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--run",type=Path);p.add_argument("--v9",type=Path);p.add_argument("--policy",type=Path)
    p.add_argument("--mode",choices=("replay","confirm"),default="replay")
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--worktree",type=Path);p.add_argument("--data",type=Path);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--hours",type=float,default=8.)
    z=p.parse_args();repo=z.repo.resolve();out=z.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if not 0<z.hours<=72 or z.threads<1:raise RuntimeError("Invalid session budget")
    deadline=time.monotonic()+3600*z.hours
    source=isolated_source(repo,z.worktree.resolve() if z.worktree else (out.parent/"v17_pinned_source").resolve())
    data=z.data.resolve() if z.data else (repo/"data/ihgcl-ml1m").resolve()
    def call(module,args):
        remain=deadline-time.monotonic()
        if remain<=0:raise TimeoutError("V17 budget exhausted")
        env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable,"-u","-m",module,*map(str,args)],cwd=source,env=env,check=True,timeout=remain)
    def flags(run,target):
        return ["--run",run,"--out",target,"--device",z.device,"--threads",z.threads,"--pools",60,100,150,"--clusters",8,"--ild-budget",.004]
    if z.mode=="replay":
        if not z.run or not z.v9:raise RuntimeError("Supply original V4 seed_7521 and original V9 fusion lock; no fresh substitution")
        run=relocated(z.run,out/"historical_input",data,z.checkpoint);v9=z.v9.resolve()
        if not (v9/"lock.json").is_file():raise RuntimeError("Missing original V9 lock")
        call("tools.slate_reranking_v17",flags(run,out/"replay")+["--v9",v9])
        r=checked_result(out/"replay");m=r["metrics"]["shapley"]["ndcg"]
        # Historical notebook reported six decimals; not bitwise equality.
        success=bool(abs(m-TARGET)<=.0000005 and r["pass_gate"] and r["enhancement_pass"])
        report=dict(scope="original historical replay, not independent test",ndcg=m,uniform=r["metrics"]["uniform"]["ndcg"],delta=m-r["metrics"]["uniform"]["ndcg"],target_rounded=TARGET,replay_pass=success,checks=r["checks"],extra_checks=r["extra_checks"],policy_sha=sha(out/"replay/policy.json"),source=PIN,seconds=r.get("seconds"),test_evaluated=False)
    else:
        if not z.policy:raise RuntimeError("Supply policy from successful exact replay")
        policy=z.policy.resolve();replay_report=policy.parent.parent/"replay_report.json"
        check=read(replay_report)
        if not check["replay_pass"] or check["policy_sha"]!=sha(policy):raise RuntimeError("Replay was not verified or policy changed")
        if read(policy)["weights"]!={"neural":1.,"knn":0.,"ease":.35,"genre":0.,"tail":.15}:raise RuntimeError("Original fusion mismatch")
        reports=[]
        for seed in SEEDS:
            prep=out/"prepare";run=prep/f"seed_{seed}"
            if not (run/"locked_candidates.json").exists():
                call("tools.reproduction_campaign_v4",["--dataset","ml1m","--data",data,"--out",prep,"--profile","pilot","--stage","prepare","--seeds",seed,"--split-seed",SPLIT,"--device",z.device,"--threads",z.threads,"--reference-epochs",60,"--adapt-epochs",20])
            valid(run)
            dst=out/f"seed_{seed}"
            call("tools.slate_reranking_v17",flags(run,dst)+["--policy",policy])
            r=checked_result(dst)
            if r["manifest"]["seed"]!=seed or r["manifest"]["split"]==read(policy)["split"]:raise RuntimeError("Seed or fresh split mismatch")
            reports.append(r)
        if len({r["manifest"]["outer"] for r in reports})!=1 or len({r["manifest"]["split"] for r in reports})!=1 or not all(r["manifest"]["policy_sha"]==sha(policy) for r in reports):raise RuntimeError("Confirmation lineage mismatch")
        controls=reports[0]["controls"]
        if not all(r["controls"]==controls for r in reports):raise RuntimeError("Controls changed")
        tests={}
        for k in controls:
            d=np.asarray([r["metrics"]["shapley"]["ndcg"]-r["metrics"][k]["ndcg"] for r in reports]);margin=.002 if k=="uniform" else 0.
            se=d.std(ddof=1)/np.sqrt(len(d));pval=float(stats.t.sf((d.mean()-margin)/se,4)) if se>0 else 1.
            ci=[float(d.mean()-stats.t.ppf(.975,4)*se),float(d.mean()+stats.t.ppf(.975,4)*se)]
            tests[k]=dict(values=d.tolist(),mean=float(d.mean()),margin=margin,p=pval,ci95=ci,all_above=bool((d>margin).all()))
        last=0.
        for j,(k,r) in enumerate(sorted(tests.items(),key=lambda kv:kv[1]["p"])):
            last=max(last,min(1.,(len(tests)-j)*r["p"]));r["holm"]=last;r["passed"]=bool(last<.05 and r["all_above"] and r["ci95"][0]>r["margin"])
        report=dict(scope="five model seeds on a new fixed outer-validation split; not external or final-test confirmation",policy_sha=sha(policy),seeds=SEEDS,split_seed=SPLIT,tests=tests,all_seed_gates=all(r["pass_gate"] for r in reports),passed=bool(all(r["pass_gate"] for r in reports) and all(t["passed"] for t in tests.values())),test_evaluated=False)
    dst=out/("replay_report.json" if z.mode=="replay" else "confirmation_report.json")
    dst.write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
