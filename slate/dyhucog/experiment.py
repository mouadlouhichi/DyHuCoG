"""One runner for all local models, matched controls and individual ablations."""
import argparse
from pathlib import Path
import subprocess
import sys
from .models import MODELS
from .download import ensure_dataset
import json
import hashlib
from .presets import PRESETS

def main():
    p=argparse.ArgumentParser();p.add_argument("--suite",choices=["smoke","pilot","controls","baselines","ablations","all","bridge","reproduction"],default="pilot")
    p.add_argument("--dataset",default="ml1m");p.add_argument("--data");p.add_argument("--out",default="runs")
    p.add_argument("--seeds",nargs="+",type=int,default=[42]);p.add_argument("--epochs",type=int,default=200);p.add_argument("--warm",type=int,default=5)
    p.add_argument("--patience",type=int,default=0);p.add_argument("--batch",type=int,default=4096);p.add_argument("--device",default="auto");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--protocol",default="temporal");p.add_argument("--min-rating",type=int,default=4)
    p.add_argument("--final-test",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--split-seed",type=int,default=20261205)
    p.add_argument("--preset",choices=list(PRESETS),default="v2-full")
    a=p.parse_args()
    controls=[("dyhucog",x,"none","none") for x in ("uniform","shapley","singleton","gradient","popularity","random","shuffle","inverse","owen","attention")]
    ablations=[("dyhucog","shapley",x,"none") for x in ("no_hyper","no_attention","no_context","no_diversity","no_autoencoder","no_contrast","no_dynamic","no_hierarchy","no_preference","no_ib","no_iicl","no_icl")]
    masking=[("dyhucog","shapley","none",x) for x in ("random","credit")]
    baseline=[(m,"uniform","none","none") for m in MODELS if m!="dyhucog"]
    suites={"smoke":[("lightgcn","uniform","none","none"),controls[0],controls[1]],"pilot":[("lightgcn","uniform","none","none"),("ihgcl","uniform","none","none"),controls[0],controls[1]],
            "controls":controls+masking,"baselines":baseline,"ablations":[controls[1]]+ablations,"all":baseline+controls+ablations+masking}
    suites["reproduction"]=[("lightgcn","uniform","none","none"),("ihgcl_rebuilt","uniform","none","none")]
    suites["bridge"]=[("lightgcn","uniform","none","none"),("ihgcl","uniform","none","none"),("ihgcl_rebuilt","uniform","none","none"),controls[0],controls[1]]
    if a.protocol=="released-fixed" and a.suite!="reproduction":raise ValueError("Fixed released benchmark is restricted to noncooperative reproduction suite")
    if a.suite=="reproduction" and (a.dataset!="ihgcl" or a.protocol!="released-fixed"):raise ValueError("Use --dataset ihgcl --protocol released-fixed for reproduction")
    if a.suite=="smoke":a.dataset="synthetic";a.epochs=3;a.warm=1;a.batch=128
    if a.dataset=="ihgcl":
        from .released import ensure_released
        a.data=str(ensure_released(a.data))
    elif a.dataset!="synthetic":a.data=str(ensure_dataset(a.dataset,a.data))
    if a.preset=="paper-fixed-released":
        if a.suite!="reproduction":raise ValueError("Released topology preset requires reproduction suite")
        from .released import audit_release
        evidence=audit_release(a.data,Path(a.out)/"release_support.json")
        if not evidence["all_released_graphs_supported"]:
            raise RuntimeError("Released graph audit failed; no training started")
    if a.preset.startswith("paper-fixed") and a.suite!="reproduction":
        raise ValueError("Paper presets require reproduction suite")
    opts=PRESETS[a.preset]
    root=Path(a.out)
    root.mkdir(parents=True,exist_ok=True)
    marker=root/"suite_config.json"
    declaration=dict(preset=a.preset,options=opts,dataset=a.dataset,epochs=a.epochs,warm=a.warm,batch=a.batch,
                     patience=a.patience,protocol=a.protocol,min_rating=a.min_rating,split_seed=a.split_seed,data=a.data,device=a.device,threads=a.threads,
                     source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))})
    if marker.exists() and json.loads(marker.read_text())!=declaration:
        raise RuntimeError("Suite configuration changed; select a new output root")
    if not marker.exists():
        if list(root.rglob("manifest.json")):raise RuntimeError("Existing legacy runs: use new output root")
        marker.write_text(json.dumps(declaration,indent=2))
    if a.final_test:
        missing=[str(Path(a.out)/a.dataset/str(seed)/"__".join(arm)) for seed in a.seeds for arm in suites[a.suite]
                 if not (Path(a.out)/a.dataset/str(seed)/"__".join(arm)/"complete.json").exists()]
        if missing:raise RuntimeError("All declared arms must finish before opening test: "+str(missing))
    for seed in a.seeds:
        for model,credit,ablation,mask in suites[a.suite]:
            path=Path(a.out)/a.dataset/str(seed)/"__".join((model,credit,ablation,mask))
            if (path/("test.json" if a.final_test else "complete.json")).exists():continue
            cmd=[sys.executable,"-m","dyhucog.train","--dataset",a.dataset,"--model",model,"--credit",credit,
                 "--ablation",ablation,"--mask",mask,"--seed",str(seed),"--epochs",str(a.epochs),"--warm",str(a.warm),
                 "--batch",str(a.batch),"--patience",str(a.patience),"--device",a.device,"--threads",str(a.threads),"--protocol",a.protocol,
                 "--min-rating",str(a.min_rating),"--split-seed",str(a.split_seed),"--out",str(path)]
            cmd+=opts
            if a.data:cmd+=["--data",a.data]
            if a.final_test:cmd+=["--final-test"]
            elif a.resume and (path/"manifest.json").exists():cmd+=["--resume"]
            print("RUN",path,flush=True);subprocess.run(cmd,check=True)
if __name__=="__main__":main()
