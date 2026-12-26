"""Clean-only receipt helpers extracted from R61; no dropout dependencies."""
import time,json
from pathlib import Path
from replay_v17 import sha,read
import core75 as R
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n");tmp.replace(p)

def bind(p,x):
    if p.exists():
        if read(p)!=x:raise RuntimeError("Immutable R61 declaration mismatch: "+str(p))
    else:write(p,x)

def stop(deadline):
    if time.monotonic()>=deadline:raise TimeoutError("R61 budget exhausted")
