"""Clean-only statistical and quality helpers, extracted from R73/R75."""
import numpy as np
from scipy import stats
LIMITS={"recall":.002,"coverage":.002,"ild":.005}

def quality_detail(m,b):
    d={k:float(m[k]-b[k]) for k in LIMITS}
    fail=[k for k,t in LIMITS.items() if m[k]<b[k]-t]
    return dict(deltas=d,failed=fail,passed=not fail,excess={k:max(0.,-LIMITS[k]-d[k]) for k in LIMITS})
def paired(a,b,margin=0.):
    x=np.asarray(a)-np.asarray(b);n=len(x);m=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    h=float(stats.t.ppf(.975,n-1)*se) if n>1 else 0.
    return dict(n=n,mean=m,ci95=[m-h,m+h],p=float(stats.t.sf((m-margin)/se,n-1)) if se>0 else 1.,margin=margin,positive=int((x>0).sum()))

def holm(rows):
    prev=0.
    for j,k in enumerate(sorted(rows,key=lambda k:rows[k]["p"])):
        r=rows[k];prev=max(prev,min(1.,r["p"]*(len(rows)-j)));r["holm"]=prev
        r["passed"]=bool(prev<.05 and r["ci95"][0]>r["margin"])
    return rows

def seed_gate(rows,margin=.002):
    if len(rows)!=5:return dict(passed=False,reason="five independent model seeds required")
    tests={}
    for k in rows[0]:
        if any(set(x)!=set(rows[0]) for x in rows):raise ValueError("Comparator mismatch")
        a=np.array([r[k] for r in rows]);m=margin if "uniform" in k else 0.
        p=paired(a,np.zeros_like(a),m);p["all_above"]=bool(np.all(a>m));p["values"]=a.tolist();tests[k]=p
    holm(tests)
    return dict(passed=all(t["passed"] and t["all_above"] for t in tests.values()),tests=tests)
