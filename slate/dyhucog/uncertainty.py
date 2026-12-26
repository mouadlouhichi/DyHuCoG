"""Uncertainty-aware interest credit. No data access or parameter writes.

All policy estimators use the same attribution positives and candidate pool.
An explicit calibration fold selects activation; the evaluation fold is not
accepted by the estimator or calibrator.
"""
import numpy as np

POLICIES=("backbone","uniform","shapley","gradient","gradient_matched","singleton","pure_shapley","random","shuffle","inverse")

def fitted_evidence(interest,history,items,base,groups=4,steps=8):
    centers,m=interest.communities(history,groups)
    x=interest.normalize(np.asarray(history,dtype=float))
    # Fit soft spherical clusters only on core history; shrink to initialization.
    initial=centers.copy()
    for _ in range(steps):
        logits=x@centers.T/.15
        prob=np.exp(logits-logits.max(1,keepdims=True))
        m=prob/prob.sum(1,keepdims=True)
        centers=interest.normalize(m.T@x+initial)
    affinities=centers@interest.normalize(items).T/.25
    affinities-=np.median(affinities,axis=1,keepdims=True)
    return np.clip(affinities,-6,6),max(float(np.std(base)),1e-8),m

def center(x):
    return x-x.mean(axis=-1,keepdims=True)

def shrink(x,floor):
    """Conservative empirical reliability, not a calibrated posterior CI."""
    x=center(np.asarray(x,dtype=float))
    if len(x)<2:raise ValueError("At least two attribution positives required")
    mu=x.mean(0);se=x.std(0,ddof=1)/np.sqrt(len(x))
    rel=np.abs(mu)/(np.abs(mu)+2*se+floor)
    return center(mu*rel),rel,se

def orthogonal(x,g):
    """Remove first-order direction from the cooperative interaction residual."""
    x=center(np.asarray(x,dtype=float));g=center(np.asarray(g,dtype=float))
    den=float(g@g)
    return center(x-g*(x@g)/den) if den>1e-24 else x

def bounded_action(direction,scale):
    d=center(np.asarray(direction,dtype=float))/max(scale,1e-10)
    return d*min(1.,.75/max(float(np.abs(d).max()),1e-12))

def match_norm(direction,target):
    """Equal L2 credit perturbation where feasible under the same box bounds."""
    d=center(np.asarray(direction,dtype=float));norm=np.linalg.norm(d)
    if norm<1e-12:return np.zeros_like(d)
    d=d/norm*target
    return d*min(1.,.75/max(float(np.abs(d).max()),1e-12))

def estimates(interest,base,aff,scale,positives,negatives,rng):
    if len(positives)<2:raise ValueError("Need independent positive-level observations")
    tables=[];sh=[];si=[];gr=[]
    for p in positives:
        v,phi,single,grad=interest.game(base,aff,scale,np.r_[p,negatives],1)
        tables.append(v);sh.append(phi);si.append(single);gr.append(grad)
    sh,si,gr=map(np.asarray,(sh,si,gr))
    higher=sh-si # exact higher-order contribution allocated by Shapley
    scale_credit=max(float(np.sqrt(np.mean(np.concatenate([center(sh),center(si),center(gr)],axis=0)**2))),1e-10)
    floor=.10*scale_credit
    g,rg,sg=shrink(gr,floor);h,rh,seh=shrink(higher,floor)
    pure,rp,_=shrink(sh,floor);single,rs,_=shrink(si,floor)
    residual=orthogonal(h,g)
    combined=bounded_action(g+residual,scale_credit)
    target=float(np.linalg.norm(combined))
    # A zero residual cannot create a spurious advantage from control normalization.
    matched=match_norm(g,target) if np.linalg.norm(residual)>1e-12 else combined.copy()
    controls={
        "backbone":np.zeros(len(g)), "uniform":np.ones(len(g)),
        "shapley":1+combined,"gradient":1+bounded_action(g,scale_credit),
        "gradient_matched":1+matched,"singleton":1+bounded_action(single,scale_credit),
        "pure_shapley":1+bounded_action(pure,scale_credit)}
    for name,h0 in (("random",rng.normal(size=len(g))),("shuffle",rng.permutation(residual)),("inverse",-residual)):
        h0=orthogonal(h0,g)
        hnorm=np.linalg.norm(h0)
        h0=h0*float(np.linalg.norm(residual))/hnorm if hnorm>1e-12 else np.zeros_like(residual)
        controls[name]=1+match_norm(g+h0,target)
    shares=[];absolute=[];eff=[]
    for v,phi in zip(tables,sh):
        mob=v.copy()
        for j in range(len(g)):
            for s in range(len(v)):
                if s&(1<<j):mob[s]-=mob[s^(1<<j)]
        mass=sum(abs(mob[s]) for s in range(1,len(v)) if s.bit_count()>=2)
        shares.append(mass/max(np.abs(mob[1:]).sum(),1e-12));absolute.append(mass)
        eff.append(abs(phi.sum()-(v[-1]-v[0])))
    diag=dict(interaction_share=float(np.median(shares)),absolute_interaction_mass=float(np.mean(absolute)),
              efficiency=float(max(eff)),gradient_reliability=float(rg.mean()),interaction_reliability=float(rh.mean()),
              shapley_reliability=float(rp.mean()),interaction_se=float(seh.mean()),
              residual_norm=float(np.linalg.norm(residual)),credit_scale=scale_credit,
              raw_shapley_gradient_action=float(np.abs(interest.policy_weights(sh.mean(0))-interest.policy_weights(gr.mean(0))).mean()),
              shapley_gradient_action=float(np.abs(controls["shapley"]-controls["gradient"]).mean()),
              shapley_singleton_action=float(np.abs(controls["shapley"]-controls["singleton"]).mean()),
              matched_norm_gap=float(abs(np.linalg.norm(matched)-target)))
    return controls,diag

def adjusted(interest,base,aff,weights,scale,activation):
    return base+activation*(interest.score(base,aff,weights,scale)-base)

def calibrate(interest,base,aff,weights,scale,seen,positives,meta,degree):
    """Same predeclared activation rule for each arm, ties favor backbone."""
    anchor=interest.top_metrics(base,seen,positives,meta,degree)
    best=anchor["ndcg"];chosen=0.
    for a in (.5,1.):
        m=interest.top_metrics(adjusted(interest,base,aff,weights,scale,a),seen,positives,meta,degree)
        diversity_ok=anchor["ild"] is None or (m["ild"] is not None and m["ild"]>=anchor["ild"]-1e-12)
        if m["ndcg"]>best+1e-12 and m["recall"]>=anchor["recall"]-1e-12 and diversity_ok:
            best=m["ndcg"];chosen=a
    return chosen

def fold_plan(probes,rng):
    """Three disjoint folds: attribution, activation calibration, evaluation."""
    halves=np.array_split(rng.permutation(probes),3)
    if min(map(len,halves))<2:raise ValueError("At least six probes required")
    return [(halves[j],halves[(j+1)%3],halves[(j+2)%3]) for j in range(3)]
