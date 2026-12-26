import numpy as np
from .metrics import ranking_totals
from .fast_rank import FullRank
from .diversity import item_profiles, intra_list_diversity

def exact_ild_rows(rows):
    """Cosine ILD identity: sum off-diagonal Gram = ||sum rows||² - sum ||row||².
    Sparse profiles are canonical CSR; no sampled users, items or approximation.
    FP64 arithmetic may reassociate the old Gram reduction at roundoff level.
    """
    _, inverse=np.unique(rows.indices,return_inverse=True)
    sums=np.bincount(inverse,weights=rows.data)
    return float(1.-(sums@sums-rows.data@rows.data)/(20*19))


def evaluate(model, train, valid, test,context=None):
    seen = train.maximum(valid)
    users = np.flatnonzero((test.getnnz(axis=1)>0) & (train.shape[1]-seen.getnnz(axis=1)>=20))
    if not len(users):
        raise ValueError('No eligible test users')
    # All methods use the same item space for diversity: train-only binary user profiles.
    profiles = item_profiles(train)
    degree = train.getnnz(axis=0)
    exposed = np.zeros(train.shape[1], bool)
    records = [];context_scores=[]
    if context is not None:
        ctx=context/np.maximum(np.linalg.norm(context,axis=1,keepdims=True),1e-8)
        pref=train@ctx;pref=pref/np.maximum(np.linalg.norm(pref,axis=1,keepdims=True),1e-8)
    cold_user, cold_item = [], []
    ranker=FullRank(model,seen)
    for start in range(0,len(users),128):
        batch = users[start:start+128]
        for u, ranking in zip(batch,ranker.recommend_batch(batch)):
            ids = np.asarray(ranking)
            if ids.shape != (20,) or len(np.unique(ids)) != 20 or np.any((ids<0)|(ids>=len(exposed))) or np.intersect1d(ids,seen.indices[seen.indptr[u]:seen.indptr[u+1]]).size:
                raise ValueError(f'Invalid top 20 for user {u}')
            exposed[ids] = True
            truth = test.indices[test.indptr[u]:test.indptr[u+1]]
            recall, ndcg = ranking_totals(ids[None,:],[u],{u:truth})
            if train.indptr[u+1]-train.indptr[u] <= 5:
                cold_user.append(ndcg)
            cold = truth[degree[truth]<=5]
            if len(cold):
                cold_item.append(ranking_totals(ids[None,:],[u],{u:cold})[1])
            rows = profiles[ids]
            ild = exact_ild_rows(rows)
            if context is not None:context_scores.append(float(np.mean(ctx[ids]@pref[u])))
            records.append((int(u),float(recall),float(ndcg),float(ild)))
    scores = np.asarray(records)
    return dict(recall=float(scores[:,1].mean()),ndcg=float(scores[:,2].mean()),
                diversity=float(scores[:,3].mean()),coverage=float(exposed.mean()),per_user=records,
                contextual_relevance=float(np.mean(context_scores)) if context_scores else None,
                cold_user=float(np.mean(cold_user)) if cold_user else None,
                cold_item=float(np.mean(cold_item)) if cold_item else None,
                cold_user_count=len(cold_user),cold_item_user_count=len(cold_item))

