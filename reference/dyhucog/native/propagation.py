import numpy as np
from scipy import sparse

K = 20
POOL = 80
NEIGHBORS = 64

def best(ids, values, limit):
    """Return positions ordered by descending value, then ascending item ID."""
    if len(ids) > limit:
        threshold = np.partition(values, -limit)[-limit]
        positions = np.flatnonzero(values >= threshold)
    else:
        positions = np.arange(len(ids))
    return positions[np.lexsort((ids[positions], -values[positions]))[:limit]]

def propagation_graph(train):
    # Rows of H are items, columns are training users (history hyperedges).
    # S = D_item^(-1/2) H D_user^(-1) H.T D_item^(-1/2).
    user_scale = np.maximum(1, train.getnnz(axis=1)).astype('f') ** -.5
    item_scale = np.maximum(1, train.getnnz(axis=0)).astype('f') ** -.5
    h = train.multiply(user_scale[:, None]).multiply(item_scale).T.tocsr()
    ht = h.T.tocsr()
    blocks = []
    for start in range(0, h.shape[0], 128):
        block = (h[start:start + 128] @ ht).tocsr()
        for i in range(block.shape[0]):
            lo, hi = block.indptr[i:i + 2]
            ids, values = block.indices[lo:hi], block.data[lo:hi]
            values[ids == start + i] = 0.
            keep = best(ids, values, NEIGHBORS)
            kept = values[keep].copy()
            values[:] = 0.
            values[keep] = kept
        block.eliminate_zeros()
        blocks.append(block)
    return sparse.vstack(blocks, format='csr')

def adjacent_swaps(original, proposed):
    """Keep ranks 1–4; swap disjoint adjacent pairs only when both have evidence."""
    result = original.copy()
    position = {item: i for i, item in enumerate(proposed)}
    for i in range(4, len(result) - 1, 2):
        first, second = original[i:i + 2]
        if first in position and second in position and position[second] < position[first]:
            result[i:i + 2] = [second, first]
    return result
