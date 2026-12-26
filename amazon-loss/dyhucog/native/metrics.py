"""Macro-averaged Recall and NDCG on users with held-out targets."""

import numpy as np


def ranking_totals(ranked_items, users, targets):
    k = ranked_items.shape[1]
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal_prefix = np.r_[0, np.cumsum(discounts)]
    recall, ndcg = 0.0, 0.0
    for user, items in zip(users, ranked_items):
        relevant = targets[user]
        rank = {item: index for index, item in enumerate(items)}
        hits = [rank[item] for item in relevant if item in rank]
        recall += len(hits) / len(relevant)
        ndcg += sum(discounts[index] for index in hits) / ideal_prefix[min(k, len(relevant))]
    return recall, ndcg
