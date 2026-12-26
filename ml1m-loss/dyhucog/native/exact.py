import numpy as np

def exact(utility, size):
    from math import comb
    credit = np.zeros(size)
    for mask in range(1 << size):
        present = mask.bit_count()
        for player in range(size):
            bit = 1 << player
            if not mask & bit:
                credit[player] += (utility(mask | bit) - utility(mask))/(size*comb(size-1, present))
    return credit
