import math
import numpy as np

def mask_game(n):
    masks=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.float64)
    coeff=np.zeros((n,1<<n))
    bz=np.zeros_like(coeff)
    for i in range(n):
        for s in range(1<<n):
            if s&(1<<i):continue
            k=s.bit_count()
            w=1/(n*math.comb(n-1,k))
            coeff[i,s]-=w;coeff[i,s|(1<<i)]+=w
            bz[i,s]-=1/(1<<(n-1));bz[i,s|(1<<i)]+=1/(1<<(n-1))
    return masks,coeff,bz
