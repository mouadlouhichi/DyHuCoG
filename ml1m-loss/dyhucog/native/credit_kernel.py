"""Exact coalition ranking accelerator. C++ only ranks known FP64 score rows.
No fast-math, new candidate, random draw or change to the utility."""
import ctypes as C
import functools
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
extern "C" void rank_rows(const double *scores, int rows, int cols, int k,
                          int32_t *out) {
    std::vector<int> positions(k);
    std::vector<double> best(k);
    for (int r=0; r<rows; ++r) {
        const double *s=scores+(size_t)r*cols;
        int n=0;
        for(int j=0;j<cols;++j) {
            const double v=s[j]>0 ? s[j] : 0.;
            if(n==k && v<=best[k-1]) continue; // ascending IDs: existing ties win
            int lo=0,hi=n;
            while(lo<hi) { int m=(lo+hi)/2; if(best[m]>=v) lo=m+1; else hi=m; }
            int end=std::min(n,k-1);
            for(int z=end;z>lo;--z) {best[z]=best[z-1];positions[z]=positions[z-1];}
            best[lo]=v;positions[lo]=j;
            n=std::min(n+1,k);
        }
        for(int j=0;j<k;++j) out[(size_t)r*k+j]=positions[j];
    }
}
// A single-support candidate has a fixed score whenever its player is present.
// Only the first k of its own group can ever be live top-k. Multi-support
// columns are never pruned. All comparisons use descending score, then ID.
struct Entry { double score; int col; };
static bool better(const Entry &a, const Entry &b) {
    return a.score>b.score || (a.score==b.score && a.col<b.col);
}
static void insert_top(std::vector<Entry> &top, Entry e, int k) {
    if (!(e.score>0)) return;
    if ((int)top.size()==k && !better(e,top.back())) return;
    auto where=std::lower_bound(top.begin(),top.end(),e,better);
    top.insert(where,e);
    if ((int)top.size()>k) top.pop_back();
}
extern "C" void rank_coalitions(const double *matrix, int players, int cols,
        const int32_t *masks, int rows, int k, int32_t *out, uint8_t *live) {
    std::vector<std::vector<Entry>> singles(players);
    std::vector<int> multi;
    for(int j=0;j<cols;++j) {
        int owner=-1;
        for(int i=0;i<players;++i) if(matrix[(size_t)i*cols+j]!=0.) {
            if(owner!=-1) {owner=-2;break;}
            owner=i;
        }
        if(owner>=0) insert_top(singles[owner],{matrix[(size_t)owner*cols+j],j},k);
        else if(owner==-2) multi.push_back(j);
    }
    // Identical ascending-player additions to the old dense subset DP.
    const int width=multi.size(), size=1<<players;
    std::vector<double> scores((size_t)size*width,0.);
    for(int bit=0;bit<players;++bit) {
        int low=1<<bit;
        for(int m=0;m<low;++m)
            for(int j=0;j<width;++j)
                scores[(size_t)(m+low)*width+j]=scores[(size_t)m*width+j]+matrix[(size_t)bit*cols+multi[j]];
    }
    std::vector<Entry> top;top.reserve(k+1);
    for(int r=0;r<rows;++r) {
        int mask=masks[r];
        top.clear();
        for(int i=0;i<players;++i) if(mask&(1<<i))
            for(const auto &e:singles[i]) {
                if((int)top.size()==k && !better(e,top.back())) break;
                insert_top(top,e,k);
            }
        for(int j=0;j<width;++j)
            insert_top(top,{scores[(size_t)mask*width+j],multi[j]},k);
        for(int j=0;j<k;++j) {
            bool valid=j<(int)top.size();
            out[(size_t)r*k+j]=valid?top[j].col:0;
            live[(size_t)r*k+j]=valid;
        }
    }
}

"""

_build_root = None
_worker_library = None

@functools.lru_cache(maxsize=1)
def kernel_library():
    """Keep one parent-owned compiled library alive across refresh worker pools."""
    global _build_root
    if _worker_library is not None:
        return _worker_library
    _build_root = tempfile.TemporaryDirectory(prefix="dyhucog-credit-")
    root=Path(_build_root.name)
    src=root/"rank.cpp";lib=root/"rank.so"
    src.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-fPIC","-shared",
                    "-fno-fast-math","-ffp-contract=off",str(src),"-o",str(lib)],check=True)
    return str(lib)

def use_parent_library(path):
    """Called only by spawned workers with the parent-created private library."""
    global _worker_library
    _worker_library=str(path)
    kernel_library.cache_clear()
    _kernel.cache_clear()
    _coalition_kernel.cache_clear()

@functools.lru_cache(maxsize=1)
def _kernel():
    dll=C.CDLL(kernel_library())
    fn=dll.rank_rows
    fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS"),
                 C.c_int,C.c_int,C.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")]
    fn.restype=None
    return fn

def rank_scores(scores,k):
    scores=np.ascontiguousarray(scores,dtype=np.float64)
    rows,cols=scores.shape;k=min(k,cols)
    out=np.empty((rows,k),np.int32)
    if k: _kernel()(scores,rows,cols,k,out)
    return out

@functools.lru_cache(maxsize=1)
def _coalition_kernel():
    dll=C.CDLL(kernel_library())
    fn=dll.rank_coalitions
    fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS"),
                 C.c_int,C.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"),
                 C.c_int,C.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"),
                 np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")]
    fn.restype=None
    return fn

def rank_coalitions(matrix,masks,k):
    """Live top-k of exact coalition sums; masked padding has no utility."""
    matrix=np.ascontiguousarray(matrix,dtype=np.float64)
    masks=np.ascontiguousarray(masks,dtype=np.int32)
    players,cols=matrix.shape
    k=min(k,cols)
    out=np.empty((len(masks),k),np.int32)
    live=np.empty(out.shape,np.uint8)
    if k:_coalition_kernel()(matrix,players,cols,masks,len(masks),k,out,live)
    return out,live.view(np.bool_)
