"""Isolated FP64 Cholesky inverse, with a numerical residual gate.

Avoids the SciPy LAPACK crash observed on Modal without changing the EASE
objective, ridge, input matrix or final normalization.
"""
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np


def inverse_spd(gram, threads=4):
    a=np.ascontiguousarray(gram,dtype=np.float64)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 1<=len(a)<=6000:
        raise ValueError("Invalid bounded EASE matrix")
    if not np.isfinite(a).all() or not np.array_equal(a,a.T):
        raise ValueError("EASE Gram must be finite and symmetric")
    if not 1<=threads<=32:raise ValueError("Invalid solver threads")
    source=Path(__file__).with_suffix(".cpp")
    started=perf_counter()
    with tempfile.TemporaryDirectory(prefix="dyhucog-ease-") as tmp:
        root=Path(tmp)
        binary, input_path, output_path=root/"ease", root/"gram.bin", root/"inverse.bin"
        subprocess.run([os.environ.get("CXX","g++"),"-O3","-std=c++17","-fopenmp",
                        str(source),"-o",str(binary)],check=True,timeout=120)
        a.tofile(input_path)
        env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC="FALSE")
        subprocess.run([str(binary),str(len(a)),str(input_path),str(output_path)],
                       env=env,check=True,timeout=600)
        if output_path.stat().st_size!=a.nbytes:
            raise ValueError("Incorrect inverse byte count")
        inv=np.fromfile(output_path,dtype=np.float64).reshape(a.shape)
    if not np.isfinite(inv).all() or not np.array_equal(inv,inv.T) or np.any(np.diag(inv)<=0):
        raise ValueError("Nonfinite, asymmetric or nonpositive-diagonal inverse")
    # Fixed independent probes, no BLAS/LAPACK; verify A(PV)=V.
    v=np.random.default_rng(20261224).choice([-1.,1.],size=(len(a),8))
    pv=np.einsum("ij,jk->ik",inv,v,optimize=False)
    residual=np.einsum("ij,jk->ik",a,pv,optimize=False)-v
    error=float(np.max(np.abs(residual)))
    if not np.isfinite(error) or error>1e-7:
        raise ValueError(f"EASE inverse residual too large: {error}")
    print(f"EASE isolated FP64 inverse: n={len(a)} residual={error:.3g} seconds={perf_counter()-started:.2f}",flush=True)
    return inv,error
