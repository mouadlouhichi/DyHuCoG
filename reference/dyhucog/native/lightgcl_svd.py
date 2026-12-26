"""Numerically checked, isolated CPU SVD for the LightGCL baseline only."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

BACKEND_ENV = "DYHUCOG_LIGHTGCL_SVD"
BACKENDS = ("inprocess_arpack", "isolated_arpack", "isolated_propack")


def backend():
    name = os.environ.get(BACKEND_ENV, BACKENDS[0])
    if name not in BACKENDS:
        raise ValueError("Unknown LightGCL SVD backend: " + name)
    return name


def verify(a, u, s, vt, rank):
    assert u.shape == (a.shape[0], rank) and vt.shape == (rank, a.shape[1])
    assert s.shape == (rank,) and all(np.isfinite(x).all() for x in (u, s, vt))
    scale = max(float(np.linalg.norm(s)), np.finfo(np.float64).tiny)
    residual = max(np.linalg.norm(a @ vt.T - u*s), np.linalg.norm(a.T @ u - vt.T*s))/scale
    orthogonality = max(np.linalg.norm(u.T @ u-np.eye(rank)), np.linalg.norm(vt @ vt.T-np.eye(rank)))
    if not (residual < 1e-5 and orthogonality < 1e-4):
        raise ValueError(f"LightGCL SVD residual={residual}, orthogonality={orthogonality}")
    return float(residual), float(orthogonality)


def isolated_svd(a, rank, seed, solver):
    """Same full matrix/rank/seed; no TensorFlow or GPU in the solver process."""
    a = a.astype(np.float64).tocsr()
    with tempfile.TemporaryDirectory(prefix="dyhucog-svd-") as tmp:
        matrix, result = Path(tmp)/"matrix.npz", Path(tmp)/"result.npz"
        sparse.save_npz(matrix, a, compressed=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONFAULTHANDLER="1")
        child = subprocess.run([sys.executable, "-m", "dyhucog.native.lightgcl_svd",
            str(matrix), str(result), str(rank), str(seed), solver], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        if child.returncode:
            raise RuntimeError(f"Isolated {solver} failed ({child.returncode}):\n{child.stdout}")
        with np.load(result, allow_pickle=False) as z:
            u, s, vt = z["u"], z["s"], z["vt"]
        residual, orthogonality = verify(a,u,s,vt,rank)
        print(f"LightGCL {solver}: rank={rank} residual={residual:.3g} orthogonality={orthogonality:.3g}",flush=True)
        return u,s,vt


def lightgcl_svd(a, rank, seed):
    name=backend()
    if name == "inprocess_arpack":
        return svds(a.astype(np.float64), k=rank, random_state=seed)
    return isolated_svd(a,rank,seed,name.removeprefix("isolated_"))


def _worker():
    matrix, result, rank, seed, solver = sys.argv[1:]
    a=sparse.load_npz(matrix).astype(np.float64)
    rank,seed=int(rank),int(seed)
    if solver not in ("arpack","propack"):
        raise ValueError(solver)
    kw=dict(k=rank,which="LM",solver=solver,random_state=seed)
    if solver=="propack":
        # PROPACK's internal tolerance is squared by SciPy. Check the
        # returned vectors explicitly, rather than trusting the stopping rule.
        kw.update(tol=1e-4,maxiter=1024)
    u,s,vt=svds(a,**kw)
    verify(a,u,s,vt,rank)
    np.savez(result,u=u,s=s,vt=vt)


if __name__ == "__main__":
    _worker()
