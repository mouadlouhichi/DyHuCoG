"""Launch helpers; keep the locked scientific implementations unchanged."""
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


def runtime_env(source=None, env=None):
    env = dict(os.environ if env is None else env)
    if source is not None:
        # Only the verified package parent should resolve the isolated workers.
        env["PYTHONPATH"] = str(Path(source).resolve())
        env.pop("PYTHONHOME", None)
    vendor = Path(sysconfig.get_path("purelib")) / "nvidia"
    libs = sorted(str(p) for p in vendor.glob("*/lib") if p.is_dir())
    if libs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    bins = sorted(str(p) for p in vendor.glob("*/bin") if p.is_dir())
    if bins:
        env["PATH"] = os.pathsep.join(bins + [env.get("PATH", "")])
    return env


def check_amazon_import(source, env):
    """Use the same ordinary Python subprocess import as the locked solvers."""
    source = Path(source).resolve()
    code = """import importlib.util, pathlib, sys
expected = pathlib.Path(sys.argv[1]).resolve()
for module in ('attention', 'lightgcl_svd'):
    spec = importlib.util.find_spec('dyhucog.native.' + module)
    assert spec and pathlib.Path(spec.origin).resolve() == expected / 'dyhucog/native' / (module + '.py'), (module, spec)
print('Verified isolated solver imports.')
"""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-c", code, str(source)], cwd=tmp, env=env, check=True)
