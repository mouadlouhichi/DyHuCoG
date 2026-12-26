"""Verify the vendored historical implementation instead of the old Git HEAD."""
from pathlib import Path
import hashlib
import json

def verify(ref):
    root = Path(__file__).resolve().parent
    if Path.cwd().resolve() != root:
        raise RuntimeError("Run from " + str(root))
    lock = json.loads((root / "source-lock.json").read_text())
    actual = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for name in ("dyhucog", "experiments")
              for p in (root / name).rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    if lock["source_commit"] != ref or actual != lock["files"]:
        raise RuntimeError("Historical source mismatch")
    print("Verified source:", ref)
