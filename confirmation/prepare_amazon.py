"""Recover the exact locked source and stage the original validation inputs."""
from pathlib import Path
import shutil
import tempfile
import zipfile
from amazon_campaign import LOCK, digest, require, verify_source, verify_receipts

HERE = Path(__file__).resolve().parent


def ensure_source(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        verify_source(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="amazon-source-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "source"
        with zipfile.ZipFile(HERE / "amazon_source_base.zip") as archive:
            archive.extractall(staged)
        shutil.copyfile(HERE / "amazon-v2-training.py", staged / "dyhucog/native/training.py")
        verify_source(staged)
        staged.rename(destination)
    return destination


def stage_inputs(inputs, work):
    inputs, work = Path(inputs).resolve(), Path(work).resolve()
    require(inputs.is_dir(), "Input directory not found")
    work.mkdir(parents=True, exist_ok=True)
    source = ensure_source(work / "source")
    data = work / "amazon.rar"
    expected = LOCK["protocol_lock"]["archive_sha256"]
    if not data.is_file():
        candidates = sorted({p for n in ("amazon.rar", "amazon.rar.bin") for p in inputs.rglob(n) if p.is_file()})
        matches = [p for p in candidates if digest(p) == expected]
        require(bool(matches), "No exact original amazon.rar (or amazon.rar.bin) found")
        tmp = data.with_suffix(".part")
        shutil.copyfile(matches[0], tmp)
        require(digest(tmp) == expected, "Staged archive mismatch")
        tmp.replace(data)
    require(digest(data) == expected, "Staged archive hash mismatch")
    receipts = work / "receipts" / "amazon-stage-c-v2-recovered" / "amazon"
    def matches(root):
        return all((root / p).is_file() and digest(root / p) == LOCK[k] for p, k in (
            ("diagnostic/summary.json", "diagnostic_summary_sha256"),
            ("validation120/summary.json", "validation_summary_sha256")))
    if not receipts.exists():
        def find(root):
            return sorted({p.parent.parent for p in root.rglob("summary.json")
                           if p.parent.name == "diagnostic" and matches(p.parent.parent)})
        candidates = find(inputs)
        with tempfile.TemporaryDirectory(prefix="amazon-receipts-", dir=work) as tmp:
            if not candidates:
                for i, archive in enumerate(sorted(inputs.rglob("amazon-stage-c-v2-evidence.zip"))):
                    with zipfile.ZipFile(archive) as z:
                        z.extractall(Path(tmp) / str(i))
                candidates = find(Path(tmp))
            require(bool(candidates), "Original validation receipts not found (ZIP or extracted directories)")
            verify_receipts(candidates[0])
            staged = Path(tmp) / "verified"
            shutil.copytree(candidates[0], staged)
            receipts.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(receipts)
    verify_receipts(receipts)
    return source, receipts, data
