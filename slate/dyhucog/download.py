"""Download official MovieLens archives, validate, and cache atomically."""
from pathlib import Path
import argparse
import hashlib
import shutil
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile

SOURCES = {
    "ml10m": ("https://files.grouplens.org/datasets/movielens/ml-10m.zip", "ml-10m.zip",
              ("ml-10M100K/ratings.dat", "ml-10M100K/movies.dat")),
    "ml100k": ("https://files.grouplens.org/datasets/movielens/ml-100k.zip", "ml-100k.zip",
               ("ml-100k/u.data", "ml-100k/u.item", "ml-100k/u.user")),
    "ml1m": ("https://files.grouplens.org/datasets/movielens/ml-1m.zip", "ml-1m.zip",
             ("ml-1m/ratings.dat", "ml-1m/movies.dat", "ml-1m/users.dat")),
}

def valid_archive(path, dataset):
    try:
        with ZipFile(path) as archive:
            required = SOURCES[dataset][2]
            if not all(name in archive.namelist() and archive.getinfo(name).file_size > 0 for name in required):
                return False
            return archive.testzip() is None
    except (BadZipFile, OSError, RuntimeError):
        return False

def ensure_dataset(dataset, path=None):
    if dataset == "synthetic":
        return None
    if dataset == "amazon":
        path = Path(path or "data/amazon-book").expanduser()
        missing = [name for name in ("train.txt", "test.txt") if not (path/name).is_file()]
        if missing:
            raise FileNotFoundError(f"Amazon-Book released split files missing in {path}: {', '.join(missing)}. Supply the intended benchmark split; no automatic substitution.")
        return path
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset: {dataset}")
    url, filename, _ = SOURCES[dataset]
    path = Path(path or Path("data")/filename).expanduser()
    if path.is_file() and valid_archive(path, dataset):
        print(f"Using cached {dataset}: {path}", flush=True)
        return path
    if path.exists() and not path.is_file():
        raise ValueError(f"Dataset destination must be a ZIP file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"Invalid or incorrect archive at {path}; replacing only after validation.", flush=True)
    last = None
    for attempt in range(3):
        temp = None
        try:
            print(f"Downloading {dataset} from {url} (attempt {attempt+1}/3)", flush=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".part", delete=False) as dest:
                temp = Path(dest.name)
                with urlopen(Request(url, headers={"User-Agent": "DyHuCoG-X/1.0"}), timeout=90) as src:
                    shutil.copyfileobj(src, dest, length=1024*1024)
            if not valid_archive(temp, dataset):
                raise ValueError("Download is not a valid expected MovieLens archive")
            sha = hashlib.sha256(temp.read_bytes()).hexdigest()
            temp.replace(path)
            print(f"Ready: {path} ({path.stat().st_size:,} bytes; SHA256 {sha})", flush=True)
            return path
        except (OSError, ValueError, BadZipFile, RuntimeError) as exc:
            last = exc
            if attempt < 2:
                time.sleep(2**attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {dataset} from {url}. Check internet access (enable Internet in Kaggle), or place the official ZIP at {path}. Last error: {last}") from last

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=[*SOURCES, "amazon"])
    p.add_argument("--data")
    a = p.parse_args()
    ensure_dataset(a.dataset, a.data)
