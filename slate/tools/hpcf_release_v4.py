"""Fetch and verify only the authors' released benchmark data."""

import hashlib
import io
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import Request, urlopen

# Ported from phd/documents/dyhucog_final/download_data.py, historical
# branch feat/dyhucog-ml10m-published-protocol. Published release only.
SPLIT_HASHES = {
    "ml10m": ("54aa17c3ba7901e890cf5ba0895f92cacf667b77c4a66bfe019a570a21af41d5",
              "0f2b6f87b87a4af2c3c99fad62b260c7d7a20ef21a1b7bd0ea027760fb4aceb4",
              "ac083f426a699e99173f1d343df35a3ac0f77f6f35ee2dd05a2ea5a9289a1a7e"),
    "amazon": ("1edd2a596f6990d251e0872dd3217f74ee9ecdfd1636fba516e40c8d892b99be",
               "02d479710d69b8d2c09594889b73f91515efd8cae72d7c641cc0985f1ec8b344",
               "8d6166faec027053cf1b086145d5b32a9d755d07a420e91fe4df19be47e84")
}


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


ARCHIVE_SHA256 = {
    'amazon.rar': '4eef98de29004f373ffa9d1ea352816505c90b81c7b9390529e884413643b78e',
    'ml10m.part01.rar': 'd076d8c4031203716c752fdd0d845a8d9fc968710ee119e7cd2a056221d49945',
    'ml10m.part02.rar': 'da4dcdc5a7ce87383abc3817a03488595baea094f3262489966e28747dd32f03',
    'ml10m.part03.rar': 'a0f5c76da14ada2622049f277301c7700c4be3a7f633354e4a6696f532a8a068',
    'ml10m.part04.rar': 'd0d0fabd99d0c70a016a0e504239325b7badd46e2611e9189abd3138981db21a',
    'ml10m.part05.rar': 'fdcbb34e529796678bfb78ce11468e006993e1b40ba5febda054d8ed323a49be',
    'ml10m.part06.rar': '0b1a95fd693e40c3a58dabdde36384e9db1b75c3ddfe09ba7a0cdc0e6a0edd3e',
    'ml10m.part07.rar': 'd9bfb0d6eb21e1a84c4b42488db3b5ca4d3fac81597fbfb07d217591a0367230',
    'ml10m.part08.rar': '1dbce1d535c0ff5430dd2a2043d4ba254d6c20cbb4274188cdcaaba7bd75b422',
}


# Release archives and binary checksums from RARLAB 7.23.
UNRAR_RELEASES = {
    ('darwin', 'arm64'): (
        'rarmacos-arm-723.tar.gz',
        '68b393c000758d477fde43c955ff7542f12f76f3f5e87cdda923152fc791bd4d',
        '99720d63484b8db77db43477db095f198d52b34515938d4ee7b165c59fa1cbe9',
    ),
    ('linux', 'x86_64'): (
        'rarlinux-x64-723.tar.gz',
        '759b4b6aa0d9f77131882162951193f3a0e54bf60e1d8dc4255aa308accab588',
        '926d3a00775ed96afccfdef69c3781334b71ccdb733931edf30f4866e4f08410',
    ),
}


def rar_extractor(work):
    search_path = os.environ.get('PATH', os.defpath)
    if sys.platform == 'darwin':
        search_path = os.pathsep.join((search_path, '/opt/homebrew/bin', '/usr/local/bin'))
    for name in ('unrar', 'unar'):
        executable = shutil.which(name, path=search_path)
        if executable:
            return name, Path(executable)

    system = (sys.platform, platform.machine().lower())
    release = UNRAR_RELEASES.get(system)
    if release is None:
        raise RuntimeError('Install unar or unrar and restart the Jupyter kernel.')
    filename, archive_sha, binary_sha = release
    cache = work / 'rar-tools'
    cache.mkdir(exist_ok=True)
    binary = cache / f'unrar-7.23-{system[0]}-{system[1]}'
    if binary.is_file() and os.access(binary, os.X_OK) and checksum(binary) == binary_sha:
        return 'unrar', binary

    print('Downloading UnRAR 7.23 into the notebook workspace.', flush=True)
    url = f'https://www.rarlab.com/rar/{filename}'
    try:
        with urlopen(url, timeout=30) as response:
            archive = response.read(2_000_001)
    except OSError as exc:
        raise RuntimeError(
            f'Could not download UnRAR from {url}. Install unar in Terminal '
            '(brew install unar on macOS), then rerun the notebook.'
        ) from exc
    if hashlib.sha256(archive).hexdigest() != archive_sha:
        raise ValueError(f'The downloaded RARLAB archive failed its checksum: {url}.')

    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as bundle:
        with bundle.extractfile('rar/unrar') as member:
            payload = member.read()
    if hashlib.sha256(payload).hexdigest() != binary_sha:
        raise ValueError('The UnRAR executable failed its checksum.')
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        staging = Path(directory) / 'unrar'
        staging.write_bytes(payload)
        staging.chmod(0o755)
        staging.replace(binary)
    return 'unrar', binary


RELEASE_REVISION = 'af4ba1a635668effcf02a587f1a9b93b3d369853'
ARCHIVE_BASE = 'https://api.github.com/repositories/588049276/contents/Data'


def _archive_names(dataset):
    if dataset == 'ml10m':
        return tuple(f'ml10m.part{part:02d}.rar' for part in range(1, 9))
    return ('amazon.rar',)


def _archive_path(name, cache):
    candidate = cache / name
    if candidate.is_file() and checksum(candidate) == ARCHIVE_SHA256[name]:
        return candidate
    print(f'Downloading official benchmark data {name}', flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        stage = Path(directory) / name
        request = Request(f'{ARCHIVE_BASE}/{name}?ref={RELEASE_REVISION}',
                          headers={'Accept': 'application/vnd.github.raw+json'})
        with urlopen(request, timeout=60) as response, stage.open('wb') as stream:
            shutil.copyfileobj(response, stream)
        if checksum(stage) != ARCHIVE_SHA256[name]:
            raise ValueError(f'Official archive failed its checksum: {name}')
        stage.replace(candidate)
    return candidate


def download_splits(dataset, target):
    cache = target.parent / '.downloads'
    if cache.resolve() != cache:
        raise ValueError(f'Expected a local cache directory: {cache}')
    cache.mkdir(parents=True, exist_ok=True)
    program_name, program = rar_extractor(cache)
    parts = [_archive_path(name, cache) for name in _archive_names(dataset)]
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        stage = Path(directory) / 'extract'
        stage.mkdir()
        if program_name == 'unrar':
            args = [program, 'x', '-idq', '-o-', parts[0], str(stage) + os.sep]
        else:
            args = [program, '-q', '-D', '-o', stage, parts[0]]
        subprocess.run(args, check=True)
        verified = Path(directory) / 'verified'
        verified.mkdir()
        for name, digest in zip(('trnMat.pkl', 'valMat.pkl', 'tstMat.pkl'), SPLIT_HASHES[dataset]):
            matches = list(stage.rglob(name))
            if len(matches) != 1 or checksum(matches[0]) != digest:
                raise ValueError(f'Invalid released split: {dataset}/{name}')
            matches[0].replace(verified / name)
        try:
            verified.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            for name in verified.iterdir():
                name.replace(target / name.name)

def load_verified(dataset,target):
    # Unpickle ONLY the three known byte-for-byte pinned public matrices.
    # Never load arbitrary user-supplied pickles or infer metadata alignment.
    import pickle
    import numpy as np
    import scipy.sparse as sp
    from dyhucog.data import Data
    target=Path(target).resolve()
    names=("trnMat.pkl","valMat.pkl","tstMat.pkl")
    if not all((target/n).is_file() for n in names):
        download_splits(dataset,target)
    mats=[]
    for name,digest in zip(names,SPLIT_HASHES[dataset]):
        p=target/name
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError("Unrecognized official split: "+str(p))
            f.seek(0);x=pickle.load(f,encoding="latin1")
        if not sp.issparse(x):raise ValueError("not sparse: "+name)
        x=x.tocsr().astype(np.float32);x.sum_duplicates();x.eliminate_zeros();x.sort_indices()
        if not np.isfinite(x.data).all() or (x.data<0).any():raise ValueError("bad interaction values")
        x.data[:]=1;mats.append(x)
    tr,va,te=mats
    if np.any(np.diff(tr.indptr)==0):raise ValueError("Official split has cold users; current backbone requires an explicit cold-user protocol, not silent filtering")
    return Data(tr,sp.csr_matrix(tr.shape,dtype=np.float32),va,te,
                sp.csr_matrix((tr.shape[1],0),dtype=np.float32),
                sp.csr_matrix((tr.shape[0],0),dtype=np.float32),np.arange(tr.shape[0]),np.arange(tr.shape[1]),
                "HPCF-pinned-"+dataset+"-release-no-verified-metadata-not-original-paper-parity").validate()
