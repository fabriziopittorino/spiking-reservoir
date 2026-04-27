import gzip
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve


def _hash_file(path, algorithm="md5", chunk_size=65535):
    hasher = hashlib.sha256() if algorithm == "sha256" else hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_file(path, expected_hash, algorithm="auto"):
    if algorithm == "auto":
        algorithm = "sha256" if len(expected_hash) == 64 else "md5"
    return _hash_file(path, algorithm=algorithm) == str(expected_hash)


def _get_file(fname, origin, md5_hash=None, cache_dir=None, cache_subdir="datasets"):
    file_hash = md5_hash
    hash_algorithm = "md5"

    cache_root = Path(cache_dir).expanduser() if cache_dir else Path.home() / ".data-cache"
    # Windows-style paths in config should not create odd relative dirs on Unix.
    if os.name != "nt" and cache_dir and len(cache_dir) >= 3 and cache_dir[1:3] == ":/":
        cache_root = Path("/tmp/.data-cache")
    if not os.access(cache_root, os.W_OK):
        cache_root = Path("/tmp/.data-cache")
    data_dir = cache_root / cache_subdir
    cache_root.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    destination = data_dir / fname
    needs_download = not destination.exists()
    if destination.exists() and file_hash is not None:
        if not _validate_file(destination, file_hash, algorithm=hash_algorithm):
            needs_download = True

    if needs_download:
        print(f"Downloading data from {origin}")
        try:
            urlretrieve(origin, destination)
        except HTTPError as exc:
            if destination.exists():
                destination.unlink()
            raise RuntimeError(f"URL fetch failure on {origin}: {exc.code} -- {exc.msg}") from exc
        except URLError as exc:
            if destination.exists():
                destination.unlink()
            raise RuntimeError(f"URL fetch failure on {origin}: {exc.errno} -- {exc.reason}") from exc

    return destination


def _get_and_gunzip(origin, filename, md5hash=None, cache_dir=None, cache_subdir="datasets"):
    gz_path = _get_file(
        filename,
        origin,
        md5_hash=md5hash,
        cache_dir=cache_dir,
        cache_subdir=cache_subdir,
    )
    out_path = Path(str(gz_path)[:-3])
    if (not out_path.exists()) or (gz_path.stat().st_mtime > out_path.stat().st_mtime):
        print(f"Decompressing {gz_path}")
        with gzip.open(gz_path, "rb") as fin, out_path.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    return out_path


def get_shd_dataset(cache_dir, cache_subdir):
    base_url = "https://zenkelab.org/datasets"
    response = urllib.request.urlopen(f"{base_url}/md5sums.txt")
    lines = response.read().decode("utf-8").split("\n")
    file_hashes = {
        line.split()[1]: line.split()[0]
        for line in lines
        if len(line.split()) == 2
    }

    files = ["shd_train.h5.gz", "shd_test.h5.gz"]
    for filename in files:
        origin = f"{base_url}/{filename}"
        h5_path = _get_and_gunzip(
            origin,
            filename,
            md5hash=file_hashes[filename],
            cache_dir=cache_dir,
            cache_subdir=cache_subdir,
        )
        print(f"Available at: {h5_path}")
