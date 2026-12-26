"""Check HST products against a manifest without changing the data tree."""

import csv
import hashlib
import shutil
from pathlib import Path


def rows(manifest):
    with Path(manifest).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def file_hash(path):
    with Path(path).open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def check(root, manifest, *, hashes=False):
    """Yield the manifest rows whose file has the listed size, and digest with `hashes`."""
    root = Path(root).resolve()
    seen = set()
    for row in rows(manifest):
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or path in seen:
            raise ValueError(f"Unexpected or duplicate path: {path}")
        seen.add(path)
        if path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"File size mismatch: {path}")
        if hashes and file_hash(path) != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        yield row
    if not seen:
        raise ValueError(f"Empty manifest: {manifest}")


def copy(root, manifest, dest):
    """Verified working copies. The drizzle steps write flags into their inputs."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for row in rows(manifest):
        source = Path(root) / row["path"]
        target = dest / source.name
        if not target.exists():
            shutil.copyfile(source, target)
        if file_hash(target) != row["sha256"]:
            raise ValueError(target)
