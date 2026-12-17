"""Only the fifteen V9.2 members pinned in the reviewed FULL archive may hydrate models."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from experiments.v92.plan import BY_ID, PROTOCOL
from experiments.v92.worker import identity

SOURCE = "0eac8a11a159c8964a3ebf1b7bb382f3ac3a8df5"
FULL_SHA = "30fe707b554667e715954364671e9e453abeaf60a6ec2f62df1a17936e5aff64"
HASHES = json.loads(Path(__file__).with_name("parents.json").read_bytes())
SLIM = "ELENDRIL_V93_PARENTS.zip"


def locate(inputs):
    explicit = os.environ.get("V93_PARENTS")
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    for name in (SLIM, "ELENDRIL_V92_FULL.zip"):
        hits = list(inputs.rglob(name))
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise ValueError("Set V93_PARENTS to one archive")
    roots = [
        p.parent.parent
        for p in inputs.rglob("decision-S20-split_value-421.pt")
        if p.parent.name == "weights"
    ]
    if len(roots) == 1:
        return roots[0]
    if roots:
        raise ValueError("Multiple expanded parent sets. Set V93_PARENTS.")
    raise FileNotFoundError(
        "Attach ELENDRIL_V93_PARENTS.zip or the original ELENDRIL_V92_FULL.zip"
    )


def member(z, key):
    path = f"weights/{key}.pt"
    if z.namelist().count(path) != 1 or z.getinfo(path).file_size > 128 * 2**20:
        raise ValueError("Missing, duplicated or oversized parent " + key)
    data = z.read(path)
    if hashlib.sha256(data).hexdigest() != HASHES[key]:
        raise ValueError("V9.2 checkpoint hash mismatch " + key)
    return data


def load(key, archive=None):
    archive = Path(archive or os.environ["V93_PARENTS"])
    if archive.is_dir():
        data = expanded(archive, key)
    else:
        with ZipFile(archive) as z:
            data = member(z, key)
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if (
        state["spec"] != identity(BY_ID[key], SOURCE)
        or state["spec"]["protocol"] != PROTOCOL
    ):
        raise ValueError("Parent lineage mismatch")
    return state["model"]


def expanded(root, key):
    expected = HASHES[key]
    path = root / "weights" / (key + ".pt")
    if path.stat().st_size > 128 * 2**20:
        raise ValueError("Oversized parent " + key)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("V9.2 checkpoint hash mismatch " + key)
    return data


def check(path):
    if Path(path).is_dir():
        for key in HASHES:
            expanded(Path(path), key)
        return len(HASHES)
    with ZipFile(path) as z:
        for key in HASHES:
            member(z, key)
    return len(HASHES)


def pack(source, dest):
    if source.resolve() == dest.resolve() or dest.exists():
        raise FileExistsError(dest)
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FULL_SHA:
            raise ValueError("Wrong V9.2 FULL")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / SLIM
        with ZipFile(source) as z, ZipFile(staged, "w") as out:
            for key in HASHES:
                out.writestr(f"weights/{key}.pt", member(z, key))
        check(staged)
        staged.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    pack(args.source, args.dest)
