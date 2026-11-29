"""Read-only, named donor restoration. Never deserialize an unregistered archive."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile
import torch

ARCHIVE_PINS = {
    "AVENDI_Y4_FULL.zip": "7d006b2e72c18ed5a763d873cb23c5bba053e6ce8426c79ad13cb1857c2bb4a1",
    "AVENDI_Y5_FULL.zip": "f144523c0e3f7822e53c6516913a3840a0ca2a5be9cc15105defd28526146797",
    "AVENDI_Y6_FULL.zip": "1edf8403508888f7ad00d2a3e669f44262aa0be412f4dcd11bc21e0e902bf4e4",
}

class MissingDonor(RuntimeError):
    pass


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def locate(inputs, filename):
    if filename not in ARCHIVE_PINS:
        raise ValueError("unregistered archive")
    found = set()
    for root in map(Path, inputs):
        if root.is_file() and root.name == filename:
            found.add(root.resolve())
        elif root.is_dir():
            found.update(x.resolve() for x in root.rglob(filename) if x.is_file())
    if len(found) != 1:
        raise MissingDonor(f"{filename}: expected one archive, found {len(found)}")
    return next(iter(found))


def checked_archive(inputs, filename, cache_root=None):
    path = locate(inputs, filename)
    expected = ARCHIVE_PINS[filename]
    # Avoid repeatedly hashing multi-GB read-only inputs. Cache only inside
    # the current run and bind it to path, file identity, size and timestamps.
    stat = path.stat()
    key = [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]
    cache = Path(cache_root)/"donor-custody"/(filename+".json") if cache_root else None
    receipt = None
    if cache and cache.exists():
        try:
            saved = json.loads(cache.read_text())
            if saved.get("file_identity") == key and saved.get("sha256") == expected:
                receipt = saved
        except (OSError, ValueError):
            pass
    if receipt is None:
        sha = file_sha(path)
        if sha != expected:
            raise ValueError(f"archive hash mismatch: {filename}")
        receipt = {"path":str(path),"sha256":sha,"file_identity":key,"size":stat.st_size}
        if cache:
            cache.parent.mkdir(parents=True,exist_ok=True)
            import os
            tmp = cache.with_name(cache.name+f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(receipt,sort_keys=True))
            tmp.replace(cache)
    return path, receipt


def load_named(inputs, filename, lineage, *, expected_updates=None, cache_root=None):
    path, custody = checked_archive(inputs, filename, cache_root)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive members")
        pointers = [n for n in names if n.split("/")[-2:] == [lineage,"LATEST"]]
        if len(pointers) != 1:
            raise MissingDonor(f"{filename}: unique LATEST for {lineage} not found")
        pointer = pointers[0]
        digest = z.read(pointer).decode("ascii").strip()
        if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid checkpoint pointer")
        root = pointer.rsplit("/",1)[0]+"/objects/"+digest+"/"
        manifest_bytes = z.read(root+"manifest.json")
        if hashlib.sha256(manifest_bytes).hexdigest()!=digest:
            raise ValueError("checkpoint manifest hash mismatch")
        manifest = json.loads(manifest_bytes)
        if manifest.get("lineage_id")!=lineage:
            raise ValueError("checkpoint lineage mismatch")
        state=manifest["state"]
        updates=int(state["global_update"])
        if expected_updates is not None and updates!=expected_updates:
            raise ValueError(f"unexpected donor updates: {updates}")
        component=[x for x in manifest["components"] if x["name"]=="model.bin"]
        if len(component)!=1:
            raise ValueError("missing unique model component")
        raw=z.read(root+"model.bin")
        if hashlib.sha256(raw).hexdigest()!=component[0]["sha256"] or len(raw)!=int(component[0]["byte_size"]):
            raise ValueError("model payload hash/size mismatch")
        weights=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    return weights, {**custody,"lineage":lineage,"checkpoint_sha256":digest,
                     "source":state["identities"]["source_commit"],"updates":updates,
                     "model_sha256":component[0]["sha256"]}
