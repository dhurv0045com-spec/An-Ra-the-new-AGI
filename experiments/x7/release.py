"""Publish verified incrementally mountable custody and compact analysis ZIP."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path
from .custody import file_sha, write_json


def publish(root):
    root = Path(root)
    manifest = {}
    for path in sorted(root.rglob("*")):
        if (
            path.is_file()
            and path.name not in {"VOLUME_MANIFEST.json", "X7_ANALYSIS.zip"}
            and not path.name.startswith(("pending-", "analysis-"))
        ):
            manifest[path.relative_to(root).as_posix()] = dict(
                bytes=path.stat().st_size, sha256=file_sha(path)
            )
    write_json(root / "VOLUME_MANIFEST.json", manifest)
    with tempfile.NamedTemporaryFile(prefix="analysis-", dir=root, delete=False) as tmp:
        target = Path(tmp.name)
    try:
        with zipfile.ZipFile(
            target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
        ) as archive:
            for name in manifest:
                if name.endswith(".json"):
                    archive.write(root / name, name)
            archive.write(root / "VOLUME_MANIFEST.json", "VOLUME_MANIFEST.json")
        import hashlib

        with zipfile.ZipFile(target) as archive:
            expected = {n for n in manifest if n.endswith(".json")} | {
                "VOLUME_MANIFEST.json"
            }
            if set(archive.namelist()) != expected:
                raise ValueError("Incomplete analysis archive")
            for name in expected - {"VOLUME_MANIFEST.json"}:
                with archive.open(name) as src:
                    if (
                        hashlib.file_digest(src, "sha256").hexdigest()
                        != manifest[name]["sha256"]
                    ):
                        raise ValueError(f"Archive digest mismatch: {name}")
            if (
                archive.testzip()
                or json.loads(archive.read("VOLUME_MANIFEST.json")) != manifest
            ):
                raise ValueError("Result export failed verification")
        os.replace(target, root / "X7_ANALYSIS.zip")
    finally:
        target.unlink(missing_ok=True)
    return len(manifest)


def verify_volume(root):
    root = Path(root)
    for name, m in json.loads((root / "VOLUME_MANIFEST.json").read_text()).items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root.resolve())
            or path.stat().st_size != m["bytes"]
            or file_sha(path) != m["sha256"]
        ):
            raise ValueError(f"Invalid prior volume member {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(publish(p.parse_args().root))
