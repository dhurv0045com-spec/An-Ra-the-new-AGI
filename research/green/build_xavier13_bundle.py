"""Deterministic offline Xavier 13 notebook payload with hashes for every file."""

import hashlib
import io
import json
import lzma
import subprocess
import sys
import tarfile
from pathlib import Path

from .build_xavier7_notebook import ROOT, _walk_local_imports


def build(dest):
    files = set()
    for folder, pattern in (
        ("research/green", "xavier*.py"),
        ("tests", "test_xavier*.py"),
        ("gauntlet", "*.py"),
        ("anra_v5/palantiri", "*.py"),
        ("anra_v5/planthir", "*.py"),
    ):
        files.update(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / folder).rglob(pattern)
            # Native comparison projects require separate compilers and source trees.
            if not p.name.removeprefix("test_").startswith(("xavier12_cpp", "xavier_iron"))
        )
    files.update(
        (
            "tests/__init__.py",
            "research/__init__.py",
            "research/green/__init__.py",
            "anra_v5/__init__.py",
        )
    )
    files.update(_walk_local_imports(sorted(files)))
    data = {
        s: (ROOT / s).read_bytes().replace(b"\r\n", b"\n")
        for s in files
        if (ROOT / s).is_file()
    }
    data.setdefault("tests/__init__.py", b"")
    data["X13_REVISION"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT
    )
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(data.items())}
    data["X13_MANIFEST.json"] = json.dumps(manifest, sort_keys=True).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for k, v in sorted(data.items()):
            info = tarfile.TarInfo(k)
            info.mtime = 946684800  # 2000 UTC, deterministic and ZIP-compatible in all zones
            info.size = len(v)
            archive.addfile(info, io.BytesIO(v))
    blob = lzma.compress(stream.getvalue(), preset=7)
    dest.write_bytes(blob)
    print(len(data), len(blob), hashlib.sha256(blob).hexdigest(), flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
