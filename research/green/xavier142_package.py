"""Assemble local inference artifacts, then exercise the extracted model and skills."""

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

from .xavier142 import Xavier142


def package(workspace, folder, output):
    source = workspace / folder / "raw.pt"
    skills = workspace / "X142-memory" / "skills"
    paths = {
        "raw.pt": source,
        **{"skills/" + f.name: f for f in skills.iterdir() if f.is_file()},
    }
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as z:
        for k, v in paths.items():
            z.write(v, k)
        z.writestr("sha256.json", json.dumps(hashes, indent=2))
    with tempfile.TemporaryDirectory() as folder_name:
        dest = Path(folder_name)
        with zipfile.ZipFile(output) as z:
            if z.testzip() is not None:
                raise RuntimeError("damaged archive")
            z.extractall(dest)
        if any(
            hashlib.sha256((dest / k).read_bytes()).hexdigest() != h
            for k, h in hashes.items()
        ):
            raise RuntimeError("content mismatch")
        model = Xavier142.load(dest / "raw.pt", dest / "skills", "cuda")
        original = Xavier142.load(source, skills, "cuda")
        inputs = ["a=3; b=4; a?", "2>3 5>0 1>5 6>2 2>"]
        options = [["3", "4"], ["3", "0", "5", "2"]]
        if model.rank(inputs, options) != original.rank(inputs, options):
            raise RuntimeError("rank drift")
        if len(model.online.records) != 16:
            raise RuntimeError("missing skills")
        for key in model.online.records:
            ix = int(key.split("_")[-1]) if key.startswith("field_") else 0
            x = torch.rand(32, 3 + ix % 3)
            if not torch.equal(
                model.online.predict(key, x), original.online.predict(key, x)
            ):
                raise RuntimeError("reload drift")
        print(
            "validated",
            len(model.online.records),
            "tasks and raw scores",
            output.stat().st_size,
        )


if __name__ == "__main__":
    package(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
