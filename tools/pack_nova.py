"""Create the portable, CPU-only Janus Nova kit from an audited run."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from tools.train_nova import digest, load
from tools.verify_nova import verify


def pack(root, out):
    dest = Path("Experiment Result/BALAH")
    verify(root, json.loads((dest / "NOVA_SYSTEM.json").read_text()))
    out.parent.mkdir(exist_ok=True, parents=True)
    data = {}
    for f in Path("experiments/nova").glob("*.py"):
        data[f.as_posix()] = f.read_bytes()
    data["experiments/__init__.py"] = b""
    data["README.md"] = Path("experiments/nova/README.md").read_bytes()
    data["JANUS_NOVA.md"] = Path("docs/BALAH/JANUS_NOVA.md").read_bytes()
    data["verify_nova.py"] = Path("tools/verify_nova.py").read_bytes()
    for name, path in {
        "demo": "small-561/step-600.pt",
        "moments": "expanded/moments-561/step-300.pt",
    }.items():
        model = load(root / path)
        buf = io.BytesIO()
        config = (
            model.width,
            len(model.blocks),
            model.interaction is not None,
            len(model.twins),
        )
        torch.save(
            {"config": config, "model": model.state_dict(), "digest": digest(model)},
            buf,
        )
        data[f"models/{name}.pt"] = buf.getvalue()
    for f in root.glob("system-*.json"):
        data["evidence/" + f.name] = f.read_bytes()
    for f in dest.glob("NOVA*.json"):
        data["results/" + f.name] = f.read_bytes()
    for folder, glob in [
        ("docs/BALAH", "NOVA*.md"),
        ("tools", "*nova*.py"),
        ("tests", "test_nova.py"),
    ]:
        for f in Path(folder).glob(glob):
            data["research/" + f.as_posix()] = f.read_bytes()
    for folder in [root, root / "expanded"]:
        for f in folder.glob("*-*/stage*/GAUNTLET_GPU_SCORECARD.*"):
            data["checks/" + f.relative_to(root).as_posix()] = f.read_bytes()
        for f in folder.glob("*-*/causal.json"):
            data["checks/" + f.relative_to(root).as_posix()] = f.read_bytes()
        data["checks/" + str((folder / "stage2.json").relative_to(root).as_posix())] = (
            folder / "stage2/report.json"
        ).read_bytes()
    rng = np.random.default_rng(63)
    x = rng.permutation((np.arange(256)[:, None] >> np.arange(8)) & 1)
    y = np.stack([x[:, 2] ^ x[:, 6], x[:, 1] | x[:, 5]], axis=1)
    data["switches.json"] = json.dumps(
        {
            "examples": x[:64].tolist(),
            "labels": y[:64].tolist(),
            "queries": x[64:72].tolist(),
        }
    ).encode()
    data["expected.json"] = json.dumps(y[64:72].tolist()).encode()
    data["SHA256.json"] = json.dumps(
        {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}, indent=2
    ).encode()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for k, v in sorted(data.items()):
            z.writestr(k, v)
    with zipfile.ZipFile(out) as z:
        if z.testzip() or not all(
            hashlib.sha256(z.read(k)).hexdigest() == v
            for k, v in json.loads(z.read("SHA256.json")).items()
        ):
            raise RuntimeError("bad export")
    print(len(data), out.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.root, args.output)
