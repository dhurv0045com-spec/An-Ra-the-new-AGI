"""Validate owner Echo inputs before any new training."""

import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import torch

from experiments.echo.campaign import PROTOCOL, key, plan
from experiments.echo.model import Echo
from experiments.echo.train import atomic

ECHO = "4252b88dc2a41e433dbf66dbf22ee3d3e4644fb7"


def restore(folder, root, check_device=True):
    jobs = plan()
    manifest = {"source": ECHO, "protocol": PROTOCOL, "jobs": jobs}
    if not (root / "plan.json").exists():
        choices = []
        for p in folder.rglob("*"):
            if p.name == "plan.json" and any(p.parent.glob("*/resume.pt")):
                if json.loads(p.read_text()) == manifest:
                    choices.append(p.parent)
            elif (
                p.suffix.lower() == ".zip"
                and "resume" in p.stem.lower()
                and is_zipfile(p)
            ):
                with ZipFile(p) as z:
                    if (
                        "plan.json" in z.namelist()
                        and json.loads(z.read("plan.json")) == manifest
                    ):
                        choices.append(p)
        if len(choices) != 1:
            raise ValueError(
                f"Need one matching ECHO_RESUME.zip or expanded dataset, found {len(choices)}. Do not use SUMMARY."
            )
        src = choices[0]
        root.mkdir(exist_ok=True, parents=True)
        if any(root.iterdir()):
            raise ValueError("Unverified local Echo folder. Start a clean session.")
        if src.is_file():
            with ZipFile(src) as z:
                if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
                    raise ValueError("corrupt Echo ZIP")
                for f in z.infolist():
                    if f.filename == "plan.json" or f.is_dir():
                        continue
                    dest = root / f.filename
                    if (
                        not dest.resolve().is_relative_to(root.resolve())
                        or Path(f.filename).parts[0] not in {key(j) for j in jobs}
                        or dest.suffix not in (".pt", ".json", ".md", ".zip")
                    ):
                        raise ValueError(f.filename)
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with z.open(f) as a, dest.open("xb") as b:
                        shutil.copyfileobj(a, b)
        else:
            for cfg in jobs:
                sub = src / key(cfg)
                if sub.exists():
                    shutil.copytree(sub, root / key(cfg))
    elif json.loads((root / "plan.json").read_text()) != manifest:
        raise ValueError("existing plan mismatch")
    done = []
    cursors = {}
    for cfg in jobs:
        d = root / key(cfg)
        if (d / "result.json").exists():
            r = json.loads((d / "result.json").read_text())
            if not r["cold_replay"] or r["curve"][-1]["step"] != cfg["steps"]:
                raise ValueError("incomplete fit")
            with ZipFile(d / "handoff.zip") as bundle:
                if bundle.testzip():
                    raise ValueError("bad handoff")
            done.append(d.name)
        elif (d / "resume.pt").exists():
            r = torch.load(d / "resume.pt", map_location="cpu", weights_only=True)
            net = Echo(cfg["arm"], cfg["width"])
            net.load_state_dict(r["weights"])
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            opt.load_state_dict(r["optimizer"])
            if (
                r["next"] != r["curve"][-1]["step"]
                or not 0 < r["next"] <= cfg["steps"]
                or not len(r["gpu_rng"])
                or not len(r["cpu_rng"])
            ):
                raise ValueError("invalid cursor")
            cursors[d.name] = r["next"]
        else:
            continue
        if r["tag"]["source"] != ECHO or r["tag"]["config"] != cfg:
            raise ValueError("wrong source or job")
        if check_device:
            for i in (0, 1):
                env = {
                    "torch": str(torch.__version__),
                    "device": torch.cuda.get_device_name(i),
                }
                if r["tag"]["env"] != env:
                    raise ValueError(
                        f"Echo requires {r['tag']['env']}, got {env}. No jobs launched."
                    )
    if len(done) < 60 or not all(
        k in done or cursors.get(k, 0) >= step
        for k, step in [
            ("stationary-192-751-local", 8040),
            ("stationary-192-751-echo", 7899),
        ]
    ):
        raise ValueError(
            "Expected the 60 completed fits and both in-flight checkpoints"
        )
    atomic(root / "plan.json", manifest)
    print("Echo verified", len(done), "complete | cursors", cursors, flush=True)
    return done, cursors


if __name__ == "__main__":
    restore(Path(sys.argv[1]), Path(sys.argv[2]))
