"""Kaggle supervisor. The original Echo checkout remains unmodified."""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from zipfile import ZipFile

from experiments.echo.train import atomic
from experiments.meridian.intake import ECHO
from experiments.meridian.train import BASE, LEGACY
from experiments.meridian.train import campaign_jobs as schedule

OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
ROOT = OUT / "Meridian"
OLD = OUT / "Echo"
CODE = Path.cwd()


def call(repo, module, *args, env=None, timeout=None):
    subprocess.run(
        [sys.executable, "-u", "-m", module, *map(str, args)],
        cwd=repo,
        env=env,
        timeout=timeout,
        check=True,
    )


def gates(repo):
    import torch

    if torch.cuda.device_count() != 2 or any(
        "T4" not in torch.cuda.get_device_name(i) for i in (0, 1)
    ):
        raise RuntimeError("Select GPU T4 x2")
    for mod, commands in (
        (
            "anra_v5.palantiri",
            ("doctor", "shield", "scientific-shield", "level9-shield", "native-audit"),
        ),
        ("gauntlet", ("selfcheck", "calibrate-v4", "calibrate-ivil")),
    ):
        for cmd in commands:
            print("Preflight", cmd, flush=True)
            with (ROOT / (cmd + ".log")).open("w") as log:
                proc = subprocess.run(
                    [sys.executable, "-m", mod, cmd],
                    stdout=log,
                    check=False,
                    stderr=subprocess.STDOUT,
                    cwd=repo,
                )
            if proc.returncode:
                raise RuntimeError((ROOT / (cmd + ".log")).read_text()[-1400:])
    call(
        repo,
        "pytest",
        "-q",
        "tests/test_echo.py",
        "tests/test_meridian.py",
        "tests/test_dia24.py",
        "tests/test_dia26.py",
        "tests/test_milestone3.py",
        "tests/test_janus_unified.py",
        *sorted(str(p) for p in Path("tests").glob("test_dia[01][0-9].py")),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
    )


def prepare(version):
    plan = {
        "protocol": "MERIDIAN-01",
        "base": BASE,
        "version": version,
        "jobs": schedule(),
    }
    legacy = dict(plan, version=LEGACY)
    saved = ROOT / "meridian-plan.json"
    if not saved.exists():
        zips = list(INPUT.rglob("MERIDIAN_RESUME.zip"))
        dirs = list(INPUT.rglob("meridian-plan.json")) if not zips else []
        if len(dirs) + len(zips) > 1:
            raise ValueError("multiple Meridian restarts")

        def allowed(name):
            p = Path(name)
            return (
                not p.is_absolute()
                and ".." not in p.parts
                and p.suffix in (".json", ".jsonl", ".md", ".zip", ".pt", ".log")
            )

        if zips:
            with ZipFile(zips[0]) as z:
                if (
                    json.loads(z.read(saved.name)) not in (plan, legacy)
                    or z.testzip()
                    or len(z.namelist()) != len(set(z.namelist()))
                ):
                    raise ValueError("invalid Meridian restart")
                for name in z.namelist():
                    if allowed(name):
                        z.extract(name, ROOT)
        if dirs:
            src = dirs[0]
            if json.loads(src.read_text()) not in (plan, legacy) or not any(
                src.parent.glob("*/handoff.zip")
            ):
                raise ValueError("wrong restart")
            for file in src.parent.rglob("*"):
                rel = file.relative_to(src.parent)
                if allowed(rel) and file.is_file():
                    (ROOT / rel).parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(file, ROOT / rel)
    if saved.exists() and json.loads(saved.read_text()) == legacy:
        atomic(ROOT / "original-plan.json", legacy)
        for path in list(ROOT.rglob("*.error.json")):
            dest = ROOT / "previous_errors" / path.relative_to(ROOT).with_suffix(".log")
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.replace(dest)
        atomic(saved, plan)
    if saved.exists() and json.loads(saved.read_text()) != plan:
        raise ValueError("different local run")
    ROOT.mkdir(exist_ok=True)
    atomic(saved, plan)
    shutil.copytree(
        CODE / "experiments/meridian",
        ROOT / "code",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )


def launch(start, old_repo, version):
    # Time checkpoints relative to the first cell. Start Echo by minute 400.
    end = start + 600 * 60
    cutoff = start + 390 * 60
    prepare(version)
    for repo, expected in [
        (CODE, os.environ.get("MERIDIAN_SNAPSHOT", BASE)),
        (old_repo, ECHO),
    ]:
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()
            != expected
        ):
            raise ValueError("wrong revision")
    echo_ready = True
    try:
        call(CODE, "experiments.meridian.intake", INPUT, OLD)
    except subprocess.CalledProcessError:
        echo_ready = False
        print(
            "Echo intake failed. Retain the original archive. Continuing independent jobs.",
            flush=True,
        )
        atomic(
            ROOT / "echo-intake.error.json",
            {"error": "Echo unavailable, see intake log."},
        )
    if echo_ready:
        (ROOT / "echo-intake.error.json").unlink(missing_ok=True)
    else:
        cutoff = end - 15 * 60
    gates(CODE)
    print(
        "Verified both source pins. Launching two GPU lanes and two CPU queues.",
        flush=True,
    )
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(ids) != 2:
        raise ValueError("expected two visible CUDA IDs")
    workers = []
    for i, gpu in enumerate(ids + ["-1"]):
        module = (
            "experiments.meridian.train" if i < 2 else "experiments.meridian.symbolic"
        )
        args = [ROOT, i, cutoff, version] if i < 2 else [ROOT / "symbolic", cutoff]
        workers.append(
            subprocess.Popen(
                [sys.executable, "-u", "-m", module, *map(str, args)],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu.strip()),
            )
        )
    workers.append(
        subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "experiments.meridian.late",
                str(ROOT / "late"),
                str(cutoff),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
        )
    )
    while any(p.poll() is None for p in workers) and time.monotonic() < cutoff + 180:
        time.sleep(3)
    for p in workers:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    codes = [p.returncode for p in workers]
    atomic(ROOT / "workers.json", {"exit_codes": codes})

    def review(phase):
        try:
            call(
                CODE,
                "experiments.meridian.review",
                ROOT,
                OLD,
                version,
                phase,
                timeout=360,
            )
        except (subprocess.SubprocessError, OSError):
            atomic(ROOT / (phase + ".error.json"), {"error": traceback.format_exc()})
            traceback.print_exc()

    review("first")
    if not echo_ready:
        review("last")
        print("Echo not resumed. New checkpoints exported separately.")
        return
    remaining = int((end - time.monotonic()) // 60) - 6
    if remaining < 25:
        raise RuntimeError("Insufficient export reserve. Retain input.")
    print(
        "Echo resumes now. Available minutes including export:", remaining, flush=True
    )
    try:
        call(
            old_repo,
            "experiments.echo.campaign",
            "--source",
            ECHO,
            "--out",
            OLD,
            "--minutes",
            remaining,
            timeout=remaining * 60,
        )
    finally:
        review("last")
    for zip_path in (
        OLD / "ECHO_SUMMARY.zip",
        OLD / "ECHO_RESUME.zip",
        OUT / "MERIDIAN_SUMMARY.zip",
        OUT / "MERIDIAN_RESUME.zip",
    ):
        with ZipFile(zip_path) as z:
            if z.testzip():
                raise RuntimeError(f"check failed: {zip_path}")
    doc = json.loads((ROOT / "STATUS.json").read_text())
    print("GPU 0 / GPU 1 / symbolic / late study exit codes", codes)
    if (
        any(codes)
        or doc.get("errors")
        or doc.get("status") == "REVIEW_ERROR"
        or any(v["adapter_error"] for v in doc.get("coverage", {}).values())
    ):
        print("CHECK ERRORS — partial evidence only. Preserve both resume archives.")
    print("Output archives verified. Independent confirmation is pending.")


if __name__ == "__main__":
    launch(float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
