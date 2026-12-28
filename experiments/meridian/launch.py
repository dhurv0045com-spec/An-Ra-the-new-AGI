"""Kaggle supervisor. The original Echo checkout remains unmodified."""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import tempfile
from pathlib import Path
from zipfile import ZipFile

from experiments.echo.train import atomic
from experiments.meridian.intake import ECHO
from experiments.meridian.train import BASE, LEGACY, DIA30_VERSION, extension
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
    prior = dict(plan, version=DIA30_VERSION)
    plan = dict(plan, jobs=schedule() + extension.jobs(), protocol="MERIDIAN-02")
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
                    json.loads(z.read(saved.name)) not in (plan, legacy, prior)
                    or z.testzip()
                    or len(z.namelist()) != len(set(z.namelist()))
                ):
                    raise ValueError("invalid Meridian restart")
                for name in z.namelist():
                    if allowed(name):
                        z.extract(name, ROOT)
        if dirs:
            src = dirs[0]
            if json.loads(src.read_text()) not in (plan, legacy, prior) or not (
                any(src.parent.glob("*/handoff.zip"))
                or any(src.parent.glob("*/resume.pt"))
            ):
                raise ValueError("wrong restart")
            for file in src.parent.rglob("*"):
                rel = file.relative_to(src.parent)
                if allowed(rel) and file.is_file():
                    (ROOT / rel).parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(file, ROOT / rel)
    if saved.exists() and json.loads(saved.read_text()) in (legacy, prior):
        atomic(ROOT / "original-plan.json", json.loads(saved.read_text()))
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


def monitor(group, limit, start):
    while any(p.poll() is None for p in group) and time.monotonic() < limit:
        elapsed = (time.monotonic() - start) / 60
        print(
            f"{elapsed:.1f} min | fits {len(list(ROOT.glob('*/result.json')))}/54 | replayed sweeps {len(list(ROOT.glob('late/sweep/*/verified.json')))} | workers {[p.poll() for p in group]}",
            flush=True,
        )
        time.sleep(min(60, max(0, limit - time.monotonic())))
    for p in group:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def limits(start, echo):
    end = start + 602 * 60
    return (start + 390 * 60 if echo else end), end


def launch(start, old_repo, version):
    # Time checkpoints relative to the first cell. Start Echo by minute 400.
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
    echo_ready = (
        (OLD / "plan.json").exists()
        or any(INPUT.rglob("ECHO_RESUME.zip"))
        or any(INPUT.rglob("plan.json"))
    )
    try:
        if echo_ready:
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
    cutoff, end = limits(start, echo_ready)
    gates(CODE)
    plan = extension.design(os.environ.get("MERIDIAN_SNAPSHOT", BASE))
    if len(plan["jobs"]) != len(extension.jobs()):
        raise ValueError("DIA32 scope drift")
    atomic(ROOT / "DIA32-plan.json", plan)
    print(
        "Verified both source pins. Launching two GPU lanes and three CPU queues.",
        flush=True,
    )
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if (
        len(ids) != 2
        or len(set(x.strip() for x in ids)) != 2
        or not all(x.strip() for x in ids)
    ):
        raise ValueError("expected two visible CUDA IDs")
    os.environ["MERIDIAN_CLAIMS"] = tempfile.mkdtemp(prefix="meridian-claims-")
    workers = []
    for i, gpu in enumerate(ids + ["-1"]):
        module = (
            "experiments.meridian.train" if i < 2 else "experiments.meridian.symbolic"
        )
        args = [ROOT, i, cutoff, version] if i < 2 else [ROOT / "symbolic", end]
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
                str(end),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
        )
    )
    workers.append(
        subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "experiments.meridian.extension",
                str(ROOT / "late"),
                str(end),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
        )
    )
    monitor(workers[:2], cutoff + 180, start)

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

    if echo_ready:
        review("first")
        remaining = int((end - time.monotonic()) // 60) - 6
        if remaining >= 25:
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
                (ROOT / "echo-run.error.json").unlink(missing_ok=True)
            except (subprocess.SubprocessError, OSError):
                atomic(ROOT / "echo-run.error.json", {"error": traceback.format_exc()})
                traceback.print_exc()
    monitor(workers[2:], end + 180, start)
    codes = [p.returncode for p in workers]
    elapsed = (time.monotonic() - start) / 60
    receipt = dict(
        exit_codes=codes,
        elapsed_minutes=elapsed,
        ten_hour_target_met=elapsed >= 600,
        echo_available=echo_ready,
    )
    atomic(ROOT / "workers.json", receipt)
    review("first")
    for name in ("MERIDIAN_SUMMARY.zip", "MERIDIAN_RESUME.zip"):
        with ZipFile(OUT / name) as z:
            if z.testzip() or json.loads(z.read("workers.json")) != receipt:
                raise RuntimeError("Invalid or stale archive: " + name)
    print("Worker exits", codes, "minutes before export", round(elapsed, 2), flush=True)
    if any(codes) or elapsed < 600:
        print(
            "Partial evidence. Inspect workers.json, errors and pending jobs before resuming."
        )


if __name__ == "__main__":
    launch(float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
