"""Owner-launched, resumable V9.5 campaign coordinator."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from anra_v5.palantiri import verify_session_archive, write_json_safe
from anra_v5.planthir.scheduler import IndependentWorkerScheduler, WorkerJobSpec
from experiments.v9.campaign import hardware

from .delivery import export, restore
from .plan import VOLUMES, registry

PREFLIGHT = (
    ("anra_v5.palantiri", "doctor"),
    ("anra_v5.palantiri", "shield"),
    ("anra_v5.palantiri", "scientific-shield"),
    ("gauntlet", "selfcheck"),
    ("gauntlet", "calibrate-v4"),
)


def preflight(require_gpu=True):
    for module, command in PREFLIGHT:
        subprocess.run(
            [sys.executable, "-m", module, command],
            check=True,
            env=dict(os.environ, PYTHONUTF8="1"),
        )
    return hardware() if require_gpu else []


def locate(inputs, dest, volume):
    name = "ELENDRIL_V95_" + volume.upper() + "_FULL.zip"
    explicit = os.environ.get("PLANTHIR_RESUME_INPUT")
    if explicit:
        path = Path(explicit)
        if not path.is_file() or path.name != name:
            raise ValueError("Explicit resume must name the matching FULL archive")
        return path
    if (dest / name).is_file():
        return dest / name
    found = list(inputs.rglob(name)) if inputs.exists() else []
    if len(found) > 1:
        raise ValueError("Multiple matching archives; set PLANTHIR_RESUME_INPUT")
    if (
        not found
        and inputs.exists()
        and any(inputs.rglob(name.replace("_FULL.zip", "_ANALYSIS.zip")))
    ):
        raise ValueError("Attach matching FULL for recovery, not ANALYSIS")
    return found[0] if found else None


PAIRS = (
    ("demo_center", "demo_pair"),
    ("raw_content", "raw_relative"),
    ("demo_kernel", "demo_pair"),
    ("demo_center", "demo_kernel"),
    ("demo_pointer", "demo_pointer_sham"),
    ("hybrid", "registers"),
    ("hybrid", "shared"),
    ("hybrid", "unstructured"),
    ("hybrid", "dependency"),
    ("demo_pair", "demo_pool"),
    ("raw_content", "raw_sham"),
)


def prerequisite(inputs, source, volume):
    prior = {"replication": "discovery", "scale": "replication"}.get(volume)
    if prior is None:
        return None
    name = "ELENDRIL_V95_" + prior.upper() + "_ANALYSIS.zip"
    explicit = os.environ.get("V95_PRIOR_ANALYSIS")
    paths = (
        [Path(explicit)]
        if explicit
        else list(inputs.rglob(name))
        if inputs.exists()
        else []
    )
    if len(paths) != 1 or paths[0].name != name or not paths[0].is_file():
        raise ValueError("Attach exactly one " + name + " or set V95_PRIOR_ANALYSIS")
    path = paths[0]
    check = verify_session_archive(
        path,
        expected_source_commit=source,
        require_sidecar_sha256=False,
        required_members=["INDEX.json"],
    )
    expected = registry(prior, tiny=False)
    if not check["verified"] or check["campaign_status"] != "COMPLETE":
        raise ValueError("Prior archive failed verification or is incomplete")
    with ZipFile(path) as z:
        index = json.loads(z.read("INDEX.json"))
        if (
            index.get("source") != source
            or index.get("volume") != prior
            or index.get("registry") != expected
            or index.get("status") != "COMPLETE"
            or index.get("pending")
            or index.get("failures")
            or index.get("completed") != sorted(expected)
        ):
            raise ValueError("Prior archive identity or coverage mismatch")
        receipts = {}
        for key, job in expected.items():
            receipt = json.loads(z.read("receipts/" + key + ".json"))
            if (
                receipt.get("spec") != {"job": job, "source": source}
                or receipt.get("cold_verified") is not True
            ):
                raise ValueError(
                    "Prior receipt lacks exact identity or cold verification"
                )
            from .evaluation import replay

            replay(job, receipt["result"])
            receipts[(job["arm"], job["seed"])] = receipt
    if volume == "scale":
        for candidate, reference in PAIRS[:2]:
            seeds = sorted(
                {j["seed"] for j in expected.values() if j["arm"] == candidate}
            )
            if len(seeds) != 5:
                raise ValueError("Scale gate requires five paired seeds")
            diffs = []
            for seed in seeds:
                scores = []
                for arm in (candidate, reference):
                    panel = receipts[(arm, seed)]["result"]["panels"]["test_8"]
                    n, exact = panel["n"], panel["exact"]
                    if n <= 0 or not 0 <= exact <= n:
                        raise ValueError("Invalid primary panel counts")
                    scores.append(exact / n)
                diffs.append(scores[0] - scores[1])
            if sum(diffs) / len(diffs) < 0.05 or sum(d >= 0 for d in diffs) < 4:
                raise ValueError(
                    f"Scale gate failed {candidate} vs {reference}: paired differences {diffs}; require mean >= 0.05 and nonnegative on 4/5 seeds"
                )
    return str(path)


def scorecard(root, failures, jobs):
    from gauntlet.v4.runner import run_stage2_campaign
    from gauntlet.v4.scorecard import write_gpu_scorecard

    groups = defaultdict(dict)
    pre = []
    for key, job in jobs.items():
        path = root / "receipts" / (key + ".json")
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf8"))
            for stage in ("stage0", "stage1"):
                if (receipt.get(stage) or {}).get("counts", {}).get("ADAPTER_ERROR", 0):
                    failures.append("ADAPTER_ERROR in " + key + " " + stage)
            pre.append(receipt["stage0"])
            stage1 = receipt.get("stage1")
            if job["track"] == "program":
                # Native exact-vector outcomes only, no translation into text benchmarks.
                case_rows = receipt["result"]["panels"]["test_8"]["predictions"]
                from .evaluation import gold, rows_for

                worlds = rows_for(job, "test_8", 8, 4, "clean")
                stage1["case_outcomes"] = {
                    f"program8_{i}": not reject and path[-1] == gold(r)[-1]
                    for i, (r, (path, reject)) in enumerate(
                        zip(worlds, case_rows, strict=True)
                    )
                }
            if isinstance(stage1, dict):
                groups[(job["track"], job["scale"], job["seed"])][job["arm"]] = stage1
    controls = list(PAIRS) + [
        ("x4_opbank", "x4_densectrl"),
        ("x4_opbank", "x4_opbank_pointer_mute"),
        ("x9_triplet_muon", "x9_triplet_adamw"),
        ("combo_low", "combo_base"),
        ("combo_low", "digits_low"),
        ("combo_low", "balance_low"),
    ]
    for data in ("curator", "fresh"):
        for opt in ("adamw", "muon"):
            controls.append((f"x9_{data}_n07_{opt}", f"x9_{data}_sham_{opt}"))
    for order in ("ab", "ba"):
        for op in (0, 1, 2):
            controls.append((f"{order}_op{op}_decision1", f"{order}_op{op}_decision0"))
    pairs = [
        [arms[b], arms[a]]
        for arms in groups.values()
        for a, b in controls
        if a in arms and b in arms
    ]
    reports = [run_stage2_campaign(pair) for pair in pairs] or [run_stage2_campaign([])]
    for r, pair in zip(reports, pairs):
        r["comparison"] = [a["model_id"] for a in pair]
    if any(r.get("counts", {}).get("ADAPTER_ERROR", 0) for r in reports):
        failures.append("ADAPTER_ERROR in Stage 2")
    write_json_safe(root / "stage2.json", {"groups": reports, "failures": failures})
    write_gpu_scorecard(
        pre + [arm for group in groups.values() for arm in group.values()] + reports,
        root,
    )


def run(source, volume, root, dest, inputs, deadline, tiny=False, smoke=False):
    root, dest, inputs = Path(root), Path(dest), Path(inputs)
    jobs = registry(volume, tiny=tiny)
    if smoke:
        jobs = dict(list(jobs.items())[:1])
    if not jobs:
        raise ValueError("Empty registry")
    archive = locate(inputs, dest, volume)
    if archive and root.exists() and any(root.iterdir()) and archive.parent != dest:
        raise ValueError(
            "Live state and attached checkpoint both present. Use a fresh session for recovery."
        )
    if archive and (not root.exists() or not any(root.iterdir())):
        restore(archive, root, source, volume, jobs)
    root.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    failures = []
    try:
        prerequisite(inputs, source, volume)
        devices = ["cpu"] if smoke else preflight()
        if volume == "retention":
            from experiments.v94.parents import locate as locate_parents

            os.environ["V94_PARENTS"] = str(locate_parents(inputs).resolve())
        pending = [
            key for key in jobs if not (root / "receipts" / (key + ".json")).exists()
        ]
        if os.environ.get("V95_PILOT") == "1" and not smoke:
            # First pair only. Full registry remains intact for resumption.
            selected = list(jobs)[:2]
            if volume in ("discovery", "replication"):
                selected = [
                    f"{volume}-{arm}-701" for arm in ("demo_pointer", "demo_center")
                ]
            pending = [key for key in selected if key in pending]
        queues = [pending[i :: len(devices)] for i in range(len(devices))]
        session = root.parent / "scheduler" / uuid4().hex
        workers = []
        for i, queue in enumerate(queues):
            if not queue:
                continue
            env = {
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            }
            if not smoke:
                env["CUDA_VISIBLE_DEVICES"] = devices[i]
            if volume == "retention":
                env["V94_PARENTS"] = os.environ["V94_PARENTS"]
            if tiny:
                env["V95_TINY"] = "1"
            if smoke:
                env["V95_DEVICE"] = "cpu"
            workers.append(
                WorkerJobSpec(
                    "lane-" + str(i),
                    session / ("lane-" + str(i)),
                    command=(
                        sys.executable,
                        "-m",
                        "experiments.v95.worker",
                        str(root),
                        source,
                        volume,
                        str(deadline),
                        *queue,
                    ),
                    device="cpu" if smoke else "cuda:" + str(i),
                    env=env,
                    timeout_seconds=max(60.0, deadline - time.time() + 180),
                )
            )
        if workers:
            receipt = IndependentWorkerScheduler(
                coordinator_root=session, max_parallel=len(devices)
            ).run(workers)
            failures.extend(
                str(r.get("stderr_tail") or r.get("status"))
                for r in receipt["workers"]
                if r["status"] != "SUCCEEDED"
            )
    except Exception as exc:  # noqa: BLE001 - preserve a partial export and report the exception
        failures.append(repr(exc))
    finally:
        try:
            scorecard(root, failures, jobs)
        except Exception as exc:  # noqa: BLE001 - preserve a partial export and report the exception
            failures.append("Stage 2: " + repr(exc))
            write_json_safe(
                root / "stage2.json", {"status": "BLOCKED", "error": repr(exc)}
            )
        result = export(root, dest, source, volume, jobs, failures)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--volume", required=True, choices=VOLUMES)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != args.source or subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    ):
        raise RuntimeError("Source pin or tracked working tree mismatch")
    if not args.launch and not args.smoke:
        print("Registered jobs:", len(registry(args.volume, tiny=False)))
        preflight(require_gpu=False)
        return
    if args.smoke and args.volume != "discovery":
        raise ValueError("Smoke is discovery only")
    base = Path("/tmp") / ("anra-v95-" + head[:12] + "-" + args.volume)
    root = args.root or base / "work"
    dest = args.dest or Path("/kaggle/working/V95") / args.volume
    started = float(os.environ.get("V95_STARTED", time.time()))
    if not 45 <= int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600")) <= 600:
        raise ValueError("Session budget must be 45 to 600 minutes")
    deadline = (
        started + (int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600")) - 25) * 60
    )
    result = run(
        head,
        args.volume,
        root,
        dest,
        args.inputs,
        deadline,
        tiny=args.smoke,
        smoke=args.smoke,
    )
    print(
        result["status"],
        len(result["completed"]),
        "completed",
        len(result["pending"]),
        "pending",
        result["failures"],
    )
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
