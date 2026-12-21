"""Palantiri job admission, obligation tracking, evidence and verified restart."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from anra_v5 import palantiri as p
from experiments.avendi_y11 import data

from .study import decide, replay


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


PREFIX = "AVENDI_Y11_T4X2"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def register(root, identity, JOBS):
    names = sorted(f"{a}-{s}" for a in ("plain", "induction") for s in (7, 19))
    diff = p.diff_planned_vs_resolved_scope(
        {"job_ids": names}, {"job_ids": sorted(JOBS)}
    )
    if names != sorted(JOBS):
        raise ValueError(diff)
    write(root / "scope.json", {"jobs": JOBS, "comparison": diff})
    lock = p.ConfirmLock(root / "confirm.lock.json")
    seal = lock.seal(
        names, source_commit=identity["source"], protocol_sha256=identity["protocol"]
    )
    if (
        seal["protocol_sha256"] != identity["protocol"]
        or seal["source_commit"] != identity["source"]
    ):
        raise ValueError("foreign seal")
    path = root / "OBLIGATIONS.json"
    exists = path.exists()
    book = p.ScientificObligationLedger(
        path, program="y11_t4", source_commit=identity["source"]
    )
    if not exists:
        for key, kind in [
            ("both_repaired", p.ObligationKind.CORRECTIVE_EXPERIMENT),
            ("both_advantage", p.ObligationKind.PRIMARY_HYPOTHESIS),
            ("both_mechanism", p.ObligationKind.MECHANISM_AUDIT),
            ("independent_confirmation", p.ObligationKind.CONFIRMATION_EVALUATION),
        ]:
            book.register(
                p.ScientificObligation(
                    obligation_id=key,
                    program="y11_t4",
                    title=key,
                    kind=kind.value,
                    status=p.ObligationStatus.PENDING.value,
                    required_job_ids=tuple(names),
                    required_evidence_keys=("INDEPENDENT.json",)
                    if key == "independent_confirmation"
                    else ("scores.json", "REPLAY.json"),
                )
            )
    return book


def audit(root, book, done, JOBS, n=256):
    if set(done) != set(JOBS):
        raise ValueError("missing cohort")
    results, checks = {}, {}
    for key in JOBS:
        path = root / (key + ".pred.npz")
        if sha(root / (key + ".weights.npz")) != done[key]["checkpoint"]:
            raise ValueError("weight drift")
        results[key] = replay(path, n)
        checks[key] = {
            "predictions": sha(path),
            "checkpoint": done[key]["checkpoint"],
            "replay": digest(results[key]),
        }
    decisions = decide(results)
    # Resample graph parents, preserving all four interventions and the paired models.
    intervals = {}
    for seed in data.SEEDS:
        with (
            np.load(root / f"induction-{seed}.pred.npz") as t,
            np.load(root / f"plain-{seed}.pred.npz") as b,
        ):
            for depth in data.PANELS:
                key = f"{depth}-random-native"
                truth = data.panel(depth, "random", n)[1]
                gain = (t[key] == truth).all(1).astype(float) - (b[key] == truth).all(1)
                rng = np.random.default_rng([1120, depth])
                draws = gain[rng.integers(n, size=(2000, n))].mean(1)
                intervals[f"{seed}-{depth}"] = {
                    "mean": float(gain.mean()),
                    "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                    "wins": int((gain > 0).sum()),
                    "losses": int((gain < 0).sum()),
                    "ties": int((gain == 0).sum()),
                }
    write(
        root / "scores.json",
        {
            "metrics": results,
            "decisions": decisions,
            "paired_parent_intervals": intervals,
        },
    )
    write(root / "REPLAY.json", checks)
    verified = {k: sha(root / k) for k in ("scores.json", "REPLAY.json")}
    for k in ("both_repaired", "both_advantage", "both_mechanism"):
        book.transition(
            k,
            "COMPLETED" if decisions[k] else "FALSIFIED",
            evidence_sha256=digest(verified),
        )
    write(
        root / "LEDGER_STATUS.json",
        book.evaluate_completion(
            completed_job_ids=sorted(done),
            total_registered_jobs=len(JOBS),
            verified_evidence=verified,
            confirmation_executed=False,
            promotion_eligible=False,
        ),
    )
    return decisions


def export(root, out, session):
    write(root / "SESSION.json", session)
    write(
        root / "PENDING_QUEUE.json",
        {"pending_job_ids": session["pending"], "pending_scoring": session["unscored"]},
    )
    if session["status"] in ("PARTIAL", "FAILED"):
        for name in (
            "stage2.json",
            "GAUNTLET_GPU_SCORECARD.json",
            "GAUNTLET_GPU_SCORECARD.md",
        ):
            path = root / name
            if not path.exists():
                marker = {
                    "status": "NOT_RUN",
                    "reason": session["status"],
                    "pending": session["pending"],
                    "unscored": session["unscored"],
                }
                if name.endswith(".md"):
                    path.write_text(
                        "# GAUNTLET campaign pending\n\nNo final campaign verdict. See PENDING_QUEUE.json.\n"
                    )
                else:
                    write(path, marker)

    for name in (
        "PENDING_QUEUE.json",
        "GAUNTLET_GPU_SCORECARD.md",
        "GAUNTLET_GPU_SCORECARD.json",
        "stage2.json",
    ):
        if (root / name).exists():
            shutil.copyfile(root / name, out / name)
    files = {
        f.name: f
        for f in root.iterdir()
        if f.is_file()
        and not f.name.startswith(".")
        and f.suffix in (".json", ".npz", ".md", ".pt")
        and f.name != "INDEX.json"
    }
    write(root / "INDEX.json", {k: sha(v) for k, v in files.items()})
    files["INDEX.json"] = root / "INDEX.json"
    analysis = {
        k: v
        for k, v in files.items()
        if k.endswith((".json", ".md")) and k != "INDEX.json"
    }
    evidence = {
        k: v
        for k, v in files.items()
        if k in analysis or k.endswith((".pred.npz", ".rollout.npz"))
    }
    p.export_session_archives(
        root,
        out,
        prefix=PREFIX,
        source_commit=session["identity"]["source"],
        protocol_sha256=session["identity"]["protocol"],
        status=session["status"],
        full_files=files,
        analysis_files=analysis,
        evidence_files=evidence,
        summary_files={
            k: v
            for k, v in analysis.items()
            if k
            in (
                "SESSION.json",
                "stage2.json",
                "GAUNTLET_GPU_SCORECARD.md",
                "GAUNTLET_GPU_SCORECARD.json",
                "scores.json",
                "rollout.json",
                "PENDING_QUEUE.json",
            )
        },
        stored_binaries=True,
    )
    for kind in ("SUMMARY", "ANALYSIS", "EVIDENCE", "FULL"):
        p.verify_session_archive(
            out / f"{PREFIX}_{kind}.zip",
            expected_source_commit=session["identity"]["source"],
            required_members=("SESSION.json",),
        )
    write(out / "FINAL_STATUS.json", session)


def restore(archive, root, identity):
    if archive.is_dir():
        if read(archive / "SESSION.json")["identity"] != identity:
            raise ValueError("different source, runtime or protocol")
        manifest = read(archive / "INDEX.json")
        if "identity.json" not in manifest or "SESSION.json" not in manifest:
            raise ValueError("incomplete continuation index")
        for name, checksum in manifest.items():
            src = archive / name
            if (
                Path(name).name != name
                or ":" in name
                or chr(92) in name
                or src.is_symlink()
                or src.suffix not in (".pt", ".json", ".md", ".npz")
                or sha(src) != checksum
            ):
                raise ValueError("invalid continuation member " + name)
        for name in manifest:
            shutil.copyfile(archive / name, root / name)
        return
    p.verify_session_archive(
        archive,
        expected_source_commit=identity["source"],
        require_sidecar_sha256=False,
        required_members=("INDEX.json", "SESSION.json"),
    )
    with zipfile.ZipFile(archive) as z:
        if json.loads(z.read("SESSION.json"))["identity"] != identity:
            raise ValueError("different source, runtime or protocol")
        for k, h in json.loads(z.read("INDEX.json")).items():
            if (
                Path(k).name != k
                or ":" in k
                or chr(92) in k
                or not k.endswith((".json", ".npz", ".md", ".pt"))
            ):
                raise ValueError(k)
            path = root / k
            if not path.exists():
                with z.open(k) as src, path.with_suffix(".writing").open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                path.with_suffix(".writing").replace(path)
            if sha(path) != h:
                raise ValueError("resume digest mismatch " + k)
