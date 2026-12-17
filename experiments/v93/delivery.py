"""Replay observations before export and again from the published payload."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from anra_v5.palantiri import (
    export_session_archives,
    verify_session_archive,
    write_json_safe,
)
from anra_v5.planthir.archives import _stream_file_sha256, safe_extract_planthir_archive
from anra_v5.planthir.obligations import (
    ScientificObligation,
    ScientificObligationLedger,
)
from experiments.v9.train import verified_slot
from gauntlet.contracts import canonical_sha256

from .analysis import metrics, report
from .plan import BATCH, JOBS, PROTOCOL
from .worker import identity

FULL = "ELENDRIL_V93_FULL.zip"


PART_BYTES = 256 * 1024 * 1024


def split_active(root, slots):
    """Keep Palantiri's 512 MiB member cap. Publish bounded, ordered optimizer chunks."""
    parts = {}
    for key, slot in slots.items():
        original = slot / "state.pt"
        if original.stat().st_size <= PART_BYTES:
            continue
        folder = root / "chunks" / key
        folder.mkdir(parents=True, exist_ok=True)
        with original.open("rb") as src:
            n = 0
            while chunk := src.read(PART_BYTES):
                dst = folder / f"part{n:03d}.pt"
                dst.write_bytes(chunk)
                parts[dst.relative_to(root).as_posix()] = dst
                n += 1
    return parts


def join_active(stage, index):
    for key, slot in index["active"].items():
        if key not in index["pending"] or slot not in ("slot0", "slot1"):
            raise ValueError("Unexpected resume path")
        folder = stage / "chunks" / key
        if not folder.exists():
            continue
        target = stage / "jobs" / key / slot / "state.pt"
        files = sorted(folder.iterdir())
        if not 2 <= len(files) <= 8:
            raise ValueError("Invalid chunk count")
        with target.open("xb") as dst:
            for n, file in enumerate(files):
                if file.name != f"part{n:03d}.pt" or file.stat().st_size > PART_BYTES:
                    raise ValueError("Invalid resume chunk")
                with file.open("rb") as src:
                    import shutil

                    shutil.copyfileobj(src, dst)
                file.unlink()
        if (
            _stream_file_sha256(target)
            != json.loads(
                (target.parent / "CHECKPOINT_TYPE_MANIFEST.json").read_bytes()
            )["model_sha256"]
        ):
            raise ValueError("Rejoined optimizer digest mismatch")


def score(job, r, source):
    if (
        r["spec"] != identity(job, source)
        or (job.track == "calibration") != (r["weights"] is None)
        or r["composition_examples"] != (job.updates * 8 if job.track == "mix" else 0)
        or r["data_examples"]
        != 2 * job.updates * BATCH[job.track] + r["composition_examples"]
        or r["result_digest"] != canonical_sha256(r["result"])
        or [x["update"] for x in r["history"]] != list(range(1, job.updates + 1))
    ):
        raise ValueError("Invalid receipt " + job.id)
    return metrics(job, r)


def inspect(root, source, jobs=JOBS):
    scores, slots = {}, {}
    known = {j.id for j in jobs}
    if any(p.stem not in known for p in (root / "receipts").glob("*.json")):
        raise ValueError("Unknown run")
    for j in jobs:
        p = root / "receipts" / (j.id + ".json")
        if p.exists():
            r = json.loads(p.read_bytes())
            if j.updates and r["weights"] != _stream_file_sha256(
                root / "weights" / (j.id + ".pt")
            ):
                raise ValueError("Final weights changed")
            scores[j.id] = score(j, r, source)
        else:
            slot = verified_slot(root / "jobs" / j.id, identity(j, source))
            if slot:
                slots[j.id] = slot
    return scores, slots


def verify(path, source, jobs=JOBS):
    check = verify_session_archive(
        path,
        expected_source_commit=source,
        require_sidecar_sha256=False,
        required_members=["INDEX.json", "REPORT.json"],
    )
    with ZipFile(path) as z:
        index = json.loads(z.read("INDEX.json"))
        ids = {Path(n).stem for n in z.namelist() if n.startswith("receipts/")}
        registry = {j.id: asdict(j) for j in jobs}
        pending = sorted(set(registry) - ids)
        status = "PARTIAL" if pending or index["failures"] else "COMPLETE"
        if (
            not check["verified"]
            or index["source"] != source
            or index["protocol"] != PROTOCOL
            or index["registry"] != registry
            or (not pending and not index["obligations"]["scientifically_complete"])
            or bool(index["obligations"].get("promotion_eligible"))
            or index["completed"] != sorted(ids)
            or not ids.issubset(registry)
            or pending != index["pending"]
            or check["campaign_status"] != status
            or index["status"] != status
            or json.loads(z.read("BUNDLE_MANIFEST.json"))["protocol_sha256"] != PROTOCOL
        ):
            raise ValueError("Invalid coverage or source")
        rows = {
            j.id: score(j, json.loads(z.read("receipts/" + j.id + ".json")), source)
            for j in jobs
            if j.id in ids
        }
        if report(rows) != json.loads(z.read("REPORT.json")):
            raise ValueError("Cold report replay failed")
        return index


def export(root, dest, source, failures=(), jobs=JOBS):
    scores, slots = inspect(root, source, jobs)
    pending = sorted({j.id for j in jobs} - scores.keys())
    status = "PARTIAL" if pending or failures else "COMPLETE"
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "OBLIGATIONS.json"
        ledger = ScientificObligationLedger(path, program="V93", source_commit=source)
        for name in sorted({j.track + "-" + j.scale for j in jobs}):
            ids = tuple(j.id for j in jobs if j.track + "-" + j.scale == name)
            ledger.register(
                ScientificObligation(
                    name,
                    "V93",
                    name,
                    kind="EXPOSURE_MATCHED_COMPARISON",
                    required_job_ids=ids,
                )
            )
            if set(ids).issubset(scores):
                ledger.transition(
                    name,
                    "COMPLETED",
                    evidence_sha256=canonical_sha256([scores[k] for k in ids]),
                )
        obligations = ledger.evaluate_completion(
            completed_job_ids=sorted(scores),
            total_registered_jobs=len(jobs),
            cause_status="UNRESOLVED",
            promotion_eligible=False,
        )
        if not pending and not obligations["scientifically_complete"]:
            raise ValueError("Unmet scientific obligations")
        write_json_safe(root / "OBLIGATIONS.json", json.loads(path.read_bytes()))
    index = {
        "obligations": obligations,
        "registry": {j.id: asdict(j) for j in jobs},
        "source": source,
        "protocol": PROTOCOL,
        "completed": sorted(scores),
        "pending": pending,
        "failures": list(failures),
        "status": status,
        "active": {k: v.name for k, v in slots.items()},
    }
    write_json_safe(root / "INDEX.json", index)
    write_json_safe(root / "REPORT.json", report(scores))
    common = {
        p.relative_to(root).as_posix(): p
        for pattern in (
            "OBLIGATIONS.json",
            "INDEX.json",
            "REPORT.json",
            "receipts/*.json",
            "canaries/*.json",
            "failures/*.json",
            "sessions/*.json",
        )
        for p in root.glob(pattern)
    }
    full = dict(common)
    for p in [
        root / "weights" / (k + ".pt")
        for k in scores
        if index["registry"][k]["updates"]
    ] + [
        d / f
        for d in slots.values()
        for f in ("state.pt", "CHECKPOINT_TYPE_MANIFEST.json")
    ]:
        if p.name != "state.pt" or p.stat().st_size <= PART_BYTES:
            full[p.relative_to(root).as_posix()] = p
    chunks = split_active(root, slots)
    full.update(chunks)
    binary = {k: _stream_file_sha256(p) for k, p in full.items() if k.endswith(".pt")}
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        bundle = export_session_archives(
            root,
            tmp,
            prefix="ELENDRIL_V93",
            analysis_files=common,
            full_files=full,
            status=status,
            source_commit=source,
            protocol_sha256=PROTOCOL,
            include_v6_manifest=True,
            required_binary_members=binary,
            stored_binaries=True,
            rescore={
                "status": "PASS" if scores else "NO_RESULTS",
                "receipts": len(scores),
            },
        )
        for key, files in (("analysis", common), ("full", full)):
            path = Path(bundle["archives"][key])
            check = verify_session_archive(
                path, expected_source_commit=source, required_members=list(files)
            )
            if (
                not check["verified"]
                or check["archive_sha256"] != bundle["archive_sha256"][key]
            ):
                raise ValueError("Archive verification failed")
        verify(Path(bundle["archives"]["analysis"]), source, jobs)
        for p in Path(tmp).glob("*.zip*"):
            p.replace(dest / p.name)
    for chunk in chunks.values():
        chunk.unlink()
    final = dict(index, delivery_verified=True, zip_sha256=bundle["archive_sha256"])
    write_json_safe(dest / "FINAL_STATUS.json", final, atomic=True)
    return final


def restore(path, root, source, jobs=JOBS):
    if path.name != FULL or root.exists():
        raise ValueError("Require FULL and empty target")
    index = verify(path, source, jobs)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "work"
        safe_extract_planthir_archive(path, stage)
        join_active(stage, index)
        scores, slots = inspect(stage, source, jobs)
        if (
            sorted(scores) != index["completed"]
            or {k: v.name for k, v in slots.items()} != index["active"]
        ):
            raise ValueError("Incomplete recovery")
        stage.rename(root)
