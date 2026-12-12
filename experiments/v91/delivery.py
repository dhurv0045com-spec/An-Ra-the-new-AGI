"""Shard custody, cold scoring and verified, resumable Palantiri bundles."""

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from anra_v5.palantiri import (
    export_session_archives,
    verify_session_archive,
    write_json_safe,
)
from anra_v5.planthir.archives import _stream_file_sha256, safe_extract_planthir_archive
from anra_v5.planthir.custody import ConfirmLock
from anra_v5.planthir.obligations import (
    ScientificObligation,
    ScientificObligationLedger,
)
from gauntlet.contracts import canonical_sha256

from .analysis import primary, validation
from .plan import BY_ID, CORE, JOBS, NOMINEES, PROTOCOL, REQUIRED
from .train import identity, load, verified_slot
from .worker import check_record, weight_path


def bind(root, source, tiny):
    lock = ConfirmLock(root / "CONFIRM_LOCK.json")
    doc = lock.seal(
        [j.id for j in NOMINEES],
        protocol_sha256=PROTOCOL,
        source_commit=source,
        metadata={"tiny": tiny, "required": sorted(REQUIRED)},
    )
    if (
        doc["source_commit"] != source
        or doc["protocol_sha256"] != PROTOCOL
        or doc["metadata"] != {"tiny": tiny, "required": sorted(REQUIRED)}
    ):
        raise ValueError("Incompatible confirmation lock")
    return lock


def validate(records, source, tiny):
    streams = {}
    for jid, rec in records.items():
        j = BY_ID[jid]
        check_record(j, rec, source, tiny)
        key = (j.seed, j.block)
        stream = canonical_sha256([h["stream"] for h in rec["history"]])
        if streams.setdefault(key, stream) != stream:
            raise ValueError("Unmatched training stream")


def inspect(root, source, tiny=False):
    records = {p.stem: load(p) for p in (root / "receipts").glob("*.json")}
    validate(records, source, tiny)
    slots = {}
    for j in JOBS:
        if j.id in records:
            r = records[j.id]
            if _stream_file_sha256(weight_path(root, j)) != r["weights"] or (
                j.nominee and r["nominee"] != r["weights"]
            ):
                raise ValueError("Changed final weights")
        else:
            slot = verified_slot(root / "jobs" / j.id, identity(j, source, tiny))
            if slot:
                slots[j.id] = slot
    return records, slots


def slot_ids(slots):
    return {k: load(v / "CHECKPOINT_TYPE_MANIFEST.json")["model_sha256"] for k, v in slots.items()}


def confirm(root, records, source, tiny):
    paths = {p.stem: p for p in (root / "confirmation").glob("*.json")}
    if not paths:
        return None
    if (
        not REQUIRED.issubset(records)
        or not set(paths).issubset({j.id for j in NOMINEES})
        or load(root / "CONFIRM_READY.json") != {jid: records[jid]["digest"] for jid in REQUIRED}
    ):
        raise ValueError("Premature confirmation")
    if len(paths) != len(NOMINEES):
        return None
    result = primary(records, {k: load(v) for k, v in paths.items()}, tiny)
    hashes = {k: _stream_file_sha256(p) for k, p in paths.items()}
    check = bind(root, source, tiny).record_confirmation_execution(
        completed_job_ids=sorted(records),
        confirmation_evidence_sha256=canonical_sha256(hashes),
        evaluated_checkpoints={j.id: records[j.id]["weights"] for j in NOMINEES},
        cold_rescore_verified=True,
        panel_id="V91-frozen-priors",
    )
    if not check["confirmation_executed"] or not check["unlocked"]:
        raise ValueError("Confirmation lock failed")
    write_json_safe(root / "PRIMARY.json", result)
    return result


def ledger(root, receipts, confirmed, source):
    path = root / "OBLIGATIONS.json"
    book = ScientificObligationLedger(path, program="V91", source_commit=source)
    for name in ("bridge", "core", "confirmation"):
        confirm = name == "confirmation"
        jobs = NOMINEES if confirm else [j for j in CORE if j.block == name]
        ids = tuple(j.id for j in jobs)
        if name not in book.obligations:
            kind = "CONFIRMATION_EVALUATION" if confirm else "EXPOSURE_MATCHED_COMPARISON"
            book.register(ScientificObligation(name, "V91", name, kind=kind, required_job_ids=ids))
        if (
            set(ids).issubset(receipts)
            and (not confirm or confirmed)
            and book.obligations[name].status != "COMPLETED"
        ):
            book.transition(
                name,
                "COMPLETED",
                evidence_sha256=canonical_sha256(
                    confirmed if confirm else [receipts[j]["digest"] for j in ids]
                ),
            )
    return book.evaluate_completion(
        completed_job_ids=sorted(REQUIRED.intersection(receipts)),
        total_registered_jobs=len(CORE),
        confirmed_job_ids=[j.id for j in NOMINEES] if confirmed else [],
        confirmation_executed=bool(confirmed),
    )


def export(root, dest, source, tiny=False, failures=(), reason=""):
    bind(root, source, tiny)
    records, slots = inspect(root, source, tiny)
    confirmed = confirm(root, records, source, tiny)
    obligations = ledger(root, records, confirmed, source)
    complete = bool(confirmed and obligations["scientifically_complete"] and not failures)
    status = "COMPLETE" if complete else "PARTIAL"
    write_json_safe(root / "COMPARISONS.json", validation(records, tiny))
    index = {
        "source": source,
        "protocol": PROTOCOL,
        "status": status,
        "tiny": tiny,
        "reason": reason,
        "required": len(CORE),
        "registered": len(JOBS),
        "completed": sorted(records),
        "failures": list(failures),
        "pending": sorted(REQUIRED - set(records)),
        "obligations": obligations,
        "registry": {j.id: asdict(j) for j in JOBS},
        "active_slots": slot_ids(slots),
        "optional_pending": sorted(set(BY_ID) - REQUIRED - set(records)),
        "pending_confirmation": [
            j.id for j in NOMINEES if not (root / "confirmation" / f"{j.id}.json").exists()
        ],
    }
    write_json_safe(root / "INDEX.json", index)
    common = {
        p.relative_to(root).as_posix(): p
        for pattern in (
            "INDEX.json",
            "CONFIRM*.json",
            "OBLIGATIONS.json",
            "COMPARISONS.json",
            "PRIMARY.json",
            "*.jsonl",
            "receipts/*.json",
            "confirmation/*.json",
            "sessions/**/*.json",
            "sessions/**/*.log",
        )
        for p in root.glob(pattern)
    }
    full = dict(common)
    for slot in slots.values():
        for file in ("state.pt", "CHECKPOINT_TYPE_MANIFEST.json"):
            path = slot / file
            full[path.relative_to(root).as_posix()] = path
    for jid in records:
        p = weight_path(root, BY_ID[jid])
        full[p.relative_to(root).as_posix()] = p
    binary = {k: _stream_file_sha256(p) for k, p in full.items() if k.endswith(".pt")}
    dest.mkdir(parents=True, exist_ok=True)
    prefix = "ELENDRIL_V91"
    # Palantiri writes its own delivery receipt before our outer validation.
    # Stage the complete set out of view, then publish the owner status last.
    with TemporaryDirectory(dir=dest) as tmp:
        bundle = export_session_archives(
            root,
            tmp,
            prefix=prefix,
            analysis_files=common,
            full_files=full,
            status=status,
            source_commit=source,
            protocol_sha256=PROTOCOL,
            include_v6_manifest=True,
            rescore={"status": "PASS" if records else "NO_RESULTS", "receipts": len(records)},
            required_binary_members=binary,
            stored_binaries=True,
        )
        for key, files in (("analysis", common), ("full", full)):
            path = Path(bundle["archives"][key])
            result = verify_session_archive(
                path, expected_source_commit=source, required_members=list(files)
            )
            if not result["verified"] or result["archive_sha256"] != bundle["archive_sha256"][key]:
                raise ValueError("Delivery verification failed")
        if tiny:
            from .rescore import verify

            verify(Path(bundle["archives"]["analysis"]), source, True)
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "experiments.v91.rescore",
                    bundle["archives"]["analysis"],
                    source,
                ],
                check=True,
            )
        for path in Path(tmp).glob("*.zip*"):
            path.replace(dest / path.name)
    final = dict(
        index,
        zip_sha256=bundle["archive_sha256"],
        delivery_verified=True,
        study_complete=complete and not tiny,
        all_registered_complete=complete and len(records) == len(JOBS),
        independent_custody="Public procedural holdout. External replication pending.",
    )
    write_json_safe(dest / "FINAL_STATUS.json", final)
    return final


def restore(path, root, source, tiny=False):
    from .rescore import verify

    if root.exists() or path.name != "ELENDRIL_V91_FULL.zip":
        raise ValueError("Only restore FULL into an empty session")
    info = verify(path, source, tiny)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "work"
        safe_extract_planthir_archive(path, stage)
        bind(stage, source, tiny)
        records, slots = inspect(stage, source, tiny)
        if sorted(records) != info["completed"] or slot_ids(slots) != info["active_slots"]:
            raise ValueError("Recovery inventory mismatch")
        stage.rename(root)
