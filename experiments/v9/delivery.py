"""Shard custody, cold scoring and verified, resumable Palantiri bundles."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from anra_v5.palantiri import export_session_archives, verify_session_archive, write_json_safe
from anra_v5.planthir.archives import _stream_file_sha256, safe_extract_planthir_archive
from anra_v5.planthir.custody import ConfirmLock
from anra_v5.planthir.obligations import ScientificObligation, ScientificObligationLedger
from gauntlet.contracts import canonical_sha256

from .analysis import effects
from .evaluation import replay
from .plan import JOBS, BY_ID, PARTS, PROTOCOL, part, scope
from .scoring import contrast
from .train import identity, load, verified_slot
from .worker import check_record, weight_path

NOMINEES = [j for j in JOBS if j.nominee]


def previous(name):
    return {j.id for j in JOBS if PARTS.index(part(j)) < PARTS.index(name)}


def current_slots(root, name, source, tiny, skip=()):
    slots = {}
    for j in scope(name):
        if j.id in skip:
            continue
        slot = verified_slot(root/"jobs"/j.id, identity(j, source, tiny))
        if slot:
            slots[j.id] = slot
    return slots


def inspect(root, name, source, tiny=False, *, combined=False):
    receipts = {}
    exposure = {}
    prior = previous(name)
    slots = {} if combined else current_slots(root, name, source, tiny)
    for path in sorted((root/"receipts").glob("*.json")):
        j = BY_ID[path.stem]
        if j.id not in prior and part(j) != name:
            raise ValueError("Unexpected future receipt")
        rec = load(path)
        check_record(j, rec, source, tiny)
        if combined:
            if _stream_file_sha256(weight_path(root, j)) != rec["weights"]:
                raise ValueError(f"Missing or changed final weights for {j.id}")
        elif j.id not in prior:
            slot = slots.get(j.id)
            if not slot or load(slot/"CHECKPOINT_TYPE_MANIFEST.json")["model_sha256"] != rec["checkpoint"]:
                raise ValueError("Missing or changed completed checkpoint")
        if j.nominee and _stream_file_sha256(root/"nominees"/f"{j.id}.pt") != rec["nominee"]:
            raise ValueError("Missing nominee")
        stream = [row["stream"] for row in rec["history"]]
        if exposure.setdefault((j.seed, j.schedule), stream) != stream:
            raise ValueError("Unmatched training exposure")
        receipts[j.id] = rec
    if not prior.issubset(receipts):
        raise ValueError("Previous stage incomplete")
    if combined:
        slots = current_slots(root, name, source, tiny, skip=receipts)
    return receipts, slots


def bind(root, source, tiny):
    lock = ConfirmLock(root/"CONFIRM_LOCK.json")
    doc = lock.seal([j.id for j in NOMINEES], protocol_sha256=PROTOCOL, source_commit=source,
                    metadata={"tiny": tiny, "required": sorted(BY_ID)})
    if (doc["source_commit"] != source or doc["protocol_sha256"] != PROTOCOL
            or doc["metadata"] != {"tiny": tiny, "required": sorted(BY_ID)}):
        raise ValueError("Incompatible lock")
    return lock


def confirmation(root, receipts, source, tiny):
    if set(receipts) != set(BY_ID):
        raise ValueError("All 110 receipts required")
    results = {}
    hashes = {}
    for j in NOMINEES:
        path = root/"confirmation"/f"{j.id}.json"
        checked = load(path)
        if checked["weights"] != receipts[j.id]["nominee"]:
            raise ValueError("Wrong weights in confirmation")
        score = replay(j, checked["evidence"], tiny, "confirm")
        if checked["metrics"] != score:
            raise ValueError("Confirmation cold rescore mismatch")
        results.setdefault(j.mode, {})[j.seed] = score["rows"]
        hashes[j.id] = _stream_file_sha256(path)
    result = contrast(results["full"], results["free"])
    delta = sum((1 if j.mode == "full" else -1)*receipts[j.id]["metrics"]["composition"]
                for j in NOMINEES)/5
    result["composition_delta_vs_free"] = delta
    result["eligible_for_review"] = bool(result["passed"] and delta >= -.02 and not tiny)
    result["evidence"] = hashes
    check = bind(root, source, tiny).record_confirmation_execution(
        completed_job_ids=sorted(receipts), confirmation_evidence_sha256=canonical_sha256(hashes),
        evaluated_checkpoints={j.id: receipts[j.id]["nominee"] for j in NOMINEES},
        cold_rescore_verified=True, panel_id="V9-independent-priors")
    if not check["confirmation_executed"] or not check["unlocked"]:
        raise ValueError("Confirmation lock failed")
    write_json_safe(root/"PRIMARY.json", result)
    return result


def ledger(root, receipts, confirmed, source):
    path = root/"OBLIGATIONS.json"
    book = ScientificObligationLedger(path, program="V9", source_commit=source)
    for name in (*PARTS, "confirmation"):
        confirm = name == "confirmation"
        jobs = NOMINEES if confirm else scope(name)
        ids = tuple(j.id for j in jobs)
        if name not in book.obligations:
            kind = "CONFIRMATION_EVALUATION" if confirm else "EXPOSURE_MATCHED_COMPARISON"
            book.register(ScientificObligation(name, "V9", name, kind=kind, required_job_ids=ids))
        if set(ids).issubset(receipts) and (not confirm or confirmed):
            if book.obligations[name].status != "COMPLETED":
                book.transition(name, "COMPLETED", evidence_sha256=canonical_sha256(
                    confirmed if confirm else [receipts[j]["digest"] for j in ids]))
    return book.evaluate_completion(completed_job_ids=sorted(receipts), total_registered_jobs=110,
                                    confirmed_job_ids=[j.id for j in NOMINEES] if confirmed else [],
                                    confirmation_executed=bool(confirmed))


def export(root, dest, name, source, tiny=False, failures=(), *, combined=False):
    receipts, slots = inspect(root, name, source, tiny, combined=combined)
    ready = all(j.id in receipts for j in scope(name))
    confirmed = None
    if name == "B2" and ready and all((root/"confirmation"/f"{j.id}.json").is_file() for j in NOMINEES):
        confirmed = confirmation(root, receipts, source, tiny)
    obligations = ledger(root, receipts, confirmed, source)
    complete = ready and not failures and (name != "B2" or (confirmed and obligations["scientifically_complete"]))
    status = "COMPLETE" if complete and (not combined or name == "B2") else "PARTIAL"
    comparisons = {}
    for schedule in ("S0", "S1", "fixed", "variable"):
        for paired in (False, True):
            selected = [j for j in JOBS if j.schedule == schedule and j.paired == paired
                        and j.id in receipts and j.mode in ("full", "free")]
            if len(selected) == 10:
                arms = {mode: {j.seed: receipts[j.id]["metrics"]["rows"] for j in selected if j.mode == mode}
                        for mode in ("full", "free")}
                comparisons[selected[0].signature.replace("-free-", "-full_vs_free-")] = contrast(
                    arms["full"], arms["free"])
    table = {jid: {k: v for k, v in rec["metrics"].items() if k != "rows"} |
             {k: rec[k] for k in ("parameters", "peak_bytes", "elapsed", "p90", "checkpoint")}
             for jid, rec in receipts.items()}
    write_json_safe(root/"COMPARISONS.json", dict(validation=comparisons, jobs=table, effects=effects(receipts)))
    index = dict(source=source, protocol=PROTOCOL, part=name, status=status, tiny=tiny,
                 registered=len(JOBS), completed=sorted(receipts), failures=list(failures),
                 pending=[j.id for j in scope(name) if j.id not in receipts], obligations=obligations,
                 registry={j.id: asdict(j) for j in JOBS})
    if combined:
        index.update(combined=True, stage_complete=bool(complete),
                     pending=[j.id for j in JOBS if j.id not in receipts],
                     pending_confirmation=[j.id for j in NOMINEES
                                           if not (root/"confirmation"/f"{j.id}.json").exists()],
                     active_slots={jid: load(slot/"CHECKPOINT_TYPE_MANIFEST.json")["model_sha256"]
                                   for jid,slot in slots.items()})
    write_json_safe(root/"INDEX.json", index)
    common = {p.relative_to(root).as_posix(): p for pattern in
              ("*.json", "*.jsonl", "receipts/*.json", "confirmation/*.json", "sessions/**/*.json",
               "sessions/**/*.log") for p in root.glob(pattern)}
    full = dict(common)
    for slot in slots.values():
        for file in ("state.pt", "CHECKPOINT_TYPE_MANIFEST.json"):
            path = slot/file
            full[path.relative_to(root).as_posix()] = path
    for p in (root/"nominees").glob("*.pt"):
        full[p.relative_to(root).as_posix()] = p
    if combined:
        for jid in receipts:
            p = weight_path(root, BY_ID[jid])
            full[p.relative_to(root).as_posix()] = p
    binary = {k: _stream_file_sha256(p) for k,p in full.items() if k.endswith(".pt")}
    dest.mkdir(parents=True, exist_ok=True)
    prefix = "ELENDRIL_V9" if combined else f"ELENDRIL_V9{name}"
    # Palantiri writes its own delivery receipt before our outer validation.
    # Stage the complete set out of view, then publish the owner status last.
    with TemporaryDirectory(dir=dest) as tmp:
        bundle = export_session_archives(root, tmp, prefix=prefix, analysis_files=common, full_files=full,
            status=status, source_commit=source, protocol_sha256=PROTOCOL, include_v6_manifest=True,
            rescore=dict(status="PASS" if receipts else "NO_RESULTS", receipts=len(receipts)),
            required_binary_members=binary, stored_binaries=True)
        for key, files in (("analysis", common), ("full", full)):
            path = Path(bundle["archives"][key])
            result = verify_session_archive(path, expected_source_commit=source, required_members=list(files))
            if not result["verified"] or result["archive_sha256"] != bundle["archive_sha256"][key]:
                raise ValueError("Delivery verification failed")
        if tiny:
            from .rescore import verify
            verify(Path(bundle["archives"]["analysis"]), source, tiny=True)
        else:
            import subprocess
            import sys
            subprocess.run([sys.executable, "-m", "experiments.v9.rescore",
                            bundle["archives"]["analysis"], source], check=True)
        for path in Path(tmp).glob("*.zip*"):
            path.replace(dest/path.name)
    final = dict(index, zip_sha256=bundle["archive_sha256"], delivery_verified=True,
                 study_complete=bool(complete and name=="B2" and not tiny),
                 independent_custody="Public procedural holdout, independent custody and replication pending")
    write_json_safe(dest/"FINAL_STATUS.json", final)
    return final


def restore(path, root, name, source, tiny=False, *, combined=False):
    if root.exists():
        raise ValueError("Refusing to overlay a live run")
    verify_session_archive(path, expected_source_commit=source,
                           required_members=["INDEX.json", "CONFIRM_LOCK.json"], require_sidecar_sha256=False)
    with ZipFile(path) as archive:
        info = json.loads(archive.read("INDEX.json"))
        manifest = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        if (manifest["protocol_sha256"] != PROTOCOL or info["source"] != source
                or info["protocol"] != PROTOCOL or info["tiny"] != tiny):
            raise ValueError("Incompatible recovery identity")
        old = info["part"]
        if bool(info.get("combined")) != combined or (combined and old != name):
            raise ValueError("Wrong recovery mode or stage")
        advance = PARTS.index(old)+1 == PARTS.index(name)
        if (old != name and not advance) or (advance and info["status"] != "COMPLETE"):
            raise ValueError("Wrong or incomplete predecessor")
        if not path.name.endswith("_FULL.zip"):
            raise ValueError("FULL recovery ZIP required")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)/"work"
        safe_extract_planthir_archive(path, stage)
        bind(stage, source, tiny)
        records, slots = inspect(stage, old, source, tiny, combined=combined)
        if combined:
            active = {jid: load(slot/"CHECKPOINT_TYPE_MANIFEST.json")["model_sha256"]
                      for jid, slot in slots.items()}
            if active != info["active_slots"]:
                raise ValueError("Interrupted checkpoint inventory mismatch")
            from .rescore import verify
            verify(path, source, tiny)
        if sorted(records) != info["completed"]:
            raise ValueError("Receipt list mismatch")
        if advance:
            # Previous FULL remains in Kaggle Input. Only current jobs need optimizer slots.
            inspect(stage, name, source, tiny)
            if (stage/"jobs").exists():
                shutil.rmtree(stage/"jobs")
        stage.rename(root)
