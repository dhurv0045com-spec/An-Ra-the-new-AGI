"""Verified, resumable V9.5 delivery bundles; science remains pending."""

import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from anra_v5.palantiri import (
    export_session_archives,
    verify_session_archive,
    write_json_safe,
)
from anra_v5.planthir.archives import _stream_file_sha256, safe_extract_planthir_archive
from experiments.v9.train import verified_slot
from gauntlet.contracts import canonical_sha256

PART_BYTES = 256 * 1024 * 1024

SCORECARDS = ("stage2.json", "GAUNTLET_GPU_SCORECARD.md", "GAUNTLET_GPU_SCORECARD.json")


def _validate_registry(registry, volume):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", volume) or not isinstance(registry, dict):
        raise ValueError("Invalid volume or registry")
    if any(
        not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", k)
        for k in registry
    ):
        raise ValueError("Invalid job id")


def _inspect(root, source, registry):
    receipts = root / "receipts"
    if any(p.stem not in registry for p in receipts.glob("*.json")):
        raise ValueError("Unknown receipt")
    done, active = [], {}
    for key, job in registry.items():
        receipt = receipts / (key + ".json")
        if receipt.exists():
            r = json.loads(receipt.read_text(encoding="utf8"))
            if (
                r.get("spec") != {"job": job, "source": source}
                or r.get("cold_verified") is not True
            ):
                raise ValueError("Invalid receipt identity or cold verification")
            if not all(
                k in r and r[k] is not None for k in ("stage0", "stage1", "result")
            ):
                raise ValueError("Missing receipt evidence")
            weight = root / "weights" / (key + ".pt")
            if not weight.is_file() or r.get("weights") != _stream_file_sha256(weight):
                raise ValueError("Weight digest mismatch")
            done.append(key)
        else:
            slot = verified_slot(root / "jobs" / key, {"job": job, "source": source})
            if slot:
                active[key] = slot.name
    return sorted(done), active


def _verify(path, source, volume, registry):
    _validate_registry(registry, volume)
    check = verify_session_archive(
        path,
        expected_source_commit=source,
        require_sidecar_sha256=False,
        required_members=["INDEX.json"],
    )
    if not check["verified"]:
        raise ValueError("Archive verification failed")
    with ZipFile(path) as z:
        idx = json.loads(z.read("INDEX.json"))
        if (
            idx["source"] != source
            or idx["volume"] != volume
            or idx["registry"] != registry
        ):
            raise ValueError("Archive identity mismatch")
        if idx["completed"] != sorted(set(registry) - set(idx["pending"])):
            raise ValueError("Invalid job coverage")
        for key in idx["completed"]:
            r = json.loads(z.read("receipts/" + key + ".json"))
            import hashlib

            if (
                r.get("spec") != {"job": registry[key], "source": source}
                or r.get("cold_verified") is not True
                or any(r.get(k) is None for k in ("stage0", "stage1", "result"))
                or hashlib.sha256(z.read("weights/" + key + ".pt")).hexdigest()
                != r.get("weights")
            ):
                raise ValueError("Invalid archived receipt")
        expected = (
            "COMPLETE"
            if not idx["pending"]
            and not idx["failures"]
            and all(x in z.namelist() for x in SCORECARDS)
            else "PARTIAL"
        )
        if idx["status"] != expected or check["campaign_status"] != expected:
            raise ValueError("Invalid archive status")
        return idx


def export(root, dest, source, volume, registry, failures=()):
    root, dest = Path(root), Path(dest)
    _validate_registry(registry, volume)
    if len(source) != 40:
        raise ValueError("Expected exact 40-character source commit")
    completed, active = _inspect(root, source, registry)
    pending = sorted(set(registry) - set(completed))
    status = (
        "COMPLETE"
        if not pending
        and not failures
        and all((root / p).is_file() for p in SCORECARDS)
        else "PARTIAL"
    )
    index = {
        "source": source,
        "volume": volume,
        "registry": registry,
        "completed": completed,
        "pending": pending,
        "active": active,
        "failures": list(failures),
        "status": status,
        "scientific_status": "PENDING",
    }
    write_json_safe(root / "INDEX.json", index)
    files = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if (
            len(parts) >= 3
            and parts[0] == "jobs"
            and parts[2] in ("slot0", "slot1")
            and active.get(parts[1]) != parts[2]
        ):
            continue
        files[rel.as_posix()] = p
    summary = {k: v for k, v in files.items() if k == "INDEX.json" or k in SCORECARDS}
    analysis = {
        k: v
        for k, v in files.items()
        if k in summary
        or (k.endswith(".json") and not k.endswith("CHECKPOINT_TYPE_MANIFEST.json"))
    }
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp)
        chunks = tmp / "chunks"
        for key, slot in active.items():
            name = f"jobs/{key}/{slot}/state.pt"
            source_file = files.get(name)
            if source_file is None:
                raise ValueError("Missing active checkpoint")
            if source_file.stat().st_size > PART_BYTES:
                del files[name]
                folder = chunks / key
                folder.mkdir(parents=True)
                with source_file.open("rb") as handle:
                    n = 0
                    while True:
                        data = handle.read(PART_BYTES)
                        if not data:
                            break
                        part = folder / f"part{n:05d}.pt"
                        part.write_bytes(data)
                        files[f"chunks/{key}/{part.name}"] = part
                        n += 1
        binaries = {
            k: _stream_file_sha256(v) for k, v in files.items() if k.endswith(".pt")
        }
        bundle = export_session_archives(
            root,
            tmp,
            prefix="ELENDRIL_V95_" + volume.upper(),
            analysis_files=analysis,
            summary_files=summary,
            full_files=files,
            status=status,
            source_commit=source,
            protocol_sha256=canonical_sha256({"volume": volume, "registry": registry}),
            include_v6_manifest=True,
            required_binary_members=binaries,
            stored_binaries=True,
            rescore={"status": "PASS" if completed else "NO_RESULTS"},
        )
        full = Path(bundle["archives"]["full"])
        _verify(full, source, volume, registry)
        for kind, required in (("analysis", analysis), ("summary", summary)):
            check = verify_session_archive(
                bundle["archives"][kind],
                expected_source_commit=source,
                required_members=list(required),
            )
            if not check["verified"]:
                raise ValueError("Summary verification failed")
        for p in tmp.glob("*.zip*"):
            p.replace(dest / p.name)
    final = dict(index, delivery_verified=True, zip_sha256=bundle["archive_sha256"])
    write_json_safe(dest / "FINAL_STATUS.json", final, atomic=True)
    return final


def restore(path, root, source, volume, registry):
    path, root = Path(path), Path(root)
    if path.name != "ELENDRIL_V95_" + volume.upper() + "_FULL.zip" or (
        root.exists() and any(root.iterdir())
    ):
        raise ValueError("Require FULL archive and empty target")
    index = _verify(path, source, volume, registry)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "work"
        safe_extract_planthir_archive(path, stage)
        chunks = stage / "chunks"
        if chunks.exists():
            for folder in chunks.iterdir():
                key = folder.name
                if (
                    key not in index["active"]
                    or key not in index["pending"]
                    or not folder.is_dir()
                ):
                    raise ValueError("Unexpected chunk folder")
                parts = sorted(folder.iterdir())
                if len(parts) < 2 or any(
                    p.name != f"part{i:05d}.pt" or p.stat().st_size > PART_BYTES
                    for i, p in enumerate(parts)
                ):
                    raise ValueError("Invalid chunk sequence")
                target = stage / "jobs" / key / index["active"][key] / "state.pt"
                with target.open("xb") as out:
                    for part in parts:
                        with part.open("rb") as inp:
                            shutil.copyfileobj(inp, out)
                marker = json.loads(
                    (target.parent / "CHECKPOINT_TYPE_MANIFEST.json").read_text(
                        encoding="utf8"
                    )
                )
                if _stream_file_sha256(target) != marker["model_sha256"]:
                    raise ValueError("Reassembled checkpoint digest mismatch")
            shutil.rmtree(chunks)
        for name in ("BUNDLE_MANIFEST.json", "README_RESULTS.md", "SHA256SUMS"):
            (stage / name).unlink(missing_ok=True)
        completed, active = _inspect(stage, source, registry)
        if completed != index["completed"] or active != index["active"]:
            raise ValueError("Restored coverage mismatch")
        if root.exists():
            root.rmdir()
        stage.rename(root)
    return index
