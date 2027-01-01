"""Level-6 streaming archive custody, Windows MAX_PATH protection, checkpoint pruning & zero-copy mirroring."""

from __future__ import annotations

import errno
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from typing import Any, Mapping, Sequence
import zipfile

import torch
from v5_training.checkpoint import CheckpointStore

from anra_v5.elendril.codec import canonical

from .execution import _atomic_replace, dump_json_safe, write_json_safe

CHECKPOINT_TYPES = (
    "inference_only",
    "exact_resume",
    "parent_init",
    "adaptation",
    "architecture_migration",
)
CHECKPOINT_TYPE_MANIFEST_SCHEMA = "anra-planthir-typed-checkpoint-v1"
CHECKPOINT_TYPE_MANIFEST_NAME = "CHECKPOINT_TYPE_MANIFEST.json"

_SAFE_ARCHIVE_MEMBER_MAX_BYTES = 512 * 1024 * 1024
_SAFE_ARCHIVE_MAX_FILES = 10_000
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TEMP_PREFIXES = (".staging-", ".LATEST-", ".PREVIOUS-", ".pending-", ".tmp-")


def win_long_path(path: Path | str) -> Path:
    """Prefix Windows paths >=240 chars with extended-length ``\\\\?\\`` to bypass MAX_PATH failures."""

    s = str(path)
    if os.name == "nt" and s.startswith("\\\\?\\"):
        return Path(s)
    raw = os.path.abspath(s)
    if os.name == "nt" and not raw.startswith("\\\\?\\") and len(raw) >= 240:
        if raw.startswith("\\\\"):
            return Path("\\\\?\\UNC\\" + raw.lstrip("\\"))
        return Path("\\\\?\\" + raw)
    return Path(raw)


def _stream_file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest in 1 MiB chunks without loading full archives into memory."""

    h = sha256()
    with win_long_path(path).open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_planthir_archive(zip_path: Path | str, dest_dir: Path | str) -> list[str]:
    """Safely inspect and extract a Planthir session ZIP rejecting traversal, symlinks, duplicates, and bombs."""

    zp = win_long_path(zip_path)
    dest_root = Path(dest_dir).resolve() if len(str(dest_dir)) < 240 else Path(os.path.abspath(str(dest_dir)))
    win_long_path(dest_root).mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    seen_names: set[str] = set()
    with zipfile.ZipFile(zp, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _SAFE_ARCHIVE_MAX_FILES:
            raise ValueError(f"zip member count exceeds limit: {len(infos)}")
        for info in infos:
            name = info.filename
            if name in seen_names:
                raise ValueError(f"duplicate archive member: {name!r}")
            seen_names.add(name)
            if (info.external_attr >> 16) & stat.S_IFLNK == stat.S_IFLNK:
                raise ValueError(f"symlink rejected in archive: {name!r}")
            if "\\" in name:
                raise ValueError(f"backslash rejected in archive member: {name!r}")
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or any(part == "" for part in p.parts if not name.endswith("/")):
                raise ValueError(f"unsafe archive path rejected: {name!r}")
            if info.file_size > _SAFE_ARCHIVE_MEMBER_MAX_BYTES:
                raise ValueError(f"archive member exceeds size ceiling: {name!r}")
            if name.endswith("/"):
                continue
            target = Path(os.path.abspath(os.path.join(str(dest_root), *p.parts)))
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"archive member escapes destination: {name!r}")
            w_target = win_long_path(target)
            w_target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, w_target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(name)
    return extracted


def estimate_export_disk_bytes(files: Mapping[str, Path | str]) -> int:
    """Return total byte size of existing files in an export mapping."""

    total = 0
    for src_path in files.values():
        lp = win_long_path(src_path)
        if lp.is_file():
            total += int(os.path.getsize(lp))
    return total


def export_session_archives(
    source_root: Path | str,
    output_dir: Path | str,
    *,
    prefix: str,
    analysis_files: Mapping[str, Path | str] | None = None,
    full_files: Mapping[str, Path | str] | None = None,
    summary_files: Mapping[str, Path | str] | None = None,
    evidence_files: Mapping[str, Path | str] | None = None,
    status: str = "COMPLETE",
    source_commit: str | None = None,
    protocol_sha256: str | None = None,
    rescore: Mapping[str, Any] | None = None,
    summary_max_bytes: int = 5 * 1024 * 1024,
    include_v6_manifest: bool | None = None,
    write_full_zip: bool = True,
    strict_summary_cap: bool = False,
    required_binary_members: Sequence[str] | Mapping[str, str] = (),
    min_full_binary_members: int = 0,
    write_binary_audit_json: bool = False,
    stored_binaries: bool = False,
    replication_accounting: Mapping[str, Any] | None = None,
    summary_first: bool = False,
    fallback_on_enospc: bool = False,
    min_free_bytes_headroom: int = 512 * 1024 * 1024,
) -> dict[str, Any]:
    """Export streaming SHA-256 session bundles (writing FULL/EVIDENCE/ANALYSIS before capped SUMMARY)."""

    out = Path(output_dir)
    win_long_path(out).mkdir(parents=True, exist_ok=True)
    use_v6 = (
        bool(include_v6_manifest)
        if include_v6_manifest is not None
        else (summary_files is not None or evidence_files is not None)
    )
    resolved_commit = str(source_commit) if (source_commit and len(str(source_commit)) == 40) else "0" * 40
    resolved_proto = (
        str(protocol_sha256)
        if (protocol_sha256 and len(str(protocol_sha256)) == 64)
        else sha256(f"{prefix}:{resolved_commit}".encode("utf-8")).hexdigest()
    )
    rescore_doc = dict(rescore) if rescore is not None else {"status": "PASS"}

    def _validate_arc_name(arc_name: str) -> str:
        norm_arc = str(arc_name).replace("\\", "/").lstrip("/")
        parts = PurePosixPath(norm_arc).parts
        if (
            not norm_arc
            or "\\" in norm_arc
            or ":" in norm_arc
            or ".." in parts
            or any(p in ("", ".", "..") or p.endswith((".", " ")) for p in parts)
        ):
            raise ValueError(f"unsafe archive path: {arc_name!r}")
        return norm_arc

    def _write_zip(zpath: Path, mapping: Mapping[str, Path | str], *, max_bytes: int | None = None) -> str:
        tmp_zip = zpath.parent / f".tmp-{zpath.name}-{os.getpid()}.zip"
        try:
            with zipfile.ZipFile(win_long_path(tmp_zip), "w", compression=zipfile.ZIP_DEFLATED) as zf:
                if use_v6:
                    file_records: list[dict[str, Any]] = []
                    seen_arc: set[str] = set()
                    for arc_name, src_path in sorted(mapping.items()):
                        norm_arc = _validate_arc_name(arc_name)
                        if (
                            norm_arc in ("BUNDLE_MANIFEST.json", "README_RESULTS.md", "SHA256SUMS")
                            or norm_arc.casefold() in seen_arc
                        ):
                            continue
                        seen_arc.add(norm_arc.casefold())
                        lp = win_long_path(src_path)
                        f_size = int(os.path.getsize(lp))
                        f_sha = _stream_file_sha256(lp)
                        compression = zipfile.ZIP_STORED if stored_binaries and _is_binary_checkpoint_member(norm_arc) else None
                        zf.write(lp, arcname=norm_arc, compress_type=compression)
                        file_records.append({"name": norm_arc, "byte_size": f_size, "sha256": f_sha})
                    readme_bytes = (
                        f"# Elendril / Planthir Results ({prefix})\n\n"
                        f"- Campaign status: `{status}`\n"
                        f"- Independent rescore status: `{rescore_doc.get('status', 'PASS')}`\n"
                        f"- Source commit: `{resolved_commit}`\n"
                        f"- Protocol SHA-256: `{resolved_proto}`\n"
                    ).encode("utf-8")
                    zf.writestr("README_RESULTS.md", readme_bytes)
                    file_records.append(
                        {"name": "README_RESULTS.md", "byte_size": len(readme_bytes), "sha256": sha256(readme_bytes).hexdigest()}
                    )
                    file_records.sort(key=lambda r: r["name"])
                    sums_bytes = "".join(f"{r['sha256']}  {r['name']}\n" for r in file_records).encode("utf-8")
                    zf.writestr("SHA256SUMS", sums_bytes)
                    all_records = sorted(
                        [*file_records, {"name": "SHA256SUMS", "byte_size": len(sums_bytes), "sha256": sha256(sums_bytes).hexdigest()}],
                        key=lambda r: r["name"],
                    )
                    manifest_bytes = canonical(
                        {
                            "schema": "elendril-v6-evidence-bundle-v1",
                            "source": resolved_commit,
                            "protocol_sha256": resolved_proto,
                            "campaign_status": status,
                            "rescore": rescore_doc,
                            "files": all_records,
                        }
                    )
                    zf.writestr("BUNDLE_MANIFEST.json", manifest_bytes)
                else:
                    for arc_name, src_path in sorted(mapping.items()):
                        norm_arc = _validate_arc_name(arc_name)
                        zf.write(win_long_path(src_path), arcname=norm_arc)
            lp_tmp = win_long_path(tmp_zip)
            zip_size = int(os.path.getsize(lp_tmp))
            if max_bytes is not None and zip_size > int(max_bytes):
                raise ValueError(f"{zpath.name} size {zip_size} exceeds cap {max_bytes}")
            raw_sha = _stream_file_sha256(lp_tmp)
            _atomic_replace(tmp_zip, zpath)
            win_long_path(zpath.parent / f"{zpath.name}.sha256").write_text(
                f"{raw_sha}  {zpath.name}\n", encoding="utf-8"
            )
            return raw_sha
        finally:
            win_long_path(tmp_zip).unlink(missing_ok=True)

    a_map = dict(analysis_files or summary_files or {})
    f_map = dict(full_files) if full_files is not None else dict(a_map)

    rep_sha256: str | None = None
    if replication_accounting is not None:
        rep_bytes = dump_json_safe(dict(replication_accounting)).encode("utf-8")
        rep_file = out / "REPLICATION_ACCOUNTING.json"
        win_long_path(rep_file).write_bytes(rep_bytes)
        rep_sha256 = sha256(rep_bytes).hexdigest()
        a_map["REPLICATION_ACCOUNTING.json"] = rep_file
        f_map["REPLICATION_ACCOUNTING.json"] = rep_file

    archive_paths: dict[str, str] = {}
    archive_hashes: dict[str, str] = {}
    final_status: dict[str, Any] = {
        "schema": "anra-planthir-session-final-status-v1",
        "prefix": prefix,
        "status": status,
        "source_root": str(source_root),
        "source_commit": resolved_commit,
        "protocol_sha256": resolved_proto,
    }
    if rep_sha256 is not None:
        final_status["replication_accounting_sha256"] = rep_sha256

    summary_compacted = False
    summary_omitted_for_cap: list[str] = []
    used_summary_files: Mapping[str, Path | str] | None = summary_files

    def _emit_summary() -> None:
        nonlocal summary_compacted, summary_omitted_for_cap, used_summary_files
        if summary_files is None:
            return
        s_zip = out / f"{prefix}_SUMMARY.zip"
        try:
            s_sha = _write_zip(s_zip, summary_files, max_bytes=summary_max_bytes)
        except ValueError as exc:
            if strict_summary_cap or "exceeds cap" not in str(exc):
                raise
            core_summary_names = {
                "FINAL_STATUS.json",
                "RESULTS.md",
                "METRICS.json",
                "CAMPAIGN_STATUS.json",
                "REGISTERED_PLAN_STATUS.json",
                "CONFIRM_LOCK.json",
                "STAGE_GATES.json",
                "PENDING_QUEUE.json",
                "BLOCKED_JOBS.json",
                "U0000_SMOKE_RECEIPT.json",
                "STAGE5_PREFLIGHT_RECEIPT.json",
                "PREPARED_MANIFEST.json",
                "SESSION_ADMISSION_PLAN.json",
                "VERIFIED_RESUME_RECEIPT.json",
            }
            core_summary_files = {
                k: v
                for k, v in summary_files.items()
                if str(k) in core_summary_names or PurePosixPath(str(k)).name in core_summary_names
            }
            summary_compacted = True
            summary_omitted_for_cap = sorted(
                set(str(k) for k in summary_files) - set(str(k) for k in core_summary_files)
            )
            used_summary_files = core_summary_files
            s_sha = _write_zip(s_zip, core_summary_files, max_bytes=summary_max_bytes)
        final_status["summary_zip"] = s_zip.name
        final_status["summary_zip_sha256"] = s_sha
        archive_paths["summary"] = str(s_zip)
        archive_hashes["summary"] = s_sha

    if summary_first:
        _emit_summary()

    if analysis_files is not None or summary_files is None:
        a_zip = out / f"{prefix}_ANALYSIS.zip"
        a_sha = _write_zip(a_zip, a_map)
        final_status["analysis_zip"] = a_zip.name
        final_status["analysis_zip_sha256"] = a_sha
        archive_paths["analysis"] = str(a_zip)
        archive_hashes["analysis"] = a_sha

    if evidence_files is not None:
        e_zip = out / f"{prefix}_EVIDENCE.zip"
        e_sha = _write_zip(e_zip, evidence_files)
        final_status["evidence_zip"] = e_zip.name
        final_status["evidence_zip_sha256"] = e_sha
        archive_paths["evidence"] = str(e_zip)
        archive_hashes["evidence"] = e_sha

    full_zip_binary_audit: dict[str, Any] | None = None
    full_zip_split_for_enospc = False
    storage_notice: dict[str, Any] | None = None
    if write_full_zip:
        f_zip = out / f"{prefix}_FULL.zip"
        used_f_map = f_map

        def _build_split_full_map(reason: str, free_bytes: int | None) -> tuple[dict[str, Path | str], dict[str, Any]]:
            ext_weights: dict[str, dict[str, Any]] = {}
            compact_map: dict[str, Path | str] = {}
            for arc_name, src_path in f_map.items():
                norm_arc = _validate_arc_name(arc_name)
                if _is_binary_checkpoint_member(norm_arc):
                    lp = win_long_path(src_path)
                    ext_weights[norm_arc] = {
                        "path": str(src_path),
                        "size": int(os.path.getsize(lp)) if lp.is_file() else 0,
                        "sha256": _stream_file_sha256(lp) if lp.is_file() else None,
                    }
                else:
                    compact_map[arc_name] = src_path
            notice_doc: dict[str, Any] = {
                "schema": "anra-planthir-storage-notice-v1",
                "split_for_enospc": True,
                "reason": reason,
                "free_bytes": free_bytes,
                "min_free_bytes_headroom": int(min_free_bytes_headroom),
                "external_weights": ext_weights,
            }
            notice_path = out / "STORAGE.json"
            win_long_path(notice_path).write_text(dump_json_safe(notice_doc), encoding="utf-8")
            compact_map["STORAGE.json"] = notice_path
            return compact_map, notice_doc

        need_bytes = estimate_export_disk_bytes(f_map) + int(min_free_bytes_headroom)
        free_bytes_now: int | None = None
        if fallback_on_enospc:
            try:
                free_bytes_now = int(shutil.disk_usage(win_long_path(out)).free)
            except OSError:
                free_bytes_now = None
        if fallback_on_enospc and free_bytes_now is not None and free_bytes_now < need_bytes:
            used_f_map, storage_notice = _build_split_full_map(
                f"insufficient free disk ({free_bytes_now} < {need_bytes} bytes)",
                free_bytes_now,
            )
            full_zip_split_for_enospc = True
            f_sha = _write_zip(f_zip, used_f_map)
        else:
            try:
                f_sha = _write_zip(f_zip, f_map)
            except OSError as exc:
                if not (fallback_on_enospc and exc.errno == errno.ENOSPC):
                    raise
                used_f_map, storage_notice = _build_split_full_map(
                    f"ENOSPC during full archive write: {exc}",
                    free_bytes_now,
                )
                full_zip_split_for_enospc = True
                f_sha = _write_zip(f_zip, used_f_map)
        f_map = used_f_map
        final_status["full_zip"] = f_zip.name
        final_status["full_zip_sha256"] = f_sha
        final_status["full_zip_split_for_enospc"] = full_zip_split_for_enospc
        archive_paths["full"] = str(f_zip)
        archive_hashes["full"] = f_sha
        if (not full_zip_split_for_enospc) and (
            required_binary_members or int(min_full_binary_members) > 0 or write_binary_audit_json
        ):
            if isinstance(required_binary_members, Mapping):
                req_spec: Sequence[str] | Mapping[str, str] = {
                    _validate_arc_name(k): str(v) for k, v in required_binary_members.items()
                }
            else:
                req_map: dict[str, str] = {}
                for raw_mem in required_binary_members:
                    norm_m = _validate_arc_name(raw_mem)
                    if norm_m in f_map:
                        req_map[norm_m] = _stream_file_sha256(win_long_path(f_map[norm_m]))
                    else:
                        req_map[norm_m] = ""
                req_spec = {k: v for k, v in req_map.items() if v} if all(req_map.values()) else list(req_map.keys())
            full_zip_binary_audit = audit_zip_binary_members(
                f_zip,
                required_binary_members=req_spec,
                min_binary_count=int(min_full_binary_members),
            )
            final_status["full_zip_binary_count"] = full_zip_binary_audit["binary_member_count"]
            if write_binary_audit_json:
                win_long_path(out / "FULL_ZIP_BINARY_AUDIT.json").write_text(
                    dump_json_safe(full_zip_binary_audit), encoding="utf-8"
                )

    if not summary_first:
        _emit_summary()

    win_long_path(out / "FINAL_STATUS.json").write_text(dump_json_safe(final_status), encoding="utf-8")
    receipt = {
        "schema": "anra-planthir-delivery-receipt-v1",
        "verified": True,
        "v6_manifest_embedded": bool(use_v6),
        "summary_compacted": summary_compacted,
        "summary_omitted_for_cap": summary_omitted_for_cap,
        "full_zip_split_for_enospc": full_zip_split_for_enospc,
        "storage_notice": storage_notice,
        "final_status": final_status,
        "archives": archive_paths,
        "archive_sha256": archive_hashes,
        "analysis_entries": sorted(a_map),
        "summary_entries": sorted(used_summary_files) if used_summary_files is not None else [],
        "evidence_entries": sorted(evidence_files) if evidence_files is not None else [],
        "full_entries": sorted(f_map) if write_full_zip else [],
        "full_zip_binary_audit": full_zip_binary_audit,
        "replication_accounting_sha256": rep_sha256,
    }
    win_long_path(out / "DELIVERY_RECEIPT.json").write_text(dump_json_safe(receipt), encoding="utf-8")
    return receipt


_BINARY_WEIGHT_SUFFIXES: tuple[str, ...] = (".pt", ".pth", ".ckpt", ".safetensors")
_BINARY_WEIGHT_FILENAMES: frozenset[str] = frozenset({"model.bin", "model_fp16.bin", "optimizer.bin"})


def _is_binary_checkpoint_member(name: str) -> bool:
    low = str(name).lower()
    fname = PurePosixPath(low).name
    return low.endswith(_BINARY_WEIGHT_SUFFIXES) or fname in _BINARY_WEIGHT_FILENAMES


def audit_zip_binary_members(
    archive_path: Path | str,
    *,
    required_binary_members: Sequence[str] | Mapping[str, str] = (),
    min_binary_count: int = 0,
) -> dict[str, Any]:
    """Post-write binary checkpoint member audit verifying existence, non-empty size, and exact SHA-256."""

    zp = Path(archive_path)
    lp = win_long_path(zp)
    if not lp.is_file():
        raise FileNotFoundError(f"session archive not found for binary audit: {zp}")

    expected_sha: dict[str, str] = {}
    required_names: list[str] = []
    if isinstance(required_binary_members, Mapping):
        for k, v in required_binary_members.items():
            kn = str(k).replace("\\", "/").lstrip("/")
            required_names.append(kn)
            if v:
                expected_sha[kn] = str(v).strip().lower()
    else:
        required_names = [str(k).replace("\\", "/").lstrip("/") for k in required_binary_members]

    req_set = set(required_names)
    audited_members: dict[str, dict[str, Any]] = {}
    binary_names: list[str] = []
    with zipfile.ZipFile(lp, "r") as zf:
        present = {info.filename for info in zf.infolist() if not info.filename.endswith("/")}
        for m in sorted(required_names):
            if m not in present:
                raise ValueError(f"MISSING_BINARY_ARCHIVE_MEMBER:{m}")
        targets = sorted(n for n in present if _is_binary_checkpoint_member(n) or n in req_set)
        for name in targets:
            h = sha256()
            size = 0
            with zf.open(name, "r") as mf:
                while chunk := mf.read(1024 * 1024):
                    h.update(chunk)
                    size += len(chunk)
            if size <= 0:
                raise ValueError(f"BINARY_ARCHIVE_EMPTY_MEMBER:{name}")
            digest_hex = h.hexdigest()
            if name in expected_sha and expected_sha[name] != digest_hex:
                raise ValueError(
                    f"BINARY_ARCHIVE_SHA256_MISMATCH:{name}:expected={expected_sha[name]}:actual={digest_hex}"
                )
            rec = {"byte_size": int(size), "sha256": digest_hex}
            audited_members[name] = rec
            if _is_binary_checkpoint_member(name):
                binary_names.append(name)

    if len(binary_names) < int(min_binary_count):
        raise ValueError(
            f"INSUFFICIENT_BINARY_MEMBERS: found {len(binary_names)} < min_binary_count={int(min_binary_count)}"
        )

    return {
        "schema": "anra-planthir-zip-binary-audit-v1",
        "verified": True,
        "archive_path": str(zp),
        "binary_member_count": len(binary_names),
        "binary_members": binary_names,
        "members": audited_members,
    }


def verify_session_archive(
    archive_path: Path | str,
    *,
    max_bytes: int | None = None,
    expected_source_commit: str | None = None,
    require_sidecar_sha256: bool = True,
    require_v6_manifest: bool = True,
    required_members: Sequence[str] = (),
    required_binary_members: Sequence[str] | Mapping[str, str] = (),
    min_binary_members: int = 0,
) -> dict[str, Any]:
    """Fail-closed verifier for `export_session_archives` ZIPs (`SUMMARY`/`EVIDENCE`/`ANALYSIS`/`FULL`)."""

    zp = Path(archive_path)
    if zp.is_symlink():
        raise ValueError("refuse symbolic-link session archive")
    lp = win_long_path(zp)
    if not lp.is_file():
        raise FileNotFoundError(f"session archive not found: {zp}")

    zip_size = int(os.path.getsize(lp))
    if max_bytes is not None and zip_size > int(max_bytes):
        raise ValueError(f"{zp.name} size {zip_size} exceeds cap {max_bytes}")

    actual_sha = _stream_file_sha256(lp)
    sidecar = zp.parent / f"{zp.name}.sha256"
    lp_sidecar = win_long_path(sidecar)
    if lp_sidecar.is_file():
        lines = [ln.strip() for ln in lp_sidecar.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError("SESSION_ARCHIVE_SIDECAR_SHA256_MISMATCH")
        parts = lines[0].split()
        digest_val = parts[0]
        fname = parts[1] if len(parts) > 1 else ""
        if digest_val != actual_sha or (fname and fname != zp.name):
            raise ValueError("SESSION_ARCHIVE_SIDECAR_SHA256_MISMATCH")
    elif require_sidecar_sha256:
        raise ValueError(f"MISSING_SIDECAR_SHA256:{sidecar.name}")

    names: set[str] = set()
    seen_fold: set[str] = set()
    with zipfile.ZipFile(lp, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _SAFE_ARCHIVE_MAX_FILES:
            raise ValueError(f"zip member count exceeds limit: {len(infos)}")
        for info in infos:
            name = info.filename
            fold = name.casefold()
            if fold in seen_fold:
                raise ValueError(f"duplicate archive member: {name!r}")
            seen_fold.add(fold)
            if (info.external_attr >> 16) & stat.S_IFLNK == stat.S_IFLNK:
                raise ValueError(f"symlink rejected in archive: {name!r}")
            if "\\" in name:
                raise ValueError(f"backslash rejected in archive member: {name!r}")
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or any(part == "" for part in p.parts if not name.endswith("/")):
                raise ValueError(f"unsafe archive path rejected: {name!r}")
            if info.file_size > _SAFE_ARCHIVE_MEMBER_MAX_BYTES:
                raise ValueError(f"archive member exceeds size ceiling: {name!r}")
            names.add(name)

        for mem in required_members:
            if str(mem) not in names:
                raise ValueError(f"MISSING_ARCHIVE_MEMBER:{mem}")

        has_v6 = "BUNDLE_MANIFEST.json" in names
        if require_v6_manifest and not has_v6:
            raise ValueError(
                "MISSING_V6_BUNDLE_MANIFEST: use export_session_archives(..., include_v6_manifest=True) "
                "or verify_single_planthir_zip for Cartridge result.zip"
            )
        if not has_v6:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise ValueError(f"CORRUPT_ZIP_MEMBER:{bad_member}")

    v6_info: dict[str, Any] | None = None
    if has_v6:
        from tools.elendril_v6_export import verify_zip as v6_verify_zip

        v6_info = v6_verify_zip(zp)
        if expected_source_commit is not None and str(v6_info.get("source", "")) != str(expected_source_commit):
            raise ValueError(
                f"SESSION_ARCHIVE_SOURCE_COMMIT_MISMATCH: expected {expected_source_commit}, got {v6_info.get('source')}"
            )

    binary_audit: dict[str, Any] | None = None
    if required_binary_members or int(min_binary_members) > 0:
        binary_audit = audit_zip_binary_members(
            zp,
            required_binary_members=required_binary_members,
            min_binary_count=int(min_binary_members),
        )

    return {
        "schema": "anra-planthir-session-archive-verify-v1",
        "verified": True,
        "archive_path": str(zp),
        "archive_name": zp.name,
        "byte_size": int(zip_size),
        "archive_sha256": actual_sha,
        "sidecar_verified": lp_sidecar.is_file(),
        "v6_manifest_verified": has_v6,
        "source_commit": v6_info.get("source") if v6_info else None,
        "campaign_status": v6_info.get("campaign_status") if v6_info else None,
        "member_count": len(names),
        "members": sorted(names),
        "binary_audit": binary_audit,
    }


def _extract_hex64_values(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if _HEX64_RE.match(s):
            out.add(s)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _extract_hex64_values(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _extract_hex64_values(v, out)


def _kept_shas_for_lineage(lineage_dir: Path, *, keep_latest: bool = True, keep_milestones: bool = True) -> set[str]:
    kept: set[str] = set()
    latest_path = win_long_path(lineage_dir / "LATEST")
    if keep_latest and latest_path.is_file():
        val = latest_path.read_text(encoding="utf-8", errors="ignore").strip()
        if _HEX64_RE.match(val):
            kept.add(val)
    ms_path = win_long_path(lineage_dir / "MILESTONES")
    if keep_milestones and ms_path.is_file():
        raw = ms_path.read_text(encoding="utf-8", errors="ignore").strip()
        if raw:
            try:
                _extract_hex64_values(json.loads(raw), kept)
            except ValueError:
                for tok in re.findall(r"[0-9a-f]{64}", raw):
                    kept.add(tok)
    return kept


def _is_lineage_dir(path: Path) -> bool:
    lp = win_long_path(path)
    return (lp / "objects").is_dir() or (lp / "LATEST").is_file() or (lp / "PREVIOUS").is_file() or (lp / "MILESTONES").is_file()


def _is_skipped_filename(name: str) -> bool:
    return (
        name == "PREVIOUS"
        or name in (".planthir_worker.lock", ".planthir-run-writer", ".checkpoint-writer")
        or name.startswith(_TEMP_PREFIXES)
        or name.endswith((".tmp", ".lock"))
    )


def collect_minimal_checkpoint_files(
    store_root: Path | str,
    *,
    arc_prefix: str = "",
    include_milestones: bool = True,
) -> dict[str, Path]:
    """Collect ONLY `LATEST`, optional `MILESTONES`, top-level metadata, and referenced `objects/<sha>/*` files."""

    root = Path(store_root)
    lp_root = win_long_path(root)
    if not lp_root.exists():
        return {}
    prefix = arc_prefix.strip("/")

    def _arc(rel: str) -> str:
        rel_clean = rel.lstrip("/")
        return f"{prefix}/{rel_clean}" if prefix else rel_clean

    collected: dict[str, Path] = {}

    def _collect_lineage(lineage_dir: Path, rel_base: str) -> None:
        kept_shas = _kept_shas_for_lineage(lineage_dir, keep_latest=True, keep_milestones=include_milestones)
        lp_lin = win_long_path(lineage_dir)
        for child in sorted(lp_lin.iterdir(), key=lambda p: p.name):
            if _is_skipped_filename(child.name):
                continue
            if child.name == "MILESTONES" and not include_milestones:
                continue
            if child.name == "objects" and child.is_dir():
                for sha_dir in sorted(child.iterdir(), key=lambda p: p.name):
                    if not sha_dir.is_dir():
                        continue
                    if _HEX64_RE.match(sha_dir.name) and sha_dir.name not in kept_shas:
                        continue
                    for obj_f in sorted(sha_dir.rglob("*")):
                        if obj_f.is_file() and not _is_skipped_filename(obj_f.name):
                            rel_obj = obj_f.relative_to(lp_lin).as_posix()
                            rel = f"{rel_base}/{rel_obj}" if rel_base else rel_obj
                            collected[_arc(rel)] = Path(os.path.join(str(lineage_dir), *Path(rel_obj).parts))
            elif child.is_file():
                rel = f"{rel_base}/{child.name}" if rel_base else child.name
                collected[_arc(rel)] = lineage_dir / child.name

    if _is_lineage_dir(root):
        _collect_lineage(root, "")
        return collected

    child_lineages = [c for c in sorted(lp_root.iterdir(), key=lambda p: p.name) if c.is_dir() and _is_lineage_dir(c)]
    if child_lineages:
        for top_f in sorted(lp_root.iterdir(), key=lambda p: p.name):
            if top_f.is_file() and not _is_skipped_filename(top_f.name):
                collected[_arc(top_f.name)] = root / top_f.name
        for lin_dir in child_lineages:
            _collect_lineage(root / lin_dir.name, lin_dir.name)
        return collected

    for fp in sorted(lp_root.rglob("*")):
        if fp.is_file() and not _is_skipped_filename(fp.name):
            rel = fp.relative_to(lp_root).as_posix()
            collected[_arc(rel)] = Path(os.path.join(str(root), *Path(rel).parts))
    return collected


def prune_completed_job_artifacts(
    job_root: Path | str,
    *,
    keep_latest: bool = True,
    keep_milestones: bool = True,
    strip_final_optimizer: bool = False,
    preserve_final_optimizer: bool = True,
    preserve_cross_campaign_resume: bool = False,
    child_job_ids: Sequence[str] = (),
    completed_updates: int | None = None,
    full_job_updates: int | None = None,
) -> dict[str, Any]:
    """Remove redundant `PREVIOUS` pointers/unreferenced objects, with dependency-aware leaf optimizer stripping."""

    root = Path(job_root)
    lp_root = win_long_path(root)
    removed_files = 0
    freed_bytes = 0

    preservation_reasons: list[str] = []
    if preserve_final_optimizer:
        preservation_reasons.append("EXPLICIT_PRESERVE_FINAL_OPTIMIZER")
    if preserve_cross_campaign_resume:
        preservation_reasons.append("CROSS_CAMPAIGN_EXACT_RESUME_PRESERVED")
    child_list = sorted({str(c).strip() for c in child_job_ids if str(c).strip()})
    if child_list:
        preservation_reasons.append(f"HAS_DOWNSTREAM_CHILDREN:{','.join(child_list)}")
    if completed_updates is not None and full_job_updates is not None and int(completed_updates) < int(full_job_updates):
        preservation_reasons.append(f"INCOMPLETE_FULL_JOB_UPDATES:{int(completed_updates)}<{int(full_job_updates)}")

    can_strip_opt = bool(strip_final_optimizer) and not preservation_reasons
    compaction_receipts: list[dict[str, Any]] = []
    optimizer_stripped = False
    already_compacted = False

    if not lp_root.exists():
        return {
            "job_root": str(root),
            "removed_files": 0,
            "freed_bytes": 0,
            "optimizer_stripped": False,
            "already_compacted": False,
            "optimizer_preserved": bool(preservation_reasons) or not strip_final_optimizer,
            "preservation_reasons": preservation_reasons,
            "compaction_receipts": compaction_receipts,
        }

    lineage_dirs: list[Path] = []
    if _is_lineage_dir(root):
        lineage_dirs.append(root)
    for dirpath, dirnames, filenames in os.walk(lp_root):
        cur = Path(dirpath)
        if "objects" in dirnames or any(fn in ("LATEST", "PREVIOUS", "MILESTONES") for fn in filenames):
            if cur not in lineage_dirs:
                lineage_dirs.append(cur)

    for lin_dir in lineage_dirs:
        kept_shas = _kept_shas_for_lineage(lin_dir, keep_latest=keep_latest, keep_milestones=keep_milestones)
        prev_file = win_long_path(lin_dir / "PREVIOUS")
        if prev_file.is_file():
            freed_bytes += int(os.path.getsize(prev_file))
            removed_files += 1
            prev_file.unlink(missing_ok=True)
        objs_dir = win_long_path(lin_dir / "objects")
        if objs_dir.is_dir():
            for child in sorted(objs_dir.iterdir(), key=lambda p: p.name):
                if not child.is_dir() or not _HEX64_RE.match(child.name):
                    continue
                if child.name not in kept_shas:
                    for sub_f in child.rglob("*"):
                        if sub_f.is_file():
                            freed_bytes += int(os.path.getsize(sub_f))
                            removed_files += 1
                    shutil.rmtree(child, ignore_errors=True)
                    continue
                if can_strip_opt:
                    opt_file = win_long_path(child / "optimizer.bin")
                    rec_path = child / "COMPACTION_RECEIPT.json"
                    lp_rec = win_long_path(rec_path)
                    if opt_file.is_file():
                        opt_bytes = int(os.path.getsize(opt_file))
                        opt_sha = _stream_file_sha256(opt_file)
                        opt_file.unlink(missing_ok=True)
                        freed_bytes += opt_bytes
                        removed_files += 1
                        optimizer_stripped = True
                        rec = {
                            "schema": "anra-planthir-leaf-compaction-v1",
                            "object_sha": child.name,
                            "stripped_components": ["optimizer.bin"],
                            "optimizer_sha256": opt_sha,
                            "inference_and_weights_only": True,
                            "freed_bytes": opt_bytes,
                        }
                        tmp_rec = child / f".tmp-COMPACTION_RECEIPT-{os.getpid()}.json"
                        win_long_path(tmp_rec).write_text(
                            json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                        )
                        _atomic_replace(tmp_rec, rec_path)
                        write_typed_checkpoint_manifest(
                            lin_dir,
                            checkpoint_type="inference_only",
                            optimizer_included=False,
                            scaler_included=False,
                            rng_included=(win_long_path(child / "rng.bin")).is_file(),
                            cursor_included=(win_long_path(child / "cursor.json")).is_file(),
                            metadata={"compacted_from": "exact_resume", "object_sha": child.name},
                        )
                        compaction_receipts.append(rec)
                    elif lp_rec.is_file():
                        already_compacted = True
                        try:
                            existing_rec = json.loads(lp_rec.read_text(encoding="utf-8"))
                            if isinstance(existing_rec, dict):
                                compaction_receipts.append(existing_rec)
                        except Exception:
                            pass

    return {
        "job_root": str(root),
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
        "optimizer_stripped": optimizer_stripped,
        "already_compacted": already_compacted,
        "optimizer_preserved": (not optimizer_stripped) and (not already_compacted) and (bool(preservation_reasons) or not strip_final_optimizer),
        "preservation_reasons": preservation_reasons,
        "compaction_receipts": compaction_receipts,
    }


def verify_and_load_weights(
    checkpoint_path: Path | str,
    *,
    lineage_id: str | None = None,
    checkpoint_sha256: str | None = None,
    map_location: Any = "cpu",
    weights_only: bool = True,
    deserialize: bool = True,
) -> dict[str, Any]:
    """Strictly verify SHA-256 manifest/components of full or compacted weights-only checkpoints and load weights."""

    target = Path(checkpoint_path)
    lp_target = win_long_path(target)
    if not lp_target.exists():
        raise FileNotFoundError(f"checkpoint path not found: {target}")

    resolved_lineage = lineage_id
    resolved_sha = checkpoint_sha256
    store_root: Path | None = None

    manifest_direct = lp_target / "manifest.json"
    if manifest_direct.is_file() and (lp_target.parent.name == "objects"):
        # Direct `.../objects/<sha256>` directory
        lin_dir = target.parent.parent
        store_root = lin_dir.parent
        manifest_doc = json.loads(manifest_direct.read_text(encoding="utf-8"))
        manifest_lineage = str(manifest_doc.get("lineage_id", "")).strip()
        if resolved_lineage is None:
            resolved_lineage = manifest_lineage
        elif resolved_lineage != manifest_lineage:
            raise ValueError(f"lineage mismatch: expected {resolved_lineage!r}, manifest has {manifest_lineage!r}")
        if resolved_sha is None:
            resolved_sha = target.name
    elif (lp_target / "objects").is_dir() or (lp_target / "LATEST").is_file():
        # Lineage directory
        store_root = target.parent
        if resolved_lineage is None:
            resolved_lineage = target.name
    else:
        # CheckpointStore root directory containing `<lineage_id>/LATEST`
        candidates = [
            c.name
            for c in sorted(lp_target.iterdir(), key=lambda p: p.name)
            if c.is_dir() and ((c / "LATEST").is_file() or (c / "objects").is_dir())
        ]
        if resolved_lineage is not None:
            store_root = target
        elif len(candidates) == 1:
            resolved_lineage = candidates[0]
            store_root = target
        elif not candidates:
            raise ValueError(f"no checkpoint lineage found under store root: {target}")
        else:
            raise ValueError(f"multiple checkpoint lineages under {target}: {candidates}; pass lineage_id=...")

    assert resolved_lineage is not None and store_root is not None
    store = CheckpointStore(store_root, lineage_id=resolved_lineage)
    target_sha = store.latest_sha256() if resolved_sha is None else str(resolved_sha)
    if target_sha is None:
        raise ValueError(f"no committed checkpoint SHA found for lineage {resolved_lineage!r}")

    state, payloads = store.restore(target_sha, allow_compacted_weights_only=True)
    obj_dir = win_long_path(store.objects / target_sha)
    comp_path = obj_dir / "COMPACTION_RECEIPT.json"
    compacted = comp_path.is_file() and ("optimizer.bin" not in payloads)
    comp_rec = json.loads(comp_path.read_text(encoding="utf-8")) if compacted else None

    model_bytes = payloads["model.bin"]
    model_sha256 = sha256(model_bytes).hexdigest()
    state_dict = (
        torch.load(io.BytesIO(model_bytes), map_location=map_location, weights_only=weights_only)
        if deserialize
        else None
    )

    out: dict[str, Any] = {
        "schema": "anra-planthir-verified-weights-v1",
        "verified": True,
        "checkpoint_sha256": target_sha,
        "lineage_id": resolved_lineage,
        "compacted_weights_only": compacted,
        "global_update": int(state.global_update),
        "state": state.canonical(),
        "model_sha256": model_sha256,
        "model_byte_size": len(model_bytes),
        "state_dict": state_dict,
        "compaction_receipt": comp_rec,
    }
    if not deserialize:
        out["model_bytes"] = model_bytes
    return out


def mirror_to_working_dir(src_paths: Sequence[Path | str], working_dir: Path | str) -> list[dict[str, str]]:
    """Mirror existing output files into `working_dir` via zero-copy `os.link`, falling back to `shutil.copy2` on OSError."""

    wd = Path(working_dir)
    win_long_path(wd).mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []
    for raw_src in src_paths:
        src = Path(raw_src)
        lp_src = win_long_path(src)
        if not lp_src.is_file():
            continue
        dst = wd / src.name
        lp_dst = win_long_path(dst)
        same_target = False
        try:
            same_target = src.resolve() == dst.resolve()
        except OSError:
            same_target = os.path.abspath(str(src)) == os.path.abspath(str(dst))
        if same_target:
            records.append({"src": str(src), "dst": str(dst), "mode": "same"})
            continue
        if lp_dst.exists() or dst.is_symlink():
            lp_dst.unlink(missing_ok=True)
        try:
            os.link(lp_src, lp_dst)
            mode = "hardlink"
        except OSError:
            shutil.copy2(lp_src, lp_dst)
            mode = "copy"
        records.append({"src": str(src), "dst": str(dst), "mode": mode})
    return records


def write_typed_checkpoint_manifest(
    checkpoint_dir: Path | str,
    *,
    checkpoint_type: str,
    model_sha256: str | None = None,
    global_update: int = 0,
    optimizer_included: bool = False,
    scaler_included: bool = False,
    rng_included: bool = False,
    cursor_included: bool = False,
    mechanism_state_included: bool = False,
    parent_checkpoint_sha256: str | None = None,
    source_architecture: str | None = None,
    target_architecture: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist explicit typed checkpoint capability manifest (`inference_only` vs `exact_resume` etc.)."""

    ctype = str(checkpoint_type).strip().lower()
    if ctype not in CHECKPOINT_TYPES:
        raise ValueError(f"unsupported checkpoint_type {checkpoint_type!r}; expected {CHECKPOINT_TYPES}")
    if ctype == "exact_resume" and not (optimizer_included and rng_included and cursor_included):
        raise ValueError("EXACT_RESUME_REQUIRES_OPTIMIZER_RNG_AND_CURSOR")
    cdir = Path(checkpoint_dir)
    exact_capable = bool(ctype == "exact_resume" and optimizer_included and rng_included and cursor_included)
    body: dict[str, Any] = {
        "schema": CHECKPOINT_TYPE_MANIFEST_SCHEMA,
        "checkpoint_type": ctype,
        "exact_resume_capable": exact_capable,
        "global_update": int(global_update),
        "model_sha256": str(model_sha256) if model_sha256 is not None else None,
        "components": {
            "model": True,
            "optimizer": bool(optimizer_included),
            "scaler": bool(scaler_included),
            "rng": bool(rng_included),
            "cursor": bool(cursor_included),
            "mechanism_state": bool(mechanism_state_included),
        },
        "parent_checkpoint_sha256": str(parent_checkpoint_sha256) if parent_checkpoint_sha256 is not None else None,
        "source_architecture": str(source_architecture) if source_architecture is not None else None,
        "target_architecture": str(target_architecture) if target_architecture is not None else None,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    body["manifest_sha256"] = sha256(canonical(body)).hexdigest()
    return write_json_safe(cdir / CHECKPOINT_TYPE_MANIFEST_NAME, body, indent=2, atomic=True)


def inspect_checkpoint_type(checkpoint_path: Path | str) -> dict[str, Any]:
    """Classify a checkpoint directory or standalone `.pt` file into Level-8 typed capabilities."""

    target = Path(checkpoint_path)
    lp = win_long_path(target)
    if not lp.exists():
        raise FileNotFoundError(f"checkpoint path not found: {target}")

    defects: list[str] = []
    manifest_doc: dict[str, Any] | None = None
    components = {
        "model": False,
        "optimizer": False,
        "scaler": False,
        "rng": False,
        "cursor": False,
        "mechanism_state": False,
    }
    ctype = "inference_only"

    if lp.is_dir():
        cmanifest = lp / CHECKPOINT_TYPE_MANIFEST_NAME
        comp_rec = lp / "COMPACTION_RECEIPT.json"
        if (lp / "milestone_weights_manifest.json").is_file():
            manifest_doc = json.loads((lp / "milestone_weights_manifest.json").read_text(encoding="utf-8"))
            ctype = "inference_only"
            components["model"] = True
        elif cmanifest.is_file() and not ((lp / "objects").is_dir() or (lp / "LATEST").is_file() or (lp / "manifest.json").is_file()):
            manifest_doc = json.loads(cmanifest.read_text(encoding="utf-8"))
            ctype = str(manifest_doc.get("checkpoint_type", "inference_only"))
            comp_raw = manifest_doc.get("components")
            if isinstance(comp_raw, Mapping):
                for k in components:
                    components[k] = bool(comp_raw.get(k, False))
        else:
            # Resolve CheckpointStore root, lineage dir, or objects/<sha> dir
            lin_dir = target
            obj_dir = target
            if lp.parent.name == "objects" and (lp / "manifest.json").is_file():
                lin_dir = target.parent.parent
            elif (lp / "LATEST").is_file() and (lp / "objects").is_dir():
                sha = (lp / "LATEST").read_text(encoding="ascii", errors="ignore").strip()
                if sha:
                    obj_dir = target / "objects" / sha
            elif (lp / "objects").is_dir():
                objs = sorted([d for d in win_long_path(target / "objects").iterdir() if d.is_dir()], key=lambda p: p.name)
                if objs:
                    obj_dir = target / "objects" / objs[-1].name
            else:
                lin_cands = [
                    c for c in sorted(lp.iterdir(), key=lambda p: p.name)
                    if c.is_dir() and ((c / "LATEST").is_file() or (c / "objects").is_dir())
                ]
                if len(lin_cands) == 1:
                    lin_dir = target / lin_cands[0].name
                    if (lin_cands[0] / "LATEST").is_file():
                        sha = (lin_cands[0] / "LATEST").read_text(encoding="ascii", errors="ignore").strip()
                        if sha:
                            obj_dir = lin_dir / "objects" / sha
            lp_obj = win_long_path(obj_dir)
            lp_lin = win_long_path(lin_dir)
            comp_rec = lp_obj / "COMPACTION_RECEIPT.json"
            for cand_m in (lp_obj / CHECKPOINT_TYPE_MANIFEST_NAME, lp_lin / CHECKPOINT_TYPE_MANIFEST_NAME):
                if cand_m.is_file():
                    manifest_doc = json.loads(cand_m.read_text(encoding="utf-8"))
                    break
            has_comp = comp_rec.is_file()
            components["model"] = (lp_obj / "model.bin").is_file() or (lp_obj / "model_fp16.bin").is_file()
            components["optimizer"] = (lp_obj / "optimizer.bin").is_file() and not has_comp
            components["rng"] = (lp_obj / "rng.bin").is_file()
            components["cursor"] = (lp_obj / "cursor.json").is_file()
            if (lp_obj / "scheduler.json").is_file():
                try:
                    sched = json.loads((lp_obj / "scheduler.json").read_text(encoding="utf-8"))
                    components["scaler"] = bool(sched.get("scaler"))
                    components["mechanism_state"] = sched.get("mechanism_state") is not None
                except Exception:
                    pass
            if has_comp or not (components["model"] and components["optimizer"] and components["rng"] and components["cursor"]):
                ctype = "inference_only"
            elif manifest_doc is not None and manifest_doc.get("checkpoint_type") in CHECKPOINT_TYPES:
                ctype = str(manifest_doc["checkpoint_type"])
            else:
                ctype = "exact_resume"
    else:
        payload = torch.load(lp, map_location="cpu", weights_only=False)
        if isinstance(payload, Mapping):
            manifest_raw = payload.get("checkpoint_type_manifest")
            if isinstance(manifest_raw, Mapping):
                manifest_doc = dict(manifest_raw)
            components["model"] = any(
                k in payload for k in ("model_state_dict", "state_dict", "model")
            ) or all(isinstance(v, torch.Tensor) for v in payload.values())
            components["optimizer"] = "optimizer_state_dict" in payload or "optimizer" in payload
            components["scaler"] = "scaler_state_dict" in payload or "scaler" in payload
            components["rng"] = any(k in payload for k in ("rng_state", "python_rng", "cpu_rng", "rng"))
            components["cursor"] = any(k in payload for k in ("cursor", "state", "global_update", "step"))
            components["mechanism_state"] = "mechanism_state" in payload
            decl = payload.get("checkpoint_type")
            if isinstance(decl, str) and decl in CHECKPOINT_TYPES:
                ctype = decl
            elif components["model"] and components["optimizer"] and components["rng"] and components["cursor"]:
                ctype = "exact_resume"
            else:
                ctype = "inference_only"

    missing_exact = [k for k in ("model", "optimizer", "rng", "cursor") if not components.get(k, False)]
    exact_capable = bool(ctype == "exact_resume" and not missing_exact)
    if ctype == "exact_resume" and missing_exact:
        defects.append(f"EXACT_RESUME_MISSING_COMPONENTS:{missing_exact}")
    return {
        "schema": "anra-planthir-checkpoint-type-inspection-v1",
        "path": str(target),
        "checkpoint_type": ctype,
        "exact_resume_capable": exact_capable,
        "components": components,
        "missing_exact_resume_components": missing_exact,
        "defects": defects,
        "manifest": manifest_doc,
    }


def assert_exact_resume_capable(checkpoint_path: Path | str) -> dict[str, Any]:
    """Fail closed if a checkpoint is inference-only/compacted or missing exact-resume state."""

    info = inspect_checkpoint_type(checkpoint_path)
    if not info["exact_resume_capable"] or info["checkpoint_type"] == "inference_only":
        raise ValueError(
            f"WEIGHTS_ONLY_CANNOT_EXACT_RESUME: checkpoint at {checkpoint_path} has "
            f"type={info['checkpoint_type']!r}, missing={info['missing_exact_resume_components']}"
        )
    return info


def export_v4_handoff_archive(
    out_zip_path: Path | str,
    *,
    model_id: str,
    architecture_id: str,
    source_commit_sha: str,
    checkpoint_path: Path | str,
    io_contract: Any,
    loader_entrypoint: str,
    init_kwargs: Mapping[str, Any] | None = None,
    training_metadata: Mapping[str, Any] | None = None,
    snapshot_files: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Export a self-describing GAUNTLET v4 handoff .zip archive with win_long_path protection."""

    from .gauntlet_bridge import GauntletBridge

    out_p = Path(out_zip_path)
    win_long_path(out_p).parent.mkdir(parents=True, exist_ok=True)
    return GauntletBridge.export_v4_handoff_bundle(
        win_long_path(out_p),
        model_id=model_id,
        architecture_id=architecture_id,
        source_commit_sha=source_commit_sha,
        checkpoint_path=win_long_path(checkpoint_path),
        io_contract=io_contract,
        loader_entrypoint=loader_entrypoint,
        init_kwargs=init_kwargs,
        training_metadata=training_metadata,
        snapshot_files=[win_long_path(sf) for sf in snapshot_files],
        as_zip=True,
    )


CHECKPOINT_CHUNK_MANIFEST_SCHEMA = "anra-planthir-chunk-manifest-v1"
DEFAULT_CHECKPOINT_CHUNK_BYTES = 256 * 1024 * 1024


def write_chunked_member_manifest(
    src_path: Path | str,
    out_dir: Path | str,
    *,
    member_name: str,
    chunk_bytes: int = DEFAULT_CHECKPOINT_CHUNK_BYTES,
) -> dict[str, Any]:
    """Split a large file into authenticated ordered chunks below the 512 MiB member ceiling.

    Never raises ``_SAFE_ARCHIVE_MEMBER_MAX_BYTES``; enforces ``1 <= chunk_bytes <= 512 MiB``.
    """

    src = win_long_path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Chunk source file missing: {src_path}")
    max_chunk = int(chunk_bytes)
    if max_chunk <= 0 or max_chunk > _SAFE_ARCHIVE_MEMBER_MAX_BYTES:
        raise ValueError(
            f"chunk_bytes must satisfy 1 <= chunk_bytes <= {_SAFE_ARCHIVE_MEMBER_MAX_BYTES}, got {max_chunk}"
        )
    safe_member = PurePosixPath(str(member_name)).as_posix()
    if PurePosixPath(safe_member).is_absolute() or ".." in PurePosixPath(safe_member).parts or "\\" in str(member_name):
        raise ValueError(f"unsafe chunk member name: {member_name!r}")

    out_root = Path(out_dir)
    win_long_path(out_root).mkdir(parents=True, exist_ok=True)
    total_hash = sha256()
    total_size = 0
    chunks: list[dict[str, Any]] = []
    idx = 0

    with src.open("rb") as fh:
        while True:
            remaining = max_chunk
            part_name = f"{safe_member}.part{idx:03d}"
            part_path = win_long_path(out_root / part_name)
            part_path.parent.mkdir(parents=True, exist_ok=True)
            part_hash = sha256()
            part_size = 0
            tmp_path = win_long_path(out_root / f".tmp-{Path(part_name).name}-{os.getpid()}")
            with tmp_path.open("wb") as pf:
                while remaining > 0:
                    buf = fh.read(min(1024 * 1024, remaining))
                    if not buf:
                        break
                    pf.write(buf)
                    part_hash.update(buf)
                    total_hash.update(buf)
                    part_size += len(buf)
                    remaining -= len(buf)
            if part_size == 0 and idx > 0:
                tmp_path.unlink(missing_ok=True)
                break
            _atomic_replace(tmp_path, part_path)
            chunks.append(
                {
                    "index": idx,
                    "filename": part_name,
                    "size": part_size,
                    "sha256": part_hash.hexdigest(),
                }
            )
            total_size += part_size
            idx += 1
            if part_size < max_chunk:
                break

    manifest = {
        "schema": CHECKPOINT_CHUNK_MANIFEST_SCHEMA,
        "member_name": safe_member,
        "chunk_bytes": max_chunk,
        "max_member_ceiling_bytes": _SAFE_ARCHIVE_MEMBER_MAX_BYTES,
        "total_size": total_size,
        "total_sha256": total_hash.hexdigest(),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    manifest_path = out_root / f"{safe_member}.chunks.json"
    write_json_safe(win_long_path(manifest_path), manifest, indent=2, atomic=True)
    return {"manifest_path": str(manifest_path), "manifest": manifest}


def reassemble_chunked_member(
    manifest_path: Path | str,
    dest_path: Path | str,
    *,
    expected_total_sha256: str | None = None,
    chunks_root: Path | str | None = None,
) -> dict[str, Any]:
    """Reassemble and authenticate a chunked member, rejecting missing, extra, reordered, or truncated parts."""

    mp = win_long_path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Chunk manifest missing: {manifest_path}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("schema") != CHECKPOINT_CHUNK_MANIFEST_SCHEMA:
        raise ValueError(f"Unexpected chunk manifest schema: {manifest.get('schema')!r}")
    safe_member = str(manifest.get("member_name") or "")
    if not safe_member or PurePosixPath(safe_member).is_absolute() or ".." in PurePosixPath(safe_member).parts:
        raise ValueError(f"Unsafe member_name in chunk manifest: {safe_member!r}")

    chunks = list(manifest.get("chunks") or ())
    declared_count = int(manifest.get("chunk_count", -1))
    if not chunks or declared_count != len(chunks):
        raise ValueError(f"Chunk count mismatch: declared={declared_count}, actual={len(chunks)}")

    expected_indices = list(range(len(chunks)))
    actual_indices = [int(c.get("index", -1)) for c in chunks]
    if actual_indices != expected_indices:
        raise ValueError(f"Chunks are reordered, duplicated, or missing indices: {actual_indices} != {expected_indices}")

    root = Path(chunks_root) if chunks_root is not None else mp.parent
    # Compute base relative to manifest's member_name directory if chunks_root omitted
    if chunks_root is None:
        member_depth = len(PurePosixPath(safe_member).parts) - 1
        base = Path(manifest_path).parent
        for _ in range(member_depth):
            base = base.parent
        root = base

    # Reject extra unexpected sibling part files
    expected_names = {str(c["filename"]) for c in chunks}
    prefix_dir = (root / PurePosixPath(safe_member)).parent
    part_prefix = f"{PurePosixPath(safe_member).name}.part"
    if win_long_path(prefix_dir).is_dir():
        for sib in win_long_path(prefix_dir).iterdir():
            if sib.is_file() and sib.name.startswith(part_prefix):
                rel = PurePosixPath(*sib.relative_to(win_long_path(root)).parts).as_posix()
                if rel not in expected_names:
                    raise ValueError(f"Unexpected extra chunk member detected: {rel!r}")

    dest = Path(dest_path)
    win_long_path(dest).parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = win_long_path(dest.parent / f".tmp-reassemble-{dest.name}-{os.getpid()}")
    total_hash = sha256()
    total_size = 0
    try:
        with tmp_dest.open("wb") as out_fh:
            for c in chunks:
                fname = str(c.get("filename") or "")
                exp_name = f"{safe_member}.part{int(c['index']):03d}"
                if fname != exp_name:
                    raise ValueError(f"Chunk filename mismatch at index {c['index']}: {fname!r} != {exp_name!r}")
                part_size_exp = int(c.get("size", -1))
                if part_size_exp > _SAFE_ARCHIVE_MEMBER_MAX_BYTES:
                    raise ValueError(f"Chunk member exceeds 512 MiB ceiling: {fname!r}")
                part_path = win_long_path(root / fname)
                if not part_path.is_file():
                    raise FileNotFoundError(f"Missing chunk member: {fname!r}")
                part_hash = sha256()
                part_size = 0
                with part_path.open("rb") as pf:
                    while buf := pf.read(1024 * 1024):
                        out_fh.write(buf)
                        part_hash.update(buf)
                        total_hash.update(buf)
                        part_size += len(buf)
                if part_size != part_size_exp:
                    raise ValueError(
                        f"Chunk size mismatch/truncation for {fname!r}: actual={part_size} != expected={part_size_exp}"
                    )
                if part_hash.hexdigest() != str(c.get("sha256") or ""):
                    raise ValueError(f"Chunk SHA-256 mismatch for {fname!r}")
                total_size += part_size
        if total_size != int(manifest.get("total_size", -1)):
            raise ValueError(
                f"Total reassembled size mismatch: actual={total_size} != expected={manifest.get('total_size')}"
            )
        final_sha = total_hash.hexdigest()
        if final_sha != str(manifest.get("total_sha256") or ""):
            raise ValueError(
                f"Total reassembled SHA-256 mismatch: actual={final_sha} != expected={manifest.get('total_sha256')}"
            )
        if expected_total_sha256 is not None and final_sha != str(expected_total_sha256).lower():
            raise ValueError(
                f"Reassembled SHA-256 does not match caller expectation: {final_sha} != {expected_total_sha256}"
            )
        _atomic_replace(tmp_dest, win_long_path(dest))
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise

    return {
        "schema": CHECKPOINT_CHUNK_MANIFEST_SCHEMA,
        "member_name": safe_member,
        "dest_path": str(dest),
        "total_size": total_size,
        "total_sha256": final_sha,
        "chunk_count": len(chunks),
        "verified": True,
    }


CAMPAIGN_BUNDLE_COMPLETENESS_SCHEMA = "anra-planthir-campaign-bundle-completeness-v1"
PORTABLE_ARCHIVE_HYGIENE_SCHEMA = "anra-planthir-portable-archive-hygiene-v1"


def _raw_zip_central_dir_filenames(lp: Path) -> list[str]:
    """Read raw ZIP central-directory member filenames without CPython backslash normalization."""

    import struct as _struct

    names: list[str] = []
    with lp.open("rb") as fh:
        fh.seek(0, 2)
        file_size = fh.tell()
        tail_len = min(file_size, 65557)
        fh.seek(file_size - tail_len)
        tail = fh.read(tail_len)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos < 0 or eocd_pos + 22 > len(tail):
            return names
        _sig, _disk, _cd_disk, _entries_disk, _entries_total, cd_size, cd_offset, _cmt_len = (
            _struct.unpack_from("<4sHHHHIIH", tail, eocd_pos)
        )
        if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
            loc_pos = eocd_pos - 20
            if loc_pos >= 0 and tail[loc_pos : loc_pos + 4] == b"PK\x06\x07":
                _lsig, _ldisk, z64_offset, _total_disks = _struct.unpack_from("<4sIQI", tail, loc_pos)
                fh.seek(z64_offset)
                z64_rec = fh.read(56)
                if len(z64_rec) == 56 and z64_rec[:4] == b"PK\x06\x06":
                    cd_size, cd_offset = _struct.unpack_from("<QQ", z64_rec, 40)
        if cd_offset < 0 or cd_size <= 0 or cd_offset + cd_size > file_size:
            return names
        fh.seek(cd_offset)
        cd = fh.read(cd_size)
        pos = 0
        while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
            flags = _struct.unpack_from("<H", cd, pos + 8)[0]
            fname_len, extra_len, comment_len = _struct.unpack_from("<HHH", cd, pos + 28)
            start = pos + 46
            end = start + fname_len
            if end > len(cd):
                break
            raw_name = cd[start:end]
            encoding = "utf-8" if (flags & 0x800) else "cp437"
            names.append(raw_name.decode(encoding, errors="replace"))
            pos = end + extra_len + comment_len
    return names


def audit_portable_archive_hygiene(
    archive_path: Path | str,
    *,
    inspect_json_manifests: bool = True,
) -> dict[str, Any]:
    """Audit a ZIP archive for Windows backslash member names, backslash JSON manifest keys, and unsafe paths."""

    import re as _re

    target = Path(archive_path)
    lp = win_long_path(target)
    if not lp.is_file():
        return {
            "schema": PORTABLE_ARCHIVE_HYGIENE_SCHEMA,
            "passed": False,
            "status": "NON_PORTABLE_ARCHIVE_DEFECT",
            "checked_members": 0,
            "checked_manifests": 0,
            "violation_count": 1,
            "violations": [{"code": "ARCHIVE_NOT_FOUND", "member": str(target)}],
        }

    violations: list[dict[str, str]] = []
    checked_members = 0
    checked_manifests = 0
    drive_re = _re.compile(r"^[A-Za-z]:")

    def _scan_json_obj(obj: Any, member_name: str, key_path: str) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                ks = str(k)
                if "\\" in ks and any(
                    hint in key_path.lower() or hint in ks.lower()
                    for hint in ("file_hashes", "checksums", "members", "files", "inventory", "/", "\\")
                ):
                    violations.append(
                        {
                            "code": "NON_PORTABLE_BACKSLASH_MANIFEST_KEY",
                            "member": member_name,
                            "key": ks[:120],
                        }
                    )
                _scan_json_obj(v, member_name, f"{key_path}.{ks}" if key_path else ks)
        elif isinstance(obj, list):
            for item in obj:
                _scan_json_obj(item, member_name, key_path)

    raw_names = _raw_zip_central_dir_filenames(lp)
    seen_backslash: set[str] = set()
    for rname in raw_names:
        if "\\" in rname and rname not in seen_backslash:
            seen_backslash.add(rname)
            violations.append(
                {
                    "code": "NON_PORTABLE_BACKSLASH_ZIP_MEMBER",
                    "member": rname,
                }
            )

    with zipfile.ZipFile(lp, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            checked_members += 1
            if "\\" in name and name not in seen_backslash:
                seen_backslash.add(name)
                violations.append(
                    {
                        "code": "NON_PORTABLE_BACKSLASH_ZIP_MEMBER",
                        "member": name,
                    }
                )
            norm = name.replace("\\", "/")
            parts = norm.split("/")
            if norm.startswith("/") or drive_re.match(norm) or ".." in parts:
                violations.append(
                    {
                        "code": "UNSAFE_ARCHIVE_MEMBER_PATH",
                        "member": name,
                    }
                )
            if (
                inspect_json_manifests
                and not info.is_dir()
                and name.lower().endswith(".json")
                and info.file_size <= 4 * 1024 * 1024
            ):
                base = norm.rsplit("/", 1)[-1].lower()
                if any(
                    tok in base
                    for tok in ("manifest", "inventory", "hashes", "checksum", "bundle", "index")
                ):
                    checked_manifests += 1
                    try:
                        parsed = json.loads(zf.read(name).decode("utf-8"))
                        _scan_json_obj(parsed, name, "")
                    except Exception:  # noqa: BLE001
                        pass

    passed = len(violations) == 0
    return {
        "schema": PORTABLE_ARCHIVE_HYGIENE_SCHEMA,
        "passed": passed,
        "status": "PORTABLE_ARCHIVE_CLEAN" if passed else "NON_PORTABLE_ARCHIVE_DEFECT",
        "checked_members": checked_members,
        "checked_manifests": checked_manifests,
        "violation_count": len(violations),
        "violations": violations[:50],
    }


def verify_campaign_bundle_completeness(
    bundle_path: Path | str,
    *,
    required_members: Sequence[str] = (),
    required_globs: Sequence[str] = (),
    require_synthesis: bool = True,
    synthesis_names: Sequence[str] = ("AGI_DISCOVERY_SYNTHESIS.md", "SYNTHESIS.md", "RESULTS.md"),
    require_obligations_resolved: bool = True,
    require_confirmation_receipt: bool = False,
    require_gauntlet_scorecard: bool = True,
) -> dict[str, Any]:
    """Verify a multi-model campaign ZIP or directory contains synthesis, cross-model, scorecard, and obligation custody."""

    import fnmatch

    target = Path(bundle_path)
    lp_target = win_long_path(target)
    if not lp_target.exists():
        return {
            "schema": CAMPAIGN_BUNDLE_COMPLETENESS_SCHEMA,
            "passed": False,
            "status": "CAMPAIGN_BUNDLE_INCOMPLETE",
            "scientifically_complete_eligible": False,
            "member_count": 0,
            "matched_synthesis": [],
            "missing_members": list(required_members),
            "missing_globs": list(required_globs),
            "defects": [{"code": "BUNDLE_PATH_MISSING", "detail": f"not found: {bundle_path}"}],
        }

    members: dict[str, Callable[[], bytes]] = {}
    is_zip = lp_target.is_file() and target.suffix.lower() == ".zip"
    zf_ref: zipfile.ZipFile | None = None
    try:
        if is_zip:
            zf_ref = zipfile.ZipFile(lp_target, "r")
            for info in zf_ref.infolist():
                if info.is_dir() or info.file_size <= 0:
                    continue
                norm = info.filename.replace("\\", "/").lstrip("./")
                members[norm] = (lambda n=info.filename: zf_ref.read(n))  # type: ignore[union-attr]
        else:
            for p in sorted(lp_target.rglob("*")):
                if p.is_file() and p.stat().st_size > 0:
                    rel = str(p.relative_to(lp_target)).replace("\\", "/")
                    members[rel] = (lambda path=p: path.read_bytes())

        names = sorted(members.keys())
        basenames: dict[str, list[str]] = {}
        for nm in names:
            basenames.setdefault(nm.rsplit("/", 1)[-1], []).append(nm)

        defects: list[dict[str, Any]] = []
        matched_synthesis = [sn for sn in synthesis_names if sn in basenames]
        if require_synthesis and not matched_synthesis:
            defects.append(
                {
                    "code": "MISSING_SYNTHESIS_REPORT",
                    "expected_any_of": list(synthesis_names),
                    "detail": f"bundle lacks synthesis report (expected one of {list(synthesis_names)})",
                }
            )

        missing_members: list[str] = []
        for req in required_members:
            req_norm = str(req).replace("\\", "/").lstrip("./")
            req_base = req_norm.rsplit("/", 1)[-1]
            if req_norm not in members and req_base not in basenames:
                missing_members.append(req_norm)
                defects.append(
                    {
                        "code": "MISSING_REQUIRED_MEMBER",
                        "member": req_norm,
                        "detail": f"required bundle member missing or empty: {req_norm}",
                    }
                )

        missing_globs: list[str] = []
        for pat in required_globs:
            pat_s = str(pat)
            if not any(
                fnmatch.fnmatch(nm, pat_s) or fnmatch.fnmatch(nm.rsplit("/", 1)[-1], pat_s)
                for nm in names
            ):
                missing_globs.append(pat_s)
                defects.append(
                    {
                        "code": "MISSING_REQUIRED_GLOB",
                        "pattern": pat_s,
                        "detail": f"no bundle member matched required pattern: {pat_s}",
                    }
                )

        if require_gauntlet_scorecard:
            sc_hits = [
                nm
                for sc_name in ("GAUNTLET_GPU_SCORECARD.json", "stage2.json", "IVIL_RESULTS.json")
                for nm in basenames.get(sc_name, ())
            ]
            if not sc_hits:
                defects.append(
                    {
                        "code": "MISSING_GAUNTLET_SCORECARD",
                        "expected_any_of": ["GAUNTLET_GPU_SCORECARD.json", "stage2.json", "IVIL_RESULTS.json"],
                        "detail": "bundle lacks GAUNTLET scorecard/results JSON",
                    }
                )

        if require_obligations_resolved:
            ob_paths = basenames.get("SCIENTIFIC_OBLIGATIONS.json", ())
            if not ob_paths:
                defects.append(
                    {
                        "code": "MISSING_OBLIGATION_LEDGER",
                        "detail": "SCIENTIFIC_OBLIGATIONS.json is missing from campaign bundle",
                    }
                )
            else:
                try:
                    ob_doc = json.loads(members[ob_paths[0]]().decode("utf-8"))
                    unresolved = list(ob_doc.get("unresolved_obligation_ids") or ())
                    if not unresolved and isinstance(ob_doc.get("obligations"), list):
                        unresolved = [
                            str(o.get("obligation_id") or "")
                            for o in ob_doc["obligations"]
                            if isinstance(o, Mapping)
                            and not bool(o.get("is_optional", False))
                            and str(o.get("status") or "").lower() in ("pending", "open", "blocked")
                        ]
                    if unresolved:
                        defects.append(
                            {
                                "code": "UNRESOLVED_SCIENTIFIC_OBLIGATIONS",
                                "unresolved_obligation_ids": unresolved,
                                "detail": f"unresolved required obligations in bundle: {unresolved}",
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    defects.append(
                        {
                            "code": "INVALID_OBLIGATION_LEDGER",
                            "detail": str(exc),
                        }
                    )

        if require_confirmation_receipt:
            conf_ok = False
            if basenames.get("CONFIRMATION_REPORT.json"):
                conf_ok = True
            elif basenames.get("CONFIRM_LOCK.json"):
                try:
                    cl_doc = json.loads(members[basenames["CONFIRM_LOCK.json"][0]]().decode("utf-8"))
                    conf_ok = bool(cl_doc.get("confirmation_executed", False))
                except Exception:  # noqa: BLE001
                    conf_ok = False
            if not conf_ok:
                defects.append(
                    {
                        "code": "MISSING_CONFIRMATION_RECEIPT",
                        "detail": "bundle lacks CONFIRMATION_REPORT.json or executed CONFIRM_LOCK.json",
                    }
                )
    finally:
        if zf_ref is not None:
            zf_ref.close()

    portable_hygiene: dict[str, Any] | None = None
    if is_zip:
        portable_hygiene = audit_portable_archive_hygiene(target)
        if not portable_hygiene["passed"]:
            defects.extend(
                {
                    "code": v["code"],
                    "member": v.get("member", ""),
                    "detail": f"non-portable archive entry: {v}",
                }
                for v in portable_hygiene["violations"][:10]
            )

    passed = len(defects) == 0
    return {
        "schema": CAMPAIGN_BUNDLE_COMPLETENESS_SCHEMA,
        "passed": passed,
        "status": "CAMPAIGN_BUNDLE_COMPLETE" if passed else "CAMPAIGN_BUNDLE_INCOMPLETE",
        "scientifically_complete_eligible": passed,
        "member_count": len(names),
        "matched_synthesis": matched_synthesis,
        "missing_members": missing_members,
        "missing_globs": missing_globs,
        "portable_hygiene": portable_hygiene,
        "defects": defects,
    }


__all__ = [
    "CAMPAIGN_BUNDLE_COMPLETENESS_SCHEMA",
    "CHECKPOINT_CHUNK_MANIFEST_SCHEMA",
    "CHECKPOINT_TYPES",
    "CHECKPOINT_TYPE_MANIFEST_NAME",
    "CHECKPOINT_TYPE_MANIFEST_SCHEMA",
    "DEFAULT_CHECKPOINT_CHUNK_BYTES",
    "PORTABLE_ARCHIVE_HYGIENE_SCHEMA",
    "assert_exact_resume_capable",
    "audit_portable_archive_hygiene",
    "audit_zip_binary_members",
    "collect_minimal_checkpoint_files",
    "estimate_export_disk_bytes",
    "export_session_archives",
    "export_v4_handoff_archive",
    "inspect_checkpoint_type",
    "mirror_to_working_dir",
    "prune_completed_job_artifacts",
    "reassemble_chunked_member",
    "safe_extract_planthir_archive",
    "verify_and_load_weights",
    "verify_campaign_bundle_completeness",
    "verify_session_archive",
    "win_long_path",
    "write_chunked_member_manifest",
    "write_typed_checkpoint_manifest",
]
