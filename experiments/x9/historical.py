"""Historical checkpoint auto-discovery, selective extraction, architecture loading & GAUNTLET v2 screening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence
import types
import zipfile

import torch
import torch.nn as nn

from anra_v5.palantiri import CheckpointCatalog, GauntletBridge, decode_generated_bytes, sanitize_for_json
from experiments.x6.models import X6_ARCHITECTURES, build_x6_model
from experiments.x7.models import X7_ARCHITECTURES, build_x7_backbone_spec
from experiments.x7b.models import X7BCognitiveModel
from experiments.x8.models import X8_ALL_ARCHITECTURES, build_x8_model
from experiments.x9.data import x9_training_batch
from experiments.x9.gauntlet_adapter import X9SubjectAdapter, gauntlet_evaluate_x9_checkpoint
from experiments.x9.models import X9_ALL_ARCHITECTURES, build_x9_model
from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.protocols.panels import build_panel

KNOWN_HISTORICAL_SOURCES: tuple[str, ...] = (
    "ELENDRIL_V8_X6_KAGGLE_T45",
    "ELENDRIL_V8_X7_KAGGLE_T4X27",
    "ELENDRIL_V715_S20_KAGGLE_T4X2",
    "ELENDRIL_V8_X2_KAGGLE_T4X2 (3)",
    "ELENDRIL_V8_X8A_KAGGLE_T4X2",
    "ELENDRIL_V8_X8B_KAGGLE_T4X2",
)

WEIGHT_EXTENSIONS = {".pt", ".pth", ".safetensors", ".ckpt"}
METADATA_NAMES = {"receipt.json", "spec.json", "manifest.json", "job_receipt.json"}


def _source_key(value: str) -> str:
    # Kaggle mounts display names as lower-case, hyphenated slugs.
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _extract_weight_record(path: Path, sha: str, *, origin_archive: str | None = None) -> dict[str, Any]:
    """Read nearby receipt/spec metadata AND inspect checkpoint keys cleanly."""
    rec: dict[str, Any] = {}
    for cand_name in ("receipt.json", "spec.json", "JOB_RECEIPT.json"):
        cand = path.parent / cand_name
        if cand.is_file():
            try:
                loaded = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    rec.update(loaded)
            except Exception:
                pass
    spec = rec.get("spec", {}) if isinstance(rec.get("spec"), Mapping) else {}
    job_spec = rec.get("job_spec", {}) if isinstance(rec.get("job_spec"), Mapping) else {}

    arch = rec.get("architecture") or spec.get("architecture") or job_spec.get("architecture") or "unknown"
    scale = rec.get("scale") or spec.get("scale") or job_spec.get("scale") or "unknown"
    objective = rec.get("objective") or spec.get("objective") or job_spec.get("objective") or "unknown"
    optimizer = rec.get("optimizer") or spec.get("optimizer") or job_spec.get("optimizer") or "unknown"
    src_commit = rec.get("source_commit") or spec.get("source_commit") or "unknown"
    job_id = rec.get("job_id") or path.parent.name

    has_opt = False
    has_rng = False
    program_family = str(rec.get("partition") or spec.get("program") or "")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, Mapping):
            has_opt = isinstance(payload.get("optimizer_state_dict"), Mapping) or "optimizer" in payload
            has_rng = "rng_state" in payload or "rng" in payload
            if arch == "unknown":
                arch = payload.get("architecture") or payload.get("job_spec", {}).get("architecture", "unknown")
            if scale == "unknown":
                scale = payload.get("scale") or payload.get("job_spec", {}).get("scale", "unknown")
            if src_commit == "unknown":
                src_commit = payload.get("source_commit", "unknown")
    except Exception:
        pass

    ckpt_class = "exact_resume" if (has_opt and has_rng) else ("partial_resume" if has_opt else "inference_only")
    if not program_family:
        a_str = str(arch)
        if a_str in X9_ALL_ARCHITECTURES and a_str.startswith("X9-"):
            program_family = "X9"
        elif a_str in X8_ALL_ARCHITECTURES:
            program_family = "X8"
        elif a_str in X7_ARCHITECTURES:
            program_family = "X7"
        elif a_str in X6_ARCHITECTURES:
            program_family = "X6"
        else:
            program_family = "HIST"

    return {
        "path": str(path),
        "sha256": sha,
        "bytes": int(path.stat().st_size),
        "job_id": str(job_id),
        "program_family": program_family,
        "architecture": str(arch),
        "scale": str(scale),
        "objective": str(objective),
        "optimizer": str(optimizer),
        "source_commit": str(src_commit),
        "has_optimizer_state": bool(has_opt),
        "has_rng_state": bool(has_rng),
        "checkpoint_class": ckpt_class,
        "origin_archive": origin_archive,
        "exposure": rec.get("training_exposure") or {
            "updates": rec.get("updates"),
            "effective_batch": rec.get("effective_batch"),
        },
    }


def discover_and_inventory_historical_inputs(input_root: str | Path) -> dict[str, Any]:
    """Scan `/kaggle/input` recursively, deduplicate by SHA-256, and classify archives vs weights."""
    root = Path(input_root)
    if not root.exists():
        return {
            "schema": "anra-x9-historical-inventory-v2",
            "input_root": str(root),
            "exists": False,
            "unique_weight_files": [],
            "archives": [],
            "receipts_count": 0,
            "palantiri_catalog_count": 0,
            "missing_known_sources": list(KNOWN_HISTORICAL_SOURCES),
        }

    try:
        catalog = CheckpointCatalog.from_paths([root])
        catalog_count = len(getattr(catalog, "records", ()))
    except Exception:
        catalog_count = 0

    seen_weight_shas: dict[str, str] = {}
    unique_weights: list[dict[str, Any]] = []
    seen_zip_shas: dict[str, str] = {}
    archives: list[dict[str, Any]] = []
    receipts_count = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in WEIGHT_EXTENSIONS:
            sha = _sha256_file(p)
            if sha in seen_weight_shas:
                continue
            seen_weight_shas[sha] = str(p)
            unique_weights.append(_extract_weight_record(p, sha))
        elif suf == ".zip":
            sha = _sha256_file(p)
            if sha in seen_zip_shas:
                continue
            seen_zip_shas[sha] = str(p)
            try:
                with zipfile.ZipFile(p) as zf:
                    names = zf.namelist()
                    weight_members = [n for n in names if Path(n).suffix.lower() in WEIGHT_EXTENSIONS]
                    receipt_members = [n for n in names if n.endswith("receipt.json")]
                archives.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "sha256": sha,
                        "bytes": int(p.stat().st_size),
                        "member_count": len(names),
                        "weight_binary_count": len(weight_members),
                        "receipt_count": len(receipt_members),
                        "has_weights": len(weight_members) > 0,
                        "classification": "WEIGHTS_ARCHIVE" if weight_members else "NO_WEIGHTS_ARCHIVE",
                    }
                )
            except Exception as exc:
                archives.append({"path": str(p), "name": p.name, "sha256": sha, "error": str(exc)})
        elif p.name == "receipt.json":
            receipts_count += 1

    observed_paths = [w["path"] for w in unique_weights] + [a["path"] for a in archives]
    # Match directory slugs, not only an archive filename. Discovery itself is content-based.
    source_matches = {
        name: [p for p in observed_paths if _source_key(name) in _source_key(p)]
        for name in KNOWN_HISTORICAL_SOURCES
    }
    missing = [name for name, matches in source_matches.items() if not matches]

    return sanitize_for_json(
        {
            "schema": "anra-x9-historical-inventory-v2",
            "input_root": str(root),
            "exists": True,
            "palantiri_catalog_count": catalog_count,
            "unique_weight_files": unique_weights,
            "archives": archives,
            "receipts_count": receipts_count,
            "missing_known_sources": missing,
            "attached_source_matches": source_matches,
        }
    )


def extract_historical_checkpoints_from_archives(
    inventory: Mapping[str, Any],
    extract_root: str | Path,
) -> list[dict[str, Any]]:
    """Selectively extract verified `.pt` binaries + sibling receipts from WEIGHTS_ARCHIVE zips cleanly."""
    ext_root = Path(extract_root)
    ext_root.mkdir(parents=True, exist_ok=True)

    dedup: dict[str, dict[str, Any]] = {}
    for item in inventory.get("unique_weight_files", ()):
        sha = str(item.get("sha256", ""))
        if sha and sha not in dedup:
            dedup[sha] = dict(item)

    for arch_info in inventory.get("archives", ()):
        if not arch_info.get("has_weights", False):
            continue
        zip_path = Path(str(arch_info["path"]))
        if not zip_path.is_file():
            continue
        zip_dir = ext_root / str(arch_info.get("sha256", zip_path.stem))[:12]
        zip_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                m
                for m in zf.namelist()
                if not m.endswith("/")
                and ".." not in Path(m).parts
                and (Path(m).suffix.lower() in WEIGHT_EXTENSIONS or Path(m).name.lower() in METADATA_NAMES)
            ]
            # Extract metadata first so _extract_weight_record sees sibling receipt.json / spec.json
            meta_first = sorted(members, key=lambda m: 0 if Path(m).name.lower() in METADATA_NAMES else 1)
            for member in meta_first:
                rel = Path(*[p for p in Path(member).parts if p not in ("", ".")])
                target = zip_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                raw = zf.read(member)
                target.write_bytes(raw)
                if Path(member).suffix.lower() in WEIGHT_EXTENSIONS:
                    sha = hashlib.sha256(raw).hexdigest()
                    if sha in dedup:
                        continue
                    # Double check written file hash matches in-memory bytes
                    if _sha256_file(target) != sha:
                        continue
                    dedup[sha] = _extract_weight_record(
                        target,
                        sha,
                        origin_archive=f"{zip_path.name}:{member}",
                    )
    return list(dedup.values())


def _normalize_generate_method(model: nn.Module) -> nn.Module:
    """Ensure legacy X6/X7/X8 models return clean list[str] from generate_bytes_batch for GAUNTLET."""
    orig_fn = model.generate_bytes_batch

    def _clean_generate(self: nn.Module, prompts: Sequence[str], **kwargs: Any) -> list[str]:
        raw = orig_fn(prompts, **kwargs)
        out: list[str] = []
        for item in raw:
            if isinstance(item, (bytes, bytearray)):
                out.append(str(decode_generated_bytes(list(item))["text"]))
            elif isinstance(item, Mapping):
                out.append(str(item.get("text", item.get("raw_text", ""))))
            else:
                out.append(str(item))
        return out

    model.generate_bytes_batch = types.MethodType(_clean_generate, model)  # type: ignore[method-assign]
    return model


def load_historical_model(
    record: Mapping[str, Any],
    *,
    device: str = "cpu",
) -> tuple[nn.Module | None, dict[str, Any]]:
    """Architecture-specific historical loader (X9/X8/X7/X6) rejecting incompatible state dicts."""
    arch = str(record.get("architecture", "unknown"))
    scale = str(record.get("scale", "unknown"))
    ckpt_path = Path(str(record["path"]))
    if scale not in ("tiny", "S9", "S20", "S50"):
        return None, {"status": "UNSUPPORTED_SCALE", "scale": scale, "architecture": arch}

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = None
    if isinstance(payload, Mapping):
        for k in ("model_state_dict", "state_dict", "model"):
            if isinstance(payload.get(k), Mapping):
                sd = payload[k]
                break
        if sd is None and all(isinstance(v, torch.Tensor) for v in payload.values()):
            sd = payload
    if not isinstance(sd, Mapping):
        return None, {"status": "MISSING_STATE_DICT"}

    fam = str(record.get("program_family", ""))
    model: nn.Module | None = None
    if (fam == "X9" or arch.startswith("X9-")) and arch in X9_ALL_ARCHITECTURES:
        model = build_x9_model(arch, scale=scale, seed=7)
    elif arch in X8_ALL_ARCHITECTURES:
        model = build_x8_model(arch, scale=scale, seed=7)
    elif arch in X7_ARCHITECTURES:
        model = X7BCognitiveModel(arch, build_x7_backbone_spec(scale), seed=7)
    elif arch in X6_ARCHITECTURES:
        model = build_x6_model(arch, scale=scale, seed=7)
    elif arch in X9_ALL_ARCHITECTURES:
        model = build_x9_model(arch, scale=scale, seed=7)
    else:
        return None, {"status": "UNKNOWN_ARCHITECTURE", "architecture": arch}

    model_sd = model.state_dict()
    filtered_sd = {
        k: v
        for k, v in sd.items()
        if k in model_sd and isinstance(v, torch.Tensor) and tuple(v.shape) == tuple(model_sd[k].shape)
    }
    matched_ratio = float(len(filtered_sd) / max(1, len(model_sd)))
    # A partially loaded model is not a historical checkpoint evaluation.
    if len(filtered_sd) != len(model_sd) or len(filtered_sd) != len(sd):
        return None, {
            "status": "INCOMPATIBLE_STATE_DICT",
            "matched_keys": len(filtered_sd),
            "expected_keys": len(model_sd),
            "matched_ratio": matched_ratio,
        }

    incomp = model.load_state_dict(filtered_sd, strict=True)
    _normalize_generate_method(model)
    model.to(device)
    model.eval()
    return model, {
        "status": "LOADED",
        "matched_ratio": matched_ratio,
        "missing_keys": len(incomp.missing_keys),
        "unexpected_keys": len(incomp.unexpected_keys),
        "param_count": int(sum(p.numel() for p in model.parameters())),
    }


def _prioritize_diverse_candidates(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Order unique checkpoints round-robin across (program_family, architecture, scale), preferring exact_resume."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in sorted(
        records,
        key=lambda r: (
            0 if r.get("checkpoint_class") == "exact_resume" else (1 if r.get("checkpoint_class") == "partial_resume" else 2),
            str(r.get("job_id", "")),
            str(r.get("sha256", "")),
        ),
    ):
        key = (str(rec.get("program_family", "")), str(rec.get("architecture", "")), str(rec.get("scale", "")))
        buckets.setdefault(key, []).append(dict(rec))

    ordered: list[dict[str, Any]] = []
    bucket_keys = sorted(buckets.keys())
    while True:
        progressed = False
        for k in bucket_keys:
            if buckets[k]:
                ordered.append(buckets[k].pop(0))
                progressed = True
        if not progressed:
            break
    return ordered


def screen_historical_checkpoints(
    inventory: Mapping[str, Any],
    *,
    extract_root: str | Path,
    budget_seconds: float = 300.0,
    device: str = "cpu",
    eval_out_dir: str | Path | None = None,
    run_full_gauntlet_t2: bool = True,
) -> dict[str, Any]:
    """Lazily screen checkpoint references with SHA-256 deduplication.

    Budget counts refer to physical file/archive references, not unique models.
    Unread archive members cannot be counted as unique or duplicate without
    hashing their contents. Report exact unique counts only once resolved.
    A positive budget allows one initial screening attempt; zero allows none.
    """
    # Inventory archive members without extracting them all. Only stage the current
    # checkpoint, then release disk space before considering the next one.
    t0 = time.monotonic()
    ext_root = Path(extract_root)
    ext_root.mkdir(parents=True, exist_ok=True)
    ordered = _prioritize_diverse_candidates(inventory.get("unique_weight_files", ()))
    archive_queues = []
    for archive in inventory.get("archives", ()):
        if not archive.get("has_weights"):
            continue
        with zipfile.ZipFile(str(archive["path"])) as zf:
            members = [
                i for i in zf.infolist()
                if not i.is_dir()
                and Path(i.filename).suffix.lower() in WEIGHT_EXTENSIONS
                and ".." not in Path(i.filename).parts
                and not Path(i.filename).is_absolute()
            ]
        archive_queues.append([
            {"archive_path": str(archive["path"]), "member": i.filename,
             "bytes": i.file_size, "job_id": Path(i.filename).parent.name}
            for i in members
        ])
    # Interleave mounted files and different archives to avoid spending the entire
    # historical budget on a single old campaign.
    queues = [ordered] + archive_queues
    ordered = []
    for offset in range(max((len(q) for q in queues), default=0)):
        for q in queues:
            if offset < len(q):
                ordered.append(q[offset])
    panel = build_panel("public_anchor_v1")
    anchor_cases = list(panel.cases[:12])
    out_base = Path(eval_out_dir) if eval_out_dir is not None else (Path(extract_root) / "gauntlet_screen")
    out_base.mkdir(parents=True, exist_ok=True)

    screened: list[dict[str, Any]] = []
    skipped_for_budget = 0
    seen_shas: set[str] = set()
    duplicate_count = 0

    for idx, item in enumerate(ordered):
        if float(budget_seconds) <= 0 or (idx > 0 and (time.monotonic() - t0) >= float(budget_seconds)):
            skipped_for_budget = len(ordered) - idx
            break
        jid = str(item.get("job_id", f"hist_{idx}"))
        staging = None
        model = None
        adapter = None
        try:
            if "archive_path" in item:
                # Maintain a conservative free-space reserve; no bulk unpacking.
                if shutil.disk_usage(ext_root).free < int(item["bytes"]) + 2 * 1024**3:
                    screened.append({"status": "DEFERRED_STORAGE", "job_id": jid,
                                     "required_bytes": int(item["bytes"])})
                    continue
                staging = tempfile.TemporaryDirectory(prefix="one-checkpoint-", dir=ext_root)
                stage = Path(staging.name)
                member = str(item["member"])
                target = stage / Path(member).name
                with zipfile.ZipFile(str(item["archive_path"])) as zf:
                    with zf.open(member) as reader, target.open("wb") as writer:
                        shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    for meta_name in ("receipt.json", "spec.json", "JOB_RECEIPT.json", "job_receipt.json"):
                        meta_member = str(Path(member).parent / meta_name)
                        try:
                            info = zf.getinfo(meta_member)
                        except KeyError:
                            continue
                        if info.file_size <= 16 * 1024**2:
                            (stage / meta_name).write_bytes(zf.read(meta_member))
                sha = _sha256_file(target)
                if sha in seen_shas:
                    duplicate_count += 1
                    continue
                item = _extract_weight_record(
                    target, sha, origin_archive=f"{Path(str(item['archive_path'])).name}:{member}"
                )
                jid = str(item.get("job_id", jid))
            sha = str(item.get("sha256", ""))
            if sha in seen_shas:
                duplicate_count += 1
                continue
            if sha:
                seen_shas.add(sha)
            # If the owner archive contains a checkpoint receipt, reject hash mismatches.
            for rec_name in ("receipt.json", "JOB_RECEIPT.json", "job_receipt.json"):
                rec_path = Path(str(item["path"])).parent / rec_name
                if not rec_path.is_file():
                    continue
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                expected = rec.get("checkpoint_sha256")
                if expected and Path(str(rec.get("checkpoint_path", Path(str(item["path"])).name))).name == Path(str(item["path"])).name:
                    if str(expected) != sha:
                        raise ValueError("Historical checkpoint SHA-256 differs from its receipt")
            model, load_info = load_historical_model(item, device=device)
            if model is None:
                screened.append({"job_id": jid, "sha256": item.get("sha256"), **load_info})
                continue

            adapter = X9SubjectAdapter(
                model,
                subject_id=f"hist_{jid}_{str(item.get('sha256', ''))[:8]}",
                architecture_id=str(item.get("architecture", "unknown")),
                algorithm_id=str(item.get("objective", "unknown")),
                data_id="broad_fresh",
                optimizer_name=str(item.get("optimizer", "unknown")),
                dataset=x9_training_batch(7, 0, recipe="broad_fresh", batch_size=4),
                checkpoint_path=str(item["path"]),
                checkpoint_sha256=str(item["sha256"]),
                source_commit=str(item.get("source_commit", "unknown")),
                training_exposure=item.get("exposure"),
            )
            preds = adapter.generate_batch([c.public_prompt for c in anchor_cases], max_new_bytes=32)
            records = [score_case_prediction(c, p) for c, p in zip(anchor_cases, preds)]
            anchor_exact = float(sum(1 for r in records if r.exact_correct) / max(1, len(records)))
            action_exact = float(sum(1 for r in records if r.action_correct) / max(1, len(records)))

            t2_payload: dict[str, Any] = {}
            if run_full_gauntlet_t2:
                ev = gauntlet_evaluate_x9_checkpoint(
                    adapter,
                    out_dir=out_base / f"{idx:03d}_{str(item.get('sha256', ''))[:10]}",
                    stage="historical_t2",
                )
                t2_payload = {
                    "gauntlet_t2_verified": bool(ev.get("verified", False)),
                    "gauntlet_weights_mutated": bool(ev.get("weights_mutated", False)),
                    "gauntlet_overall_score": ev.get("published_overall_score"),
                    "rating_profiles": ev.get("rating_profiles", {}),
                }

            screened.append(
                {
                    "status": "SCREENED",
                    "job_id": jid,
                    "program_family": item.get("program_family"),
                    "architecture": item.get("architecture"),
                    "scale": item.get("scale"),
                    "objective": item.get("objective"),
                    "checkpoint_sha256": item.get("sha256"),
                    "checkpoint_class": item.get("checkpoint_class"),
                    "origin_archive": item.get("origin_archive"),
                    "matched_ratio": load_info.get("matched_ratio"),
                    "param_count": load_info.get("param_count"),
                    "strict_anchor_exact": anchor_exact,
                    "strict_anchor_action": action_exact,
                    **t2_payload,
                }
            )
        except Exception as exc:
            screened.append({"status": "ERROR", "job_id": jid, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            adapter = None
            model = None
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if staging is not None:
                staging.cleanup()

    unresolved_identities = len(ordered) - duplicate_count - len(seen_shas)
    return sanitize_for_json(
        {
            "schema": "anra-x9-historical-screening-v2",
            "scorer": "gauntlet_v2_strict",
            "candidate_reference_count": len(ordered),
            "references_examined": len(ordered) - skipped_for_budget,
            "total_unique_candidates": len(ordered) - duplicate_count,
            "unique_checkpoint_hashes_observed": len(seen_shas),
            "unresolved_identity_reference_count": unresolved_identities,
            "candidate_count_is_upper_bound": unresolved_identities > 0,
            "duplicate_checkpoints_skipped": duplicate_count,
            "skipped_for_budget_unit": "physical_checkpoint_references",
            "screened_count": len(screened),
            "skipped_for_budget": skipped_for_budget,
            "budget_exhausted": skipped_for_budget > 0,
            "elapsed_seconds": float(time.monotonic() - t0),
            "results": screened,
        }
    )


def screen_compatible_x8_checkpoints(
    inventory: Mapping[str, Any],
    *,
    extract_root: str | Path | None = None,
    budget_seconds: float = 300.0,
    device: str = "cpu",
    run_full_gauntlet_t2: bool = True,
) -> dict[str, Any]:
    """Backwards-compatible entrypoint delegating cleanly to unbounded budget-aware GAUNTLET v2 screening."""
    root = Path(extract_root) if extract_root is not None else (Path(str(inventory.get("input_root", "."))) / "_hist_extracted")
    return screen_historical_checkpoints(
        inventory,
        extract_root=root,
        budget_seconds=budget_seconds,
        device=device,
        run_full_gauntlet_t2=run_full_gauntlet_t2,
    )
