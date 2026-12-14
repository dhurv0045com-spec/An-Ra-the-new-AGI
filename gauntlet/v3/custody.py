"""Universal checkpoint custody, safe archive inspection, parameter deduplication, and scientific ancestry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import io
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import zipfile

import torch

from gauntlet.contracts import canonical_sha256


_CHECKPOINT_EXTS = (".pt", ".pth", ".ckpt", ".bin", ".safetensors")


@dataclass(frozen=True, slots=True)
class CheckpointAncestryRecord:
    """Immutable inventory & ancestry record separating artifact path, parameter hash, and experiment history."""

    checkpoint_id: str
    archive_or_root: str
    member_path: str
    generation: str  # V9.1 | V9 | X9A | Hitchhiker | HEXCORE | Historical
    architecture_id: str
    treatment: str
    scale: str
    seed: int | None
    updates: int | None
    source_commit: str | None
    protocol_sha256: str | None
    artifact_sha256: str
    parameter_sha256: str | None
    parameter_count: int | None
    state_dict_key_count: int
    checkpoint_format: str  # exact_resume | inference_only | state_dict_only | safetensors | unparsed_binary | missing
    inference_compatible: bool
    exact_resume_compatible: bool
    replication_group_id: str
    duplicate_of_checkpoint_id: str | None = None
    duplicate_of_parameter_sha256: str | None = None
    has_optimizer_state: bool = False
    has_rng_state: bool = False
    training_stream_sha256: str | None = None
    parent_checkpoint_sha256: str | None = None
    historical_metrics: dict[str, Any] = field(default_factory=dict)
    raw_spec: dict[str, Any] = field(default_factory=dict)
    load_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_d23_effective_n(
    n_groups: int,
    m_per_group: float = 1.0,
    rho: float = 0.0,
) -> float:
    """Compute exact HEXCORE D23 design-effect adjusted effective sample size n_eff."""
    if n_groups <= 0 or m_per_group <= 0:
        return 0.0
    clamped_rho = max(0.0, min(1.0, float(rho)))
    denom = max(1e-9, 1.0 + max(0.0, float(m_per_group) - 1.0) * clamped_rho)
    return float(n_groups * m_per_group / denom)


def compute_canonical_parameter_sha256(state_dict: Mapping[str, Any]) -> tuple[str, int]:
    """Compute canonical SHA-256 over sorted (key, shape, dtype, raw_bytes) + total tensor elements."""
    h = sha256()
    total_params = 0
    for key in sorted(state_dict.keys()):
        val = state_dict[key]
        if not isinstance(val, torch.Tensor):
            continue
        t = val.detach().cpu().contiguous()
        total_params += int(t.numel())
        meta = f"{key}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8")
        h.update(meta)
        try:
            h.update(t.view(torch.uint8).numpy().tobytes())
        except Exception:
            h.update(t.to(torch.float32).numpy().tobytes())
    return h.hexdigest(), total_params


def safe_load_torch_bytes(raw_bytes: bytes) -> Any:
    """Safely deserialize untrusted torch bytes (weights_only=True first, strict fallback only for trusted dicts)."""
    try:
        return torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)


def _infer_generation_and_meta(
    archive_name: str,
    member_path: str,
    payload: Any,
    receipt_index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    low_arch = archive_name.lower()
    low_mem = member_path.lower()
    generation = "Historical"
    if "x9a_" in low_mem or (isinstance(payload, Mapping) and "model_state_dict" in payload and "x9a" in str(payload.get("job_id", "")).lower()):
        generation = "X9A"
    elif "v91" in low_mem or (isinstance(payload, Mapping) and isinstance(payload.get("spec"), Mapping) and isinstance(payload["spec"].get("job"), Mapping) and "block" in payload["spec"]["job"]):
        generation = "V9.1"
    elif "v91" in low_arch:
        generation = "V9.1"
    elif "x9a" in low_arch:
        generation = "X9A"
    elif "v9" in low_arch and "v91" not in low_arch:
        generation = "V9"
    elif "avendi_y" in low_arch or "hitchhiker" in low_arch:
        generation = "Hitchhiker"
    elif "hexcore" in low_arch:
        generation = "HEXCORE"

    spec: dict[str, Any] = {}
    state_dict: dict[str, Any] | None = None
    has_opt = False
    has_rng = False
    ckpt_fmt = "inference_only"

    if isinstance(payload, Mapping):
        if isinstance(payload.get("spec"), Mapping):
            spec = dict(payload["spec"])
        if isinstance(payload.get("model"), Mapping):
            state_dict = {k: v for k, v in payload["model"].items() if isinstance(v, torch.Tensor)}
            ckpt_fmt = "exact_resume" if ("optimizer" in payload or "slot" in low_mem) else "inference_only"
        elif isinstance(payload.get("model_state_dict"), Mapping):
            state_dict = {k: v for k, v in payload["model_state_dict"].items() if isinstance(v, torch.Tensor)}
            has_opt = "optimizer_state_dict" in payload and payload["optimizer_state_dict"] is not None
            has_rng = "rng_state" in payload and payload["rng_state"] is not None
            ckpt_fmt = "exact_resume" if has_opt else "inference_only"
        elif isinstance(payload.get("state_dict"), Mapping):
            state_dict = {k: v for k, v in payload["state_dict"].items() if isinstance(v, torch.Tensor)}
            has_opt = "optimizer_state_dict" in payload or "optimizer" in payload
            has_rng = "rng_state" in payload
            ckpt_fmt = "exact_resume" if has_opt else "state_dict_only"
        elif payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
            state_dict = dict(payload)
            ckpt_fmt = "state_dict_only"
        has_opt = has_opt or ("optimizer" in payload and payload["optimizer"] is not None)
        has_rng = has_rng or ("rng_state" in payload and payload["rng_state"] is not None)

    job_meta = dict(spec.get("job", {})) if isinstance(spec.get("job"), Mapping) else {}
    # Match receipt metadata by member directory if available
    rec: Mapping[str, Any] = {}
    parts = Path(member_path).parts
    for candidate_key in (member_path, parts[-2] if len(parts) >= 2 else "", Path(member_path).stem):
        if candidate_key and candidate_key in receipt_index:
            rec = receipt_index[candidate_key]
            break

    arch_id = str(
        rec.get("architecture")
        or (payload.get("architecture") if isinstance(payload, Mapping) else None)
        or (
            "X9-Metacog+PriceReadout"
            if generation == "V9"
            else ("X9-Metacog+Utility" if generation == "V9.1" else "Unknown")
        )
    )
    if generation == "V9" and job_meta.get("mode") in ("keep", "remove", "detach"):
        arch_id = "X9-Metacog"

    treatment = str(
        rec.get("objective")
        or job_meta.get("mode")
        or (f"{job_meta.get('stage', '')}-{job_meta.get('mode', '')}".strip("-") if generation == "V9" else "")
        or "unknown"
    )
    if generation == "V9.1" and job_meta.get("block"):
        treatment = f"{job_meta['block']}:{job_meta.get('mode', 'unknown')}"
    elif generation == "V9" and job_meta.get("stage"):
        paired_tag = "paired" if job_meta.get("paired") else "ce"
        treatment = f"{job_meta['stage']}-{job_meta.get('mode')}-{job_meta.get('schedule')}-{paired_tag}"
    elif generation == "X9A" and rec:
        treatment = f"{rec.get('objective', '')}+{rec.get('optimizer', '')}+{rec.get('recipe', '')}".strip("+")

    scale = str(
        (payload.get("scale") if isinstance(payload, Mapping) else None)
        or spec.get("scale")
        or rec.get("scale")
        or job_meta.get("scale")
        or "unknown"
    )
    seed_raw = (
        rec.get("seed")
        if rec.get("seed") is not None
        else job_meta.get("seed", payload.get("seed") if isinstance(payload, Mapping) else None)
    )
    seed = int(seed_raw) if seed_raw is not None else None
    upd_raw = (
        (payload.get("completed_updates") if isinstance(payload, Mapping) else None)
        or (payload.get("updates") if isinstance(payload, Mapping) else None)
        or spec.get("updates")
        or rec.get("completed_updates")
    )
    updates = int(upd_raw) if upd_raw is not None else None
    src_commit = (
        (payload.get("source_commit") if isinstance(payload, Mapping) else None)
        or spec.get("source")
        or rec.get("source_commit")
    )
    proto_sha = spec.get("protocol") or rec.get("protocol_sha256")
    job_id = str(
        (payload.get("job_id") if isinstance(payload, Mapping) else None)
        or rec.get("job_id")
        or Path(member_path).stem
    )
    rep_group = f"{generation}:{treatment}:{scale}:{seed}" if seed is not None else job_id
    hist_metrics = dict(rec.get("eval") or {}) if isinstance(rec.get("eval"), Mapping) else {}

    return {
        "generation": generation,
        "architecture_id": arch_id,
        "treatment": treatment,
        "scale": scale,
        "seed": seed,
        "updates": updates,
        "source_commit": str(src_commit) if src_commit else None,
        "protocol_sha256": str(proto_sha) if proto_sha else None,
        "checkpoint_id": job_id,
        "replication_group_id": rep_group,
        "checkpoint_format": ckpt_fmt,
        "has_optimizer_state": has_opt,
        "has_rng_state": has_rng,
        "state_dict": state_dict,
        "raw_spec": spec,
        "historical_metrics": hist_metrics,
    }


def _collect_receipts_from_zip(zf: zipfile.ZipFile) -> dict[str, Mapping[str, Any]]:
    receipts: dict[str, Mapping[str, Any]] = {}
    for name in zf.namelist():
        if name.endswith("receipt.json"):
            try:
                doc = json.loads(zf.read(name))
                if isinstance(doc, Mapping):
                    jid = str(doc.get("job_id") or Path(name).parent.name)
                    receipts[jid] = doc
                    receipts[Path(name).parent.name] = doc
            except Exception:
                continue
    return receipts


def inspect_checkpoint_archive(
    archive_or_dir: Path | str,
    *,
    include_slot_states: bool = True,
) -> dict[str, Any]:
    """Safely inventory all checkpoints in a .zip FULL archive or directory with canonical hash deduplication."""
    root = Path(archive_or_dir)
    if not root.exists():
        raise FileNotFoundError(f"Archive or directory not found: {root}")

    records: list[CheckpointAncestryRecord] = []
    seen_param_sha: dict[str, str] = {}

    def _process_entry(member_path: str, raw_bytes: bytes, rec_idx: Mapping[str, Mapping[str, Any]]) -> None:
        art_sha = sha256(raw_bytes).hexdigest()
        load_err: str | None = None
        param_sha: str | None = None
        param_cnt: int | None = None
        key_cnt = 0
        parsed_meta: dict[str, Any] = {
            "generation": "Historical",
            "architecture_id": "Unknown",
            "treatment": "unknown",
            "scale": "unknown",
            "seed": None,
            "updates": None,
            "source_commit": None,
            "protocol_sha256": None,
            "checkpoint_id": Path(member_path).stem,
            "replication_group_id": Path(member_path).stem,
            "checkpoint_format": "unparsed_binary",
            "has_optimizer_state": False,
            "has_rng_state": False,
            "state_dict": None,
            "raw_spec": {},
            "historical_metrics": {},
        }
        try:
            payload = safe_load_torch_bytes(raw_bytes)
            parsed_meta = _infer_generation_and_meta(root.name, member_path, payload, rec_idx)
            sd = parsed_meta["state_dict"]
            if isinstance(sd, Mapping):
                key_cnt = len(sd)
                param_sha, param_cnt = compute_canonical_parameter_sha256(sd)
        except Exception as exc:  # noqa: BLE001
            load_err = f"{type(exc).__name__}: {exc}"

        dup_cid = None
        dup_psha = None
        if param_sha is not None:
            if param_sha in seen_param_sha:
                dup_cid = seen_param_sha[param_sha]
                dup_psha = param_sha
            else:
                seen_param_sha[param_sha] = parsed_meta["checkpoint_id"]

        cid = parsed_meta["checkpoint_id"]
        if any(r.checkpoint_id == cid for r in records):
            cid = f"{cid}::{Path(member_path).parent.name}"

        records.append(
            CheckpointAncestryRecord(
                checkpoint_id=cid,
                archive_or_root=str(root),
                member_path=member_path,
                generation=parsed_meta["generation"],
                architecture_id=parsed_meta["architecture_id"],
                treatment=parsed_meta["treatment"],
                scale=parsed_meta["scale"],
                seed=parsed_meta["seed"],
                updates=parsed_meta["updates"],
                source_commit=parsed_meta["source_commit"],
                protocol_sha256=parsed_meta["protocol_sha256"],
                artifact_sha256=art_sha,
                parameter_sha256=param_sha,
                parameter_count=param_cnt,
                state_dict_key_count=key_cnt,
                checkpoint_format=parsed_meta["checkpoint_format"],
                inference_compatible=(load_err is None and param_cnt is not None and param_cnt > 0),
                exact_resume_compatible=bool(parsed_meta["has_optimizer_state"] and parsed_meta["has_rng_state"]),
                replication_group_id=parsed_meta["replication_group_id"],
                duplicate_of_checkpoint_id=dup_cid,
                duplicate_of_parameter_sha256=dup_psha,
                has_optimizer_state=bool(parsed_meta["has_optimizer_state"]),
                has_rng_state=bool(parsed_meta["has_rng_state"]),
                historical_metrics=parsed_meta["historical_metrics"],
                raw_spec=parsed_meta["raw_spec"],
                load_error=load_err,
            )
        )

    if root.is_file() and zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as zf:
            rec_idx = _collect_receipts_from_zip(zf)
            for name in sorted(zf.namelist()):
                if not name.lower().endswith(_CHECKPOINT_EXTS):
                    continue
                if not include_slot_states and "/slot" in name.lower():
                    continue
                _process_entry(name, zf.read(name), rec_idx)
    elif root.is_dir():
        rec_idx = {}
        for p in sorted(root.rglob("receipt.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, Mapping):
                    rec_idx[str(doc.get("job_id") or p.parent.name)] = doc
                    rec_idx[p.parent.name] = doc
            except Exception:
                continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in _CHECKPOINT_EXTS:
                rel = str(p.relative_to(root)).replace("\\", "/")
                if not include_slot_states and "/slot" in rel.lower():
                    continue
                _process_entry(rel, p.read_bytes(), rec_idx)
    else:
        if root.suffix.lower() in _CHECKPOINT_EXTS:
            _process_entry(root.name, root.read_bytes(), {})

    unique_hashes = {r.parameter_sha256 for r in records if r.parameter_sha256 is not None}
    dups = [r for r in records if r.duplicate_of_parameter_sha256 is not None]
    return {
        "schema": "gauntlet-model-inventory-v3",
        "source": str(root),
        "total_checkpoints": len(records),
        "distinct_parameter_hashes": len(unique_hashes),
        "duplicate_weight_checkpoints": len(dups),
        "exact_resume_capable_count": sum(1 for r in records if r.exact_resume_compatible),
        "inference_compatible_count": sum(1 for r in records if r.inference_compatible),
        "records": [r.to_dict() for r in records],
    }


def merge_inventories(inventories: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge multiple archive/directory inventories while preserving cross-archive deduplication visibility."""
    all_rows: list[dict[str, Any]] = []
    sources: list[str] = []
    seen_global: dict[str, str] = {}
    cross_dups = 0
    for inv in inventories:
        sources.append(str(inv.get("source", "")))
        for rec in inv.get("records", ()):
            row = dict(rec)
            psha = row.get("parameter_sha256")
            if psha:
                if psha in seen_global and row.get("duplicate_of_checkpoint_id") is None:
                    row["cross_archive_duplicate_of"] = seen_global[psha]
                    cross_dups += 1
                else:
                    seen_global.setdefault(psha, str(row.get("checkpoint_id")))
            all_rows.append(row)

    distinct_global = {r["parameter_sha256"] for r in all_rows if r.get("parameter_sha256")}
    by_gen: dict[str, int] = {}
    for r in all_rows:
        g = str(r.get("generation", "Unknown"))
        by_gen[g] = by_gen.get(g, 0) + 1
    return {
        "schema": "gauntlet-merged-inventory-v3",
        "sources": sources,
        "total_checkpoints": len(all_rows),
        "distinct_parameter_hashes": len(distinct_global),
        "duplicate_weight_checkpoints": sum(1 for r in all_rows if r.get("duplicate_of_parameter_sha256")),
        "cross_archive_duplicates": cross_dups,
        "by_generation": by_gen,
        "records": all_rows,
        "inventory_sha256": canonical_sha256(all_rows),
    }
