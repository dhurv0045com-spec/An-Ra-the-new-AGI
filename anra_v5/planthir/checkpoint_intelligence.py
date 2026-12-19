"""Checkpoint Intelligence: discover, query, diff, and restore checkpoints for causal probing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Any, Mapping, Sequence
import zipfile

import torch
import torch.nn.functional as F

from anra_v5.elendril.backend import BackendIdentity, NeuralBackend
from anra_v5.elendril.representation import LEGACY, SpecialToken, UTF8
from anra_v5.elendril.training import _load
from anra_v5.elendril.v8.contracts import ARCHITECTURES, V8ModelSpec, build_v8_model_spec
from anra_v5.elendril.v8.models import build_v8_model
from v5_contracts.model_spec import ModelSpec
from v5_model.core import initialize
from v5_training.checkpoint import CheckpointStore, MILESTONES_FILENAME
from v5_training.state import TrainingState

from .adapters.v8_adapter import V8ObservablePolicy
from .archives import win_long_path
from .contracts import UniversalAction, UniversalObservation
from .evidence import verify_single_planthir_zip
from .execution import write_json_safe

_HEX64 = set("0123456789abcdef")


def _is_sha256(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX64 for c in value)


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """Indexed metadata summary of a committed Tier-3 checkpoint without loading weights."""

    checkpoint_sha256: str
    lineage_id: str
    checkpoint_root: str
    generation: int
    global_update: int
    cumulative_tokens: int
    curriculum_phase: str
    source_commit: str
    model_spec_sha256: str
    data_manifest_sha256: str
    program_family: str
    architecture: str
    parameter_count: int | None
    total_byte_size: int
    is_latest: bool
    is_milestone: bool
    parent_checkpoint_sha256: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_win_long_prefix(path: Path) -> str:
    s = str(path)
    if s.startswith("\\\\?\\UNC\\"):
        return "\\\\" + s[8:]
    if s.startswith("\\\\?\\"):
        return s[4:]
    return s


def _resolve_store_for_lineage_dir(lineage_dir: Path, sample_sha: str | None = None) -> CheckpointStore | None:
    """Resolve the (root, lineage_id) pair matching an on-disk CheckpointStore lineage directory."""

    ldir_clean = Path(_strip_win_long_prefix(lineage_dir))
    lineage_id = ldir_clean.name
    candidates = [ldir_clean.parent, ldir_clean.parent.parent]
    resolved_str = os.path.normcase(os.path.abspath(str(ldir_clean)))
    for cand_root in candidates:
        try:
            store = CheckpointStore(cand_root, lineage_id)
        except ValueError:
            continue
        if os.path.normcase(os.path.abspath(_strip_win_long_prefix(store.lineage_root))) != resolved_str:
            continue
        if sample_sha is None:
            if win_long_path(store.objects).is_dir() or win_long_path(ldir_clean / "LATEST").is_file():
                return store
        else:
            if win_long_path(store.objects / sample_sha / "manifest.json").is_file():
                return store
    return None


def _reconstruct_model_spec(raw: Mapping[str, Any]) -> ModelSpec:
    valid_keys = {f.name for f in fields(ModelSpec)}
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return ModelSpec(**filtered)


def _reconstruct_v8_spec(raw: Mapping[str, Any]) -> V8ModelSpec:
    data = dict(raw)
    if isinstance(data.get("base_spec"), Mapping):
        data["base_spec"] = _reconstruct_model_spec(data["base_spec"])
    if isinstance(data.get("output_mapping"), list):
        data["output_mapping"] = tuple(str(x) for x in data["output_mapping"])
    valid_keys = {f.name for f in fields(V8ModelSpec)}
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return V8ModelSpec(**filtered)


def _reconstruct_x1_s20_spec(raw: Mapping[str, Any]):
    from anra_v5.elendril.v8x.contracts import X1ModelSpec

    data = dict(raw)
    if isinstance(data.get("base_spec"), Mapping):
        data["base_spec"] = _reconstruct_model_spec(data["base_spec"])
    if isinstance(data.get("output_mapping"), list):
        data["output_mapping"] = tuple(str(x) for x in data["output_mapping"])
    valid_keys = {f.name for f in fields(X1ModelSpec)}
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return X1ModelSpec(**filtered)


def _reconstruct_x1_spec(raw: Mapping[str, Any]):
    from .adapters.x1_rd2_adapter import X1RD2Spec

    valid_keys = {f.name for f in fields(X1RD2Spec)}
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return X1RD2Spec(**filtered)


_BUILTIN_BACKEND_IDS = ("v8", "x1_rd2", "x1_s20", "byte_prompt")


def _extract_arch_and_params(
    scheduler_payload: Mapping[str, Any],
) -> tuple[str, str, int | None, Any, ModelSpec | None]:
    meta = scheduler_payload.get("metadata", scheduler_payload)
    if not isinstance(meta, Mapping):
        meta = {}

    if isinstance(meta.get("backend_id"), str) and meta["backend_id"]:
        bid = str(meta["backend_id"])
        from .backend import get_backend

        be = None
        try:
            be = get_backend(bid)
        except (KeyError, ValueError):
            be = None
        if be is not None and callable(getattr(be, "extract_checkpoint_metadata", None)):
            extracted = be.extract_checkpoint_metadata(meta)  # type: ignore[attr-defined]
            if extracted is not None:
                return extracted
        if be is None and bid not in _BUILTIN_BACKEND_IDS:
            arch = str(meta.get("architecture", meta.get("method", "unknown")))
            pcount_raw = meta.get("parameter_count")
            pcount_val = int(pcount_raw) if isinstance(pcount_raw, (int, float)) else None
            return bid, arch, pcount_val, None, None

    if isinstance(meta.get("x1_model_spec"), Mapping):
        raw_x1 = meta["x1_model_spec"]
        if meta.get("schema") == "elendril-x1-s20-training-v1" or isinstance(raw_x1.get("base_spec"), Mapping):
            x1_s20_spec = _reconstruct_x1_s20_spec(raw_x1)
            prog = "X1-byte" if x1_s20_spec.architecture == "B0" else "X1-S20"
            return prog, x1_s20_spec.architecture, int(x1_s20_spec.total_parameters()), x1_s20_spec, x1_s20_spec.base_spec
        x1_spec = _reconstruct_x1_spec(raw_x1)
        return "X1-RD2", x1_spec.architecture, int(x1_spec.total_parameters()), x1_spec, None

    if isinstance(meta.get("v8_model_spec"), Mapping):
        v8_spec = _reconstruct_v8_spec(meta["v8_model_spec"])
        try:
            param_count = int(v8_spec.total_parameters())
        except Exception:
            param_count = None
        prog = "V8-byte" if v8_spec.architecture == "B0" else "V8-typed"
        return prog, v8_spec.architecture, param_count, v8_spec, v8_spec.base_spec

    for key in ("model_spec", "spec", "base_spec", "model"):
        if isinstance(meta.get(key), Mapping):
            spec = _reconstruct_model_spec(meta[key])
            prov = meta.get("provenance")
            if isinstance(prov, Mapping) and isinstance(prov.get("v8_job"), Mapping):
                v8_job = prov["v8_job"]
                if str(v8_job.get("arm", "")) == "B0":
                    max_seq = int(v8_job.get("max_sequence_length", spec.context_length))
                    v8_spec = build_v8_model_spec(
                        "B0", base_spec=spec, max_sequence_length=max_seq
                    )
                    return (
                        "V8-byte",
                        "B0",
                        int(v8_spec.total_parameters()),
                        v8_spec,
                        spec,
                    )
            try:
                param_count = int(spec.parameter_receipt().total)
            except Exception:
                param_count = None
            arch = str(meta.get("architecture", meta.get("method", spec.family)))
            prog = str(meta.get("schema", "Elendril-V5/V7"))
            return prog, arch, param_count, None, spec

    arch = str(meta.get("architecture", meta.get("method", "unknown")))
    return "unknown", arch, None, None, None


def _read_nearby_metrics(lineage_dir: Path) -> dict[str, Any]:
    for candidate_dir in (lineage_dir, lineage_dir.parent, lineage_dir.parent.parent):
        for fname in ("SCIENTIFIC_SUMMARY.json", "METRICS.json"):
            path = candidate_dir / fname
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, Mapping):
                        return dict(data)
                except Exception:
                    continue
    return {}


def _build_record_from_object_dir(
    store: CheckpointStore,
    obj_dir: Path,
    *,
    latest_sha: str | None,
    milestone_shas: set[str],
    nearby_metrics: Mapping[str, Any],
) -> CheckpointRecord | None:
    obj_fs = win_long_path(obj_dir)
    sha = obj_fs.name
    state_path = obj_fs / "training_state.json"
    sched_path = obj_fs / "scheduler.json"
    manifest_path = obj_fs / "manifest.json"
    if not (state_path.is_file() and sched_path.is_file() and manifest_path.is_file()):
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        sched = json.loads(sched_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if state.get("lineage_id") != store.lineage_id:
        return None

    ident = state.get("identities", {})
    prog, arch, pcount, _, _ = _extract_arch_and_params(sched)
    total_bytes = sum(int(comp.get("byte_size", 0)) for comp in manifest.get("components", []))
    return CheckpointRecord(
        checkpoint_sha256=sha,
        lineage_id=store.lineage_id,
        checkpoint_root=str(store.root),
        generation=int(state.get("generation", 0)),
        global_update=int(state.get("global_update", 0)),
        cumulative_tokens=int(state.get("cumulative_tokens", 0)),
        curriculum_phase=str(state.get("curriculum_phase", "unknown")),
        source_commit=str(ident.get("source_commit", "")),
        model_spec_sha256=str(ident.get("model_spec_sha256", "")),
        data_manifest_sha256=str(ident.get("data_manifest_sha256", "")),
        program_family=prog,
        architecture=arch,
        parameter_count=pcount,
        total_byte_size=total_bytes,
        is_latest=(sha == latest_sha),
        is_milestone=(sha in milestone_shas),
        parent_checkpoint_sha256=state.get("parent_checkpoint_sha256"),
        metrics=dict(nearby_metrics) if sha == latest_sha else {},
        metadata={
            "schema": manifest.get("schema"),
            "run_spec_sha256": ident.get("run_spec_sha256"),
            "object_dir": str(obj_dir),
        },
    )


def _safe_extract_members(
    zf: zipfile.ZipFile,
    members: Sequence[str],
    dest_dir: Path,
) -> None:
    """Extract specific ZIP members into dest_dir while rejecting path traversal."""

    dest_root = Path(os.path.abspath(_strip_win_long_prefix(dest_dir)))
    win_long_path(dest_root).mkdir(parents=True, exist_ok=True)
    for member in members:
        if member.endswith("/"):
            continue
        if "\\" in member:
            raise ValueError(f"unsafe archive member backslash in path: {member!r}")
        p = PurePosixPath(member)
        if p.is_absolute() or ".." in p.parts or any(part == "" for part in p.parts):
            raise ValueError(f"unsafe archive member path: {member!r}")
        target = Path(os.path.abspath(str(dest_root / Path(*p.parts))))
        if os.path.normcase(str(target)) != os.path.normcase(str(dest_root)) and os.path.commonpath(
            [os.path.normcase(str(dest_root)), os.path.normcase(str(target))]
        ) != os.path.normcase(str(dest_root)):
            raise ValueError(f"archive member escapes destination directory: {member!r}")
        target_fs = win_long_path(target)
        target_fs.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member, "r") as src, target_fs.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def _instantiate_checkpoint_bundle(
    *,
    sha: str,
    state: TrainingState,
    sched: Mapping[str, Any],
    weights: Mapping[str, Any],
    payload_keys: Sequence[str],
    mode: str,
    copy_enabled_override: bool | None,
    device: str,
) -> dict[str, Any]:
    """Build model + ObservablePolicy and load weights for frozen causal probing."""

    from anra_v5.elendril.v8x.contracts import X1ModelSpec
    from anra_v5.elendril.v8x.evaluation import X1S20ObservablePolicy
    from anra_v5.elendril.v8x.models import build_x1_s20_model
    from .adapters.x1_rd2_adapter import X1ObservablePolicy, X1RD2Spec, build_x1_model

    meta = sched.get("metadata", sched)
    if isinstance(meta, Mapping) and isinstance(meta.get("backend_id"), str) and meta["backend_id"]:
        bid = str(meta["backend_id"])
        from .backend import get_backend

        try:
            be = get_backend(bid)
        except (KeyError, ValueError) as exc:
            if bid not in _BUILTIN_BACKEND_IDS:
                raise ValueError(f"MISSING_BACKEND_PLUGIN:{bid}: set PLANTHIR_BACKEND_MODULES to register plugin") from exc
            be = None
        if be is not None and callable(getattr(be, "restore_checkpoint_bundle", None)):
            custom_res = be.restore_checkpoint_bundle(  # type: ignore[attr-defined]
                state=state,
                sched=sched,
                weights=weights,
                sha=sha,
                mode=mode,
                device=device,
                copy_enabled_override=copy_enabled_override,
            )
            if custom_res is not None:
                return custom_res

    prog, arch, pcount, backend_spec, base_spec = _extract_arch_and_params(sched)
    if isinstance(backend_spec, X1ModelSpec):
        v8_spec = None
        resolved_backend_id = "x1_s20"
        model = build_x1_s20_model(backend_spec, 0, torch_module=torch).to(torch.device(device))
        model.load_state_dict(weights, strict=True)
        model.eval()
        policy = X1S20ObservablePolicy(
            model,
            backend_spec,
            model_identity=f"{state.lineage_id}:{sha[:12]}",
            mode=mode,
            copy_enabled_override=copy_enabled_override,
        )
    elif isinstance(backend_spec, X1RD2Spec):
        resolved_backend_id = "x1_rd2"
        model = build_x1_model(backend_spec, 0).to(torch.device(device))
        model.load_state_dict(weights, strict=True)
        model.eval()
        policy: Any = X1ObservablePolicy(
            model,
            backend_spec,
            model_identity=f"{state.lineage_id}:{sha[:12]}",
            mode=mode,
        )
        v8_spec = None
    elif isinstance(backend_spec, V8ModelSpec) and backend_spec.architecture in ARCHITECTURES:
        v8_spec = backend_spec
        resolved_backend_id = "v8"
        model = build_v8_model(v8_spec, 0, torch_module=torch).to(torch.device(device))
        model.load_state_dict(weights, strict=True)
        model.eval()
        policy = V8ObservablePolicy(
            model,
            v8_spec,
            model_identity=f"{state.lineage_id}:{sha[:12]}",
            mode=mode,
            copy_enabled_override=copy_enabled_override,
        )
    elif base_spec is not None:
        v8_spec = None
        resolved_backend_id = str(meta.get("backend_id") or "v8") if isinstance(meta, Mapping) else "v8"
        model = initialize(base_spec, 0).to(torch.device(device))
        model.load_state_dict(weights, strict=True)
        model.eval()
        policy = LegacyByteObservablePolicy(
            model,
            base_spec,
            model_identity=f"{state.lineage_id}:{sha[:12]}",
            mode=mode,
            copy_enabled_override=copy_enabled_override,
            device=device,
        )
    else:
        raise ValueError(f"cannot reconstruct model spec from scheduler.json for {sha}")

    return {
        "checkpoint_sha256": sha,
        "lineage_id": state.lineage_id,
        "global_update": state.global_update,
        "cumulative_tokens": state.cumulative_tokens,
        "curriculum_phase": state.curriculum_phase,
        "backend_id": resolved_backend_id,
        "program_family": prog,
        "architecture": arch,
        "parameter_count": pcount,
        "state": state,
        "model": model,
        "policy": policy,
        "v8_spec": v8_spec,
        "x1_spec": backend_spec if isinstance(backend_spec, (X1RD2Spec, X1ModelSpec)) else None,
        "model_spec": base_spec or (backend_spec if isinstance(backend_spec, X1RD2Spec) else None),
        "scheduler": dict(sched),
        "payload_keys": sorted(payload_keys),
    }


def _restore_compact_fp16_object(
    obj_dir: Path,
    *,
    expected_lineage: str,
    expected_sha: str,
    mode: str,
    copy_enabled_override: bool | None,
    device: str,
) -> dict[str, Any]:
    """Verify manifest/state digests and load model_fp16.bin into FP32 model weights."""

    required_compact = (
        "training_state.json",
        "scheduler.json",
        "cursor.json",
        "ledger.json",
        "rng.bin",
    )
    obj_fs = win_long_path(obj_dir)
    manifest_path = obj_fs / "manifest.json"
    fp16_path = obj_fs / "model_fp16.bin"
    if not (manifest_path.is_file() and fp16_path.is_file()):
        raise ValueError(f"compact checkpoint object missing manifest.json or model_fp16.bin in {obj_dir}")

    manifest_bytes = manifest_path.read_bytes()
    if sha256(manifest_bytes).hexdigest() != expected_sha:
        raise ValueError(f"compact checkpoint manifest SHA-256 mismatch for {expected_sha}")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("lineage_id") != expected_lineage:
        raise ValueError("compact checkpoint lineage mismatch in manifest.json")

    comp_map = {str(item["name"]): item for item in manifest.get("components", [])}
    for req_name in required_compact:
        if req_name not in comp_map:
            raise ValueError(f"compact checkpoint manifest missing component: {req_name}")

    for comp_name, item in comp_map.items():
        comp_path = obj_fs / comp_name
        if comp_name in ("model.bin", "optimizer.bin") and not comp_path.exists():
            continue
        if not comp_path.is_file():
            raise ValueError(f"compact checkpoint component missing: {comp_name}")
        raw = comp_path.read_bytes()
        if len(raw) != int(item["byte_size"]) or sha256(raw).hexdigest() != str(item["sha256"]):
            raise ValueError(f"compact checkpoint component corrupted: {comp_name}")

    state = TrainingState.from_dict(manifest["state"])
    if state.lineage_id != expected_lineage:
        raise ValueError("compact checkpoint TrainingState lineage mismatch")
    if state.sha256() != manifest.get("state_sha256"):
        raise ValueError("compact checkpoint TrainingState SHA-256 mismatch")

    sched = json.loads((obj_fs / "scheduler.json").read_text(encoding="utf-8"))
    fp16_weights = _load(fp16_path.read_bytes())
    if not isinstance(fp16_weights, Mapping):
        raise ValueError("model_fp16.bin did not deserialize to a state_dict mapping")
    weights = {
        key: (val.float() if isinstance(val, torch.Tensor) and torch.is_floating_point(val) else val)
        for key, val in fp16_weights.items()
    }
    payload_keys = [p.name for p in obj_fs.iterdir() if p.is_file()]
    return _instantiate_checkpoint_bundle(
        sha=expected_sha,
        state=state,
        sched=sched,
        weights=weights,
        payload_keys=payload_keys,
        mode=mode,
        copy_enabled_override=copy_enabled_override,
        device=device,
    )


class CheckpointCatalog:
    """Discover, filter, diff, classify archives, and restore historical checkpoints for counterfactual probing."""

    def __init__(
        self,
        records: Sequence[CheckpointRecord] = (),
        *,
        archive_classifications: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self._records: list[CheckpointRecord] = list(records)
        self._archive_classifications: tuple[dict[str, Any], ...] = tuple(dict(a) for a in archive_classifications)

    @property
    def records(self) -> tuple[CheckpointRecord, ...]:
        return tuple(self._records)

    @property
    def archive_classifications(self) -> tuple[dict[str, Any], ...]:
        return self._archive_classifications

    @staticmethod
    def inspect_zip_archive(zip_path: Path | str) -> dict[str, Any]:
        """Classify a `.zip` bundle as WEIGHTS_ARCHIVE vs NO_WEIGHTS_ARCHIVE and inference_only vs exact_resume."""

        zp = Path(zip_path)
        lp = win_long_path(zp)
        if not lp.is_file():
            raise FileNotFoundError(f"zip archive not found: {zp}")

        h_zip = sha256()
        with lp.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h_zip.update(chunk)

        binary_suffixes = (".pt", ".pth", ".ckpt", ".safetensors")
        weight_bins = {"model.bin", "model_fp16.bin"}
        with zipfile.ZipFile(lp, "r") as zf:
            members = sorted(info.filename for info in zf.infolist() if not info.filename.endswith("/"))

        binary_members = [
            m
            for m in members
            if m.lower().endswith(binary_suffixes) or PurePosixPath(m.lower()).name in weight_bins
        ]
        has_optimizer = any(PurePosixPath(m.lower()).name == "optimizer.bin" for m in members)
        has_compaction = any(PurePosixPath(m.upper()).name == "COMPACTION_RECEIPT.JSON" for m in members)
        has_rng = any(PurePosixPath(m.lower()).name == "rng.bin" for m in members)
        has_cursor = any(PurePosixPath(m.lower()).name == "cursor.json" for m in members)
        has_bundle_manifest = any(PurePosixPath(m.upper()).name == "BUNDLE_MANIFEST.JSON" for m in members)

        has_weights = len(binary_members) > 0
        archive_class = "WEIGHTS_ARCHIVE" if has_weights else "NO_WEIGHTS_ARCHIVE"
        if not has_weights:
            ctype = "none"
            exact_capable = False
        elif has_optimizer and not has_compaction and ((has_rng and has_cursor) or any(PurePosixPath(m.lower()).name in weight_bins for m in binary_members)):
            ctype = "exact_resume"
            exact_capable = True
        else:
            ctype = "inference_only"
            exact_capable = False

        return {
            "schema": "anra-planthir-zip-classification-v1",
            "path": str(zp),
            "archive_name": zp.name,
            "byte_size": int(os.path.getsize(lp)),
            "archive_sha256": h_zip.hexdigest(),
            "archive_classification": archive_class,
            "checkpoint_type": ctype,
            "exact_resume_capable": exact_capable,
            "binary_member_count": len(binary_members),
            "binary_members": binary_members,
            "has_optimizer": has_optimizer,
            "has_compaction_receipt": has_compaction,
            "has_bundle_manifest": has_bundle_manifest,
            "member_count": len(members),
        }

    @classmethod
    def classify_archives(cls, paths: Sequence[Path | str]) -> list[dict[str, Any]]:
        """Discover and classify `.zip` archives under any mix of file and directory paths."""

        zip_paths: list[Path] = []
        seen: set[str] = set()
        for raw in paths:
            p = Path(raw)
            lp = win_long_path(p)
            if not lp.exists():
                continue
            if lp.is_file() and p.suffix.lower() == ".zip":
                norm = os.path.normcase(os.path.abspath(str(p)))
                if norm not in seen:
                    seen.add(norm)
                    zip_paths.append(p)
            elif lp.is_dir():
                for zcand in sorted(lp.rglob("*.zip")):
                    if zcand.is_file():
                        plain = Path(_strip_win_long_prefix(zcand))
                        norm = os.path.normcase(os.path.abspath(str(plain)))
                        if norm not in seen:
                            seen.add(norm)
                            zip_paths.append(plain)
        return [cls.inspect_zip_archive(zp) for zp in zip_paths]

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[Path | str],
        *,
        include_all_generations: bool = False,
    ) -> "CheckpointCatalog":
        """Build a unified `CheckpointCatalog` from checkpoint stores AND `.zip` archives under `paths`."""

        cat = cls.discover_checkpoints(paths, include_all_generations=include_all_generations)
        zips = cls.classify_archives(paths)
        return cls(cat.records, archive_classifications=zips)

    @staticmethod
    def inspect_pt_file(path: Path | str) -> dict[str, Any]:
        """Inspect a standalone `.pt` file (SHA-256, size, tensor counts, and Level-8 checkpoint type)."""

        from .archives import inspect_checkpoint_type

        p = Path(path)
        lp = win_long_path(p)
        if not lp.is_file():
            raise FileNotFoundError(f"checkpoint .pt file not found: {p}")
        h = sha256()
        with lp.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h.update(chunk)
        type_info = inspect_checkpoint_type(p)
        raw = torch.load(lp, map_location="cpu", weights_only=False)
        top_keys: list[str] = []
        state_dict_obj: Mapping[str, Any] = {}
        if isinstance(raw, Mapping):
            top_keys = sorted(str(k) for k in raw.keys())
            for cand_key in ("model_state_dict", "state_dict", "model"):
                if isinstance(raw.get(cand_key), Mapping):
                    state_dict_obj = raw[cand_key]
                    break
            if not state_dict_obj and all(isinstance(v, torch.Tensor) for v in raw.values()):
                state_dict_obj = raw
        tensor_count = sum(1 for v in state_dict_obj.values() if isinstance(v, torch.Tensor))
        param_numel = sum(int(v.numel()) for v in state_dict_obj.values() if isinstance(v, torch.Tensor))
        return {
            "schema": "anra-planthir-pt-inspection-v1",
            "path": str(p),
            "byte_size": int(os.path.getsize(lp)),
            "file_sha256": h.hexdigest(),
            "checkpoint_type": type_info["checkpoint_type"],
            "exact_resume_capable": type_info["exact_resume_capable"],
            "components": type_info["components"],
            "missing_exact_resume_components": type_info["missing_exact_resume_components"],
            "top_level_keys": top_keys,
            "tensor_count": tensor_count,
            "parameter_numel": param_numel,
            "architecture": raw.get("architecture") if isinstance(raw, Mapping) else None,
            "global_update": raw.get("global_update", raw.get("step")) if isinstance(raw, Mapping) else None,
        }

    @classmethod
    def discover_checkpoints(
        cls,
        roots: Sequence[Path | str],
        *,
        include_all_generations: bool = False,
    ) -> "CheckpointCatalog":
        """Scan root directories for CheckpointStore lineages and index committed checkpoints."""

        discovered: list[CheckpointRecord] = []
        seen_keys: set[tuple[str, str]] = set()
        lineage_dirs_seen: set[Path] = set()

        for raw_root in roots:
            root = win_long_path(raw_root)
            if not root.exists():
                continue
            for latest_path in sorted(root.rglob("LATEST")):
                if latest_path.is_file():
                    lineage_dirs_seen.add(Path(_strip_win_long_prefix(latest_path.parent)))
            for ms_path in sorted(root.rglob(MILESTONES_FILENAME)):
                if ms_path.is_file():
                    lineage_dirs_seen.add(Path(_strip_win_long_prefix(ms_path.parent)))

        for lineage_dir in sorted(lineage_dirs_seen):
            ldir_fs = win_long_path(lineage_dir)
            latest_file = ldir_fs / "LATEST"
            latest_sha: str | None = None
            if latest_file.is_file():
                cand = latest_file.read_text(encoding="ascii", errors="ignore").strip()
                if _is_sha256(cand):
                    latest_sha = cand

            milestone_shas: set[str] = set()
            ms_file = ldir_fs / MILESTONES_FILENAME
            if ms_file.is_file():
                try:
                    ms_doc = json.loads(ms_file.read_text(encoding="utf-8"))
                    milestone_shas = {
                        str(v) for v in ms_doc.get("milestones", {}).values() if _is_sha256(str(v))
                    }
                except Exception:
                    milestone_shas = set()

            probe_sha = latest_sha or (next(iter(milestone_shas)) if milestone_shas else None)
            store = _resolve_store_for_lineage_dir(lineage_dir, sample_sha=probe_sha)
            if store is None:
                continue

            nearby_metrics = _read_nearby_metrics(ldir_fs)
            target_shas: list[str]
            store_objs_fs = win_long_path(store.objects)
            if include_all_generations and store_objs_fs.is_dir():
                target_shas = [
                    child.name
                    for child in sorted(store_objs_fs.iterdir())
                    if child.is_dir() and _is_sha256(child.name)
                ]
            else:
                target_shas = sorted(({latest_sha} if latest_sha else set()) | milestone_shas)

            for sha in target_shas:
                key = (os.path.normcase(os.path.abspath(_strip_win_long_prefix(store.lineage_root))), sha)
                if key in seen_keys:
                    continue
                obj_dir = store.objects / sha
                if not win_long_path(obj_dir).is_dir():
                    continue
                rec = _build_record_from_object_dir(
                    store,
                    obj_dir,
                    latest_sha=latest_sha,
                    milestone_shas=milestone_shas,
                    nearby_metrics=nearby_metrics,
                )
                if rec is not None:
                    seen_keys.add(key)
                    discovered.append(rec)

        return cls(discovered)

    def bind_metrics(self, checkpoint_sha256: str, metrics: Mapping[str, Any]) -> None:
        updated: list[CheckpointRecord] = []
        for rec in self._records:
            if rec.checkpoint_sha256 == checkpoint_sha256:
                merged = dict(rec.metrics)
                merged.update(dict(metrics))
                updated.append(
                    CheckpointRecord(
                        **{**rec.to_dict(), "metrics": merged}
                    )
                )
            else:
                updated.append(rec)
        self._records = updated

    def query_compatible_checkpoints(
        self,
        *,
        architecture: str | None = None,
        program_family: str | None = None,
        curriculum_phase: str | None = None,
        min_global_update: int | None = None,
        max_parameter_count: int | None = None,
        only_latest: bool = False,
        only_milestones: bool = False,
    ) -> list[CheckpointRecord]:
        out: list[CheckpointRecord] = []
        for rec in self._records:
            if architecture is not None and rec.architecture != architecture:
                continue
            if program_family is not None and rec.program_family != program_family:
                continue
            if curriculum_phase is not None and rec.curriculum_phase != curriculum_phase:
                continue
            if min_global_update is not None and rec.global_update < min_global_update:
                continue
            if max_parameter_count is not None and rec.parameter_count is not None:
                if rec.parameter_count > max_parameter_count:
                    continue
            if only_latest and not rec.is_latest:
                continue
            if only_milestones and not rec.is_milestone:
                continue
            out.append(rec)
        return out

    @staticmethod
    def diff_checkpoints(
        rec_a: CheckpointRecord,
        rec_b: CheckpointRecord,
    ) -> dict[str, Any]:
        """Compare two checkpoints to expose controlled vs confounded experimental factors."""

        fields_to_compare = (
            "program_family",
            "architecture",
            "parameter_count",
            "curriculum_phase",
            "source_commit",
            "model_spec_sha256",
            "data_manifest_sha256",
            "global_update",
            "cumulative_tokens",
        )
        same: dict[str, Any] = {}
        changed: dict[str, tuple[Any, Any]] = {}
        for fname in fields_to_compare:
            va = getattr(rec_a, fname)
            vb = getattr(rec_b, fname)
            if va == vb:
                same[fname] = va
            else:
                changed[fname] = (va, vb)
        return {
            "checkpoint_a": rec_a.checkpoint_sha256,
            "checkpoint_b": rec_b.checkpoint_sha256,
            "held_constant": same,
            "changed_factors": changed,
            "single_architecture_contrast": (
                "architecture" in changed
                and "data_manifest_sha256" in same
                and "source_commit" in same
            ),
        }

    @staticmethod
    def load_checkpoint_for_causal_probing(
        target: CheckpointRecord | Path | str,
        *,
        lineage_id: str | None = None,
        checkpoint_sha256: str | None = None,
        mode: str = "raw",
        copy_enabled_override: bool | None = None,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """Verify SHA-256 inventory and restore a frozen checkpoint wrapped for causal diagnostics."""

        if isinstance(target, CheckpointRecord):
            store = CheckpointStore(Path(target.checkpoint_root), target.lineage_id)
            sha = checkpoint_sha256 or target.checkpoint_sha256
        else:
            root_path = Path(target)
            if lineage_id is None:
                # Caller may pass the lineage_root directory itself containing LATEST
                if (root_path / "LATEST").is_file() or (root_path / MILESTONES_FILENAME).is_file():
                    resolved = _resolve_store_for_lineage_dir(root_path, sample_sha=checkpoint_sha256)
                    if resolved is None:
                        raise ValueError(f"cannot resolve CheckpointStore from lineage directory: {root_path}")
                    store = resolved
                else:
                    raise ValueError("lineage_id is required when target is a checkpoint store root")
            else:
                store = CheckpointStore(root_path, lineage_id)
            sha = checkpoint_sha256 or store.latest_sha256()
            if sha is None:
                raise ValueError(f"no LATEST checkpoint committed for lineage {store.lineage_id}")

        state, payloads = store.restore(sha)
        sched = json.loads(payloads["scheduler.json"])
        weights = _load(payloads["model.bin"])
        return _instantiate_checkpoint_bundle(
            sha=sha,
            state=state,
            sched=sched,
            weights=weights,
            payload_keys=list(payloads.keys()),
            mode=mode,
            copy_enabled_override=copy_enabled_override,
            device=device,
        )

    @classmethod
    def load_from_result_zip(
        cls,
        result_zip: Path | str,
        *,
        experiment_id: str | None = None,
        lineage_id: str | None = None,
        expected_source_commit: str | None = None,
        mode: str = "raw",
        copy_enabled_override: bool | None = None,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """Load a frozen model + policy directly from a verified result.zip (full_embedded or compact_fp16)."""

        verified = verify_single_planthir_zip(
            result_zip, expected_source_commit=expected_source_commit
        )
        index_doc = verified["checkpoint_index"]
        entries = list(index_doc.get("entries", []))
        if index_doc.get("checkpoint_mode_in_result_zip") == "sidecar_only":
            raise ValueError("result.zip contains evidence only; restore checkpoint_full.zip with restore_full_checkpoint_zip")

        candidates = [
            entry
            for entry in entries
            if entry.get("checkpoint_prefix") and entry.get("latest_checkpoint_sha256")
        ]
        if experiment_id is not None:
            candidates = [e for e in candidates if e.get("experiment_id") == experiment_id]
        if lineage_id is not None:
            candidates = [e for e in candidates if e.get("lineage_id") == lineage_id]

        if not candidates:
            raise ValueError(
                f"no matching checkpoint entry in {result_zip!r} "
                f"(experiment_id={experiment_id!r}, lineage_id={lineage_id!r})"
            )

        unique_targets = {
            (str(e["lineage_id"]), str(e["latest_checkpoint_sha256"])) for e in candidates
        }
        if len(unique_targets) > 1:
            raise ValueError(
                f"ambiguous checkpoint selection ({len(unique_targets)} targets); "
                "specify experiment_id or lineage_id"
            )
        selected = candidates[0]
        checkpoint_prefix = str(selected["checkpoint_prefix"])
        sel_lineage = str(selected["lineage_id"])
        sel_sha = str(selected["latest_checkpoint_sha256"])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            with zipfile.ZipFile(result_zip, "r") as zf:
                ckpt_members = [
                    m
                    for m in zf.namelist()
                    if m.startswith(checkpoint_prefix) and not m.endswith("/")
                ]
                if not ckpt_members:
                    raise ValueError(
                        f"checkpoint files missing inside {result_zip!r} for prefix {checkpoint_prefix!r}"
                    )
                _safe_extract_members(zf, ckpt_members, tmp_root)

            obj_dir = tmp_root / "checkpoints" / sel_lineage / "objects" / sel_sha
            if not obj_dir.is_dir():
                raise ValueError(f"missing extracted checkpoint object directory for {sel_lineage}:{sel_sha}")

            if (obj_dir / "model.bin").is_file() and (obj_dir / "optimizer.bin").is_file():
                sub_catalog = cls.discover_checkpoints(
                    [tmp_root / "checkpoints"], include_all_generations=True
                )
                matched = [
                    rec
                    for rec in sub_catalog.records
                    if rec.lineage_id == sel_lineage and rec.checkpoint_sha256 == sel_sha
                ]
                if len(matched) != 1:
                    raise ValueError(
                        f"failed to discover extracted full checkpoint {sel_lineage}:{sel_sha}"
                    )
                bundle = cls.load_checkpoint_for_causal_probing(
                    matched[0],
                    mode=mode,
                    copy_enabled_override=copy_enabled_override,
                    device=device,
                )
                source_archive = "result.zip (full_embedded)"
            else:
                bundle = _restore_compact_fp16_object(
                    obj_dir,
                    expected_lineage=sel_lineage,
                    expected_sha=sel_sha,
                    mode=mode,
                    copy_enabled_override=copy_enabled_override,
                    device=device,
                )
                source_archive = "result.zip (compact_fp16)"

        bundle["source_archive"] = source_archive
        bundle["weights_lossy"] = source_archive.endswith("(compact_fp16)")
        bundle["resumable"] = source_archive.endswith("(full_embedded)")
        bundle["whole_checkpoint_embedded"] = bool(index_doc.get("whole_checkpoint_embedded", False))
        bundle["bundle_status"] = verified["final_status"].get("status")
        bundle["experiment_id"] = selected.get("experiment_id")
        return bundle

    @staticmethod
    def _validate_full_restore(dest: Path, verified: Mapping[str, Any]) -> None:
        checkpoints_root = dest / "checkpoints"
        expected = {
            (str(e["lineage_id"]), str(e["latest_checkpoint_sha256"]))
            for e in verified["checkpoint_index"].get("entries", [])
            if e.get("lineage_id") and e.get("latest_checkpoint_sha256")
        }
        for lineage, sha in expected:
            if not _is_sha256(sha) or Path(lineage).name != lineage or lineage in (".", ".."):
                raise ValueError("invalid checkpoint index target")
            store = CheckpointStore(checkpoints_root, lineage)
            if store.latest_sha256() != sha:
                raise ValueError(f"restored lineage LATEST mismatch: {lineage}")
            store.restore(sha)
        if checkpoints_root.is_dir():
            for ldir in checkpoints_root.iterdir():
                if ldir.is_dir():
                    store = CheckpointStore(checkpoints_root, ldir.name)
                    if store.latest_sha256() is None:
                        raise ValueError(f"restored lineage missing LATEST commit: {ldir.name}")
                    store.restore(store.latest_sha256())
                    if store.objects.is_dir():
                        for obj in store.objects.iterdir():
                            if obj.is_dir():
                                store.restore(obj.name)

    @classmethod
    def restore_full_checkpoint_zip(
        cls,
        full_zip: Path | str,
        dest_dir: Path | str,
        *,
        expected_source_commit: str | None = None,
    ) -> dict[str, Any]:
        """Verify and extract checkpoint_full.zip, validating full CheckpointStore restoration."""

        verified = verify_single_planthir_zip(
            full_zip, expected_source_commit=expected_source_commit
        )
        if verified["manifest"].get("kind") != "checkpoint_full":
            raise ValueError("archive is not a full checkpoint archive")
        dest = Path(dest_dir)
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise ValueError(f"restore destination must be absent or empty: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, ignore_cleanup_errors=True) as tmp:
            staged = Path(tmp) / "restore"
            with zipfile.ZipFile(full_zip, "r") as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
                _safe_extract_members(zf, members, staged)
            cls._validate_full_restore(staged, verified)
            if dest.exists():
                dest.rmdir()
            staged.rename(dest)

        checkpoints_root = dest / "checkpoints"
        checkpoints_root_fs = win_long_path(checkpoints_root)
        verified_lineages: list[dict[str, Any]] = []
        if checkpoints_root_fs.is_dir():
            for ldir in sorted(p for p in checkpoints_root_fs.iterdir() if p.is_dir()):
                if not ((ldir / "LATEST").is_file() or (ldir / MILESTONES_FILENAME).is_file()):
                    continue
                store = CheckpointStore(checkpoints_root, ldir.name)
                latest_sha = store.latest_sha256()
                if latest_sha is None:
                    raise ValueError(f"restored lineage missing LATEST commit: {ldir.name}")
                latest_state, _ = store.restore(latest_sha)
                object_count = 0
                objs_fs = win_long_path(store.objects)
                if objs_fs.is_dir():
                    for obj in sorted(objs_fs.iterdir()):
                        if obj.is_dir():
                            store.restore(obj.name)
                            object_count += 1
                verified_lineages.append({
                    "lineage_id": ldir.name,
                    "latest_checkpoint_sha256": latest_sha,
                    "global_update": int(latest_state.global_update),
                    "object_count": object_count,
                    "restored": True,
                })

        catalog = (
            cls.discover_checkpoints([checkpoints_root], include_all_generations=True)
            if checkpoints_root.is_dir()
            else cls(())
        )
        return {
            "verified": True,
            "dest_dir": str(dest),
            "checkpoints_root": str(checkpoints_root),
            "catalog": catalog,
            "verified_lineages": verified_lineages,
            "checkpoint_count": len(verified_lineages),
            "manifest_sha256": verified["manifest"]["manifest_sha256"],
        }


_LEGACY_BYTE_AP_SYMBOLS = tuple("ABCDEFGHIJKLMNOP")


class LegacyByteObservablePolicy:
    """ObservablePolicy adapter for legacy `v5_model.core.Core` / `V6Trainer` / `Y1Trainer` checkpoints."""

    policy_id = "planthir-legacy-byte-policy-v1"

    def __init__(
        self,
        model: Any,
        model_spec: ModelSpec,
        *,
        model_identity: str = "legacy-byte-model",
        mode: str = "raw",
        copy_enabled_override: bool | None = None,
        device: str = "cpu",
        max_new_tokens: int = 3,
    ) -> None:
        self.model = model
        self.model_spec = model_spec
        self.model_identity = str(model_identity)
        self.mode = str(mode)
        self.copy_enabled_override = copy_enabled_override
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.tokenizer = UTF8 if int(model_spec.vocabulary_size) == int(UTF8.vocabulary_size) else LEGACY
        self.backend = NeuralBackend(
            model,
            BackendIdentity(
                model_spec.sha256(),
                self.tokenizer.identity,
                model_spec.vocabulary_size,
                model_spec.context_length,
            ),
            pad_id=self.tokenizer.pad_id,
            bos_id=self.tokenizer.bos_id,
            eos_id=self.tokenizer.eos_id,
        )
        self._ans_delim = UTF8.special(SpecialToken.ANSWER) if self.tokenizer is UTF8 else None

    def _frame_prompt_tokens(self, obs: UniversalObservation) -> tuple[int, ...]:
        if isinstance(obs.metadata, Mapping) and obs.metadata.get("prompt_tokens") is not None:
            seq = [int(t) for t in obs.metadata["prompt_tokens"]]
        else:
            seq = [int(self.tokenizer.bos_id), *[int(t) for t in self.tokenizer.encode(obs.rendered_text)]]
        if not seq or seq[0] != self.tokenizer.bos_id:
            seq = [self.tokenizer.bos_id, *seq]
        if self._ans_delim is not None and seq[-1] != self._ans_delim:
            seq.append(self._ans_delim)
        if len(seq) > self.model_spec.context_length:
            # Keep BOS prefix and tail window if oversized for probe safety
            keep = self.model_spec.context_length - 1
            seq = [self.tokenizer.bos_id, *seq[-keep:]]
        return tuple(seq)

    def _decode_emitted_action(self, content_tokens: Sequence[int]) -> tuple[str, str | None]:
        if not content_tokens:
            return ("ABSTAIN", None)
        text, valid = self.tokenizer.decode_lossy(content_tokens, strip_special=True)
        if not valid or not text:
            return ("ABSTAIN", None)
        if text == "Q":
            return ("QUERY", None)
        if text == "R":
            return ("RETRIEVE", None)
        if text == "!":
            return ("ABSTAIN", None)
        return ("ANSWER", text)

    def _action_distribution(self, first_logits: torch.Tensor) -> dict[str, float]:
        probs = F.softmax(first_logits.float(), dim=-1)
        if self.tokenizer is UTF8:
            dist = {
                f"ANSWER:{sym}": float(probs[int(UTF8.encode(sym)[0])].item())
                for sym in _LEGACY_BYTE_AP_SYMBOLS
            }
            dist["QUERY:Q"] = float(probs[int(UTF8.encode("Q")[0])].item())
            dist["RETRIEVE:R"] = float(probs[int(UTF8.encode("R")[0])].item())
            dist["ABSTAIN:!"] = float(probs[int(UTF8.encode("!")[0])].item())
            return dist
        return {
            "EOS": float(probs[self.tokenizer.eos_id].item()),
            "TOP1": float(probs.max().item()),
        }

    def propose_with_telemetry(self, obs: UniversalObservation) -> UniversalAction:
        prompt_seq = list(self._frame_prompt_tokens(obs))
        cur_seq = list(prompt_seq)
        stop_ids = {self.tokenizer.eos_id, self.tokenizer.pad_id, self.tokenizer.bos_id}
        if self._ans_delim is not None:
            stop_ids.add(self._ans_delim)

        dev = self.backend.device
        was_training = bool(self.model.training)
        self.model.eval()
        emitted: list[int] = []
        first_logits: torch.Tensor | None = None
        try:
            with torch.inference_mode():
                for step in range(self.max_new_tokens):
                    t_in = torch.tensor([cur_seq], device=dev, dtype=torch.int64)
                    step_logits = self.backend.logits(t_in, torch.zeros_like(t_in))[0, -1].detach().cpu().float()
                    if step == 0:
                        first_logits = step_logits
                    next_tok = int(torch.argmax(step_logits).item())
                    emitted.append(next_tok)
                    if next_tok in stop_ids or len(cur_seq) >= self.model_spec.context_length:
                        break
                    cur_seq.append(next_tok)
        finally:
            self.model.train(was_training)

        assert first_logits is not None
        content_tokens = [tok for tok in emitted if tok not in stop_ids]
        op, arg = self._decode_emitted_action(content_tokens)
        probs = F.softmax(first_logits, dim=-1)
        lead_tok = emitted[0] if emitted else self.tokenizer.eos_id
        lp = float(torch.log(probs[lead_tok].clamp_min(1e-8)).item())
        return UniversalAction(
            operation=op,
            argument=arg,
            log_probability=lp,
            action_distribution=self._action_distribution(first_logits),
            mode=self.mode,
            raw_operation=op,
            raw_argument=arg,
            metadata={
                "raw_tokens": emitted,
                "first_logits": [float(v) for v in first_logits.tolist()],
            },
        )

    def reset_episode(self) -> None:
        """Reset episode state between worlds (stateless byte prompt wrapper)."""
        return None

    def propose_batch(self, obs_batch: Sequence[UniversalObservation]) -> list[UniversalAction]:
        return [self.propose_with_telemetry(obs) for obs in obs_batch]

    def extract_representations(self, obs_batch: Sequence[UniversalObservation]) -> dict[str, torch.Tensor]:
        if not obs_batch:
            return {"decision_hidden": torch.zeros((0, self.model_spec.vocabulary_size), dtype=torch.float32)}
        seqs = [self._frame_prompt_tokens(obs) for obs in obs_batch]
        max_len = max(len(s) for s in seqs)
        pad_id = self.tokenizer.pad_id
        dev = self.backend.device
        tokens_rows = [list(s) + [pad_id] * (max_len - len(s)) for s in seqs]
        seg_rows = [[0] * len(s) + [-1] * (max_len - len(s)) for s in seqs]
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            with torch.inference_mode():
                tok_t = torch.tensor(tokens_rows, device=dev, dtype=torch.int64)
                seg_t = torch.tensor(seg_rows, device=dev, dtype=torch.int64)
                logits_all = self.backend.logits(tok_t, seg_t)
                reps = torch.stack([logits_all[i, len(s) - 1, :] for i, s in enumerate(seqs)], dim=0).detach().cpu()
        finally:
            self.model.train(was_training)
        return {"decision_hidden": reps}


def locate_checkpoint_store_root(
    checkpoint_root_or_zip: Path | str,
    temp_extract_dir: Path | str | None = None,
    *,
    expected_lineages: Sequence[str] = (),
) -> Path | None:
    """Resolve either an unpacked CheckpointStore root or a `.zip` containing `checkpoints/`."""
    target = Path(checkpoint_root_or_zip)
    if not target.exists():
        return None
    expected_set = [str(x) for x in expected_lineages]

    if target.is_file() and target.suffix.lower() == ".zip":
        if temp_extract_dir is None:
            raise ValueError("temp_extract_dir is required when locating checkpoints inside a .zip archive")
        ext_root = Path(temp_extract_dir)
        with zipfile.ZipFile(target, "r") as zf:
            cp_members = [m for m in zf.namelist() if m.startswith("checkpoints/") and not m.endswith("/")]
            if not cp_members:
                return None
            _safe_extract_members(zf, cp_members, ext_root)
        return ext_root / "checkpoints"

    if target.is_dir():
        if (target / "LATEST").is_file() or (target / MILESTONES_FILENAME).is_file():
            return target.parent
        if (target / "checkpoints").is_dir():
            return target / "checkpoints"
        if any(p.is_dir() and ((p / "LATEST").is_file() or (p / MILESTONES_FILENAME).is_file()) for p in target.iterdir()):
            return target
        if expected_set and any((target / lin).is_dir() for lin in expected_set):
            return target
        for cand in sorted(target.rglob("*.zip")):
            if cand.is_file():
                try:
                    with zipfile.ZipFile(cand, "r") as zf:
                        if any(m.startswith("checkpoints/") for m in zf.namelist()):
                            return locate_checkpoint_store_root(
                                cand, temp_extract_dir=temp_extract_dir, expected_lineages=expected_set
                            )
                except Exception:
                    continue
        for cand_dir in sorted(target.rglob("checkpoints")):
            if cand_dir.is_dir():
                return cand_dir
    return None


def load_legacy_byte_checkpoint(
    checkpoint_root_or_zip: Path | str,
    *,
    lineage_id: str,
    checkpoint_sha256: str | None = None,
    mode: str = "raw",
    device: str = "cpu",
) -> dict[str, Any]:
    """One-call loader restoring a verified legacy V6/Y1/byte checkpoint wrapped with LegacyByteObservablePolicy."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store_root = locate_checkpoint_store_root(
            checkpoint_root_or_zip,
            temp_extract_dir=Path(tmp),
            expected_lineages=(lineage_id,),
        )
        if store_root is None or not store_root.is_dir():
            raise FileNotFoundError(f"no CheckpointStore root found inside {checkpoint_root_or_zip!r}")
        return CheckpointCatalog.load_checkpoint_for_causal_probing(
            store_root,
            lineage_id=lineage_id,
            checkpoint_sha256=checkpoint_sha256,
            mode=mode,
            device=device,
        )


def build_deterministic_retraining_recipe(
    missing_lineages: Sequence[str],
    *,
    original_source_commit: str = "",
    original_protocol_sha256: str = "",
    command_template: str = "",
    hyperparameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce an explicit, non-forged deterministic retraining recipe when full weights are absent."""
    return {
        "schema": "anra-planthir-retraining-recipe-v1",
        "status": "REQUIRES_FRESH_IDENTITY_AND_OWNER_COMPUTE_APPROVAL",
        "note": (
            "SUMMARY and EVIDENCE archives do not contain model weights. Recreating missing lineages "
            "requires a fresh run identity and explicit owner GPU authorization."
        ),
        "original_source_commit": str(original_source_commit),
        "original_protocol_sha256": str(original_protocol_sha256),
        "missing_lineages": [str(x) for x in missing_lineages],
        "recreation_command_template": str(command_template),
        "hyperparameters": dict(hyperparameters or {}),
    }


def _torch_load_cpu(path: Path) -> Any:
    lp = win_long_path(path)
    try:
        return torch.load(lp, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(lp, map_location="cpu")


def save_exact_checkpoint_with_providers(
    ckpt_dir: Path | str,
    *,
    model_state: Mapping[str, Any],
    optimizer_state: Mapping[str, Any],
    rng_state: Mapping[str, Any],
    stream_cursor: Any,
    scaler_state: Mapping[str, Any] | None = None,
    state_providers: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save exact training state plus named custom state providers with per-provider SHA-256 verification."""

    root = Path(ckpt_dir)
    win_long_path(root).mkdir(parents=True, exist_ok=True)
    prov_dir = root / "providers"
    win_long_path(prov_dir).mkdir(parents=True, exist_ok=True)

    core_path = root / "exact_core_state.pt"
    core_payload = {
        "model_state": dict(model_state),
        "optimizer_state": dict(optimizer_state),
        "rng_state": dict(rng_state),
        "stream_cursor": stream_cursor,
        "scaler_state": dict(scaler_state) if scaler_state is not None else None,
        "metadata": dict(metadata or {}),
    }
    torch.save(core_payload, win_long_path(core_path))
    core_sha = sha256(win_long_path(core_path).read_bytes()).hexdigest()

    provider_manifest: dict[str, dict[str, Any]] = {}
    for raw_name, prov in sorted((state_providers or {}).items()):
        name = str(raw_name).strip()
        if not name:
            raise ValueError("State provider name must be non-empty")
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        state_val = prov.state_dict() if hasattr(prov, "state_dict") and callable(prov.state_dict) else (prov() if callable(prov) else prov)
        p_file = prov_dir / f"{safe_name}.pt"
        torch.save(state_val, win_long_path(p_file))
        p_sha = sha256(win_long_path(p_file).read_bytes()).hexdigest()
        provider_manifest[name] = {
            "provider_name": name,
            "file": f"providers/{safe_name}.pt",
            "sha256": p_sha,
            "byte_size": int(win_long_path(p_file).stat().st_size),
        }

    manifest = {
        "schema": "anra-planthir-checkpoint-providers-v1",
        "core_file": "exact_core_state.pt",
        "core_sha256": core_sha,
        "providers": provider_manifest,
        "metadata": dict(metadata or {}),
    }
    write_json_safe(root / "CHECKPOINT_PROVIDERS_MANIFEST.json", manifest, indent=2, atomic=True)
    return manifest


def restore_exact_checkpoint_with_providers(
    ckpt_dir: Path | str,
    *,
    state_providers: Mapping[str, Any] | None = None,
    require_all_providers: bool = True,
) -> dict[str, Any]:
    """Restore core state + verified named custom state providers, failing closed on missing or tampered state."""

    root = Path(ckpt_dir)
    man_path = win_long_path(root / "CHECKPOINT_PROVIDERS_MANIFEST.json")
    if not man_path.is_file():
        raise FileNotFoundError(f"CHECKPOINT_PROVIDERS_MANIFEST.json missing in {root}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    core_path = win_long_path(root / str(manifest.get("core_file", "exact_core_state.pt")))
    if not core_path.is_file():
        raise FileNotFoundError(f"MISSING_CORE_STATE_FILE:{core_path}")
    actual_core_sha = sha256(core_path.read_bytes()).hexdigest()
    if actual_core_sha != str(manifest.get("core_sha256", "")):
        raise ValueError(
            f"CORE_STATE_SHA256_MISMATCH:expected={manifest.get('core_sha256')}:actual={actual_core_sha}"
        )
    core_payload = dict(_torch_load_cpu(core_path))

    declared_providers = dict(manifest.get("providers", {}))
    restored_provider_states: dict[str, Any] = {}
    targets = dict(state_providers or {})

    if require_all_providers:
        missing_targets = sorted(set(declared_providers) - set(targets))
        if missing_targets:
            raise ValueError(f"MISSING_STATE_PROVIDER:{missing_targets}")

    for name, info in sorted(declared_providers.items()):
        p_file = win_long_path(root / str(info["file"]))
        if not p_file.is_file():
            raise FileNotFoundError(f"MISSING_PROVIDER_STATE_FILE:{name}:{p_file}")
        act_sha = sha256(p_file.read_bytes()).hexdigest()
        if act_sha != str(info["sha256"]):
            raise ValueError(
                f"STATE_PROVIDER_SHA256_MISMATCH:{name}:expected={info['sha256']}:actual={act_sha}"
            )
        loaded_val = _torch_load_cpu(p_file)
        restored_provider_states[name] = loaded_val
        if name in targets and hasattr(targets[name], "load_state_dict") and callable(targets[name].load_state_dict):
            targets[name].load_state_dict(loaded_val)

    return {
        "schema": "anra-planthir-restored-providers-v1",
        "verified": True,
        "core_sha256": actual_core_sha,
        "core_state": core_payload,
        "provider_states": restored_provider_states,
        "restored_providers": sorted(restored_provider_states),
    }


__all__ = [
    "CheckpointCatalog",
    "CheckpointRecord",
    "LegacyByteObservablePolicy",
    "build_deterministic_retraining_recipe",
    "load_legacy_byte_checkpoint",
    "locate_checkpoint_store_root",
    "restore_exact_checkpoint_with_providers",
    "save_exact_checkpoint_with_providers",
]
