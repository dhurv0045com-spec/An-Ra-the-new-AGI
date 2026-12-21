"""Universal checkpoint handoff bundle (EVALUATION_HANDOFF_MANIFEST.json) & cross-branch loader."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch

from gauntlet.contracts import serialize_json
from gauntlet.v4.io_contract import (
    HANDOFF_MANIFEST_SCHEMA,
    AdapterContractError,
    IOContract,
    LiveModelAdapter,
    resolve_device,
)


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def validate_handoff_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Validate required fields and types on EVALUATION_HANDOFF_MANIFEST.json."""
    errors: list[str] = []
    if manifest.get("schema") != HANDOFF_MANIFEST_SCHEMA:
        errors.append(f"Expected schema {HANDOFF_MANIFEST_SCHEMA!r}, got {manifest.get('schema')!r}")
    for key in ("model_id", "architecture_id", "source_commit_sha", "checkpoint_file", "checkpoint_sha256", "io_contract", "loader"):
        if not manifest.get(key):
            errors.append(f"Missing required field {key!r}")
    if isinstance(manifest.get("io_contract"), Mapping):
        try:
            IOContract.from_dict(manifest["io_contract"])
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"Invalid io_contract: {exc}")
    loader = manifest.get("loader")
    if isinstance(loader, Mapping):
        ep = str(loader.get("entrypoint", ""))
        if ":" not in ep:
            errors.append("loader.entrypoint must use 'module.path:callable_name' format")
    elif loader is not None:
        errors.append("loader must be a JSON object")
    return errors


def write_handoff_bundle(
    out_path: str | Path,
    *,
    model_id: str,
    architecture_id: str,
    source_commit_sha: str,
    checkpoint_path: str | Path,
    io_contract: IOContract,
    loader_entrypoint: str,
    init_kwargs: Mapping[str, Any] | None = None,
    training_metadata: Mapping[str, Any] | None = None,
    snapshot_files: Sequence[str | Path] = (),
    as_zip: bool = False,
) -> Path:
    """Create a self-contained directory or .zip bundle governed by EVALUATION_HANDOFF_MANIFEST.json."""
    ckpt_src = Path(checkpoint_path)
    if not ckpt_src.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_src}")
    ckpt_sha = file_sha256(ckpt_src)
    ckpt_name = "checkpoint" + (ckpt_src.suffix or ".pt")

    out_p = Path(out_path)
    stage_dir = Path(tempfile.mkdtemp(prefix="gauntlet_bundle_")) if as_zip else out_p
    stage_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ckpt_src, stage_dir / ckpt_name)
    snap_rel = None
    if snapshot_files:
        snap_dir = stage_dir / "model_snapshot"
        snap_dir.mkdir(parents=True, exist_ok=True)
        for sf in snapshot_files:
            sf_p = Path(sf)
            shutil.copy2(sf_p, snap_dir / sf_p.name)
        snap_rel = "model_snapshot"

    manifest = {
        "schema": HANDOFF_MANIFEST_SCHEMA,
        "model_id": str(model_id),
        "architecture_id": str(architecture_id),
        "source_commit_sha": str(source_commit_sha),
        "checkpoint_file": ckpt_name,
        "checkpoint_sha256": ckpt_sha,
        "io_contract": io_contract.to_dict(),
        "loader": {
            "entrypoint": str(loader_entrypoint),
            "snapshot_dir": snap_rel,
            "init_kwargs": dict(init_kwargs or {}),
        },
        "training_metadata": dict(training_metadata or {}),
    }
    (stage_dir / "EVALUATION_HANDOFF_MANIFEST.json").write_text(serialize_json(manifest), encoding="utf-8")

    if not as_zip:
        return stage_dir / "EVALUATION_HANDOFF_MANIFEST.json"

    out_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(out_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(stage_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, item.relative_to(stage_dir).as_posix())
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return out_p


def _import_entrypoint(entrypoint: str, snapshot_dir: Path | None) -> Any:
    import importlib.util

    mod_name, _, attr_name = entrypoint.partition(":")
    try:
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    except Exception as orig_exc:
        if snapshot_dir is not None and snapshot_dir.is_dir():
            short_mod = mod_name.rsplit(".", 1)[-1]
            cand_file = snapshot_dir / f"{short_mod}.py"
            if cand_file.is_file():
                try:
                    spec = importlib.util.spec_from_file_location(f"_gauntlet_snap_{short_mod}_{abs(hash(str(cand_file)))}", cand_file)
                    if spec is not None and spec.loader is not None:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        return getattr(mod, attr_name)
                except Exception as snap_exc:
                    raise AdapterContractError(
                        "ENTRYPOINT_IMPORT_FAILED",
                        f"Failed importing {entrypoint!r} from snapshot {cand_file.name}: {snap_exc}",
                        probe_name="bundle_loader",
                    ) from snap_exc
        raise AdapterContractError(
            "ENTRYPOINT_IMPORT_FAILED",
            f"Failed importing {entrypoint!r}: {orig_exc}",
            probe_name="bundle_loader",
        ) from orig_exc


def load_handoff_bundle(
    bundle_path: str | Path,
    *,
    device: str = "auto",
    batch_size: int = 32,
) -> LiveModelAdapter:
    """Load any directory or .zip bundle via EVALUATION_HANDOFF_MANIFEST.json into a LiveModelAdapter."""
    bp = Path(bundle_path)
    tmp_extract: Path | None = None
    if bp.is_file() and bp.suffix.lower() == ".zip":
        tmp_extract = Path(tempfile.mkdtemp(prefix="gauntlet_unzip_"))
        try:
            base_resolved = tmp_extract.resolve()
            with zipfile.ZipFile(bp, "r") as zf:
                for member in zf.infolist():
                    dest = (tmp_extract / member.filename).resolve()
                    if dest != base_resolved and base_resolved not in dest.parents:
                        raise AdapterContractError(
                            "ZIP_PATH_TRAVERSAL",
                            f"Refusing unsafe zip member path: {member.filename!r}",
                            probe_name="bundle_loader",
                        )
                zf.extractall(tmp_extract)
            root = tmp_extract
        except Exception:
            shutil.rmtree(tmp_extract, ignore_errors=True)
            raise
    elif bp.is_file() and bp.name == "EVALUATION_HANDOFF_MANIFEST.json":
        root = bp.parent
    elif bp.is_dir():
        root = bp
    else:
        raise AdapterContractError("BUNDLE_NOT_FOUND", f"Unsupported bundle path: {bp}", probe_name="bundle_loader")

    manifest_path = root / "EVALUATION_HANDOFF_MANIFEST.json"
    if not manifest_path.is_file():
        raise AdapterContractError("MANIFEST_MISSING", f"Missing EVALUATION_HANDOFF_MANIFEST.json in {root}", probe_name="bundle_loader")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errs = validate_handoff_manifest(manifest)
    if errs:
        raise AdapterContractError("INVALID_HANDOFF_MANIFEST", "; ".join(errs), probe_name="bundle_loader")

    ckpt_path = root / str(manifest["checkpoint_file"])
    if not ckpt_path.is_file():
        raise AdapterContractError("CHECKPOINT_MISSING", f"Missing checkpoint {ckpt_path.name}", probe_name="bundle_loader")
    actual_sha = file_sha256(ckpt_path)
    if actual_sha != str(manifest["checkpoint_sha256"]):
        raise AdapterContractError(
            "CHECKPOINT_SHA_MISMATCH",
            f"Expected sha256 {manifest['checkpoint_sha256']}, got {actual_sha}",
            probe_name="bundle_loader",
        )

    io_contract = IOContract.from_dict(manifest["io_contract"])
    loader_info = dict(manifest["loader"])
    snap_rel = loader_info.get("snapshot_dir")
    snap_dir = (root / str(snap_rel)) if snap_rel else None
    entrypoint = _import_entrypoint(str(loader_info["entrypoint"]), snap_dir)

    target_dev = resolve_device(device)
    init_kwargs = dict(loader_info.get("init_kwargs") or {})
    loaded = entrypoint(checkpoint_path=ckpt_path, device=str(target_dev), io_contract=io_contract, **init_kwargs)

    if isinstance(loaded, LiveModelAdapter):
        return loaded
    if isinstance(loaded, torch.nn.Module):
        loaded = loaded.to(target_dev)
        return LiveModelAdapter(
            model_id=str(manifest["model_id"]),
            architecture_id=str(manifest["architecture_id"]),
            io_contract=io_contract,
            module=loaded,
            device=target_dev,
            batch_size=batch_size,
            training_metadata=manifest.get("training_metadata"),
        )
    if isinstance(loaded, Mapping) and "module" in loaded:
        mod = loaded["module"]
        if isinstance(mod, torch.nn.Module):
            mod = mod.to(target_dev)
        return LiveModelAdapter(
            model_id=str(manifest["model_id"]),
            architecture_id=str(manifest["architecture_id"]),
            io_contract=io_contract,
            module=mod,
            device=target_dev,
            batch_size=batch_size,
            generate_fn=loaded.get("generate_fn"),
            score_choices_fn=loaded.get("score_choices_fn"),
            predict_actions_fn=loaded.get("predict_actions_fn"),
            predict_numeric_fn=loaded.get("predict_numeric_fn"),
            forward_logits_fn=loaded.get("forward_logits_fn"),
            ablate_fn=loaded.get("ablate_fn"),
            stopping_diag_fn=loaded.get("stopping_diag_fn"),
            training_metadata=manifest.get("training_metadata"),
        )
    raise AdapterContractError(
        "INVALID_LOADER_RETURN",
        f"Entrypoint returned {type(loaded).__name__}; expected LiveModelAdapter, nn.Module, or dict hooks",
        probe_name="bundle_loader",
    )
