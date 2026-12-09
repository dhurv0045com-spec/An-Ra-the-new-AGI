"""Historical checkpoint auto-discovery, deduplication & frozen T2 screening for X9A."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

from anra_v5.palantiri import CheckpointCatalog, sanitize_for_json
from experiments.x8.data import build_x8_split_catalog
from experiments.x8.gauntlet import _evaluate_gold_logp_and_exact
from experiments.x8.models import build_x8_model

KNOWN_HISTORICAL_SOURCES: tuple[str, ...] = (
    "ELENDRIL_V8_X8A_KAGGLE_T4X2",
    "ELENDRIL_V8_X8B_KAGGLE_T4X2",
    "ELENDRIL_V8_X6_FULL.zip",
    "X7_ALL_OUTPUTS.zip",
    "ELENDRIL_V8_X7_KAGGLE_T4X288937eff1c",
    "ELENDRIL_V8_X2_KAGGLE_T4X2",
    "ELENDRIL_V715_S20_KAGGLE_T4X2",
    "ELENDRIL_V7_KAGGLE_T4X2",
    "ELENDRIL_V6_KAGGLE_T4X2",
)

WEIGHT_EXTENSIONS = {".pt", ".pth", ".safetensors", ".ckpt"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def discover_and_inventory_historical_inputs(input_root: str | Path) -> dict[str, Any]:
    """Scan `/kaggle/input` recursively, deduplicate by SHA-256, and distinguish weights vs receipts-only."""
    root = Path(input_root)
    if not root.exists():
        return {
            "input_root": str(root),
            "exists": False,
            "unique_weight_files": [],
            "archives": [],
            "receipts": [],
            "palantiri_catalog_count": 0,
            "missing_known_sources": list(KNOWN_HISTORICAL_SOURCES),
        }

    # Leverage Palantiri Level-8 CheckpointCatalog as well as deep weight/archive classification
    try:
        catalog = CheckpointCatalog.from_paths([root])
        catalog_count = len(getattr(catalog, "records", ()))
    except Exception:
        catalog_count = 0

    seen_weight_shas: dict[str, str] = {}
    unique_weights: list[dict[str, Any]] = []
    seen_zip_shas: dict[str, str] = {}
    archives: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in WEIGHT_EXTENSIONS:
            sha = _sha256_file(p)
            if sha in seen_weight_shas:
                continue
            seen_weight_shas[sha] = str(p)
            # Check nearby receipt.json to classify exact_resume vs inference_only
            rec_path = p.parent / "receipt.json"
            rec = {}
            if rec_path.is_file():
                try:
                    rec = json.loads(rec_path.read_text(encoding="utf-8"))
                except Exception:
                    rec = {}
            spec = rec.get("spec", {}) if isinstance(rec, dict) else {}
            unique_weights.append(
                {
                    "path": str(p),
                    "sha256": sha,
                    "bytes": p.stat().st_size,
                    "job_id": rec.get("job_id") or p.parent.name,
                    "architecture": spec.get("architecture", rec.get("architecture", "unknown")),
                    "scale": spec.get("scale", rec.get("scale", "unknown")),
                    "source_commit": rec.get("source_commit", "unknown"),
                    "objective": spec.get("objective", "unknown"),
                    "checkpoint_class": "weights_on_disk",
                }
            )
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
                        "bytes": p.stat().st_size,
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
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
                receipts.append(
                    {
                        "job_id": r.get("job_id"),
                        "status": r.get("status"),
                        "source_commit": r.get("source_commit"),
                        "architecture": r.get("spec", {}).get("architecture"),
                        "scale": r.get("spec", {}).get("scale"),
                    }
                )
            except Exception:
                pass

    joined_paths = " ".join([w["path"] for w in unique_weights] + [a["path"] for a in archives]).lower()
    missing = [s for s in KNOWN_HISTORICAL_SOURCES if s.lower().replace(".zip", "") not in joined_paths]

    return sanitize_for_json(
        {
            "schema": "anra-x9-historical-inventory-v1",
            "input_root": str(root),
            "exists": True,
            "palantiri_catalog_count": catalog_count,
            "unique_weight_files": unique_weights,
            "archives": archives,
            "receipts_count": len(receipts),
            "missing_known_sources": missing,
        }
    )


def screen_compatible_x8_checkpoints(
    inventory: dict[str, Any],
    *,
    max_to_screen: int = 12,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Run cheap frozen T2 screening on compatible recovered X8 weight binaries without retraining."""
    import torch

    dev_cases = build_x8_split_catalog(per_split=12, seed=80801)["dev"]
    screened: list[dict[str, Any]] = []
    for item in inventory.get("unique_weight_files", []):
        if len(screened) >= max_to_screen:
            break
        arch = item.get("architecture", "unknown")
        scale = item.get("scale", "unknown")
        if arch in ("unknown", None) or scale not in ("tiny", "S9", "S20", "S50"):
            continue
        p = Path(item["path"])
        try:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            sd = payload.get("model_state_dict") if isinstance(payload, dict) else None
            if not isinstance(sd, dict):
                continue
            has_opt = isinstance(payload, dict) and "optimizer_state_dict" in payload
            m = build_x8_model(arch, scale=scale, seed=7)
            m.load_state_dict(sd, strict=False)
            m.to(device)
            res = _evaluate_gold_logp_and_exact(m, dev_cases)
            screened.append(
                {
                    "job_id": item["job_id"],
                    "architecture": arch,
                    "scale": scale,
                    "checkpoint_sha256": item["sha256"],
                    "checkpoint_class": "exact_resume" if has_opt else "inference_only",
                    "frozen_dev_exact": res["exact_acc"],
                    "frozen_dev_logp": res["mean_gold_logp"],
                }
            )
            del m
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as exc:
            screened.append({"job_id": item.get("job_id"), "error": f"{type(exc).__name__}: {exc}"})
    return sanitize_for_json(screened)
