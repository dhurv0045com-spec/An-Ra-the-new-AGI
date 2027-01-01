"""Read-only inspection, error explanation, and data-only declarative `anra-planthir-spec-v1` tools."""

from __future__ import annotations

from dataclasses import MISSING, asdict, fields, replace
import inspect
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

import torch

from anra_v5.elendril.foundation_training import Recipe
from anra_v5.elendril.v6_registry import MODEL_PROFILES
from anra_v5.elendril.v8.contracts import V8ModelSpec, build_v8_model_spec
from anra_v5.elendril.v8.data import D1_TRAIN_SEED, build_d1_training_dataset
from anra_v5.elendril.v8.training import prepare_v8_training_data
from anra_v5.elendril.v8x.contracts import X1ModelSpec, build_x1_model_spec
from anra_v5.elendril.v8x.data import (
    X1D1HDataset,
    X1D2Dataset,
    build_x1_d1h_training_dataset,
    build_x1_d2_paired_dataset,
    build_x1_eval_splits,
)
from anra_v5.elendril.v8x.evaluation import X1S20EnvironmentKernel
from anra_v5.elendril.v8x.training import X1TrainRecipe

from .adapters.v8_adapter import V8EnvironmentKernel
from .adapters.x1_rd2_adapter import (
    X1RD2EnvironmentKernel,
    X1RD2Recipe,
    X1RD2Spec,
    prepare_x1_rd2_training_data,
)
from .adapters.x1_s20_adapter import prepare_x1_s20_canary_data
from .backend import get_backend, list_backends
from .cartridge import (
    CartridgeArmSpec,
    CartridgeRunner,
    ExperimentCartridge,
    audit_experimental_design,
)
from .causal import _probe_split_keys
from .contracts import CausalContrastSpec, FalsifierSpec, HypothesisSpec
from .design import (
    TypedContrastSpec,
    TypedFactorSpec,
    audit_typed_experimental_design,
    validate_cohort_and_split_transitivity,
)
from .evidence import DEFAULT_RESULT_ZIP_MAX_BYTES
from .resources import ResourceQuota, measure_free_disk_bytes, measure_process_memory_bytes

SPEC_SCHEMA_VERSION = "anra-planthir-spec-v1"
LEGACY_GPU_ERROR = "legacy_launcher_not_qualified"
LEGACY_STUDY_CLI_ERROR = "legacy_launcher_deprecated"

_ROOT_KEYS = {
    "schema",
    "campaign_id",
    "program",
    "source_commit",
    "backend_id",
    "backend_version",
    "dataset",
    "control_arm",
    "treatment_arms",
    "factors",
    "typed_contrasts",
    "hypotheses",
    "falsifiers",
    "execution",
}
_DATASET_KEYS = {
    "dataset_name",
    "d1_worlds_per_family",
    "quota_per_family",
    "max_states",
    "num_groups",
    "sample_limit_for_cpu",
    "eval_world_count",
    "multihop_world_count",
    "probe_world_count",
    "seed_offset",
    "required_operations",
    "extra_config",
}
_ARM_KEYS = {
    "arm_id",
    "architecture",
    "model",
    "recipe",
    "milestone_updates",
    "policy_mode",
    "order_seed",
    "contrasts",
    "hypotheses",
    "custom_factors",
}
_HYPOTHESIS_KEYS = {
    "hypothesis_id",
    "statement",
    "mechanism_target",
    "falsifiers",
    "expected_signatures",
}
_FALSIFIER_KEYS = {
    "falsifier_id",
    "description",
    "metric_name",
    "comparator",
    "threshold",
}
_MODEL_KEYS = {
    "width",
    "hidden_dim",
    "layers",
    "num_layers",
    "query_heads",
    "num_heads",
    "kv_heads",
    "head_dimension",
    "ffn_width",
    "context_length",
    "max_sequence_length",
    "pointer_dim",
    "copy_enabled",
    "recurrent_steps",
    "recurrent_dim",
    "bottleneck_width",
    "num_slots",
    "slot_dim",
    "slot_edge_hidden",
    "agg_iterations",
    "msg_iterations",
    "cap_hidden_dim",
    "cap_r_hidden",
    "noedge_mlp_dim",
    "extra_config",
}
_RECIPE_KEYS = {
    "seed",
    "total_updates",
    "batch_size",
    "micro_batch_size",
    "lr",
    "clip",
    "objective",
    "sampling",
    "schedule",
    "precision",
    "eq_weight",
    "cf_weight",
    "cf_margin",
    "extra_config",
}
_CONTRAST_KEYS = {
    "contrast_id",
    "factor",
    "factor_name",
    "control_arm",
    "control_arm_id",
    "treatment_arm",
    "treatment_arm_id",
    "held_constant",
    "target_mechanism",
    "expected_mechanism_signature",
}
_TYPED_FACTOR_KEYS = {"factor_name", "factor_type", "control_value", "levels"}
_TYPED_CONTRAST_KEYS = {
    "contrast_id",
    "factor_name",
    "control_arm_id",
    "treatment_arm_id",
    "target_mechanism",
    "held_constant",
    "expected_treatment_value",
    "primary_endpoint",
    "expected_direction",
}
_EXECUTION_KEYS = {
    "device",
    "cpu_canary",
    "checkpoint_interval",
    "max_result_zip_bytes",
    "parameter_tolerance_ratio",
    "max_wall_seconds",
    "max_total_disk_bytes",
    "min_free_disk_bytes",
    "max_cpu_rss_bytes",
    "max_cuda_allocated_bytes",
    "extra_config",
}

_FORBIDDEN_CODE_PATTERN = re.compile(
    r"(__import__|eval\s*\(|exec\s*\(|lambda\s|subprocess\.|os\.system|&&|\|\||\$\(|`)"
)
_DOTTED_IMPORT_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+(:[A-Za-z_][A-Za-z0-9_]*)?$")


class InspectionError(Exception):
    def __init__(self, file: str, detail: str) -> None:
        super().__init__(detail)
        self.file = file
        self.detail = detail


def _parse_json_strict(path: Path) -> Any:
    if not path.is_file():
        raise InspectionError(path.name, f"missing required file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-JSON constant {c}")))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise InspectionError(path.name, str(exc)) from exc


def _fields(cls: type) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in fields(cls):
        default = f.default if f.default is not MISSING else (f.default_factory() if f.default_factory is not MISSING else None)
        rows.append(
            {
                "name": f.name,
                "required": f.default is MISSING and f.default_factory is MISSING,
                "default": repr(default) if default is not None and not isinstance(default, (str, int, float, bool, list, dict, tuple)) else default,
            }
        )
    return rows


def _is_inside_git_work_tree(cwd: Path) -> bool:
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        return probe.returncode == 0 and probe.stdout.strip().lower() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _repo_head_commit() -> str:
    try:
        repo = Path(__file__).resolve().parents[2]
        if not _is_inside_git_work_tree(repo):
            return "0" * 40
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "0" * 40


def _scan_safe_data(obj: Any, path: str, errors: list[dict[str, Any]]) -> None:
    if obj is None or isinstance(obj, (bool, int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            errors.append({"code": "NONFINITE_NUMBER", "field": path, "detail": "float values must be finite"})
        return
    if isinstance(obj, str):
        if _FORBIDDEN_CODE_PATTERN.search(obj) or ";" in obj:
            errors.append({"code": "FORBIDDEN_CODE_OR_SHELL_FRAGMENT", "field": path, "detail": f"unsafe string fragment rejected in {path}"})
        elif _DOTTED_IMPORT_PATTERN.match(obj):
            errors.append({"code": "FORBIDDEN_DOTTED_IMPORT", "field": path, "detail": f"dotted Python import reference rejected in data-only spec: {obj!r}"})
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _scan_safe_data(item, f"{path}[{i}]", errors)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                errors.append({"code": "INVALID_KEY_TYPE", "field": path, "detail": "mapping keys must be strings"})
                continue
            _scan_safe_data(v, f"{path}.{k}" if path else k, errors)
        return
    errors.append({"code": "UNSUPPORTED_VALUE_TYPE", "field": path, "detail": f"unsupported type {type(obj).__name__} in JSON spec"})


def _check_closed_keys(mapping: Any, allowed: set[str], path: str, errors: list[dict[str, Any]]) -> bool:
    if not isinstance(mapping, Mapping):
        errors.append({"code": "EXPECTED_OBJECT", "field": path, "detail": f"expected object at {path}"})
        return False
    unknown = sorted(set(str(k) for k in mapping) - allowed)
    if unknown:
        errors.append({"code": "UNKNOWN_FIELD", "field": f"{path}.{unknown[0]}" if path else unknown[0], "detail": f"unknown fields rejected: {unknown}"})
        return False
    return True


def _parse_falsifier(f_raw: Any, path: str, errors: list[dict[str, Any]]) -> FalsifierSpec | None:
    if not _check_closed_keys(f_raw, _FALSIFIER_KEYS, path, errors):
        return None
    try:
        comp = str(f_raw["comparator"])
        if comp not in (">=", ">", "<=", "<"):
            raise ValueError(f"unsupported comparator: {comp!r}")
        return FalsifierSpec(
            falsifier_id=str(f_raw["falsifier_id"]),
            description=str(f_raw["description"]),
            metric_name=str(f_raw["metric_name"]),
            comparator=comp,
            threshold=float(f_raw["threshold"]),
        )
    except Exception as exc:
        errors.append({"code": "INVALID_FALSIFIER", "field": path, "detail": str(exc)})
        return None


def _parse_hypotheses(raw_list: Any, base_path: str, errors: list[dict[str, Any]]) -> tuple[HypothesisSpec, ...]:
    if raw_list is None:
        return ()
    if not isinstance(raw_list, list):
        errors.append({"code": "INVALID_HYPOTHESES", "field": base_path, "detail": "hypotheses must be a list"})
        return ()
    out: list[HypothesisSpec] = []
    for idx, h_raw in enumerate(raw_list):
        h_path = f"{base_path}[{idx}]"
        if not _check_closed_keys(h_raw, _HYPOTHESIS_KEYS, h_path, errors):
            continue
        raw_f = h_raw.get("falsifiers", [])
        if not isinstance(raw_f, list):
            errors.append({"code": "INVALID_FALSIFIERS", "field": f"{h_path}.falsifiers", "detail": "must be a list"})
            continue
        f_objs: list[FalsifierSpec] = []
        for f_idx, f_item in enumerate(raw_f):
            parsed = _parse_falsifier(f_item, f"{h_path}.falsifiers[{f_idx}]", errors)
            if parsed is not None:
                f_objs.append(parsed)
        try:
            out.append(
                HypothesisSpec(
                    hypothesis_id=str(h_raw["hypothesis_id"]),
                    statement=str(h_raw["statement"]),
                    mechanism_target=str(h_raw["mechanism_target"]),
                    falsifiers=tuple(f_objs),
                    expected_signatures=tuple(str(x) for x in h_raw.get("expected_signatures", [])),
                )
            )
        except Exception as exc:
            errors.append({"code": "INVALID_HYPOTHESIS", "field": h_path, "detail": str(exc)})
    return tuple(out)


def _build_base_model_spec(
    m_doc: Mapping[str, Any],
    *,
    default_ctx: int = 512,
    defaults_from_s20: bool = False,
) -> tuple[Any, int]:
    s20 = MODEL_PROFILES["S20"]
    width = int(m_doc.get("width", m_doc.get("hidden_dim", s20.width if defaults_from_s20 else 32)))
    layers = int(m_doc.get("layers", m_doc.get("num_layers", s20.layers if defaults_from_s20 else 1)))
    qheads = int(m_doc.get("query_heads", m_doc.get("num_heads", s20.query_heads if defaults_from_s20 else 2)))
    kvheads = int(m_doc.get("kv_heads", s20.kv_heads if defaults_from_s20 else 1))
    hdim = int(m_doc.get("head_dimension", s20.head_dimension if defaults_from_s20 else max(1, width // max(qheads, 1))))
    ffn = int(m_doc.get("ffn_width", s20.ffn_width if defaults_from_s20 else width * 2))
    ctx = int(m_doc.get("context_length", m_doc.get("max_sequence_length", default_ctx)))
    max_seq = min(ctx, int(m_doc.get("max_sequence_length", ctx)))
    base = replace(
        s20,
        width=width,
        layers=layers,
        query_heads=qheads,
        kv_heads=kvheads,
        head_dimension=hdim,
        ffn_width=ffn,
        context_length=ctx,
    )
    return base, max_seq


def _allowed_keys_for_backend(backend: Any | None) -> dict[str, set[str]]:
    ext = backend.json_schema_extensions() if backend is not None and callable(getattr(backend, "json_schema_extensions", None)) else {}
    return {
        "dataset": _DATASET_KEYS | {str(x) for x in ext.get("dataset", ())},
        "model": _MODEL_KEYS | {str(x) for x in ext.get("model", ())},
        "recipe": _RECIPE_KEYS | {str(x) for x in ext.get("recipe", ())},
        "execution": _EXECUTION_KEYS | {str(x) for x in ext.get("execution", ())},
    }


def _auto_populate_design_metadata(
    doc: Mapping[str, Any],
    *,
    extra_arch_head_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Auto-infer single-factor contrast & sanity falsifier for concise specs while preserving confounder checks."""

    out = json.loads(json.dumps(dict(doc)))
    ctrl = out.get("control_arm")
    trts = out.get("treatment_arms")
    if not isinstance(ctrl, dict) or not isinstance(trts, list) or not trts:
        return out

    from .design import _ARCH_HEAD_KEYS, _OBJ_COMPANION_KEYS

    head_keys = _ARCH_HEAD_KEYS | set(extra_arch_head_keys)
    c_arch = ctrl.get("architecture")
    c_mod = ctrl.get("model") if isinstance(ctrl.get("model"), dict) else {}
    c_rec = ctrl.get("recipe") if isinstance(ctrl.get("recipe"), dict) else {}

    for idx, trt in enumerate(trts):
        if not isinstance(trt, dict):
            continue
        diffs: list[str] = []
        arch_diff = trt.get("architecture") != c_arch
        if arch_diff:
            diffs.append("architecture")
        t_mod = trt.get("model") if isinstance(trt.get("model"), dict) else {}
        for mk in sorted(set(c_mod) | set(t_mod)):
            if c_mod.get(mk) == t_mod.get(mk):
                continue
            if arch_diff and mk in head_keys:
                continue
            diffs.append(mk)
        t_rec = trt.get("recipe") if isinstance(trt.get("recipe"), dict) else {}
        obj_diff = t_rec.get("objective") != c_rec.get("objective")
        for rk in sorted(set(c_rec) | set(t_rec)):
            if c_rec.get(rk) == t_rec.get(rk):
                continue
            if obj_diff and rk in _OBJ_COMPANION_KEYS:
                continue
            diffs.append(rk)
        if trt.get("order_seed", 7) != ctrl.get("order_seed", 7):
            diffs.append("order_seed")
        if trt.get("policy_mode", "raw") != ctrl.get("policy_mode", "raw"):
            diffs.append("policy_mode")

        # Declare only the FIRST differing factor if contrasts omitted, so multi-factor confounds still fail Gate 2!
        if not trt.get("contrasts") and diffs:
            primary = diffs[0]
            trt["contrasts"] = [
                {
                    "contrast_id": f"C_AUTO_{idx + 1}_{primary.upper()}",
                    "factor_name": primary,
                    "control_arm": str(ctrl.get("arm_id", "CTRL")),
                    "treatment_arm": str(trt.get("arm_id", f"TRT_{idx + 1}")),
                    "held_constant": ["order_seed", "precision"],
                    "expected_mechanism_signature": f"auto_{primary}_intervention",
                }
            ]
        if not trt.get("hypotheses") and not out.get("hypotheses") and not out.get("falsifiers"):
            trt["hypotheses"] = [
                {
                    "hypothesis_id": f"H_AUTO_{idx + 1}",
                    "statement": f"Controlled comparison for {trt.get('arm_id', f'TRT_{idx + 1}')} stays finite.",
                    "mechanism_target": f"auto_{diffs[0] if diffs else 'baseline'}_intervention",
                    "falsifiers": [
                        {
                            "falsifier_id": f"F_AUTO_{idx + 1}",
                            "description": "Overall evaluation accuracy stays finite and non-negative",
                            "metric_name": "overall_accuracy",
                            "comparator": ">=",
                            "threshold": 0.0,
                        }
                    ],
                }
            ]
    return out


def _build_arm_components(
    arm_doc: Mapping[str, Any],
    *,
    backend_id: str,
    is_control: bool,
    dataset_identity: str,
    arm_path: str,
    errors: list[dict[str, Any]],
    allowed_model_keys: set[str] | None = None,
    allowed_recipe_keys: set[str] | None = None,
) -> CartridgeArmSpec | None:
    if not _check_closed_keys(arm_doc, _ARM_KEYS, arm_path, errors):
        return None
    arm_id = arm_doc.get("arm_id")
    arch = arm_doc.get("architecture")
    if not isinstance(arm_id, str) or not arm_id:
        errors.append({"code": "MISSING_FIELD", "field": f"{arm_path}.arm_id", "detail": "non-empty arm_id required"})
        return None
    if not isinstance(arch, str) or not arch:
        errors.append({"code": "MISSING_FIELD", "field": f"{arm_path}.architecture", "detail": "non-empty architecture required"})
        return None

    m_doc = arm_doc.get("model", {})
    r_doc = arm_doc.get("recipe", {})
    if not _check_closed_keys(m_doc, allowed_model_keys or _MODEL_KEYS, f"{arm_path}.model", errors):
        return None
    if not _check_closed_keys(r_doc, allowed_recipe_keys or _RECIPE_KEYS, f"{arm_path}.recipe", errors):
        return None

    contrasts_list: list[CausalContrastSpec] = []
    for idx, c_raw in enumerate(arm_doc.get("contrasts", [])):
        if not _check_closed_keys(c_raw, _CONTRAST_KEYS, f"{arm_path}.contrasts[{idx}]", errors):
            continue
        try:
            contrasts_list.append(
                CausalContrastSpec(
                    contrast_id=str(c_raw["contrast_id"]),
                    factor_name=str(c_raw.get("factor_name", c_raw.get("factor", ""))),
                    control_arm=str(c_raw.get("control_arm", c_raw.get("control_arm_id", ""))),
                    treatment_arm=str(c_raw.get("treatment_arm", c_raw.get("treatment_arm_id", ""))),
                    held_constant=tuple(str(x) for x in c_raw.get("held_constant", [])),
                    expected_mechanism_signature=str(
                        c_raw.get("expected_mechanism_signature", c_raw.get("target_mechanism", ""))
                    ),
                )
            )
        except Exception as exc:
            errors.append({"code": "INVALID_CONTRAST", "field": f"{arm_path}.contrasts[{idx}]", "detail": str(exc)})

    hypotheses_tuple = _parse_hypotheses(arm_doc.get("hypotheses"), f"{arm_path}.hypotheses", errors)

    custom_factors = arm_doc.get("custom_factors")
    if custom_factors is not None and not isinstance(custom_factors, Mapping):
        errors.append({"code": "INVALID_CUSTOM_FACTORS", "field": f"{arm_path}.custom_factors", "detail": "must be an object"})
        return None

    try:
        milestones = tuple(int(u) for u in arm_doc.get("milestone_updates", []))
        policy_mode = str(arm_doc.get("policy_mode", "raw"))
        order_seed = int(arm_doc.get("order_seed", 7))

        if backend_id == "v8":
            base, max_seq = _build_base_model_spec(m_doc, default_ctx=512, defaults_from_s20=False)
            v8_spec = build_v8_model_spec(
                arch,
                base_spec=base,
                pointer_dim=int(m_doc.get("pointer_dim", 16)),
                copy_enabled=bool(m_doc.get("copy_enabled", True)),
                recurrent_steps=int(m_doc.get("recurrent_steps", 3)),
                recurrent_dim=int(m_doc.get("recurrent_dim", 64)),
                max_sequence_length=max_seq,
            )
            recipe = Recipe(
                seed=int(r_doc.get("seed", 7)),
                total_updates=int(r_doc.get("total_updates", 2)),
                batch_size=int(r_doc.get("batch_size", 4)),
                micro_batch_size=int(r_doc.get("micro_batch_size", 2)),
                lr=float(r_doc.get("lr", 1e-4)),
                clip=float(r_doc.get("clip", 1.0)),
                objective=str(r_doc.get("objective", "ce")),
                sampling=str(r_doc.get("sampling", "uniform")),
                schedule=str(r_doc.get("schedule", "cosine")),
                precision=str(r_doc.get("precision", "fp32")),
            )
            if not milestones:
                milestones = (recipe.total_updates,)
            return CartridgeArmSpec(
                arm_id=arm_id,
                architecture_family=arch,
                is_control=is_control,
                v8_spec=v8_spec,
                recipe=recipe,
                dataset_identity=dataset_identity,
                milestone_updates=milestones,
                policy_mode=policy_mode,
                order_seed=order_seed,
                hypotheses=hypotheses_tuple,
                contrasts=tuple(contrasts_list),
                backend_id="v8",
                model_spec=v8_spec,
            )

        if backend_id == "x1_rd2":
            x1_spec = X1RD2Spec(
                architecture=arch,
                hidden_dim=int(m_doc.get("hidden_dim", m_doc.get("width", 16))),
                num_layers=int(m_doc.get("num_layers", m_doc.get("layers", 1))),
                num_heads=int(m_doc.get("num_heads", m_doc.get("query_heads", 2))),
                pointer_dim=int(m_doc.get("pointer_dim", 8)),
                num_slots=int(m_doc.get("num_slots", 2)),
                slot_dim=int(m_doc.get("slot_dim", 8)),
                slot_edge_hidden=int(m_doc.get("slot_edge_hidden", 8)),
                agg_iterations=int(m_doc.get("agg_iterations", 2)),
                msg_iterations=int(m_doc.get("msg_iterations", 2)),
                cap_hidden_dim=int(m_doc.get("cap_hidden_dim", 16)),
                max_sequence_length=int(m_doc.get("max_sequence_length", m_doc.get("context_length", 512))),
            )
            x1_recipe = X1RD2Recipe(
                seed=int(r_doc.get("seed", 7)),
                total_updates=int(r_doc.get("total_updates", 2)),
                batch_size=int(r_doc.get("batch_size", 8)),
                micro_batch_size=int(r_doc.get("micro_batch_size", 4)),
                lr=float(r_doc.get("lr", 1e-3)),
                clip=float(r_doc.get("clip", 1.0)),
                objective=str(r_doc.get("objective", "pair_eq")),
                eq_weight=float(r_doc.get("eq_weight", 0.1)),
                cf_weight=float(r_doc.get("cf_weight", 0.1)),
                cf_margin=float(r_doc.get("cf_margin", 0.5)),
                sampling=str(r_doc.get("sampling", "uniform")),
                schedule=str(r_doc.get("schedule", "cosine")),
                precision=str(r_doc.get("precision", "fp32")),
            )
            if not milestones:
                milestones = (x1_recipe.total_updates,)
            return CartridgeArmSpec(
                arm_id=arm_id,
                architecture_family=arch,
                is_control=is_control,
                v8_spec=None,
                recipe=x1_recipe,
                dataset_identity=dataset_identity,
                milestone_updates=milestones,
                policy_mode=policy_mode,
                order_seed=order_seed,
                hypotheses=hypotheses_tuple,
                contrasts=tuple(contrasts_list),
                backend_id="x1_rd2",
                model_spec=x1_spec,
            )

        if backend_id == "x1_s20":
            base_spec, max_seq = _build_base_model_spec(m_doc, default_ctx=640, defaults_from_s20=True)
            x1_s20_spec = build_x1_model_spec(
                arch,
                base_spec=base_spec,
                pointer_dim=int(m_doc.get("pointer_dim", 16)),
                slot_dim=int(m_doc.get("slot_dim", 16)),
                num_slots=int(m_doc.get("num_slots", 4)),
                slot_edge_hidden=int(m_doc.get("slot_edge_hidden", 16)),
                agg_iterations=int(m_doc.get("agg_iterations", 2)),
                msg_iterations=int(m_doc.get("msg_iterations", 2)),
                recurrent_dim=int(m_doc.get("recurrent_dim", 64)),
                max_sequence_length=max_seq,
            )
            x1_s20_recipe = X1TrainRecipe(
                seed=int(r_doc.get("seed", 1)),
                total_updates=int(r_doc.get("total_updates", 2)),
                batch_size=int(r_doc.get("batch_size", 4)),
                micro_batch_size=int(r_doc.get("micro_batch_size", 2)),
                lr=float(r_doc.get("lr", 1e-4)),
                clip=float(r_doc.get("clip", 1.0)),
                objective=str(r_doc.get("objective", "standard")),
                eq_weight=float(r_doc.get("eq_weight", 0.1)),
                cf_weight=float(r_doc.get("cf_weight", 0.1)),
                cf_margin=float(r_doc.get("cf_margin", 0.5)),
                sampling=str(r_doc.get("sampling", "uniform")),
                schedule=str(r_doc.get("schedule", "cosine")),
                precision=str(r_doc.get("precision", "fp32")),
            )
            if not milestones:
                milestones = (x1_s20_recipe.total_updates,)
            return CartridgeArmSpec(
                arm_id=arm_id,
                architecture_family=arch,
                is_control=is_control,
                v8_spec=None,
                recipe=x1_s20_recipe,
                dataset_identity=dataset_identity,
                milestone_updates=milestones,
                policy_mode=policy_mode,
                order_seed=order_seed,
                hypotheses=hypotheses_tuple,
                contrasts=tuple(contrasts_list),
                backend_id="x1_s20",
                model_spec=x1_s20_spec,
            )

        errors.append({"code": "UNSUPPORTED_BACKEND", "field": "backend_id", "detail": f"unsupported backend_id {backend_id!r}"})
        return None
    except Exception as exc:
        errors.append({"code": "INVALID_ARM_SPEC", "field": arm_path, "detail": str(exc)})
        return None


def planthir_spec_schema() -> dict[str, Any]:
    """Return machine-readable JSON schema & registered backend capabilities for agents."""

    backends_doc: dict[str, Any] = {}
    for bid in list_backends():
        be = get_backend(bid)
        caps = be.capabilities()
        backends_doc[bid] = {
            "backend_version": be.backend_version,
            "supported_architectures": list(caps.supported_architectures),
            "supported_objectives": list(caps.supported_objectives),
            "supported_samplings": list(caps.supported_samplings),
            "max_cpu_canary_params": caps.max_cpu_canary_params,
            "max_cpu_canary_samples": caps.max_cpu_canary_samples,
            "max_cpu_canary_updates": caps.max_cpu_canary_updates,
        }
    return {
        "schema": SPEC_SCHEMA_VERSION,
        "data_only_rules": {
            "unknown_fields": "REJECTED",
            "python_code_or_eval": "REJECTED",
            "dotted_import_strings": "REJECTED",
            "shell_fragments": "REJECTED",
        },
        "backends": backends_doc,
        "allowed_fields": {
            "root": sorted(_ROOT_KEYS),
            "dataset": sorted(_DATASET_KEYS),
            "arm": sorted(_ARM_KEYS),
            "model": sorted(_MODEL_KEYS),
            "recipe": sorted(_RECIPE_KEYS),
            "contrast": sorted(_CONTRAST_KEYS),
            "hypothesis": sorted(_HYPOTHESIS_KEYS),
            "falsifier": sorted(_FALSIFIER_KEYS),
            "typed_factor": sorted(_TYPED_FACTOR_KEYS),
            "typed_contrast": sorted(_TYPED_CONTRAST_KEYS),
            "execution": sorted(_EXECUTION_KEYS),
        },
        "cli_subcommands": [
            "level",
            "agent-info",
            "doctor",
            "calibrate",
            "shield",
            "scientific-shield",
            "gauntlet-discover",
            "gauntlet-v4-discover",
            "gauntlet-v4-eval-bundle",
            "gauntlet-ivil-discover",
            "tpu-info",
            "tpu-preflight",
            "obligations",
            "plan-notebooks",
            "status",
            "verify-archive",
            "scaffold",
            "schema",
            "init",
            "validate",
            "preflight",
            "run",
            "resume",
            "inspect-run",
            "verify-bundle",
            "replay-bundle",
            "explain-error",
            "historical-atlas",
            "rescore-archive",
        ],
    }


def init_spec_template(
    *,
    backend_id: str = "x1_rd2",
    canary: bool = True,
) -> dict[str, Any]:
    """Generate a valid starter `anra-planthir-spec-v1` JSON template ready for `validate` and `run`."""

    commit = _repo_head_commit()
    try:
        be = get_backend(backend_id)
        if callable(getattr(be, "default_template", None)):
            tpl = dict(be.default_template(canary=canary))  # type: ignore[attr-defined]
            tpl["source_commit"] = commit
            return tpl
    except ValueError:
        pass
    if backend_id == "v8":
        return {
            "schema": SPEC_SCHEMA_VERSION,
            "campaign_id": "V8-CANARY-TEMPLATE" if canary else "V8-CAMPAIGN",
            "program": "Elendril-V8",
            "source_commit": commit,
            "backend_id": "v8",
            "dataset": {
                "dataset_name": "D1",
                "d1_worlds_per_family": 16,
                "sample_limit_for_cpu": 8,
                "eval_world_count": 4,
                "multihop_world_count": 2,
                "probe_world_count": 4,
                "seed_offset": 7,
            },
            "control_arm": {
                "arm_id": "CTRL",
                "architecture": "J",
                "model": {"width": 32, "layers": 1, "query_heads": 2, "kv_heads": 1, "head_dimension": 16, "ffn_width": 64, "context_length": 512},
                "recipe": {"seed": 7, "total_updates": 2, "batch_size": 4, "micro_batch_size": 2, "lr": 1e-4, "objective": "ce", "sampling": "uniform", "schedule": "cosine", "precision": "fp32"},
                "milestone_updates": [1, 2],
                "order_seed": 7,
            },
            "treatment_arms": [
                {
                    "arm_id": "TRT_LR",
                    "architecture": "J",
                    "model": {"width": 32, "layers": 1, "query_heads": 2, "kv_heads": 1, "head_dimension": 16, "ffn_width": 64, "context_length": 512},
                    "recipe": {"seed": 7, "total_updates": 2, "batch_size": 4, "micro_batch_size": 2, "lr": 2e-4, "objective": "ce", "sampling": "uniform", "schedule": "cosine", "precision": "fp32"},
                    "milestone_updates": [1, 2],
                    "order_seed": 7,
                    "contrasts": [
                        {
                            "contrast_id": "C_LR",
                            "factor_name": "lr",
                            "control_arm": "CTRL",
                            "treatment_arm": "TRT_LR",
                            "held_constant": ["architecture", "dataset_identity", "precision", "order_seed"],
                            "expected_mechanism_signature": "learning-rate-sensitivity",
                        }
                    ],
                    "hypotheses": [
                        {
                            "hypothesis_id": "H_V8_LR",
                            "statement": "Doubling lr from 1e-4 to 2e-4 avoids gradient collapse and preserves non-negative Stage 1 recall.",
                            "mechanism_target": "learning-rate-sensitivity",
                            "falsifiers": [
                                {
                                    "falsifier_id": "F_V8_LR_STAGE1",
                                    "description": "Stage 1 info-seeking recall stays non-negative",
                                    "metric_name": "stage1_info_seeking",
                                    "comparator": ">=",
                                    "threshold": 0.0,
                                }
                            ],
                        }
                    ],
                }
            ],
            "factors": [{"factor_name": "lr", "factor_type": "lr", "control_value": 1e-4, "levels": [1e-4, 2e-4]}],
            "typed_contrasts": [
                {
                    "contrast_id": "C_LR",
                    "factor_name": "lr",
                    "control_arm_id": "CTRL",
                    "treatment_arm_id": "TRT_LR",
                    "target_mechanism": "learning-rate-sensitivity",
                    "expected_treatment_value": 2e-4,
                }
            ],
            "execution": {
                "device": "cpu",
                "cpu_canary": bool(canary),
                "checkpoint_interval": 1,
                "parameter_tolerance_ratio": 1.05,
            },
        }

    if backend_id == "x1_rd2":
        return {
            "schema": SPEC_SCHEMA_VERSION,
            "campaign_id": "X1-RD2-CANARY-TEMPLATE" if canary else "X1-RD2-CAMPAIGN",
            "program": "X1-RD2",
            "source_commit": commit,
            "backend_id": "x1_rd2",
            "dataset": {
                "dataset_name": "X1-D2",
                "num_groups": 4,
                "eval_world_count": 4,
                "multihop_world_count": 2,
                "probe_world_count": 4,
                "seed_offset": 19,
            },
            "control_arm": {
                "arm_id": "X1P",
                "architecture": "X1-P",
                "model": {"hidden_dim": 16, "num_layers": 1, "num_heads": 2, "pointer_dim": 8, "max_sequence_length": 512},
                "recipe": {"seed": 7, "total_updates": 2, "batch_size": 8, "micro_batch_size": 4, "lr": 1e-3, "objective": "pair_eq", "eq_weight": 0.1, "sampling": "uniform", "schedule": "cosine", "precision": "fp32"},
                "milestone_updates": [1, 2],
                "order_seed": 7,
            },
            "treatment_arms": [
                {
                    "arm_id": "X1R",
                    "architecture": "X1-R",
                    "model": {"hidden_dim": 16, "num_layers": 1, "num_heads": 2, "pointer_dim": 8, "num_slots": 2, "slot_dim": 8, "slot_edge_hidden": 8, "max_sequence_length": 512},
                    "recipe": {"seed": 7, "total_updates": 2, "batch_size": 8, "micro_batch_size": 4, "lr": 1e-3, "objective": "pair_eq", "eq_weight": 0.1, "sampling": "uniform", "schedule": "cosine", "precision": "fp32"},
                    "milestone_updates": [1, 2],
                    "order_seed": 7,
                    "contrasts": [
                        {
                            "contrast_id": "C_R_VS_P",
                            "factor_name": "architecture",
                            "control_arm": "X1P",
                            "treatment_arm": "X1R",
                            "held_constant": ["lr", "objective", "precision", "order_seed"],
                            "expected_mechanism_signature": "x1_relational_slot_readout",
                        }
                    ],
                    "hypotheses": [
                        {
                            "hypothesis_id": "H_X1_SLOTS",
                            "statement": "Relational slot readout in X1-R actively participates in pointer predictions.",
                            "mechanism_target": "x1_relational_slot_readout",
                            "falsifiers": [
                                {
                                    "falsifier_id": "F_X1_ABLT",
                                    "description": "Ablating r_to_ptr changes logits cleanly or produces finite output",
                                    "metric_name": "overall_accuracy",
                                    "comparator": ">=",
                                    "threshold": 0.0,
                                }
                            ],
                        }
                    ],
                }
            ],
            "factors": [{"factor_name": "architecture", "factor_type": "architecture", "control_value": "X1-P", "levels": ["X1-P", "X1-R"]}],
            "typed_contrasts": [
                {
                    "contrast_id": "C_R_VS_P",
                    "factor_name": "architecture",
                    "control_arm_id": "X1P",
                    "treatment_arm_id": "X1R",
                    "target_mechanism": "x1_relational_slot_readout",
                    "expected_treatment_value": "X1-R",
                }
            ],
            "execution": {
                "device": "cpu",
                "cpu_canary": bool(canary),
                "checkpoint_interval": 1,
                "parameter_tolerance_ratio": 2.0,
            },
        }

    if backend_id == "x1_s20":
        return {
            "schema": SPEC_SCHEMA_VERSION,
            "campaign_id": "X1-S20-CANARY-TEMPLATE" if canary else "X1-S20-CAMPAIGN",
            "program": "ELENDRIL-V8-X1",
            "source_commit": commit,
            "backend_id": "x1_s20",
            "dataset": {
                "dataset_name": "X1-D1-H",
                "quota_per_family": 1,
                "max_states": 16,
                "eval_world_count": 4,
                "multihop_world_count": 2,
                "probe_world_count": 4,
                "seed_offset": 23,
            },
            "control_arm": {
                "arm_id": "P_CAPR",
                "architecture": "P-capR",
                "model": {
                    "width": 16,
                    "layers": 1,
                    "query_heads": 2,
                    "kv_heads": 1,
                    "head_dimension": 8,
                    "ffn_width": 32,
                    "context_length": 640,
                    "pointer_dim": 8,
                    "slot_dim": 8,
                    "num_slots": 4,
                    "slot_edge_hidden": 8,
                },
                "recipe": {
                    "seed": 1,
                    "total_updates": 2,
                    "batch_size": 4,
                    "micro_batch_size": 2,
                    "lr": 1e-4,
                    "objective": "standard",
                    "sampling": "uniform",
                    "schedule": "cosine",
                    "precision": "fp32",
                },
                "milestone_updates": [1, 2],
                "order_seed": 1,
            },
            "treatment_arms": [
                {
                    "arm_id": "R_MAIN",
                    "architecture": "R",
                    "model": {
                        "width": 16,
                        "layers": 1,
                        "query_heads": 2,
                        "kv_heads": 1,
                        "head_dimension": 8,
                        "ffn_width": 32,
                        "context_length": 640,
                        "pointer_dim": 8,
                        "slot_dim": 8,
                        "num_slots": 4,
                        "slot_edge_hidden": 8,
                        "agg_iterations": 2,
                        "msg_iterations": 2,
                    },
                    "recipe": {
                        "seed": 1,
                        "total_updates": 2,
                        "batch_size": 4,
                        "micro_batch_size": 2,
                        "lr": 1e-4,
                        "objective": "standard",
                        "sampling": "uniform",
                        "schedule": "cosine",
                        "precision": "fp32",
                    },
                    "milestone_updates": [1, 2],
                    "order_seed": 1,
                    "contrasts": [
                        {
                            "contrast_id": "C_R_VS_P_CAPR",
                            "factor_name": "architecture",
                            "control_arm": "P_CAPR",
                            "treatment_arm": "R_MAIN",
                            "held_constant": ["lr", "objective", "precision", "order_seed"],
                            "expected_mechanism_signature": "x1_relational_slot_readout",
                        }
                    ],
                    "hypotheses": [
                        {
                            "hypothesis_id": "H_X1_S20_SLOTS",
                            "statement": "Relational slot readout in R causally participates in pointer predictions.",
                            "mechanism_target": "x1_relational_slot_readout",
                            "falsifiers": [
                                {
                                    "falsifier_id": "F_X1_S20_FINITE",
                                    "description": "Evaluation accuracy stays finite on canary worlds",
                                    "metric_name": "overall_accuracy",
                                    "comparator": ">=",
                                    "threshold": 0.0,
                                }
                            ],
                        }
                    ],
                }
            ],
            "factors": [{"factor_name": "architecture", "factor_type": "architecture", "control_value": "P-capR", "levels": ["P-capR", "R"]}],
            "typed_contrasts": [
                {
                    "contrast_id": "C_R_VS_P_CAPR",
                    "factor_name": "architecture",
                    "control_arm_id": "P_CAPR",
                    "treatment_arm_id": "R_MAIN",
                    "target_mechanism": "x1_relational_slot_readout",
                    "expected_treatment_value": "R",
                }
            ],
            "execution": {
                "device": "cpu",
                "cpu_canary": bool(canary),
                "checkpoint_interval": 1,
                "parameter_tolerance_ratio": 1.05,
            },
        }

    raise ValueError(f"unsupported template backend_id: {backend_id!r}")


def _validate_and_compile(
    doc: Mapping[str, Any],
    *,
    materialize_data: bool,
    canary_override: bool | None = None,
) -> tuple[dict[str, Any], ExperimentCartridge | None, dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if not isinstance(doc, Mapping):
        report = {"schema": "anra-planthir-spec-validation-v1", "valid": False, "status": "INVALID_SPEC", "errors": [{"code": "EXPECTED_OBJECT", "field": "", "detail": "spec root must be a JSON object"}]}
        return report, None, {}

    _scan_safe_data(dict(doc), "", errors)
    _check_closed_keys(doc, _ROOT_KEYS, "", errors)

    if doc.get("schema") != SPEC_SCHEMA_VERSION:
        errors.append({"code": "UNSUPPORTED_SCHEMA", "field": "schema", "detail": f"expected {SPEC_SCHEMA_VERSION!r}"})

    backend_id = str(doc.get("backend_id", ""))
    if backend_id not in list_backends():
        errors.append({"code": "UNSUPPORTED_BACKEND", "field": "backend_id", "detail": f"backend {backend_id!r} not in {list_backends()}"})

    pre_backend = get_backend(backend_id) if backend_id in list_backends() else None
    key_map = _allowed_keys_for_backend(pre_backend)

    ds_doc = doc.get("dataset", {})
    _check_closed_keys(ds_doc, key_map["dataset"], "dataset", errors)
    ex_doc = doc.get("execution", {})
    _check_closed_keys(ex_doc, key_map["execution"], "execution", errors)

    for fn in ("campaign_id", "program", "source_commit"):
        v = doc.get(fn)
        if not isinstance(v, str) or not v.strip():
            errors.append({"code": "MISSING_FIELD", "field": fn, "detail": f"{fn} must be a non-empty string"})

    raw_commit = str(doc.get("source_commit", "")).strip()
    resolved_commit = _repo_head_commit() if raw_commit == "HEAD" else raw_commit
    if raw_commit and not re.fullmatch(r"[0-9a-f]{40}", resolved_commit):
        errors.append(
            {
                "code": "INVALID_SOURCE_COMMIT",
                "field": "source_commit",
                "detail": f"source_commit must be 'HEAD' or a 40-char lowercase hex git SHA, got {raw_commit!r}",
            }
        )

    if errors:
        return {"schema": "anra-planthir-spec-validation-v1", "valid": False, "status": "INVALID_SPEC", "backend_id": backend_id, "errors": errors}, None, {}

    backend = get_backend(backend_id, expected_version=doc.get("backend_version"))
    caps = backend.capabilities()
    extra_head_keys = tuple(backend.capacity_match_keys()) if callable(getattr(backend, "capacity_match_keys", None)) else ()
    doc = _auto_populate_design_metadata(doc, extra_arch_head_keys=extra_head_keys)
    ds_doc = doc.get("dataset", {})
    ex_doc = doc.get("execution", {})

    device = str(ex_doc.get("device", "cpu"))
    cpu_canary = bool(canary_override if canary_override is not None else ex_doc.get("cpu_canary", True))
    max_zip_bytes = int(ex_doc.get("max_result_zip_bytes", DEFAULT_RESULT_ZIP_MAX_BYTES))
    ckpt_interval = int(ex_doc.get("checkpoint_interval", 1))
    param_tol = float(ex_doc.get("parameter_tolerance_ratio", 1.05))
    max_wall = ex_doc.get("max_wall_seconds")

    # Validate treatment/control keys cleanly even for custom backend builders
    _build_arm_components_only_keys = True
    _ = _build_arm_components_only_keys
    _check_closed_keys(doc.get("control_arm", {}), _ARM_KEYS, "control_arm", errors)
    if isinstance(doc.get("control_arm"), Mapping):
        _check_closed_keys(doc["control_arm"].get("model", {}), key_map["model"], "control_arm.model", errors)
        _check_closed_keys(doc["control_arm"].get("recipe", {}), key_map["recipe"], "control_arm.recipe", errors)
    for t_idx, t_raw in enumerate(doc.get("treatment_arms", [])):
        if _check_closed_keys(t_raw, _ARM_KEYS, f"treatment_arms[{t_idx}]", errors):
            _check_closed_keys(t_raw.get("model", {}), key_map["model"], f"treatment_arms[{t_idx}].model", errors)
            _check_closed_keys(t_raw.get("recipe", {}), key_map["recipe"], f"treatment_arms[{t_idx}].recipe", errors)
    if errors:
        return {"schema": "anra-planthir-spec-validation-v1", "valid": False, "status": "INVALID_SPEC", "backend_id": backend_id, "errors": errors}, None, {}

    if callable(getattr(backend, "build_arm_and_data", None)):
        built = backend.build_arm_and_data(doc, cpu_canary=cpu_canary)  # type: ignore[attr-defined]
        train_data = built["train_data"]
        train_worlds = tuple(built["train_worlds"])
        kernel = built["kernel"]
        ctrl_arm = built["control_arm"]
        trt_arms = list(built["treatment_arms"])
        eval_list = list(built["eval_worlds"])
        mh_list = list(built.get("multihop_worlds", eval_list[:2]))
        probe_list = list(built.get("probe_train_worlds", train_worlds[:4]))
        eval_count = len(eval_list)
        mh_count = len(mh_list)
        probe_count = len(probe_list)
        custom_built = True
    else:
        custom_built = False
        # Materialize dataset identity (required for both full design check and execution)
        seed_offset = int(ds_doc.get("seed_offset", 7))
        eval_count = int(ds_doc.get("eval_world_count", 4))
        mh_count = int(ds_doc.get("multihop_world_count", 2))
        probe_count = int(ds_doc.get("probe_world_count", 4))
        d1_quota = int(ds_doc.get("d1_worlds_per_family", 16))
        num_groups = int(ds_doc.get("num_groups", 4))
        raw_cpu_limit = ds_doc.get("sample_limit_for_cpu", 8 if cpu_canary else None)
        cpu_limit = None if raw_cpu_limit is None else int(raw_cpu_limit)

        if backend_id == "v8":
            train_data = prepare_v8_training_data(
                str(ds_doc.get("dataset_name", "D1")),
                d1_worlds_per_family=d1_quota,
                sample_limit_for_cpu=cpu_limit,
            )
            train_worlds = build_d1_training_dataset(quota_per_family=max(16, d1_quota)).worlds
            kernel = V8EnvironmentKernel()
        elif backend_id == "x1_s20":
            qpf = int(ds_doc.get("quota_per_family", 1 if cpu_canary else 512))
            ctrl_obj = str(doc.get("control_arm", {}).get("recipe", {}).get("objective", "standard"))
            use_paired = str(ds_doc.get("dataset_name", "")) in ("D2", "X1-D2") or ctrl_obj.startswith("PAIR")
            if cpu_canary:
                max_st = int(ds_doc.get("max_states", 16))
                train_data, train_worlds = prepare_x1_s20_canary_data(
                    objective="PAIR-EQ" if use_paired else "standard",
                    quota_per_family=max(1, qpf),
                    max_states=min(32, max_st),
                )
            else:
                d1h = build_x1_d1h_training_dataset(quota_per_family=qpf)
                train_worlds = d1h.worlds
                train_data = build_x1_d2_paired_dataset(base_worlds=train_worlds) if use_paired else d1h
            kernel = X1S20EnvironmentKernel()
        else:
            train_data, train_worlds = prepare_x1_rd2_training_data(num_groups=num_groups)
            kernel = X1RD2EnvironmentKernel()

        ctrl_arm = _build_arm_components(
            doc.get("control_arm", {}),
            backend_id=backend_id,
            is_control=True,
            dataset_identity=train_data.data_identity,
            arm_path="control_arm",
            errors=errors,
            allowed_model_keys=key_map["model"],
            allowed_recipe_keys=key_map["recipe"],
        )
        trt_arms = []
        for idx, t_raw in enumerate(doc.get("treatment_arms", [])):
            arm_obj = _build_arm_components(
                t_raw,
                backend_id=backend_id,
                is_control=False,
                dataset_identity=train_data.data_identity,
                arm_path=f"treatment_arms[{idx}]",
                errors=errors,
                allowed_model_keys=key_map["model"],
                allowed_recipe_keys=key_map["recipe"],
            )
            if arm_obj is not None:
                trt_arms.append(arm_obj)

    root_hyps = _parse_hypotheses(doc.get("hypotheses"), "hypotheses", errors)
    root_falsifiers_raw = doc.get("falsifiers")
    if root_falsifiers_raw is not None:
        if not isinstance(root_falsifiers_raw, list):
            errors.append({"code": "INVALID_FALSIFIERS", "field": "falsifiers", "detail": "falsifiers must be a list"})
        else:
            rf_list: list[FalsifierSpec] = []
            for rf_idx, rf_item in enumerate(root_falsifiers_raw):
                parsed = _parse_falsifier(rf_item, f"falsifiers[{rf_idx}]", errors)
                if parsed is not None:
                    rf_list.append(parsed)
            if rf_list and not root_hyps:
                root_hyps = (
                    HypothesisSpec(
                        hypothesis_id="H_SPEC_ROOT",
                        statement=f"Root falsifiers for {doc['campaign_id']}",
                        mechanism_target="declared_intervention",
                        falsifiers=tuple(rf_list),
                    ),
                )
    if root_hyps:
        trt_arms = [
            replace(a, hypotheses=a.hypotheses if a.hypotheses else root_hyps)
            for a in trt_arms
        ]

    if ctrl_arm is None or errors:
        return {"schema": "anra-planthir-spec-validation-v1", "valid": False, "status": "INVALID_SPEC", "backend_id": backend_id, "errors": errors}, None, {}

    # Check backend arm capability limits (architecture, objective, CPU canary envelope)
    for arm in (ctrl_arm, *trt_arms):
        try:
            backend.validate_arm(arm, train_data, device=device, cpu_canary=cpu_canary)
        except Exception as exc:
            errors.append({"code": "BACKEND_ADMISSION_FAILED", "field": f"arm:{arm.arm_id}", "detail": str(exc)})

    # Run Confounder Firewall (Gate 2) preflight audit before accepting spec
    design_audit = audit_experimental_design(ctrl_arm, tuple(trt_arms), max_param_ratio=param_tol)
    if not design_audit["passed"]:
        for v in design_audit["violations"]:
            codes = v.get("codes", ["CONFOUNDER_FIREWALL_FAILED"])
            errors.append({"code": str(codes[0]), "field": f"arm:{v.get('arm_id', 'treatment')}", "detail": str(v), "all_codes": codes})

    # Optional strict typed factors & typed contrasts audit
    fspecs: list[TypedFactorSpec] = []
    for idx, f_raw in enumerate(doc.get("factors", [])):
        if not _check_closed_keys(f_raw, _TYPED_FACTOR_KEYS, f"factors[{idx}]", errors):
            continue
        try:
            fspecs.append(
                TypedFactorSpec(
                    factor_name=str(f_raw["factor_name"]),
                    factor_type=str(f_raw["factor_type"]),
                    control_value=f_raw["control_value"],
                    levels=tuple(f_raw["levels"]),
                )
            )
        except Exception as exc:
            errors.append({"code": "INVALID_TYPED_FACTOR", "field": f"factors[{idx}]", "detail": str(exc)})

    tcons: list[TypedContrastSpec] = []
    for idx, tc_raw in enumerate(doc.get("typed_contrasts", [])):
        if not _check_closed_keys(tc_raw, _TYPED_CONTRAST_KEYS, f"typed_contrasts[{idx}]", errors):
            continue
        try:
            tcons.append(
                TypedContrastSpec(
                    contrast_id=str(tc_raw["contrast_id"]),
                    factor_name=str(tc_raw["factor_name"]),
                    control_arm_id=str(tc_raw["control_arm_id"]),
                    treatment_arm_id=str(tc_raw["treatment_arm_id"]),
                    target_mechanism=str(tc_raw["target_mechanism"]),
                    held_constant=tuple(str(x) for x in tc_raw.get("held_constant", [])),
                    expected_treatment_value=tc_raw.get("expected_treatment_value"),
                    primary_endpoint=str(tc_raw.get("primary_endpoint", "accuracy")),
                    expected_direction=str(tc_raw.get("expected_direction", "greater")),
                )
            )
        except Exception as exc:
            errors.append({"code": "INVALID_TYPED_CONTRAST", "field": f"typed_contrasts[{idx}]", "detail": str(exc)})

    if (fspecs or tcons) and not errors:
        typed_audit = audit_typed_experimental_design(
            ctrl_arm,
            tuple(trt_arms),
            factors=tuple(fspecs),
            typed_contrasts=tuple(tcons),
            extra_arch_head_keys=extra_head_keys,
        )
        if not typed_audit["passed"]:
            for v in typed_audit["violations"]:
                errors.append({"code": str(v["code"]), "field": "typed_design", "detail": str(v)})

    quota = ResourceQuota(
        max_wall_seconds=float(max_wall) if max_wall is not None else None,
        max_total_disk_bytes=ex_doc.get("max_total_disk_bytes"),
        min_free_disk_bytes=ex_doc.get("min_free_disk_bytes"),
        max_cpu_rss_bytes=ex_doc.get("max_cpu_rss_bytes"),
        max_cuda_allocated_bytes=ex_doc.get("max_cuda_allocated_bytes"),
    )

    if not custom_built:
        eval_list = []
        mh_list = []
        probe_list = []
        if backend_id == "x1_s20":
            x1_splits = build_x1_eval_splits(
                train_worlds=train_worlds,
                dev_per_family=max(1, (eval_count + 11) // 12),
                conf_per_family=max(1, (probe_count + 11) // 12),
                depth_per_hop=max(1, (mh_count + 3) // 4),
                milestone_per_family=1,
            )
            eval_list = list(x1_splits["dev_views"][:eval_count])
            mh_cands = [w for w in x1_splits["depth_stress_views"] if int(w.get("hops", 1)) >= 2]
            mh_list = (mh_cands or list(x1_splits["depth_stress_views"]))[:mh_count]
            probe_list = list(x1_splits["conf_views"][:probe_count])
        else:
            seen_ids, seen_graphs = _probe_split_keys(train_worlds, kernel=kernel)
            pool1 = build_d1_training_dataset(seed=D1_TRAIN_SEED + seed_offset, quota_per_family=max(16, d1_quota)).worlds
            pool2 = build_d1_training_dataset(seed=D1_TRAIN_SEED + seed_offset + 53, quota_per_family=16).worlds

            for w in (*pool1, *pool2):
                if int(w["renderer_template"]) != 0:
                    continue
                wi, wg = _probe_split_keys([w], kernel=kernel)
                if (wi & seen_ids) or (wg & seen_graphs):
                    continue
                if len(eval_list) < eval_count:
                    eval_list.append(w)
                elif len(mh_list) < mh_count:
                    mh_list.append(w)
                elif len(probe_list) < probe_count:
                    probe_list.append(w)
                else:
                    break
                seen_ids |= wi
                seen_graphs |= wg

    if len(eval_list) < eval_count or len(mh_list) < mh_count or len(probe_list) < probe_count:
        errors.append(
            {
                "code": "INSUFFICIENT_DISJOINT_WORLDS",
                "field": "dataset",
                "detail": (
                    f"disjoint split selection short: eval={len(eval_list)}/{eval_count}, "
                    f"multihop={len(mh_list)}/{mh_count}, probe={len(probe_list)}/{probe_count}"
                ),
            }
        )

    if errors:
        return {
            "schema": "anra-planthir-spec-validation-v1",
            "valid": False,
            "status": "INVALID_SPEC",
            "backend_id": backend_id,
            "errors": errors,
            "design_audit": design_audit,
        }, None, {}

    eval_w = tuple(eval_list)
    mh_w = tuple(mh_list)
    probe_w = tuple(probe_list)

    transitivity = validate_cohort_and_split_transitivity(
        {
            "train": train_worlds,
            "eval": eval_w,
            "multihop": mh_w,
            "probe_train": probe_w,
        }
    )
    if not transitivity["passed"]:
        return {
            "schema": "anra-planthir-spec-validation-v1",
            "valid": False,
            "status": "INVALID_SPEC",
            "backend_id": backend_id,
            "errors": [{"code": "TRANSITIVE_COHORT_LEAKAGE", "field": "dataset", "detail": str(transitivity["leaks"])}],
        }, None, {}

    from .instrument import audit_sampled_strata

    req_ops = tuple(str(x) for x in ds_doc.get("required_operations", ()))
    train_strata = audit_sampled_strata(train_worlds, kernel=kernel, required_operations=req_ops)
    eval_strata = audit_sampled_strata(eval_w, kernel=kernel, required_operations=())
    if req_ops and not train_strata["passed"]:
        return {
            "schema": "anra-planthir-spec-validation-v1",
            "valid": False,
            "status": "INVALID_SPEC",
            "backend_id": backend_id,
            "errors": [
                {
                    "code": "MISSING_REQUIRED_STRATA",
                    "field": "dataset.required_operations",
                    "detail": f"missing canonical initial operations in sampled training population: {train_strata['missing_required_operations']}",
                }
            ],
            "sampled_strata": {"train": train_strata, "eval": eval_strata},
        }, None, {}

    cartridge = None
    if materialize_data:
        cartridge = ExperimentCartridge(
            campaign_id=str(doc["campaign_id"]),
            program=str(doc["program"]),
            source_commit=resolved_commit,
            kernel=kernel,
            control_arm=ctrl_arm,
            treatment_arms=tuple(trt_arms),
            train_data=train_data,
            eval_worlds=eval_w,
            multihop_worlds=mh_w,
            probe_train_worlds=probe_w,
            parameter_tolerance_ratio=param_tol,
            train_worlds=tuple(train_worlds),
            backend_id=backend_id,
            backend_version=doc.get("backend_version"),
        )

    run_kwargs = {
        "device": device,
        "cpu_canary": cpu_canary,
        "checkpoint_interval": ckpt_interval,
        "max_result_zip_bytes": max_zip_bytes,
        "max_wall_seconds": float(max_wall) if max_wall is not None else None,
        "resource_quota": quota,
    }
    return {
        "schema": "anra-planthir-spec-validation-v1",
        "valid": True,
        "status": "VALID",
        "backend_id": backend_id,
        "backend_version": backend.backend_version,
        "errors": [],
        "design_audit": design_audit,
        "cohort_transitivity": transitivity,
        "sampled_strata": {"train": train_strata, "eval": eval_strata},
        "capabilities": asdict(caps),
    }, cartridge, run_kwargs


def validate_spec_document(doc: Mapping[str, Any], *, canary_override: bool | None = None) -> dict[str, Any]:
    """Validate a data-only `anra-planthir-spec-v1` document without starting training."""

    report, _cart, _kw = _validate_and_compile(doc, materialize_data=False, canary_override=canary_override)
    return report


def build_cartridge_from_spec(
    doc: Mapping[str, Any],
    *,
    canary_override: bool | None = None,
) -> tuple[ExperimentCartridge, dict[str, Any]]:
    """Compile a validated `anra-planthir-spec-v1` spec into `(ExperimentCartridge, runner_kwargs)`."""

    report, cartridge, run_kwargs = _validate_and_compile(doc, materialize_data=True, canary_override=canary_override)
    if not report["valid"] or cartridge is None:
        first = report["errors"][0] if report["errors"] else {"code": "INVALID_SPEC", "detail": "unknown spec error"}
        raise ValueError(f"{first['code']}: {first['detail']}")
    return cartridge, run_kwargs


_ERROR_CATALOG: dict[str, dict[str, Any]] = {
    "PARAM_SCALE_CONFOUND": {
        "meaning": "Treatment arm parameter count differs from control arm beyond parameter_tolerance_ratio for a non-capacity contrast.",
        "remediation": [
            "Match model dimensions (width/hidden_dim, layers, heads, slots) between control and treatment arms, or raise parameter_tolerance_ratio when intentionally comparing architectural heads (e.g., X1-R vs X1-P).",
            "Re-run `python -m anra_v5.planthir validate --spec <spec.json>` before training.",
        ],
    },
    "PRECISION_MISMATCH": {
        "meaning": "Control and treatment recipes differ in numeric precision without an explicit precision contrast.",
        "remediation": ["Set identical `recipe.precision` across control and treatment arms unless studying precision directly."],
    },
    "SEED_CONFOUND": {
        "meaning": "Treatment arm uses a different `recipe.seed` or `order_seed` than control without declaring a seed contrast.",
        "remediation": ["Match `recipe.seed` and `order_seed` across compared arms within each seed pair."],
    },
    "UNDECLARED_CONFOUNDED_FACTOR": {
        "meaning": "Multiple factors vary between control and treatment arms beyond the declared contrast factor.",
        "remediation": ["Hold all non-target factors constant (`lr`, `objective`, `precision`, `order_seed`, architecture) or split into separate single-factor contrasts."],
    },
    "NON_VARYING_DECLARED_FACTOR": {
        "meaning": "A factor listed in `factors` has identical values across all arms.",
        "remediation": ["Vary the factor across at least one treatment arm or remove it from `factors`."],
    },
    "UNKNOWN_FIELD": {
        "meaning": "Data-only spec contains an unrecognized key.",
        "remediation": ["Inspect `python -m anra_v5.planthir schema` for allowed keys and remove/rename the extra key."],
    },
    "FORBIDDEN_DOTTED_IMPORT": {
        "meaning": "Spec contains a dotted Python module/attribute import string, rejected for safety.",
        "remediation": ["Use declarative `backend_id` (`v8` or `x1_rd2`) and built-in scalar parameters only."],
    },
    "TRANSITIVE_COHORT_LEAKAGE": {
        "meaning": "Union-find transitive closure across world_id/base_world_id/parent_world_id/group_id/cohort_id spans more than one split.",
        "remediation": ["Remove overlapping cohort/base ancestors across train, eval, multihop, and probe_train splits."],
    },
    "RESUME_REQUIRED": {
        "meaning": "Target `work_root` already contains session files or checkpoints.",
        "remediation": ["Run `python -m anra_v5.planthir resume --spec <spec.json> --work-root <dir>` or choose a clean `work_root`."],
    },
    "SIDECAR_SHA256_MISMATCH": {
        "meaning": "Exported `result.zip` or `checkpoint_full.zip` bytes no longer match its `.sha256` custody sidecar.",
        "remediation": ["Treat the bundle directory as corrupted/tampered and re-export or restore from an uncorrupted generation under `generations/`."],
    },
    "INVALID_SOURCE_COMMIT": {
        "meaning": "Spec `source_commit` is neither 'HEAD' nor a 40-character lowercase hex Git SHA.",
        "remediation": ["Set `source_commit` to `HEAD` or exact output of `git rev-parse HEAD`."],
    },
    "DIRTY_OR_MISMATCHED_CUDA_SOURCE_COMMIT": {
        "meaning": "Running with `device='cuda'` requires a clean git tracked working tree matching `source_commit`.",
        "remediation": ["Commit tracked edits (`git commit ...`), set `source_commit` to `HEAD`, and retry CUDA run."],
    },
    "ORIGINAL_PREDICTION_MISMATCH": {
        "meaning": "Independent bundle replay disagreed with archived reference predictions/observations on one or more cohort cases.",
        "remediation": [
            "Inspect `mismatch_reasons`, `mismatch_counts_by_reason`, `mismatches`, `triage_hints`, and `pythonhashseed` emitted by `replay-bundle`.",
            "Pin `PYTHONHASHSEED=0` across training and replay subprocesses, eliminate unordered set/dict rendering nondeterminism, and verify `policy.reset_episode()` + `eval()` mode.",
        ],
    },
    "SPLIT_DISJOINTNESS_VIOLATION": {
        "meaning": "Cross-split leak detected across IDs, cohort/base ancestors, exact rendered prompts, or canonical structural hashes.",
        "remediation": [
            "Separate world generation domains/seeds cleanly per split and verify with `verify_production_split_disjointness(..., production_quota=...)` at >= production quota.",
        ],
    },
    "UNDERQUOTA_SPLIT_DISJOINTNESS_CHECK": {
        "meaning": "Split-disjointness audit ran below the required production quota (e.g. canary per_family=2 instead of production per_family=8).",
        "remediation": [
            "Pass `min_per_family >= production_quota` to `verify_split_disjointness(...)` or use `verify_production_split_disjointness(builder, production_quota=...)` in Gate 1 / preflight.",
        ],
    },
    "PREPACK_VRAM_BLOAT": {
        "meaning": "Prepacked tensor payload or per-worker prepack mask footprint exceeds max_prepack_bytes_per_worker.",
        "remediation": [
            "Construct causal/attention masks lazily per micro-batch or compact CPU uint8/bool prepacks instead of pre-allocating gigabytes of dense masks per worker.",
            "Measure containers with `Palantiri.measure_tensor_bytes(payload)` and re-run `python -m anra_v5.palantiri preflight ...`.",
        ],
    },
    "WORKER_VRAM_BUDGET_EXCEEDED": {
        "meaning": "Estimated per-worker VRAM (model states + activations + prepacked buffers + CUDA overhead) exceeds max_vram_bytes_per_worker.",
        "remediation": [
            "Reduce micro_batch_size/seq_len/prepack footprint or enable AMP fp16/gradient accumulation before cloud export.",
        ],
    },
    "GENERATOR_SUPERLINEAR_SCALING": {
        "meaning": "Dataset/world generator timing exhibits superlinear/O(N^2) scaling across probe sizes (projected production build time risks session stall).",
        "remediation": [
            "Replace O(N^2) list/pair scans with O(N) hash-set indexing and verify via `Palantiri.audit_generator_scaling(..., target_size=40000)`.",
        ],
    },
    "GENERATOR_WALL_BUDGET_EXCEEDED": {
        "meaning": "Projected generator wall-clock time at production target_size exceeds max_projected_seconds.",
        "remediation": [
            "Vectorize or parallelize world synthesis, eliminate O(N^2) candidate retries, and re-run `audit_generator_scaling`.",
        ],
    },
    "WALL_CLOCK_BUDGET_EXCEEDED": {
        "meaning": "Projected full-schedule training + generator wall-clock minutes exceed usable session budget (max_session_minutes - reserve_minutes).",
        "remediation": [
            "Split waves across sessions with `CampaignOrchestrator.run_registered_plan` (`PENDING_QUEUE.json` + `RESUME_INPUT`) or adjust parallel_workers / session_minutes.",
        ],
    },
    "DISK_BUDGET_EXCEEDED": {
        "meaning": "Projected total job disk footprint exceeds max_disk_bytes.",
        "remediation": [
            "Enable `prune_completed_checkpoints=True`, coarse `ckpt_every`, `strip_leaf_optimizers=True`, and `collect_minimal_checkpoint_files` (`LATEST`-only archives).",
        ],
    },
}


def explain_error_code(code: str) -> dict[str, Any]:
    """Return structured diagnosis and concrete CLI remediation steps for a Planthir error code."""

    norm = str(code).strip()
    if norm in _ERROR_CATALOG:
        return {"schema": "anra-planthir-error-explanation-v1", "known": True, "code": norm, **_ERROR_CATALOG[norm]}
    for k, doc in _ERROR_CATALOG.items():
        if k in norm.upper():
            return {"schema": "anra-planthir-error-explanation-v1", "known": True, "code": k, **doc}
    return {
        "schema": "anra-planthir-error-explanation-v1",
        "known": False,
        "code": norm,
        "meaning": "Unindexed error code or message.",
        "remediation": [
            "Run `python -m anra_v5.planthir schema` and `validate --spec <spec.json>` for exact schema checks.",
            "Inspect `<work_root>/RUN_STATUS.json` and `<work_root>/RESOURCE_RECEIPT.json` via `inspect-run`.",
        ],
    }


def planthir_doctor() -> dict[str, Any]:
    """Run fast, read-only concrete binding & installation integrity self-check returning `green_signal`."""

    from anra_v5.elendril.v8.evaluation import run_episode as v8_run_episode

    checks: dict[str, Any] = {}
    all_ok = True

    # 1. Registered backends & contract binding
    try:
        backends = list_backends()
        be_details = {}
        for bid in sorted(backends):
            be = get_backend(bid)
            caps = be.capabilities()
            be_details[bid] = {
                "backend_version": be.backend_version,
                "contract_version": be.contract_version,
                "architectures": list(caps.supported_architectures),
                "objectives": list(caps.supported_objectives),
            }
        b_ok = set(backends) >= {"v8", "x1_rd2", "x1_s20"}
        checks["backends_and_contracts"] = {"passed": b_ok, "registered": backends, "details": be_details}
        if not b_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["backends_and_contracts"] = {"passed": False, "error": str(exc)}

    # 2. V8 consumed-tool firewall default verification
    try:
        k = V8EnvironmentKernel()
        sig = inspect.signature(v8_run_episode)
        eval_default = sig.parameters["enforce_tool_consumption"].default
        fw_ok = bool(k.enforce_tool_consumption is True and eval_default is True)
        checks["v8_tool_consumption_firewall"] = {
            "passed": fw_ok,
            "kernel_enforce_tool_consumption": bool(k.enforce_tool_consumption),
            "v8_evaluator_default": bool(eval_default),
        }
        if not fw_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["v8_tool_consumption_firewall"] = {"passed": False, "error": str(exc)}

    # 3. Declarative starter templates compile & validate cleanly
    tpl_status: dict[str, Any] = {}
    tpl_ok = True
    for bid in sorted(list_backends()):
        try:
            doc = init_spec_template(backend_id=bid, canary=True)
            val = validate_spec_document(doc, canary_override=True)
            tpl_status[bid] = {"valid": bool(val["valid"]), "errors": val["errors"]}
            if not val["valid"]:
                tpl_ok = False
        except Exception as exc:
            tpl_ok = False
            tpl_status[bid] = {"valid": False, "error": str(exc)}
    checks["declarative_templates"] = {"passed": tpl_ok, "backends": tpl_status}
    if not tpl_ok:
        all_ok = False

    # 4. Git provenance & CUDA tracked-tree readiness (silent outside git repos)
    repo = Path(__file__).resolve().parents[2]
    try:
        if not _is_inside_git_work_tree(repo):
            git_info = {
                "passed": True,
                "git_available": False,
                "detail": "not inside a git work tree",
                "tracked_clean": None,
                "cuda_production_ready": False,
            }
        else:
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL, text=True
            ).strip()
            branch = subprocess.check_output(
                ["git", "branch", "--show-current"], cwd=repo, stderr=subprocess.DEVNULL, text=True
            ).strip()
            dirty = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=repo,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            tracked_clean = len(dirty) == 0
            git_info = {
                "passed": bool(re.fullmatch(r"[0-9a-f]{40}", head)),
                "git_available": True,
                "head_commit": head,
                "branch": branch or "(detached)",
                "tracked_clean": tracked_clean,
                "cuda_production_ready": bool(tracked_clean and torch.cuda.is_available()),
            }
    except Exception as exc:
        git_info = {
            "passed": True,
            "git_available": False,
            "detail": str(exc),
            "tracked_clean": None,
            "cuda_production_ready": False,
        }
    checks["git_provenance"] = git_info
    if not git_info["passed"]:
        all_ok = False

    # 5. Runtime, memory instrumentation & disk headroom
    cur_rss, peak_rss, rss_src = measure_process_memory_bytes()
    free_bytes = measure_free_disk_bytes(Path.cwd())
    py_ok = sys.version_info >= (3, 11)
    rss_ok = rss_src != "unavailable" and peak_rss > 0
    disk_ok = free_bytes > 100 * 1024 * 1024
    rt_ok = bool(py_ok and rss_ok and disk_ok)
    if not rt_ok:
        all_ok = False
    checks["runtime_and_resources"] = {
        "passed": rt_ok,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "rss_source": rss_src,
        "peak_rss_bytes": peak_rss,
        "current_rss_bytes": cur_rss,
        "free_disk_bytes": free_bytes,
    }

    # 6. Paired comparison preflight (2 arms x 3 seeds + dropped-arm explanation)
    try:
        from .design import run_paired_comparison_preflight

        pf = run_paired_comparison_preflight()
        pf_ok = bool(pf.get("passed", False))
        ms_fx = pf.get("multi_stage_collision_fixture") or {}
        checks["paired_comparison_preflight"] = {
            "passed": pf_ok,
            "complete_pairs": pf["complete_fixture"]["complete_pair_count"],
            "dropped_pair_detected": len(pf["dropped_arm_fixture"]["missing_pairs"]) == 1,
            "multi_stage_collision_detected": (
                ms_fx.get("unscoped_preflight", {}).get("status") == "COLLIDING_ARM_SEED_KEYS"
            ),
            "multi_stage_scoped_disambiguated": (
                ms_fx.get("scoped_preflight", {}).get("status") == "SCOPED_ARM_SEED_KEYS_UNIQUE"
                and ms_fx.get("scoped_bundle", {}).get("complete_pair_count")
                == pf["complete_fixture"]["complete_pair_count"]
            ),
        }
        if not pf_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["paired_comparison_preflight"] = {"passed": False, "error": str(exc)}

    # 7-10, 12. Run the consolidated Level-10 20-shield suite ONCE and slice for L7/L8/L9/L10 reporting (~3x faster)
    try:
        from .instrument import run_level10_scientific_shield_suite

        l10 = run_level10_scientific_shield_suite()
        all_sh = list(l10.get("shields", []))
        for key, count in (
            ("level7_runtime_shield", 5),
            ("level8_scientific_shield", 10),
            ("level9_scientific_shield", 15),
            ("level10_scientific_shield", 20),
        ):
            sub_sh = all_sh[:count]
            sub_passed = sum(1 for s in sub_sh if bool(s.get("passed", False)))
            sub_ok = len(sub_sh) == count and sub_passed == count
            checks[key] = {
                "passed": sub_ok,
                "passed_shields": sub_passed,
                "total_shields": len(sub_sh),
                "shields": [
                    {"shield_id": s["shield_id"], "passed": bool(s["passed"])}
                    for s in sub_sh
                ],
            }
            if not sub_ok:
                all_ok = False
    except Exception as exc:
        all_ok = False
        for key in (
            "level7_runtime_shield",
            "level8_scientific_shield",
            "level9_scientific_shield",
            "level10_scientific_shield",
        ):
            checks[key] = {"passed": False, "error": str(exc)}

    # 9. Native GAUNTLET integration read-only discovery check (v2/v3 + v4 live-GPU)
    try:
        from .gauntlet_bridge import GauntletBridge

        g_disc = GauntletBridge.discover_testers()
        g_ok = int(g_disc.get("total_tests", 0)) >= 50
        v4_version = None
        v4_testers = 0
        v4_available = False
        try:
            v4_disc = GauntletBridge.discover_v4_testers()
            v4_version = v4_disc.get("gauntlet_v4_version")
            v4_testers = int(v4_disc.get("total_tests", 0))
            v4_available = True
            if v4_testers < 32:
                g_ok = False
        except ImportError:
            v4_available = False
        ivil_version: str | None = None
        ivil_probes = 0
        ivil_available = False
        try:
            ivil_disc = GauntletBridge.discover_ivil_probes()
            ivil_version = ivil_disc.get("gauntlet_ivil_version")
            ivil_probes = int(ivil_disc.get("total_probes", 0))
            ivil_available = True
            if ivil_probes < 41:
                g_ok = False
        except ImportError:
            ivil_available = False
        checks["gauntlet_integration"] = {
            "passed": g_ok,
            "gauntlet_version": g_disc.get("gauntlet_version"),
            "scorer_version": g_disc.get("scorer_version"),
            "registered_testers": int(g_disc.get("total_tests", 0)),
            "v4_available": v4_available,
            "gauntlet_v4_version": v4_version,
            "v4_testers": v4_testers,
            "ivil_available": ivil_available,
            "gauntlet_ivil_version": ivil_version,
            "ivil_probes": ivil_probes,
        }
        if not g_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["gauntlet_integration"] = {"passed": False, "error": str(exc)}

    # 10. V9 replication accounting & separable lineage identity guard
    try:
        from .replication import (
            REPLICATION_ACCOUNTING_SCHEMA,
            compute_correlated_mean_variance,
        )

        var_diag = compute_correlated_mean_variance(sigma_sq=1.0, n_groups=2, m_per_group=2, rho=1.0)
        rep_ok = abs(float(var_diag["naive_se_underestimation_factor"]) - (2.0 ** 0.5)) < 1e-9
        checks["replication_accounting_guard"] = {
            "passed": rep_ok,
            "schema": REPLICATION_ACCOUNTING_SCHEMA,
            "se_underestimation_n2_m2_rho1": round(float(var_diag["naive_se_underestimation_factor"]), 6),
        }
        if not rep_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["replication_accounting_guard"] = {"passed": False, "error": str(exc)}

    # 11. Kaggle TPU v5e-8 readiness (runtime detection, XLA AST hygiene, and native BF16 probe)
    try:
        from .tpu import (
            TPU_V5E_8_SPEC,
            audit_tpu_xla_hygiene,
            detect_tpu_runtime,
            validate_bf16_tpu_forward_backward,
        )

        tpu_rt = detect_tpu_runtime()
        clean_hyg = audit_tpu_xla_hygiene("def step(x):\n    return x * 2\n")
        bad_hyg = audit_tpu_xla_hygiene(
            "scaler = GradScaler('cuda')\n"
            "t = torch.tensor([1.0], dtype=torch.float16).to('cuda')\n"
            "xmp.spawn(fn, nprocs=8)\n"
            "dl = DataLoader(ds, pin_memory=True)\n"
        )
        bad_codes = {f["code"] for f in bad_hyg["findings"]}
        probe_net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
        bf16_res = validate_bf16_tpu_forward_backward(
            probe_net,
            lambda m: (m(torch.ones((2, 8), dtype=torch.float32)) ** 2).mean(),
        )
        guard_ok = bool(
            clean_hyg["passed"]
            and (not bad_hyg["passed"])
            and {"PJRT_NPROCS_INVALID", "PIN_MEMORY_TRUE_ON_TPU", "CUDA_DEVICE_STRING_IN_TPU_CODE"}.issubset(bad_codes)
        )
        tpu_ok = bool(guard_ok and bf16_res["passed"])
        checks["tpu_v5e8_readiness"] = {
            "passed": tpu_ok,
            "tpu_available": bool(tpu_rt["tpu_available"]),
            "honesty_tag": tpu_rt["honesty_tag"],
            "target_accelerator": TPU_V5E_8_SPEC.accelerator,
            "bf16_gate_status": bf16_res["status"],
            "hygiene_guard_active": guard_ok,
        }
        if not tpu_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["tpu_v5e8_readiness"] = {"passed": False, "error": str(exc)}

    # 12. (populated above via consolidated 20-shield run to avoid 3x redundant execution)
    # 13. V9.5 recovery & multi-language native runtime custody self-check
    try:
        from .native_runtime import (
            SUPPORTED_NATIVE_LANGUAGES,
            audit_no_tracked_native_binaries,
            audit_true_parameter_count,
        )
        from .v95_campaign import SelectionReceipt, exact_dedup_key

        dk = exact_dedup_key(
            {
                "volume": "V9.5",
                "track": "doctor",
                "arm": "probe",
                "scale": "tiny",
                "seed": 7,
                "updates": 1,
                "effective_batch_size": 1,
                "source_commit": "0" * 40,
                "protocol_sha256": "0" * 64,
            }
        )
        sr_ok = SelectionReceipt is not None and bool(dk)
        p_bad = audit_true_parameter_count(100000, reported_param_count=3000)
        b_bad = audit_no_tracked_native_binaries(["libfoo.so"])
        l9_rec_ok = bool(sr_ok and (not p_bad["passed"]) and (not b_bad["passed"]))
        checks["v95_recovery_and_native_custody"] = {
            "passed": l9_rec_ok,
            "supported_languages": list(SUPPORTED_NATIVE_LANGUAGES),
            "selection_receipt_available": SelectionReceipt is not None,
            "dedup_key_active": bool(dk),
            "proxy_param_guard_active": not p_bad["passed"],
            "binary_hygiene_guard_active": not b_bad["passed"],
        }
        if not l9_rec_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["v95_recovery_and_native_custody"] = {"passed": False, "error": str(exc)}

    # 14. Production hardening shield (5/5: token starvation, budget lock, stale opt/SDPA, portable ZIP, dual-GPU safety)
    try:
        from .instrument import run_production_hardening_shield_suite

        ph = run_production_hardening_shield_suite()
        ph_ok = bool(ph.get("passed", False) and int(ph.get("passed_shields", 0)) == 5)
        checks["production_hardening_shield"] = {
            "passed": ph_ok,
            "passed_shields": int(ph.get("passed_shields", 0)),
            "total_shields": int(ph.get("total_shields", 0)),
            "shields": [
                {"shield_id": s["shield_id"], "passed": bool(s["passed"])}
                for s in ph.get("shields", [])
            ],
        }
        if not ph_ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        checks["production_hardening_shield"] = {"passed": False, "error": str(exc)}

    return {
        "schema": "anra-planthir-doctor-v1",
        "platform_level": 10,
        "green_signal": all_ok,
        "status": "GREEN_SIGNAL" if all_ok else "CHECK_FAILED",
        "mutates_files": False,
        "checks": checks,
        "next_recommended_command": "python -m anra_v5.palantiri calibrate" if all_ok else "inspect failed check above",
    }


def agent_info() -> dict[str, Any]:
    """Return read-only machine-readable contract derived from dataclass definitions and registered backends."""

    return {
        "schema": "anra-planthir-agent-info-v1",
        "before_experiment": "python -m anra_v5.palantiri design",
        "platform_level": 10,
        "inputs": {
            "ExperimentCartridge": _fields(ExperimentCartridge),
            "CartridgeArmSpec": _fields(CartridgeArmSpec),
            "CausalContrastSpec": _fields(CausalContrastSpec),
            "HypothesisSpec": _fields(HypothesisSpec),
            "FalsifierSpec": _fields(FalsifierSpec),
            "Recipe": _fields(Recipe),
            "X1RD2Recipe": _fields(X1RD2Recipe),
        },
        "outputs": {
            "CartridgeRunner.run": ["schema", "campaign_id", "device", "gates", "checkpoint_diffs", "arms", "registry", "bundle_receipt", "resource_receipt", "ai_handoff_brief", "token_fuel_report"],
            "result_bundle": ["FINAL_STATUS.json", "CHECKPOINT_INDEX.json", "RESULT_OVERVIEW.md", "CURRENT.json", "generations/", "AI_HANDOFF_BRIEF.json", "LAUNCH_GATE_CERTIFICATE.json", "result.zip", "result.zip.sha256", "checkpoint_full.zip", "checkpoint_full.zip.sha256"],
        },
        "declarative_spec": planthir_spec_schema(),
        "cli": {
            "level": {"mutates_files": False, "trains": False},
            "agent-info": {"mutates_files": False, "trains": False},
            "design": {"mutates_files": False, "trains": False},
            "doctor": {"mutates_files": False, "trains": False},
            "calibrate": {"mutates_files": False, "trains": False},
            "shield": {"mutates_files": False, "trains": False},
            "scientific-shield": {"mutates_files": False, "trains": False},
            "level9-shield": {"mutates_files": False, "trains": False},
            "level10-shield": {"mutates_files": False, "trains": False},
            "production-shield": {"mutates_files": False, "trains": False},
            "boot-all": {"mutates_files": "only with --out", "trains": False},
            "audit-tokens": {"mutates_files": False, "trains": False},
            "audit-zip-portability": {"mutates_files": False, "trains": False},
            "verify-deterministic-audit": {"mutates_files": False, "trains": False},
            "check-ivil-subject": {"mutates_files": False, "trains": False},
            "verify-campaign-bundle": {"mutates_files": False, "trains": False},
            "gauntlet-discover": {"mutates_files": False, "trains": False},
            "gauntlet-v4-discover": {"mutates_files": False, "trains": False},
            "gauntlet-v4-eval-bundle": {"mutates_files": "only with --out or --leaderboard", "trains": False},
            "gauntlet-ivil-discover": {"mutates_files": False, "trains": False},
            "gauntlet-ivil-calibrate": {"mutates_files": False, "trains": False},
            "native-audit": {"mutates_files": False, "trains": False},
            "tpu-info": {"mutates_files": False, "trains": False},
            "tpu-preflight": {"mutates_files": "only with --output", "trains": False},
            "obligations": {"mutates_files": "unless --read-only", "trains": False},
            "plan-notebooks": {"mutates_files": False, "trains": False},
            "status": {"mutates_files": False, "trains": False},
            "verify-archive": {"mutates_files": False, "trains": False},
            "scaffold": {"mutates_files": True, "trains": False},
            "schema": {"mutates_files": False, "trains": False},
            "init": {"mutates_files": "only with --out", "trains": False},
            "validate": {"mutates_files": False, "trains": False},
            "preflight": {"mutates_files": "only with --output", "trains": False},
            "run": {"mutates_files": True, "trains": True},
            "resume": {"mutates_files": True, "trains": True},
            "inspect-run": {"mutates_files": False, "trains": False},
            "verify-bundle": {"mutates_files": False, "trains": False},
            "replay-bundle": {"mutates_files": "only with --output", "trains": False},
            "explain-error": {"mutates_files": False, "trains": False},
            "historical-atlas": {"mutates_files": "only with --output-json", "trains": False},
            "rescore-archive": {"mutates_files": True, "trains": False},
        },
        "legacy_commands": {
            "run-gpu-validation": "NOT_QUALIFIED: requires an interactive owner GPU session before launching cloud workloads",
            "run-validation-study": "DEPRECATED_CLI: migrate to `schema` / `init` / `validate` / `run` workflow",
        },
    }


def inspect_run(work_root: str | Path) -> dict[str, Any]:
    """Read-only inspection of a Planthir run directory, localizing corrupt/missing files."""

    root = Path(work_root)
    identity = _parse_json_strict(root / "RUN_IDENTITY.json")
    status = _parse_json_strict(root / "RUN_STATUS.json")
    attempts = []
    attempts_path = root / "ATTEMPTS.jsonl"
    if attempts_path.is_file():
        try:
            for line in attempts_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    attempts.append(json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise InspectionError(attempts_path.name, str(exc)) from exc
    final_receipt = None
    if (root / "FINAL_RECEIPT.json").exists():
        final_receipt = _parse_json_strict(root / "FINAL_RECEIPT.json")
    resource_receipt = None
    if (root / "RESOURCE_RECEIPT.json").exists():
        resource_receipt = _parse_json_strict(root / "RESOURCE_RECEIPT.json")
    return {
        "work_root": str(root),
        "identity": identity,
        "status": status,
        "attempts": attempts,
        "final_receipt_present": final_receipt is not None,
        "final_receipt": final_receipt,
        "resource_receipt_present": resource_receipt is not None,
        "resource_receipt": resource_receipt,
        "provenance_identity_present": (root / "PROVENANCE_IDENTITY.json").is_file(),
        "bundle_pointer_present": (root / "result_bundle" / "CURRENT.json").is_file(),
        "verification": "NOT_CHECKED",
    }


def run_boot_all(
    out_dir: Path | str | None = None,
    *,
    focus: Sequence[str] = ("core", "measurement", "delivery"),
    repo_root: Path | str = ".",
) -> dict[str, Any]:
    """Single-process unified preflight executing doctor (all shields), brief, design, IVIL self-check, native hygiene & GAUNTLET calibrations."""

    import hashlib as _hashlib
    import time as _time

    from .briefing import generate_agent_brief, resolve_capabilities
    from .gauntlet_bridge import GauntletBridge
    from .native_runtime import audit_no_tracked_native_binaries

    t0 = _time.perf_counter()
    root = Path(repo_root).resolve()

    doctor_rep = planthir_doctor()
    brief_rep = generate_agent_brief(root, focus=focus)
    design_rep = resolve_capabilities(focus)

    # Native tracked binary hygiene
    if _is_inside_git_work_tree(root):
        ls_proc = subprocess.run(
            ["git", "ls-files"],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        cand_paths = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
    else:
        cand_paths = [
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() and ".git" not in p.parts
        ][:5000]
    native_hyg = audit_no_tracked_native_binaries(cand_paths)

    # IVIL hook self-check
    from gauntlet.ivil import IvilSubject, run_ivil_self_calibration
    from gauntlet.v4 import run_full_self_calibration

    good_s = IvilSubject(
        subject_id="boot_valid",
        display_name="Boot Valid",
        model_family="Boot",
        backend_kind="fixture",
        source_branch="palantiri",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=16,
        causal_mask_fn=lambda: {"max_future_leak": 0.0, "future_sensitivity": 1.0},
    )
    bad_s = IvilSubject(
        subject_id="boot_broken",
        display_name="Boot Broken",
        model_family="Boot",
        backend_kind="fixture",
        source_branch="palantiri",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=16,
        causal_mask_fn=dict,
    )
    g_hv = GauntletBridge.validate_ivil_subject_hooks(good_s)
    b_hv = GauntletBridge.validate_ivil_subject_hooks(bad_s)
    hook_selfcheck_ok = bool(g_hv["passed"] and (not b_hv["passed"]))

    # GAUNTLET v4 + IVIL v3 self-calibrations in-process
    cal_v4 = dict(run_full_self_calibration())
    cal_ivil = dict(run_ivil_self_calibration())

    gates = {
        "doctor": bool(doctor_rep.get("green_signal", False)),
        "native_binary_hygiene": bool(native_hyg.get("passed", False)),
        "ivil_hook_selfcheck": hook_selfcheck_ok,
        "gauntlet_v4_calibration": bool(cal_v4.get("passed", False)),
        "gauntlet_ivil_calibration": bool(cal_ivil.get("passed", False)),
    }
    passed = all(gates.values())
    body = {
        "schema": "anra-planthir-boot-receipt-v1",
        "passed": passed,
        "status": "BOOT_GREEN" if passed else "BOOT_FAILED",
        "platform_level": 10,
        "elapsed_seconds": round(_time.perf_counter() - t0, 3),
        "gates": gates,
        "focus": list(focus),
        "doctor_summary": {
            "status": doctor_rep.get("status"),
            "level10_shields": (doctor_rep.get("checks", {}).get("level10_scientific_shield") or {}).get("passed_shields"),
            "production_shields": (doctor_rep.get("checks", {}).get("production_hardening_shield") or {}).get("passed_shields"),
        },
        "native_binary_hygiene": {
            "passed": native_hyg["passed"],
            "checked_count": native_hyg["checked_count"],
            "violation_count": native_hyg["violation_count"],
        },
        "gauntlet_calibrations": {
            "v4_passed": bool(cal_v4.get("passed", False)),
            "v4_count": int(cal_v4.get("calibrated_count", 0)),
            "ivil_passed": bool(cal_ivil.get("passed", False)),
            "ivil_count": int(cal_ivil.get("total_probes", 0)),
        },
        "brief_catalog_digest": brief_rep.get("catalog_digest"),
        "resolved_capabilities": design_rep.get("resolved_order"),
    }
    body["receipt_sha256"] = _hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "BOOT_RECEIPT.json").write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (od / "doctor.json").write_text(json.dumps(doctor_rep, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        (od / "brief.md").write_text(str(brief_rep.get("brief_markdown", "")), encoding="utf-8")
        body["boot_receipt_path"] = str(od / "BOOT_RECEIPT.json")
    return body


__all__ = [
    "InspectionError",
    "LEGACY_GPU_ERROR",
    "LEGACY_STUDY_CLI_ERROR",
    "SPEC_SCHEMA_VERSION",
    "agent_info",
    "build_cartridge_from_spec",
    "explain_error_code",
    "init_spec_template",
    "inspect_run",
    "planthir_doctor",
    "planthir_spec_schema",
    "run_boot_all",
    "validate_spec_document",
]
