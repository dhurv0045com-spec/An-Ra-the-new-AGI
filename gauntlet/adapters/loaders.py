"""Discovery and manifest-driven loaders for local subjects without launching training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import importlib

from gauntlet.adapters.reference_model import (
    REFERENCE_ARCHITECTURES,
    build_gauntlet_model,
    compute_reference_objective_losses,
    get_default_objective_fn,
)

from gauntlet.contracts import AdapterCapabilities, SubjectManifest
from gauntlet.protocols.panels import build_panel

from .base import SubjectAdapter
from .models import (
    ArchiveReceiptAdapter,
    CheckpointArtifactAdapter,
    DatasetAdapter,
    ObjectiveAlgorithmAdapter,
    X7ModelAdapter,
)
from .oracles import (
    AbstainingPolicy,
    CorruptedOutputPolicy,
    ExactOraclePolicy,
    FamilyShortcutPolicy,
    LastRowCopyPolicy,
    RandomBytePolicy,
)


def discover_local_subjects(repo_root: Path | str = ".") -> dict[str, Any]:
    """Scan repository for available checkpoints, experiment modules, datasets, and historical results."""
    root = Path(repo_root).resolve()
    checkpoints = sorted(
        str(p.relative_to(root))
        for ext in ("*.pt", "*.pth", "*.ckpt")
        for p in root.rglob(ext)
        if ".git" not in p.parts
    )
    zips = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*.zip")
        if ".git" not in p.parts
    )
    experiment_modules = sorted(
        p.name for p in (root / "experiments").iterdir() if p.is_dir() and not p.name.startswith("_")
    ) if (root / "experiments").is_dir() else []
    result_programs = sorted(
        p.name for p in (root / "Experiment Result").iterdir() if p.is_dir()
    ) if (root / "Experiment Result").is_dir() else []
    return {
        "repo_root": str(root),
        "checkpoints_found": checkpoints,
        "archives_found": zips,
        "experiment_modules": experiment_modules,
        "result_programs": result_programs,
        "builtin_policies": [
            "oracle",
            "random",
            "family_shortcut",
            "last_row_copy",
            "abstain",
            "corrupt_0xb5",
        ],
        "builtin_architectures": list(REFERENCE_ARCHITECTURES),
        "builtin_objectives": [
            "gauntlet:gauntlet-ce-v1",
            "gauntlet:gauntlet-action-choice-v1",
            "gauntlet:gauntlet-utility-choice-v1",
            "x7:pure-ce",
            "x7b:pure-ce-x7b-v1",
            "x7b:action-choice-x7b-v1",
            "x7b:utility-choice-x7b-v1",
        ],
    }


def load_builtin_policy(name: str) -> SubjectAdapter:
    key = str(name).strip().lower()
    if key == "oracle":
        return ExactOraclePolicy()
    if key == "random":
        return RandomBytePolicy()
    if key in ("family_shortcut", "shortcut"):
        return FamilyShortcutPolicy()
    if key in ("last_row_copy", "last_row"):
        return LastRowCopyPolicy()
    if key == "abstain":
        return AbstainingPolicy()
    if key in ("corrupt", "corrupt_0xb5"):
        return CorruptedOutputPolicy()
    raise ValueError(f"Unknown builtin policy: {name!r}")


def load_subject_from_manifest(manifest_path: Path | str) -> SubjectAdapter:
    """Load a subject adapter from a JSON manifest file without invoking training."""
    p = Path(manifest_path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    kind = str(doc.get("subject_kind", "")).strip().lower()
    if kind == "data":
        panel_id = str(doc.get("panel_id", "public_anchor_v1"))
        panel = build_panel(panel_id, parents_per_family=int(doc.get("parents_per_family", 2)))
        splits = doc.get("splits")
        if splits is None:
            rows = [
                {
                    "case_id": c.case_id,
                    "parent_id": c.parent_id,
                    "family": c.family,
                    "renderer": c.renderer,
                    "is_edited": c.is_edited,
                    "edit_relevance": c.edit_relevance,
                    "ladder_level": c.ladder_level,
                    "prompt": c.public_prompt,
                    "available_actions": list(c.available_actions),
                    "value_kind": c.value_kind,
                    "gold_op": c.gold_op,
                    "gold_payload": c.gold_payload,
                    "structural_key": c.structural_key,
                }
                for c in panel.cases
            ]
            splits = {"anchor": rows}
        return DatasetAdapter(
            subject_id=str(doc.get("subject_id", panel_id)),
            splits=splits,
            intended_recipe=doc.get("intended_recipe"),
            is_fixture=bool(doc.get("is_fixture", False)),
            intended_claim=str(doc.get("intended_claim", "Audit dataset manifest")),
        )

    if kind == "algorithm":
        obj_spec = str(doc.get("objective", "default"))
        if obj_spec == "default":
            fn, obj_name = get_default_objective_fn()
        elif obj_spec.startswith("gauntlet:"):
            obj_name = obj_spec.split(":", 1)[1]
            fn = compute_reference_objective_losses
        elif obj_spec.startswith("x7b:"):
            obj_name = obj_spec.split(":", 1)[1]
            fn = importlib.import_module("experiments.x7b.math").compute_x7b_objective_losses
        elif obj_spec.startswith("x7:"):
            obj_name = obj_spec.split(":", 1)[1]
            fn = importlib.import_module("experiments.x7.objectives").compute_x7_objective_losses
        else:
            obj_name = obj_spec
            if obj_name.endswith("x7b-v1"):
                fn = importlib.import_module("experiments.x7b.math").compute_x7b_objective_losses
            else:
                fn = compute_reference_objective_losses
        return ObjectiveAlgorithmAdapter(
            subject_id=str(doc.get("subject_id", obj_spec)),
            objective_fn=fn,
            objective_name=obj_name,
            is_fixture=bool(doc.get("is_fixture", False)),
            intended_claim=str(doc.get("intended_claim", f"Verify mathematical behavior of {obj_spec}")),
        )

    if kind == "checkpoint":
        ckpt = doc.get("checkpoint_path")
        if not ckpt:
            raise ValueError("checkpoint manifest requires 'checkpoint_path'")
        return CheckpointArtifactAdapter(
            ckpt,
            expected_parent_sha256=doc.get("expected_parent_sha256"),
            intended_claim=str(doc.get("intended_claim", "Evaluate checkpoint")),
            is_fixture=bool(doc.get("is_fixture", False)),
        )

    if kind == "architecture":
        arch = str(doc.get("architecture", "Base"))
        scale = str(doc.get("scale", "tiny"))
        seed = int(doc.get("seed", 7))
        model = build_gauntlet_model(arch, scale, seed=seed)
        return X7ModelAdapter(
            model,
            subject_id=str(doc.get("subject_id", f"arch-{arch}-{scale}")),
            architecture_id=arch,
            is_fixture=bool(doc.get("is_fixture", True)),
            intended_claim=str(doc.get("intended_claim", f"Verify architecture {arch}")),
        )

    if kind == "archive":
        root = doc.get("archive_path") or doc.get("run_dir")
        if not root:
            raise ValueError("archive manifest requires 'archive_path' or 'run_dir'")
        return ArchiveReceiptAdapter(root, is_fixture=bool(doc.get("is_fixture", False)))

    if kind == "model" and "policy" in doc:
        return load_builtin_policy(str(doc["policy"]))

    raise ValueError(f"Unsupported subject_kind in manifest: {kind!r}")


def build_branch_subject_manifest(
    *,
    branch: str,
    commit: str | None,
    changed_paths: Sequence[str],
    inferred_kind: str,
) -> SubjectManifest:
    """Create a SubjectManifest describing a Git branch diff without instantiating heavy weights."""
    return SubjectManifest(
        subject_id=f"branch-{branch}-{(commit or 'worktree')[:8]}",
        subject_kind=inferred_kind,
        branch=branch,
        commit=commit,
        component_paths=tuple(changed_paths),
        intended_claim=f"Targeted regression & audit for changes on {branch}",
        adapter_id="git-diff-planner",
        capabilities=AdapterCapabilities(
            has_dataset=(inferred_kind == "data"),
            has_objective=(inferred_kind == "algorithm"),
            has_archive=(inferred_kind == "archive"),
        ),
        unknown_reasons={"checkpoint_sha256": "branch diff planning does not train or load checkpoints by default"},
    )
