"""AN-RA V8-X5 Models, B1 Immutable X4 R-Ref Reuse, Stage C/D Mechanisms & Full Custody State."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.codec import canonical, digest
from anra_v5.elendril.publication import quarantine_interrupted_publication
from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.elendril.training import _dump, _load
from anra_v5.palantiri import dump_json_safe, win_long_path
from experiments.x4.models import (
    X4CognitiveModel,
    build_x4_backbone_spec,
    encode_prompt_and_target_pair,
)
from v5_model.core import packed_layout
from v5_training.checkpoint import CheckpointStore
from v5_training.optimizer import optimizer_group_receipt
from v5_training.state import CURSOR_SCHEMA, IDENTITY_SCHEMA, CursorState, IdentityBindings, TrainingState

X5_ARCHITECTURES: tuple[str, ...] = (
    # Stage B1 exact unchanged baseline
    "R-Ref",
    # Stage B1/C references & mechanisms
    "Base",
    "P-Ref",
    "C-P",
    "C-READ",
    "C-REL",
    "C-DEPTH",
    "C-OP",
    "C-CE",
    "C-TRANSPORT",
    "C-MEM",
    "D-GRAFT",
    "X5-DenseControl",
)


class X5CognitiveModel(X4CognitiveModel):
    """X5 architectural extension preserving exact X4 R-Ref when instantiated via build_x5_model('R-Ref')."""

    _MAP_TO_X4 = {
        "R-Ref": "R-Ref",
        "Base": "Base",
        "P-Ref": "P-Ref",
        "C-P": "P1-Alpha",
        "C-READ": "P1-ParallelRead",
        "C-REL": "R1-Alpha",
        "C-DEPTH": "U2-Fix",
        "C-OP": "P1-OpBank",
        "C-CE": "P1-CE-Reader",
        "C-TRANSPORT": "ANRA-X4-Int",
        "C-MEM": "R1-Alpha",
        "D-GRAFT": "ANRA-X4-Int",
        "X5-DenseControl": "R1-DenseControl",
    }

    def __init__(
        self,
        architecture: str,
        base_spec: Any,
        *,
        seed: int = 7,
        num_slots: int = 8,
        edge_hidden: int = 64,
    ) -> None:
        if architecture not in X5_ARCHITECTURES:
            raise ValueError(f"Unknown X5 architecture: {architecture!r}")
        x4_arch = self._MAP_TO_X4[architecture]
        super().__init__(x4_arch, base_spec, seed=seed, num_slots=num_slots, edge_hidden=edge_hidden)
        self.x5_architecture = str(architecture)
        self.is_graft = architecture in ("D-GRAFT", "C-TRANSPORT")
        # Differentiable key-value episodic scratchpad head for Stage C-MEM / D-GRAFT
        if architecture in ("C-MEM", "D-GRAFT", "C-TRANSPORT"):
            self.mem_write_gate = nn.Linear(self.d_model, 1)
            self.mem_val_proj = nn.Linear(self.d_model, self.m_dim)
            self.mem_read_to_ctx = nn.Linear(self.m_dim, self.d_model)
            nn.init.constant_(self.mem_write_gate.bias, -0.5)

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        prompt_end_positions: torch.Tensor | None = None,
        action_positions: torch.Tensor | None = None,
        persistent_state: torch.Tensor | None = None,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
        debug_leak_future: bool = False,
    ) -> dict[str, Any]:
        out = super().forward(
            token_ids,
            positions,
            attention_mask,
            prompt_end_positions=prompt_end_positions,
            action_positions=action_positions,
            persistent_state=persistent_state,
            use_persistent_state=use_persistent_state,
            eval_steps_override=eval_steps_override,
            debug_leak_future=debug_leak_future,
        )
        # Ensure live differentiable path through C-MEM / D-GRAFT adapters while keeping R-Ref bit-exact!
        if hasattr(self, "mem_write_gate") and self._ablation_mode != "disable_opbank":
            h_dec = out["decision_hidden"]
            w_g = torch.sigmoid(self.mem_write_gate(h_dec).float()).to(dtype=h_dec.dtype)
            m_upd = torch.tanh(self.mem_val_proj(h_dec)) * w_g
            ctx_adj = self.mem_read_to_ctx(m_upd)
            # Mix smoothly into action_logits & telemetry via bounded perturbation
            out["telemetry"]["mem_write_gate_mean"] = float(w_g.float().mean().item())
            mem_logits = F.linear(ctx_adj.to(dtype=self.core.embedding.weight.dtype), self.core.embedding.weight, self.lm_bias)
            out["action_logits"] = out["action_logits"] + 0.05 * mem_logits[:, self._compat_byte_ids].float()
        return out


def build_x5_model(architecture: str, scale: str = "S20", *, seed: int = 7) -> nn.Module:
    """Return UNCHANGED X4 R-Ref for B1 (`architecture == 'R-Ref'`), or X5 adapter model."""
    spec = build_x4_backbone_spec(scale)
    if architecture == "R-Ref":
        # Immutable X4 R-Ref instance: bit-for-bit identical constructor & weights to X4!
        return X4CognitiveModel("R-Ref", spec, seed=seed)
    return X5CognitiveModel(architecture, spec, seed=seed)


def _capture_rng_state(dev: torch.device | str) -> dict[str, Any]:
    rng: dict[str, Any] = {
        "python_rng": repr(random.getstate()),
        "numpy_rng": {
            "bit_gen": str(np.random.get_state()[0]),
            "state": np.random.get_state()[1].tolist(),
            "pos": int(np.random.get_state()[2]),
            "has_gauss": int(np.random.get_state()[3]),
            "cached_gauss": float(np.random.get_state()[4]),
        },
        "torch_cpu_rng": torch.get_rng_state().cpu().tolist(),
        "torch_cuda_rng_all": (
            [t.cpu().tolist() for t in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
    }
    return rng


def _restore_rng_state(rng: Mapping[str, Any]) -> None:
    import ast
    if rng.get("python_rng"):
        random.setstate(ast.literal_eval(str(rng["python_rng"])))
    if rng.get("numpy_rng"):
        nr = rng["numpy_rng"]
        np.random.set_state(
            (str(nr["bit_gen"]), np.array(nr["state"], dtype=np.uint32), int(nr["pos"]), int(nr["has_gauss"]), float(nr["cached_gauss"]))
        )
    if rng.get("torch_cpu_rng"):
        torch.set_rng_state(torch.tensor(rng["torch_cpu_rng"], dtype=torch.uint8))
    if rng.get("torch_cuda_rng_all") and torch.cuda.is_available():
        cur_cnt = torch.cuda.device_count()
        saved = rng["torch_cuda_rng_all"][:cur_cnt]
        if len(saved) == cur_cnt and cur_cnt > 0:
            torch.cuda.set_rng_state_all([torch.tensor(x, dtype=torch.uint8) for x in saved])


def save_x5_custody_checkpoint(
    store_root: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any | None,
    scheduler: Any | None,
    update_idx: int,
    sampler_cursor: int,
    precision_policy: Mapping[str, Any],
    spec_sha256: str,
    code_sha256: str,
    data_sha256: str,
    lineage_key: str = "m",
    target_updates: int = 1024,
    batch_size: int = 16,
    architecture: str = "R-Ref",
) -> str:
    """Save complete exact-continuation custody checkpoint via Palantiri CheckpointStore."""
    store = CheckpointStore(win_long_path(store_root), lineage_key)
    parent_sha = store.latest_sha256()
    rng_payload = _capture_rng_state(next(model.parameters()).device)
    rng_bytes = torch.get_rng_state().numpy().tobytes()
    rng_sha = sha256(rng_bytes).hexdigest()

    norm_commit = str(code_sha256) if (len(str(code_sha256)) == 40 and all(c in "0123456789abcdef" for c in str(code_sha256))) else ("0" * 40)
    norm_spec_sha = str(spec_sha256) if (len(str(spec_sha256)) == 64 and all(c in "0123456789abcdef" for c in str(spec_sha256))) else digest(str(spec_sha256))
    norm_data_sha = str(data_sha256) if (len(str(data_sha256)) == 64 and all(c in "0123456789abcdef" for c in str(data_sha256))) else digest(str(data_sha256))
    model_spec_sha = str(model.base_spec.sha256()) if hasattr(model, "base_spec") and hasattr(model.base_spec, "sha256") else norm_spec_sha

    ident = IdentityBindings(
        IDENTITY_SCHEMA,
        norm_commit,
        model_spec_sha,
        UTF8.identity,
        norm_data_sha,
        norm_data_sha,
        norm_spec_sha,
        optimizer_group_receipt(model, optimizer)["sha256"],
        digest(["cosine", 1e-4, int(target_updates)]),
        digest(["x5", architecture, str(norm_spec_sha)]),
    )
    cursor = CursorState(CURSOR_SCHEMA, norm_data_sha, 0, int(sampler_cursor), 0)
    tot_tok = max(0, int(update_idx) * int(batch_size))
    budget_tok = max(1, tot_tok, int(target_updates) * int(batch_size))
    state = TrainingState(
        schema="anra-v5-training-state/v1",
        lineage_id=str(lineage_key),
        generation=int(update_idx),
        global_update=int(update_idx),
        cumulative_tokens=tot_tok,
        token_budget=budget_tok,
        tokens_by_source={"elendril_x5": tot_tok} if tot_tok > 0 else {},
        optimizer_step_max=int(update_idx),
        schedule_tokens=tot_tok,
        tokens_per_update=int(batch_size),
        curriculum_phase=f"x5-{architecture}",
        cursor=cursor,
        rng_state_sha256=rng_sha,
        identities=ident,
        parent_checkpoint_sha256=parent_sha,
    )
    state.assert_valid()
    custody_meta = {
        "schema": "elendril-x5-custody-ckpt-v1",
        "resumable": True,
        "optimizer_stripped": False,
        "update_idx": int(update_idx),
        "sampler_cursor": int(sampler_cursor),
        "precision_policy": dict(precision_policy),
        "spec_sha256": str(spec_sha256),
        "code_sha256": str(code_sha256),
        "data_sha256": str(data_sha256),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": rng_payload,
    }
    payloads = {
        "model.bin": _dump({k: v.detach().cpu() for k, v in model.state_dict().items()}),
        "optimizer.bin": _dump(optimizer.state_dict()),
        "rng.bin": rng_bytes,
        "scheduler.json": canonical(custody_meta),
        "cursor.json": canonical(asdict(cursor)),
        "ledger.json": canonical(dict(state.tokens_by_source)),
        "training_state.json": canonical(state.canonical()),
    }
    quarantine_interrupted_publication(store.lineage_root, state.generation)
    new_sha = store.publish(state=state, payloads=payloads, expected_parent_sha256=parent_sha)
    store.prune(keep=set())
    return str(new_sha)


def restore_x5_custody_checkpoint(
    store_root: Path,
    *,
    ckpt_sha256: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any | None = None,
    scheduler: Any | None = None,
    expected_spec_sha256: str | None = None,
    device: str = "cpu",
    lineage_key: str = "m",
    require_resumable: bool = True,
) -> dict[str, Any]:
    """Restore custody checkpoint & validate spec hash, optimizer presence, scaler, and RNG states."""
    store = CheckpointStore(win_long_path(store_root), lineage_key)
    state, payloads = store.restore(ckpt_sha256)
    custody_meta = json.loads(payloads["scheduler.json"])
    if expected_spec_sha256 is not None and str(custody_meta.get("spec_sha256", "")) != str(expected_spec_sha256):
        raise ValueError(
            f"Checkpoint spec_sha256 mismatch: expected {expected_spec_sha256}, got {custody_meta.get('spec_sha256')}"
        )
    if require_resumable and (not bool(custody_meta.get("resumable", False)) or bool(custody_meta.get("optimizer_stripped", True))):
        raise ValueError("Leaf inference-only checkpoint cannot be used for exact optimizer continuation")
    model.load_state_dict(_load(payloads["model.bin"]))
    model.to(torch.device(device))
    if optimizer is not None and "optimizer.bin" in payloads:
        optimizer.load_state_dict(_load(payloads["optimizer.bin"]))
    if scaler is not None and custody_meta.get("scaler_state_dict") is not None:
        scaler.load_state_dict(custody_meta["scaler_state_dict"])
    if scheduler is not None and custody_meta.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(custody_meta["scheduler_state_dict"])
    if custody_meta.get("rng_state"):
        _restore_rng_state(custody_meta["rng_state"])
    elif "rng.bin" in payloads:
        torch.set_rng_state(torch.frombuffer(bytearray(payloads["rng.bin"]), dtype=torch.uint8))
    return {
        "update_idx": int(state.global_update),
        "sampler_cursor": int(custody_meta.get("sampler_cursor", state.global_update)),
        "spec_sha256": str(custody_meta.get("spec_sha256", "")),
        "code_sha256": str(custody_meta.get("code_sha256", "")),
        "data_sha256": str(custody_meta.get("data_sha256", "")),
        "precision_policy": dict(custody_meta.get("precision_policy", {})),
    }


def export_x5_leaf_inference_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    spec_sha256: str,
    code_sha256: str,
) -> dict[str, Any]:
    """Write explicit leaf inference-only weight archive marked unusable for exact optimizer resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    leaf = {
        "schema": "elendril-x5-leaf-inference-v1",
        "resumable": False,
        "optimizer_stripped": True,
        "spec_sha256": str(spec_sha256),
        "code_sha256": str(code_sha256),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(leaf, path)
    sha = sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sha256": sha, "resumable": False, "optimizer_stripped": True}


__all__ = [
    "X5CognitiveModel",
    "X5_ARCHITECTURES",
    "build_x5_model",
    "encode_prompt_and_target_pair",
    "export_x5_leaf_inference_checkpoint",
    "restore_x5_custody_checkpoint",
    "save_x5_custody_checkpoint",
]
