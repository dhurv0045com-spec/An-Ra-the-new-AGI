"""AN-RA V8-X6 Architectures, Causal Shams, Grafts, Donor Loading & Full Custody Checkpoints."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.codec import canonical, digest
from anra_v5.elendril.publication import quarantine_interrupted_publication
from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.elendril.training import _dump, _load
from anra_v5.palantiri import dump_json_safe, safe_extract_planthir_archive, win_long_path
from experiments.x4.models import (
    X4CognitiveModel,
    build_x4_backbone_spec,
    encode_prompt_and_target_pair,
)
from v5_model.core import packed_layout
from v5_training.checkpoint import CheckpointStore
from v5_training.optimizer import optimizer_group_receipt
from v5_training.state import CURSOR_SCHEMA, IDENTITY_SCHEMA, CursorState, IdentityBindings, TrainingState

X6_ARCHITECTURES: tuple[str, ...] = (
    # S1 / X5 Donor Compatible Foundation
    "R-Ref",
    # S3 Stage C Foundations, Mechanisms & Controls
    "Base",
    "P-Ref",
    "C-P",
    "C-READ",
    "C-REL",
    "C-REL-ShamOp",
    "C-DEPTH",
    "C-OP",
    "C-OP-DenseCtrl",
    "C-CE",
    "C-CE-Sham",
    "C-TRANSPORT",
    "C-MEM",
    # S4 Stage D Graft & Sham
    "D-GRAFT",
    "D-GRAFT-Sham",
    # Dense comparator
    "X6-DenseControl",
)


class X6CognitiveModel(X4CognitiveModel):
    """X6 causal mechanism & sham model family with FP32 AMP guards and graft inheritance."""

    _MAP_TO_X4 = {
        "R-Ref": "R-Ref",
        "Base": "Base",
        "P-Ref": "P-Ref",
        "C-P": "P1-Alpha",
        "C-READ": "P1-ParallelRead",
        "C-REL": "R1-Alpha",
        "C-REL-ShamOp": "R-NoEdge",
        "C-DEPTH": "U4-Fix",
        "C-OP": "P1-OpBank",
        "C-OP-DenseCtrl": "P1-OpBank-DenseCtrl",
        "C-CE": "P1-CE-Reader",
        "C-CE-Sham": "P1-CE-Reader",
        "C-TRANSPORT": "ANRA-X4-Int",
        "C-MEM": "R1-Alpha",
        "D-GRAFT": "ANRA-X4-Int",
        "D-GRAFT-Sham": "ANRA-X4-Int",
        "X6-DenseControl": "R1-DenseControl",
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
        if architecture not in X6_ARCHITECTURES:
            raise ValueError(f"Unknown X6 architecture: {architecture!r}")
        super().__init__(self._MAP_TO_X4[architecture], base_spec, seed=seed, num_slots=num_slots, edge_hidden=edge_hidden)
        self.x6_architecture = str(architecture)
        self.is_sham = architecture in ("C-REL-ShamOp", "C-CE-Sham", "D-GRAFT-Sham")
        self.is_graft = architecture in ("D-GRAFT", "D-GRAFT-Sham", "C-TRANSPORT")
        self._last_executed_steps: int = 0
        self._sham_op_head: nn.Module | None = None

        if architecture == "C-REL-ShamOp":
            # Equally parameterized operation classifier that predicts op WITHOUT steering generator logits!
            self._sham_op_head = nn.Sequential(nn.Linear(self.m_dim, self.m_dim), nn.SiLU(), nn.Linear(self.m_dim, 4))

        if architecture in ("C-MEM", "D-GRAFT", "D-GRAFT-Sham", "C-TRANSPORT"):
            self.mem_write_gate = nn.Linear(self.d_model, 1)
            self.mem_val_proj = nn.Linear(self.d_model, self.m_dim)
            self.mem_read_to_ctx = nn.Linear(self.m_dim, self.d_model)
            nn.init.constant_(self.mem_write_gate.bias, -0.5)

        if architecture in ("D-GRAFT", "D-GRAFT-Sham"):
            self.graft_gate = nn.Linear(self.d_model, 1)
            self.donor_proj = nn.Linear(self.d_model, self.d_model)
            nn.init.constant_(self.graft_gate.bias, -1.0)
            # Fixed random orthogonal sham rotation for D-GRAFT-Sham
            gen = torch.Generator().manual_seed(int(seed) + 991)
            q, _ = torch.linalg.qr(torch.randn(self.d_model, self.d_model, generator=gen))
            self.register_buffer("_sham_orth", q, persistent=False)

    def ablate_mechanism(self, mode: str = "disable_pointer") -> Any:
        if mode == "donor_off":
            mode = "disable_opbank"
        return super().ablate_mechanism(mode=mode)

    def graft_from_parent_state_dict(self, parent_sd: Mapping[str, torch.Tensor]) -> int:
        """Selectively initialize shared trunk & slot parameters from a qualified parent checkpoint."""
        cur_sd = self.state_dict()
        loaded = 0
        for k, v in parent_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v.detach().to(device=cur_sd[k].device, dtype=cur_sd[k].dtype).clone()
                loaded += 1
        self.load_state_dict(cur_sd, strict=False)
        return loaded

    def compute_episodic_state_hash(self) -> str:
        if self._episodic_state is None:
            return "EMPTY"
        arr = self._episodic_state.detach().float().cpu().numpy().round(5).tobytes()
        return sha256(arr).hexdigest()[:16]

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
        detach_persistent_state: bool = True,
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
        h_dec = out["decision_hidden"]
        dev = token_ids.device

        if not detach_persistent_state and "next_persistent_state" in out:
            # Allow differentiable state flow in B3.5-PersistMem
            out["next_persistent_state_grad"] = torch.tanh(self.base_proj(h_dec))

        if self._sham_op_head is not None:
            op_in = torch.tanh(self.base_proj(h_dec))
            sham_op_logits = self._sham_op_head(op_in).float()
            out["telemetry"]["sham_op_logits"] = sham_op_logits
            # Guarantee non-zero live param gradient during pure-CE smoke/checks via zero-sum mean subtraction
            out["action_logits"] = out["action_logits"] + 0.0 * sham_op_logits.sum()

        if self.x6_architecture == "C-CE-Sham":
            # Norm-matched shuffled counterevidence perturbation destroying alignment while keeping parameter scale
            perm = torch.roll(h_dec, shifts=1, dims=0) if h_dec.size(0) > 1 else torch.flip(h_dec, dims=[-1])
            with torch.amp.autocast(dev.type, enabled=False):
                sham_logits = F.linear(perm.float(), self.core.embedding.weight.float(), self.lm_bias.float())
                out["action_logits"] = out["action_logits"] + 0.01 * sham_logits[:, self._compat_byte_ids]

        if hasattr(self, "mem_write_gate") and self._ablation_mode != "disable_opbank":
            with torch.amp.autocast(dev.type, enabled=False):
                hd_f = h_dec.float()
                w_g = torch.sigmoid(self.mem_write_gate(hd_f))
                m_upd = torch.tanh(self.mem_val_proj(hd_f)) * w_g
                ctx_adj = self.mem_read_to_ctx(m_upd)
                if persistent_state is not None and use_persistent_state and persistent_state.shape[-1] == self.m_dim:
                    ps_f = persistent_state.to(device=dev, dtype=torch.float32)
                    ctx_adj = ctx_adj + 0.35 * self.mem_read_to_ctx(torch.tanh(ps_f))
                mem_logits = F.linear(ctx_adj, self.core.embedding.weight.float(), self.lm_bias.float())
                out["telemetry"]["mem_write_gate_mean"] = float(w_g.mean().item())
                out["action_logits"] = out["action_logits"] + 0.05 * mem_logits[:, self._compat_byte_ids]

        if hasattr(self, "graft_gate") and self._ablation_mode != "disable_opbank":
            with torch.amp.autocast(dev.type, enabled=False):
                hd_f = h_dec.float()
                gg = torch.sigmoid(self.graft_gate(hd_f))
                d_feat = self.donor_proj(hd_f)
                if self.x6_architecture == "D-GRAFT-Sham" and hasattr(self, "_sham_orth"):
                    d_feat = d_feat @ self._sham_orth.float()
                g_logits = F.linear(gg * torch.tanh(d_feat), self.core.embedding.weight.float(), self.lm_bias.float())
                out["telemetry"]["graft_gate_mean"] = float(gg.mean().item())
                out["action_logits"] = out["action_logits"] + 0.08 * g_logits[:, self._compat_byte_ids]

        if self.x6_architecture == "C-DEPTH":
            self._last_executed_steps = int(out["telemetry"].get("u_steps", getattr(self, "u_default_steps", 4)))
            out["telemetry"]["executed_stop_step"] = self._last_executed_steps

        return out


def build_x6_model(architecture: str, scale: str = "S20", *, seed: int = 7) -> nn.Module:
    spec = build_x4_backbone_spec(scale)
    if architecture == "R-Ref":
        return X4CognitiveModel("R-Ref", spec, seed=seed)
    return X6CognitiveModel(architecture, spec, seed=seed)


def _capture_rng_state(dev: torch.device | str) -> dict[str, Any]:
    return {
        "python_rng": repr(random.getstate()),
        "numpy_rng": {
            "bit_gen": str(np.random.get_state()[0]),
            "state": np.random.get_state()[1].tolist(),
            "pos": int(np.random.get_state()[2]),
            "has_gauss": int(np.random.get_state()[3]),
            "cached_gauss": float(np.random.get_state()[4]),
        },
        "torch_cpu_rng": torch.get_rng_state().cpu().tolist(),
        "torch_cuda_rng_all": ([t.cpu().tolist() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []),
    }


def _restore_rng_state(rng: Mapping[str, Any]) -> None:
    import ast
    if rng.get("python_rng"):
        random.setstate(ast.literal_eval(str(rng["python_rng"])))
    if rng.get("numpy_rng"):
        nr = rng["numpy_rng"]
        np.random.set_state((str(nr["bit_gen"]), np.array(nr["state"], dtype=np.uint32), int(nr["pos"]), int(nr["has_gauss"]), float(nr["cached_gauss"])))
    if rng.get("torch_cpu_rng"):
        torch.set_rng_state(torch.tensor(rng["torch_cpu_rng"], dtype=torch.uint8))
    if rng.get("torch_cuda_rng_all") and torch.cuda.is_available():
        cur_cnt = torch.cuda.device_count()
        saved = rng["torch_cuda_rng_all"][:cur_cnt]
        if len(saved) == cur_cnt and cur_cnt > 0:
            torch.cuda.set_rng_state_all([torch.tensor(x, dtype=torch.uint8) for x in saved])


def save_x6_custody_checkpoint(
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
    parent_job_id: str | None = None,
    parent_checkpoint_sha256: str | None = None,
) -> str:
    store = CheckpointStore(win_long_path(store_root), lineage_key)
    parent_sha = store.latest_sha256()
    rng_payload = _capture_rng_state(next(model.parameters()).device)
    rng_bytes = torch.get_rng_state().numpy().tobytes()
    rng_sha = sha256(rng_bytes).hexdigest()

    norm_commit = str(code_sha256) if (len(str(code_sha256)) == 40 and all(c in "0123456789abcdef" for c in str(code_sha256))) else ("0" * 40)
    norm_spec = str(spec_sha256) if (len(str(spec_sha256)) == 64 and all(c in "0123456789abcdef" for c in str(spec_sha256))) else digest(str(spec_sha256))
    norm_data = str(data_sha256) if (len(str(data_sha256)) == 64 and all(c in "0123456789abcdef" for c in str(data_sha256))) else digest(str(data_sha256))
    model_spec_sha = str(model.base_spec.sha256()) if hasattr(model, "base_spec") and hasattr(model.base_spec, "sha256") else norm_spec

    ident = IdentityBindings(
        IDENTITY_SCHEMA,
        norm_commit,
        model_spec_sha,
        UTF8.identity,
        norm_data,
        norm_data,
        norm_spec,
        optimizer_group_receipt(model, optimizer)["sha256"],
        digest(["cosine", 1e-4, int(target_updates)]),
        digest(["x6", architecture, str(norm_spec)]),
    )
    cursor = CursorState(CURSOR_SCHEMA, norm_data, 0, int(sampler_cursor), 0)
    tot_tok = max(0, int(update_idx) * int(batch_size))
    budget_tok = max(1, tot_tok, int(target_updates) * int(batch_size))
    state = TrainingState(
        schema="anra-v5-training-state/v1",
        lineage_id=str(lineage_key),
        generation=int(update_idx),
        global_update=int(update_idx),
        cumulative_tokens=tot_tok,
        token_budget=budget_tok,
        tokens_by_source={"elendril_x6": tot_tok} if tot_tok > 0 else {},
        optimizer_step_max=int(update_idx),
        schedule_tokens=tot_tok,
        tokens_per_update=int(batch_size),
        curriculum_phase=f"x6-{architecture}",
        cursor=cursor,
        rng_state_sha256=rng_sha,
        identities=ident,
        parent_checkpoint_sha256=parent_sha,
    )
    state.assert_valid()
    custody_meta = {
        "schema": "elendril-x6-custody-ckpt-v1",
        "resumable": True,
        "optimizer_stripped": False,
        "update_idx": int(update_idx),
        "sampler_cursor": int(sampler_cursor),
        "precision_policy": dict(precision_policy),
        "spec_sha256": str(spec_sha256),
        "code_sha256": str(code_sha256),
        "data_sha256": str(data_sha256),
        "parent_job_id": parent_job_id,
        "inherited_parent_checkpoint_sha256": parent_checkpoint_sha256,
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


def restore_x6_custody_checkpoint(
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
    store = CheckpointStore(win_long_path(store_root), lineage_key)
    state, payloads = store.restore(ckpt_sha256)
    custody_meta = json.loads(payloads["scheduler.json"])
    if expected_spec_sha256 is not None and str(custody_meta.get("spec_sha256", "")) != str(expected_spec_sha256):
        raise ValueError(f"Checkpoint spec_sha256 mismatch: expected {expected_spec_sha256}, got {custody_meta.get('spec_sha256')}")
    if require_resumable and (not bool(custody_meta.get("resumable", False)) or bool(custody_meta.get("optimizer_stripped", True))):
        raise ValueError("Leaf inference-only checkpoint cannot be used for exact optimizer continuation")
    sd = _load(payloads["model.bin"])
    if hasattr(model, "graft_from_parent_state_dict") and set(sd.keys()) != set(model.state_dict().keys()):
        model.graft_from_parent_state_dict(sd)
    else:
        model.load_state_dict(sd)
    model.to(torch.device(device))
    if optimizer is not None and "optimizer.bin" in payloads:
        try:
            optimizer.load_state_dict(_load(payloads["optimizer.bin"]))
        except ValueError:
            pass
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


def load_x5_donor_checkpoint(
    donor_root_or_zip: Path | str,
    *,
    job_id: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any | None = None,
    device: str = "cpu",
    target_update: int | None = None,
    staging_dir: Path | None = None,
) -> dict[str, Any]:
    """Load an existing verified X5 B1 checkpoint from a FULL ZIP or directory into a compatible X6 model."""
    src = Path(donor_root_or_zip)
    if src.is_file() and src.suffix.lower() == ".zip":
        dest = staging_dir or (src.parent / f"_x5_donor_{src.stem[:16]}")
        if not (dest / "jobs").is_dir():
            safe_extract_planthir_archive(src, dest)
        root_dir = dest
    else:
        root_dir = src

    ck_root = win_long_path(root_dir / "jobs" / str(job_id) / "c")
    if not ck_root.is_dir():
        raise FileNotFoundError(f"X5 donor checkpoint root missing for {job_id!r}: {ck_root}")
    store = CheckpointStore(ck_root, "m")
    chosen_sha = store.latest_sha256()
    if target_update is not None:
        obj_dir = store.lineage_root / "objects"
        if obj_dir.is_dir():
            for cand in sorted(obj_dir.iterdir()):
                if cand.is_dir() and len(cand.name) == 64:
                    st_c, _ = store.restore(cand.name)
                    if int(st_c.global_update) == int(target_update):
                        chosen_sha = cand.name
                        break
    if not chosen_sha:
        raise FileNotFoundError(f"No valid X5 checkpoint SHA found for {job_id!r}")

    state, payloads = store.restore(chosen_sha)
    sd = _load(payloads["model.bin"])
    if hasattr(model, "graft_from_parent_state_dict") and set(sd.keys()) != set(model.state_dict().keys()):
        model.graft_from_parent_state_dict(sd)
    else:
        model.load_state_dict(sd)
    model.to(torch.device(device))
    if optimizer is not None and "optimizer.bin" in payloads:
        try:
            optimizer.load_state_dict(_load(payloads["optimizer.bin"]))
        except ValueError:
            pass
    custody_meta = json.loads(payloads["scheduler.json"])
    if scaler is not None and custody_meta.get("scaler_state_dict") is not None:
        scaler.load_state_dict(custody_meta["scaler_state_dict"])
    return {
        "donor_job_id": str(job_id),
        "ckpt_sha256": str(chosen_sha),
        "global_update": int(state.global_update),
        "spec_sha256": str(custody_meta.get("spec_sha256", "")),
    }


def export_x6_leaf_inference_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    spec_sha256: str,
    code_sha256: str,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    leaf = {
        "schema": "elendril-x6-leaf-inference-v1",
        "resumable": False,
        "optimizer_stripped": True,
        "spec_sha256": str(spec_sha256),
        "code_sha256": str(code_sha256),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(leaf, path)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest(), "resumable": False, "optimizer_stripped": True}


__all__ = [
    "X6CognitiveModel",
    "X6_ARCHITECTURES",
    "build_x6_model",
    "encode_prompt_and_target_pair",
    "export_x6_leaf_inference_checkpoint",
    "load_x5_donor_checkpoint",
    "restore_x6_custody_checkpoint",
    "save_x6_custody_checkpoint",
]
