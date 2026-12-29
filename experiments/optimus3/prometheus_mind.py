"""Unified Persistent ANRQ · Optimus-3 (`PrometheusMind`) on branch PROMETHEUS.

Composes all three developmental faculties under ONE persistent identity with exact
SHA-256-verified cold-restart save/load:
  1. `self.wake_sleep`: `WakeSleepPrometheusCore` (continuous GF(61) latent ops + live
     multi-level Causal DAG + neural-guided Wake-Sleep macro invention).
  2. `self.epistemic`: `EpistemicActiveMind` (unknown-noise multiset EIG with confirmatory
     re-query, DIA-34B mid-budget rival regeneration, and online noise-vs-drift filter).
  3. `self.code_mind`: `PythonCodeMind` (AST-sandboxed real Python synthesis, traceback
     self-debugging, and persistent helper library transfer).
  4. `self.skill_registry`: unified `dict[str, PersistentSkillRecord]` indexing every
     promoted latent DAG macro and verified Python helper across sessions.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from experiments.optimus3 import (
    OP3_ARCH_NAME,
    OP3_BRANCH,
    OP3_MODEL_NAME,
    OP3_PROTOCOL_ID,
)
from experiments.optimus3.code_mind import IO_FEAT_DIM, PythonCodeMind
from experiments.optimus3.contracts import PersistentSkillRecord
from experiments.optimus3.epistemic_agent import EpistemicActiveMind
from experiments.optimus3.python_sandbox import execute_python_candidate
from experiments.optimus3.wake_sleep_core import WakeSleepPrometheusCore
from experiments.optimus3.world_composition import (
    BIRTH_PRIMITIVE_IDS,
    COMP_MODULUS,
    COMP_TRAIN_XS,
    GEN1_TASKS,
)
from experiments.optimus3.world_epistemic import ACTIVE_MODULUS

PROMETHEUS_MANIFEST_SCHEMA = "anra-optimus3-prometheus-manifest-v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_op3_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class PrometheusMind:
    """Unified persistent ANRQ · Optimus-3 developmental mind across all three faculties."""

    MODEL_NAME = OP3_MODEL_NAME
    ARCH_NAME = OP3_ARCH_NAME
    PROTOCOL_ID = OP3_PROTOCOL_ID

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        seed: int = 701,
        num_values: int = COMP_MODULUS,
        d_model: int = 64,
        init_slots: int = 8,
        max_slots: int = 64,
        init_rank: int = 24,
        active_modulus: int = ACTIVE_MODULUS,
    ) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)
        self.num_values = int(num_values)
        self.d_model = int(d_model)
        self.init_slots = int(init_slots)
        self.max_slots = int(max_slots)
        self.init_rank = int(init_rank)
        self.active_modulus = int(active_modulus)

        torch.manual_seed(self.seed)
        self.wake_sleep = WakeSleepPrometheusCore(
            num_values=self.num_values,
            d_model=self.d_model,
            init_slots=self.init_slots,
            max_slots=self.max_slots,
            init_rank=self.init_rank,
            seed=self.seed,
        ).to(self.device)
        self.epistemic = EpistemicActiveMind(
            num_values=self.active_modulus,
            num_hypotheses=64,
        ).to(self.device)
        self.code_mind = PythonCodeMind(device=self.device, seed=self.seed)

        self.skill_registry: dict[str, PersistentSkillRecord] = {}
        self.lifecycle_log: list[dict[str, Any]] = []

    def sync_skill_registry(self) -> int:
        """Index every live latent DAG macro and verified Python helper in `self.skill_registry`."""
        for macro in self.wake_sleep.invented_macros:
            if isinstance(macro, dict):
                slot = int(macro["slot"])
            elif isinstance(macro, (tuple, list)):
                slot = int(macro[0])
            else:
                slot = int(macro)
            sid = f"latent_macro_{slot}"
            left = int(self.wake_sleep.dag_core.dag_left[slot].item())
            right = int(self.wake_sleep.dag_core.dag_right[slot].item())
            parents = [f"latent_op_{p}" for p in (left, right) if p >= 0]
            depth = int(self.wake_sleep.dag_depth(slot))
            expr = f"compose({left}, {right})" if (left >= 0 and right >= 0) else f"op({slot})"
            self.skill_registry[sid] = PersistentSkillRecord(
                skill_id=sid,
                domain="latent_dag",
                expression=expr,
                parents=parents,
                depth=depth,
                verified_score=1.0,
                metadata={"slot": slot, "left": left, "right": right},
            )

        for name in self.code_mind.library_order:
            self.skill_registry[name] = self.code_mind.library_records[name]
        return len(self.skill_registry)

    def status(self) -> dict[str, Any]:
        """Return a compact, JSON-serializable snapshot of all three faculties."""
        self.sync_skill_registry()
        return {
            "model_name": self.MODEL_NAME,
            "arch_name": self.ARCH_NAME,
            "protocol_id": self.PROTOCOL_ID,
            "branch": OP3_BRANCH,
            "seed": self.seed,
            "device": str(self.device),
            "latent_active_slots": int(self.wake_sleep.dag_core.active_slots),
            "latent_rank": int(self.wake_sleep.dag_core.rank),
            "latent_macros_count": len(self.wake_sleep.invented_macros),
            "latent_guide_num_ops": int(self.wake_sleep.guide.num_ops),
            "python_helpers_count": len(self.code_mind.library_order),
            "code_base_consolidated": bool(self.code_mind.policy.base_consolidated),
            "total_registered_skills": len(self.skill_registry),
            "lifecycle_events": len(self.lifecycle_log),
        }

    def save_brain(self, brain_dir: str | Path) -> dict[str, Any]:
        """Atomically persist weights, expanded shapes, Python library, and registry with SHA-256."""
        self.sync_skill_registry()
        out_dir = Path(brain_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "weights.pt"
        manifest_path = out_dir / "manifest.json"

        weights_payload: dict[str, Any] = {
            "wake_sleep": {k: v.detach().cpu() for k, v in self.wake_sleep.state_dict().items()},
            "epistemic": {k: v.detach().cpu() for k, v in self.epistemic.state_dict().items()},
            "code_policy": {k: v.detach().cpu() for k, v in self.code_mind.policy.state_dict().items()},
        }
        fd, tmp_w = tempfile.mkstemp(prefix="tmp_op3_w_", suffix=".pt", dir=str(out_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                torch.save(weights_payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_w, str(weights_path))
        except Exception:
            if os.path.exists(tmp_w):
                os.unlink(tmp_w)
            raise

        weights_sha256 = _sha256_file(weights_path)
        manifest: dict[str, Any] = {
            "schema": PROMETHEUS_MANIFEST_SCHEMA,
            "protocol_id": self.PROTOCOL_ID,
            "model_name": self.MODEL_NAME,
            "arch_name": self.ARCH_NAME,
            "branch": OP3_BRANCH,
            "seed": self.seed,
            "weights_file": "weights.pt",
            "weights_sha256": weights_sha256,
            "wake_sleep_meta": {
                "num_values": self.num_values,
                "d_model": self.d_model,
                "init_slots": self.init_slots,
                "max_slots": self.max_slots,
                "init_rank": self.init_rank,
                "active_slots": int(self.wake_sleep.dag_core.active_slots),
                "rank": int(self.wake_sleep.dag_core.rank),
                "guide_num_ops": int(self.wake_sleep.guide.num_ops),
                "invented_macros": [
                    [int(s), [int(a), int(b)]] if isinstance(m, (tuple, list)) and len(m) == 2 else m
                    for m in self.wake_sleep.invented_macros
                    for s, pair in ([m] if isinstance(m, (tuple, list)) and len(m) == 2 else [(None, (None, None))])
                    for a, b in ([pair] if isinstance(pair, (tuple, list)) and len(pair) == 2 else [(None, None)])
                ],
                "max_expand_preservation_diff": float(self.wake_sleep.max_expand_preservation_diff),
            },
            "epistemic_meta": {
                "active_modulus": self.active_modulus,
                "num_hypotheses": int(self.epistemic.active_learner.num_hypotheses),
            },
            "code_mind_meta": {
                "base_consolidated": bool(self.code_mind.policy.base_consolidated),
                "num_library_helpers": int(self.code_mind.policy.num_library_helpers),
                "library": self.code_mind.to_library_dict(),
            },
            "skill_registry": {
                k: {
                    "skill_id": rec.skill_id,
                    "domain": rec.domain,
                    "expression": rec.expression,
                    "parents": list(rec.parents),
                    "depth": int(rec.depth),
                    "verified_score": float(rec.verified_score),
                    "metadata": dict(rec.metadata),
                }
                for k, rec in sorted(self.skill_registry.items())
            },
            "lifecycle_log": list(self.lifecycle_log),
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write_bytes(manifest_path, manifest_bytes)
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        return {
            "brain_dir": str(out_dir),
            "weights_sha256": weights_sha256,
            "manifest_sha256": manifest_sha256,
            "total_skills": len(self.skill_registry),
        }

    @classmethod
    def load_brain(
        cls,
        brain_dir: str | Path,
        *,
        device: torch.device | str = "cpu",
    ) -> PrometheusMind:
        """Reload a persisted `PrometheusMind` with fail-closed SHA-256 verification."""
        bdir = Path(brain_dir)
        manifest_path = bdir / "manifest.json"
        weights_path = bdir / "weights.pt"
        if not manifest_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"Incomplete brain directory: {bdir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != PROMETHEUS_MANIFEST_SCHEMA:
            raise ValueError(f"Unsupported manifest schema: {manifest.get('schema')!r}")

        expected_sha = str(manifest["weights_sha256"])
        actual_sha = _sha256_file(weights_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Fail-closed SHA-256 mismatch on weights.pt: expected {expected_sha}, got {actual_sha}"
            )

        ws_meta = manifest["wake_sleep_meta"]
        ep_meta = manifest["epistemic_meta"]
        cm_meta = manifest["code_mind_meta"]

        mind = cls(
            device=device,
            seed=int(manifest["seed"]),
            num_values=int(ws_meta["num_values"]),
            d_model=int(ws_meta["d_model"]),
            init_slots=int(ws_meta["init_slots"]),
            max_slots=int(ws_meta["max_slots"]),
            init_rank=int(ws_meta["init_rank"]),
            active_modulus=int(ep_meta["active_modulus"]),
        )

        # Reconstruct exact expanded DAG & NeuralSearchGuide shapes before strict load
        mind.wake_sleep.dag_core.expand_capacity(
            int(ws_meta["active_slots"]),
            int(ws_meta["rank"]),
            seed=mind.seed,
        )
        mind.wake_sleep.guide.expand_num_ops(int(ws_meta["guide_num_ops"]), seed=mind.seed)
        mind.wake_sleep.invented_macros = [
            (int(m[0]), (int(m[1][0]), int(m[1][1]))) if isinstance(m, (list, tuple)) and len(m) == 2 else m
            for m in ws_meta.get("invented_macros", [])
        ]
        mind.wake_sleep.max_expand_preservation_diff = float(
            ws_meta.get("max_expand_preservation_diff", 0.0)
        )

        # Recompile verified Python helpers & expand synthesis heads before strict load
        lib_data = cm_meta.get("library", {"skills": []})
        mind.code_mind.from_library_dict(lib_data)
        target_lib_n = int(cm_meta.get("num_library_helpers", len(mind.code_mind.library_order)))
        cur_lib_n = int(mind.code_mind.policy.num_library_helpers)
        if target_lib_n > cur_lib_n:
            mind.code_mind.policy.expand_synthesis_head(target_lib_n - cur_lib_n)

        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        mind.wake_sleep.load_state_dict(ckpt["wake_sleep"], strict=True)
        mind.epistemic.load_state_dict(ckpt["epistemic"], strict=True)
        mind.code_mind.policy.load_state_dict(ckpt["code_policy"], strict=True)
        mind.wake_sleep.to(mind.device)
        mind.epistemic.to(mind.device)
        mind.code_mind.policy.to(mind.device)

        if bool(cm_meta.get("base_consolidated", False)):
            mind.code_mind.consolidate_c1_c2()

        mind.skill_registry = {
            k: PersistentSkillRecord(
                skill_id=v["skill_id"],
                domain=v["domain"],
                expression=v["expression"],
                parents=list(v.get("parents", [])),
                depth=int(v.get("depth", 1)),
                verified_score=float(v.get("verified_score", 0.0)),
                metadata=dict(v.get("metadata", {})),
            )
            for k, v in manifest.get("skill_registry", {}).items()
        }
        mind.lifecycle_log = list(manifest.get("lifecycle_log", []))
        mind.wake_sleep.eval()
        mind.epistemic.eval()
        mind.code_mind.policy.eval()
        return mind


def verify_cold_restart_persistence(
    device: torch.device | str,
    work_dir: str | Path,
    *,
    seed: int = 701,
) -> dict[str, Any]:
    """Run a compact multi-faculty lifecycle, save cold to disk, reload, and verify exact parity."""
    dev = torch.device(device)
    bdir = Path(work_dir)
    mind = PrometheusMind(device=dev, seed=seed)

    # 1. Faculty 1: train birth primitives & run 1 Sleep macro promotion
    mind.wake_sleep.train_birth_primitives(dev, seed=seed, max_steps=180, lr=0.04)
    sample_progs = [list(t.primitive_seq) for t in GEN1_TASKS[:8]]
    mind.wake_sleep.sleep_abstract_and_dream(
        sample_progs,
        max_new_macros=2,
        min_pair_count=2,
        run_dreaming=True,
        dream_steps=60,
        device=dev,
        seed=seed,
    )

    # 2. Faculty 2: run epistemic posterior & query check
    ox = torch.tensor([[0, 2, 0]], dtype=torch.long, device=dev)
    oy = torch.tensor([[3, 7, 3]], dtype=torch.long, device=dev)

    # 3. Faculty 3: promote 2 real verified Python helpers + freeze base encoder
    mind.code_mind.promote_to_library(
        name="lib_filter_pos",
        code_str="def helper(xs):\n    return [x for x in xs if x > 0]\n",
        in_type="list[int]",
        out_type="list[int]",
        parents=["filter_positives"],
        depth=1,
        verified_score=1.0,
    )
    mind.code_mind.promote_to_library(
        name="lib_square_all",
        code_str="def helper(xs):\n    return [x * x for x in xs]\n",
        in_type="list[int]",
        out_type="list[int]",
        parents=["square_elements"],
        depth=1,
        verified_score=1.0,
    )
    mind.code_mind.consolidate_c1_c2()
    mind.lifecycle_log.append({"event": "cold_restart_probe", "seed": int(seed)})
    mind.sync_skill_registry()

    # Capture pre-save predictions across ALL 3 faculties
    xs_probe = torch.tensor(COMP_TRAIN_XS[:16], dtype=torch.long, device=dev)
    sids_probe = torch.tensor(BIRTH_PRIMITIVE_IDS + [0] * 8, dtype=torch.long, device=dev)
    mind.wake_sleep.eval()
    mind.epistemic.eval()
    mind.code_mind.policy.eval()
    with torch.no_grad():
        pre_dag = mind.wake_sleep.dag_core.forward_single(sids_probe, xs_probe).detach().cpu()
        pre_ep_out = mind.epistemic.active_learner.posterior(ox, oy)
        pre_ep_q = pre_ep_out["q_h"].detach().cpu()
        pre_ep_pred = pre_ep_out["pred_clean"].detach().cpu()
        io_probe = torch.zeros((2, IO_FEAT_DIM), dtype=torch.float32, device=dev)
        pre_cm_lib, pre_cm_op2 = mind.code_mind.policy.forward_library(io_probe)
        pre_cm_lib = pre_cm_lib.detach().cpu()
        pre_cm_op2 = pre_cm_op2.detach().cpu()

    test_prog = "def solve(xs):\n    return lib_square_all(lib_filter_pos(xs))\n"
    test_in = [([-3, 2, 0, 5],), ([-1, -2],), ([4],)]
    pre_py = execute_python_candidate(test_prog, "solve", test_in, helpers=mind.code_mind.compiled_helpers)
    pre_registry_keys = sorted(mind.skill_registry.keys())

    # Save & cold-reload into a brand-new instance
    receipt = mind.save_brain(bdir)
    reloaded = PrometheusMind.load_brain(bdir, device=dev)

    with torch.no_grad():
        post_dag = reloaded.wake_sleep.dag_core.forward_single(sids_probe, xs_probe).detach().cpu()
        post_ep_out = reloaded.epistemic.active_learner.posterior(ox, oy)
        post_ep_q = post_ep_out["q_h"].detach().cpu()
        post_ep_pred = post_ep_out["pred_clean"].detach().cpu()
        post_cm_lib, post_cm_op2 = reloaded.code_mind.policy.forward_library(io_probe)
        post_cm_lib = post_cm_lib.detach().cpu()
        post_cm_op2 = post_cm_op2.detach().cpu()

    post_py = execute_python_candidate(test_prog, "solve", test_in, helpers=reloaded.code_mind.compiled_helpers)
    post_registry_keys = sorted(reloaded.skill_registry.keys())

    dag_diff = float((pre_dag - post_dag).abs().max().item())
    ep_q_diff = float((pre_ep_q - post_ep_q).abs().max().item())
    ep_p_diff = float((pre_ep_pred - post_ep_pred).abs().max().item())
    cm_diff = max(
        float((pre_cm_lib - post_cm_lib).abs().max().item()),
        float((pre_cm_op2 - post_cm_op2).abs().max().item()),
    )
    py_outputs_match = [r.get("output") for r in pre_py] == [r.get("output") for r in post_py] and all(
        r.get("ok") for r in post_py
    )
    registry_match = pre_registry_keys == post_registry_keys

    exact_match = (
        dag_diff < 1e-6
        and ep_q_diff < 1e-6
        and ep_p_diff < 1e-6
        and cm_diff < 1e-6
        and py_outputs_match
        and registry_match
    )
    return {
        "cold_restart_exact_match": bool(exact_match),
        "dag_max_diff": dag_diff,
        "epistemic_q_max_diff": ep_q_diff,
        "epistemic_pred_max_diff": ep_p_diff,
        "code_policy_max_diff": cm_diff,
        "python_helper_outputs_match": bool(py_outputs_match),
        "python_helper_outputs": [r.get("output") for r in post_py],
        "skill_registry_match": bool(registry_match),
        "persisted_skills_count": len(post_registry_keys),
        "weights_sha256": receipt["weights_sha256"],
        "manifest_sha256": receipt["manifest_sha256"],
    }


__all__ = [
    "PROMETHEUS_MANIFEST_SCHEMA",
    "PrometheusMind",
    "verify_cold_restart_persistence",
]
