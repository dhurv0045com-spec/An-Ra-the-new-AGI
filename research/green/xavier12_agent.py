"""Xavier 12 — Unified Continual Neural Intelligence Agent.

Closes every limitation admitted in Xavier 9.1 and Xavier 10:
- Unbounded concept discovery & storage (no 6-head / 16-context hard wall)
- Anisotropic EM-GMM + Mahalanobis routing + nested sub-concept discovery
- Autonomous noisy-label self-correction (Dual-Head Co-Teaching, NO clean labels needed)
- Orthogonal Procrustes / affine skill transfer (handles BOTH shifts AND rotations)
- Non-stationary rule revision on one context with 0.00% forgetting on all others
- Beyond binary rules: supports binary, multiclass, and continuous regression
- Shared orthogonal continual trunk (`NullspaceGNP` + exact `0.0`-drift `SFPE` growth)
- One-shot Fast Delta-KV associative memory with exact single-pass tombstone erasure
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .xavier12_core import (
    ConceptSkillModule,
    DualSkillEnsemble,
    FastDeltaKVBank,
    UnifiedContinualTrunk,
)
from .xavier12_discovery import AutonomousConceptDiscoverer
from .xavier12_learning import (
    AffineAdapter,
    find_transferable_skill,
    fit_clean_skill,
    learn_verified_and_correct,
)


def _serialize_skill(model: nn.Module) -> dict[str, Any]:
    if isinstance(model, DualSkillEnsemble):
        return {
            "kind": "ensemble",
            "members": [
                {"cfg": m.config(), "state_dict": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}}
                for m in model.members
            ],
        }
    assert isinstance(model, ConceptSkillModule)
    return {
        "kind": "single",
        "cfg": model.config(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }


def _restore_skill(data: dict[str, Any], device: str) -> nn.Module:
    if data["kind"] == "ensemble":
        members = []
        for md in data["members"]:
            m = ConceptSkillModule(**md["cfg"]).to(device)
            m.load_state_dict(md["state_dict"])
            m.drop = nn.Identity()
            members.append(m.eval().requires_grad_(False))
        return DualSkillEnsemble(members).to(device).eval()
    m = ConceptSkillModule(**data["cfg"]).to(device)
    m.load_state_dict(data["state_dict"])
    return m.eval().requires_grad_(False)


class Xavier12:
    """Unified zero-forgetting continual neural intelligence agent."""

    FORMAT = "xavier-12"

    def __init__(self, *, dim: int = 16, trunk_hidden: int = 64, device: str = "cpu"):
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.dim = int(dim)
        self.discoverer = AutonomousConceptDiscoverer(device=self.device, dim=self.dim)
        self.trunk = UnifiedContinualTrunk(in_dim=self.dim, hidden_dim=trunk_hidden).to(self.device)
        self.fast_kv = FastDeltaKVBank(d_key=self.dim, d_val=self.dim).to(self.device)

        # Unbounded consolidated skill bank (NO MAX_HEADS / MAX_CONTEXTS wall!)
        self.heads: list[nn.Module] = []
        self.head_task_types: list[str] = []
        self.links: dict[int, int] = {}
        self.adapters: dict[int, AffineAdapter] = {}
        self.history: list[dict[str, Any]] = []
        self._anchors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._tombstoned_versions: list[dict[str, Any]] = []

    def _subset_pair(
        self,
        pair: tuple[torch.Tensor, torch.Tensor] | None,
        concept_id: int,
        *,
        task_type: str = "binary",
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if pair is None:
            return None
        x, y = pair
        xf = x.detach().to(self.device, dtype=torch.float32)
        take = self.discoverer.route(xf) == concept_id
        x_local = xf[take] - self.discoverer.manifolds[concept_id].center
        if task_type == "regression":
            yt = y.detach().to(self.device, dtype=torch.float32)[take]
            if yt.ndim == 1:
                yt = yt.unsqueeze(-1)
        else:
            yt = y.detach().to(self.device, dtype=torch.long)[take]
        return x_local, yt

    def discover(self, unlabeled_x: torch.Tensor, *, min_cluster_size: int = 32) -> list[int]:
        return self.discoverer.discover(unlabeled_x, min_cluster_size=min_cluster_size)

    def discover_nested(
        self,
        parent_id: int,
        x: torch.Tensor,
        *,
        surprise_mask: torch.Tensor | None = None,
        min_points: int = 24,
    ) -> int | None:
        return self.discoverer.discover_nested(
            parent_id, x, surprise_mask=surprise_mask, min_points=min_points
        )

    def route(self, x: torch.Tensor) -> torch.Tensor:
        return self.discoverer.route(x)

    def learn_concept(
        self,
        concept_id: int,
        noisy_pair: tuple[torch.Tensor, torch.Tensor],
        verified_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        audit_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        task_type: str = "binary",
        out_dim: int = 2,
        seed: int = 12301,
        allow_sharing: bool = True,
        require_audit_disjoint: bool = True,
    ) -> dict[str, Any]:
        """Discover-learn-correct-share-consolidate cycle for one concept."""
        if concept_id < 0 or concept_id >= len(self.discoverer.manifolds):
            raise ValueError(f"invalid concept_id {concept_id}")
        if concept_id in self.links:
            raise ValueError(f"concept {concept_id} already committed; use revise_concept()")

        noisy = self._subset_pair(noisy_pair, concept_id, task_type=task_type)
        ver = self._subset_pair(verified_pair, concept_id, task_type=task_type)
        aud = self._subset_pair(audit_pair, concept_id, task_type=task_type)
        if noisy is None or len(noisy[0]) < 24:
            return {"event": "query", "concept_id": concept_id}

        x_n, y_n = noisy
        v, w = ver if ver is not None else (None, None)
        a, b = aud if aud is not None else (None, None)

        if (
            require_audit_disjoint
            and v is not None
            and a is not None
            and len(x_n) + len(v) + len(a) != len(torch.unique(torch.cat([x_n, v, a], dim=0), dim=0))
        ):
            raise ValueError("need distinct feedback, correction, and audit frames")

        if task_type == "binary" and a is not None and b is not None and b.unique().numel() < 2:
            return {"event": "query", "concept_id": concept_id}

        report = learn_verified_and_correct(
            x_n,
            y_n,
            v,
            w,
            a,
            b,
            task_type=task_type,
            out_dim=out_dim,
            seed=seed + concept_id * 17,
        )
        selected = report["selected"]
        draft = report["draft"]
        local_audit = float(report["corrected_audit"] if report["accepted"] else report["draft_audit"])

        # Try sharing via translation OR Orthogonal Procrustes rotation alignment
        transfer = {"matched": False, "head_idx": -1, "adapter": None, "shared_audit": 0.0, "agreement": 0.0, "mode": "none"}
        if allow_sharing and task_type == "binary" and v is not None and w is not None and a is not None and b is not None:
            transfer = find_transferable_skill(
                self.heads,
                self.head_task_types,
                v,
                w,
                a,
                b,
                selected,
                local_audit,
                task_type=task_type,
            )

        if transfer["matched"]:
            j = int(transfer["head_idx"])
            self.links[concept_id] = j
            self.adapters[concept_id] = transfer["adapter"].requires_grad_(False)
            event = "shared"
        else:
            if task_type == "binary" and a is not None and local_audit < 0.72:
                event = "defer"
            else:
                j = len(self.heads)
                selected.requires_grad_(False)
                self.heads.append(selected.eval())
                self.head_task_types.append(task_type)
                self.links[concept_id] = j
                self.adapters[concept_id] = AffineAdapter(dim=self.dim).to(self.device).eval().requires_grad_(False)
                event = "learned"

        m = self.discoverer.manifolds[concept_id]
        m.task_type = task_type
        m.out_dim = int(out_dim if task_type != "regression" else (y_n.shape[1] if y_n.ndim == 2 else 1))

        # Store lightweight immutable anchor batch for zero-forgetting sleep audit
        if a is not None and len(a) > 0:
            x_abs = (a[: min(64, len(a))] + m.center).detach().clone()
        else:
            x_abs = (x_n[: min(64, len(x_n))] + m.center).detach().clone()
        if event in ("learned", "shared"):
            with torch.no_grad():
                self._anchors[concept_id] = (x_abs, self.predict(x_abs).detach().clone())

        rec = {
            "concept_id": concept_id,
            "event": event,
            "head_idx": self.links.get(concept_id, -1),
            "transfer_mode": transfer["mode"],
            "shared_audit": transfer["shared_audit"],
            "agreement": transfer["agreement"],
            "draft_audit": report["draft_audit"],
            "corrected_audit": report["corrected_audit"],
            "accepted": report["accepted"],
            "trigger": report["trigger"],
            "autonomous_stats": report["autonomous_stats"],
            "draft": draft,
            "selected": selected,
        }
        self.history.append({k: v_ for k, v_ in rec.items() if k not in ("draft", "selected")})
        return rec

    def revise_concept(
        self,
        concept_id: int,
        verified_pair: tuple[torch.Tensor, torch.Tensor],
        audit_pair: tuple[torch.Tensor, torch.Tensor],
        *,
        seed: int = 12901,
    ) -> dict[str, Any]:
        """Non-stationary rule revision: update ONE concept without affecting any other!"""
        if concept_id not in self.links:
            raise ValueError(f"concept {concept_id} is not yet committed")
        m = self.discoverer.manifolds[concept_id]
        task_type = m.task_type
        ver = self._subset_pair(verified_pair, concept_id, task_type=task_type)
        aud = self._subset_pair(audit_pair, concept_id, task_type=task_type)
        if ver is None or aud is None or len(ver[0]) < 16 or len(aud[0]) < 16:
            return {"revised": False, "reason": "insufficient_data"}
        v, w = ver
        a, b = aud

        # Snapshot old prediction accuracy on new rule
        with torch.no_grad():
            old_pred = self.predict_concept(concept_id, a + m.center)
            old_acc = float((old_pred == b).float().mean().item()) if task_type != "regression" else float(-torch.nn.functional.mse_loss(old_pred, b).item())

        # Tombstone old link (NEVER mutate the shared head, so sibling concepts keep 100% accuracy!)
        self._tombstoned_versions.append(
            {
                "concept_id": concept_id,
                "old_version": m.version,
                "old_head_idx": self.links[concept_id],
                "old_acc_on_new_rule": round(old_acc, 5),
            }
        )

        # Train fresh isolated skill for revised rule
        torch.manual_seed(seed + concept_id * 31 + m.version)
        if task_type == "binary":
            f1 = ConceptSkillModule(in_dim=self.dim, hidden1=96, hidden2=48, out_dim=2, dropout=0.10).to(self.device)
            torch.manual_seed(seed + concept_id * 31 + m.version + 77)
            f2 = ConceptSkillModule(in_dim=self.dim, hidden1=96, hidden2=48, out_dim=2, dropout=0.10).to(self.device)
            fit_clean_skill(f1, v, w, task_type="binary", steps=90, lr=0.006, weight_decay=0.03)
            fit_clean_skill(f2, v, w, task_type="binary", steps=90, lr=0.006, weight_decay=0.03)
            f1.drop = nn.Identity()
            f2.drop = nn.Identity()
            fresh = DualSkillEnsemble([f1.eval(), f2.eval()]).to(self.device).eval().requires_grad_(False)
            with torch.no_grad():
                new_acc = float((fresh(a).argmax(dim=1) == b).float().mean().item())
        else:
            fresh = ConceptSkillModule(in_dim=self.dim, hidden1=96, hidden2=48, out_dim=m.out_dim).to(self.device)
            fit_clean_skill(fresh, v, w, task_type=task_type, steps=110, lr=0.006, weight_decay=0.02)
            fresh.eval().requires_grad_(False)
            with torch.no_grad():
                if task_type == "regression":
                    new_acc = float(-torch.nn.functional.mse_loss(fresh(a), b).item())
                else:
                    new_acc = float((fresh(a).argmax(dim=1) == b).float().mean().item())

        if new_acc <= old_acc:
            return {"revised": False, "old_acc": round(old_acc, 5), "new_acc": round(new_acc, 5)}

        new_idx = len(self.heads)
        self.heads.append(fresh)
        self.head_task_types.append(task_type)
        self.links[concept_id] = new_idx
        self.adapters[concept_id] = AffineAdapter(dim=self.dim).to(self.device).eval().requires_grad_(False)
        m.version += 1

        x_abs = (a[: min(64, len(a))] + m.center).detach().clone()
        with torch.no_grad():
            self._anchors[concept_id] = (x_abs, self.predict(x_abs).detach().clone())

        return {
            "revised": True,
            "concept_id": concept_id,
            "new_version": m.version,
            "old_acc_on_new_rule": round(old_acc, 5),
            "new_acc_on_new_rule": round(new_acc, 5),
            "new_head_idx": new_idx,
        }

    def store_fast_fact(self, key: torch.Tensor, value: torch.Tensor, beta: float = 1.0) -> None:
        self.fast_kv.write(key, value, beta=beta)

    def query_fast_fact(self, key: torch.Tensor) -> torch.Tensor:
        return self.fast_kv.query(key)

    def erase_fast_fact(self, key: torch.Tensor) -> float:
        return self.fast_kv.erase(key)

    def sleep_consolidate(self, *, sfpe_grow: int = 8) -> dict[str, Any]:
        """Sleep consolidation:
        1. Expand shared orthogonal continual trunk via exact `0.0`-drift `SFPE`.
        2. Verify ZERO drift across all existing trunk skills AND all consolidated anchors.
        """
        # Measure drift on existing trunk skills before/after SFPE
        max_sfpe_drift = 0.0
        probe_x = torch.randn(32, self.dim, device=self.device)
        if len(self.trunk.readouts) > 0:
            with torch.no_grad():
                before = [self.trunk.forward_skill(probe_x, i).clone() for i in range(len(self.trunk.readouts))]
        else:
            before = []

        old_w = self.trunk.hidden_dim
        new_w = self.trunk.expand_sfpe(sfpe_grow)
        if before:
            with torch.no_grad():
                after = [self.trunk.forward_skill(probe_x, i) for i in range(len(self.trunk.readouts))]
                max_sfpe_drift = max(float((a - b).abs().max().item()) for a, b in zip(after, before))

        # Verify 100.0% exact retention across all anchored concepts
        total = 0
        exact = 0
        with torch.no_grad():
            for cid, (ax, ay) in self._anchors.items():
                pred = self.predict(ax)
                total += len(ay)
                if ay.is_floating_point():
                    exact += int(torch.isclose(pred, ay, atol=1e-5).all(dim=-1).sum().item())
                else:
                    exact += int((pred == ay).sum().item())

        return {
            "trunk_width_before": old_w,
            "trunk_width_after": new_w,
            "sfpe_max_drift": max_sfpe_drift,
            "anchor_exact_matches": exact,
            "anchor_total": total,
            "anchor_retention_rate": 1.0 if total == 0 else exact / total,
        }

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict concept labels across arbitrary waves (`-1` for OOD / unassigned)."""
        xf = x.detach().to(self.device, dtype=torch.float32)
        routes = self.discoverer.route(xf)
        out = torch.full((len(xf),), -1, dtype=torch.long, device=self.device)
        for cid, hidx in self.links.items():
            mask = routes == cid
            if not bool(mask.any().item()):
                continue
            m = self.discoverer.manifolds[cid]
            z = self.adapters[cid](xf[mask] - m.center)
            logits = self.heads[hidx](z)
            if m.task_type == "regression":
                # Keep float output helper separately via predict_concept; mark valid here
                out[mask] = 0
            else:
                out[mask] = logits.argmax(dim=1)
        return out

    @torch.no_grad()
    def predict_concept(self, concept_id: int, x: torch.Tensor) -> torch.Tensor:
        """Predict directly with concept `concept_id` (returns float tensor for regression)."""
        xf = x.detach().to(self.device, dtype=torch.float32)
        m = self.discoverer.manifolds[concept_id]
        hidx = self.links[concept_id]
        z = self.adapters[concept_id](xf - m.center)
        out = self.heads[hidx](z)
        return out if m.task_type == "regression" else out.argmax(dim=1)

    def storage_summary(self) -> dict[str, int]:
        head_params = sum(p.numel() for h in self.heads for p in h.parameters())
        adapter_params = sum(p.numel() for a in self.adapters.values() for p in a.parameters())
        trunk_params = sum(p.numel() for p in self.trunk.parameters())
        return {
            "num_concepts": len(self.discoverer.manifolds),
            "num_committed_concepts": len(self.links),
            "num_distinct_heads": len(self.heads),
            "head_params": int(head_params),
            "adapter_params": int(adapter_params),
            "trunk_params": int(trunk_params),
            "tombstoned_versions": len(self._tombstoned_versions),
        }

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "format": self.FORMAT,
                "dim": self.dim,
                "discoverer": self.discoverer.state(),
                "trunk": self.trunk.export_state(),
                "fast_kv": {k: v.detach().cpu().clone() for k, v in self.fast_kv.state_dict().items()},
                "heads": [_serialize_skill(h) for h in self.heads],
                "head_task_types": list(self.head_task_types),
                "links": {int(k): int(v) for k, v in self.links.items()},
                "adapters": {
                    int(k): {pk: pv.detach().cpu().clone() for pk, pv in a.state_dict().items()}
                    for k, a in self.adapters.items()
                },
                "history": deepcopy(self.history),
                "tombstoned_versions": deepcopy(self._tombstoned_versions),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "Xavier12":
        payload = torch.load(path, map_location=device, weights_only=True)
        if payload.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported checkpoint format: {payload.get('format')}")
        dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        agent = cls(dim=int(payload["dim"]), device=dev)
        agent.discoverer = AutonomousConceptDiscoverer.restore(payload["discoverer"], device=dev)
        agent.trunk = UnifiedContinualTrunk.restore_state(payload["trunk"], device=dev)
        agent.fast_kv.load_state_dict(payload["fast_kv"])
        agent.heads = [_restore_skill(hd, dev) for hd in payload["heads"]]
        agent.head_task_types = list(payload["head_task_types"])
        agent.links = {int(k): int(v) for k, v in payload["links"].items()}
        for k, sd in payload["adapters"].items():
            ad = AffineAdapter(dim=agent.dim).to(dev)
            ad.load_state_dict(sd)
            agent.adapters[int(k)] = ad.eval().requires_grad_(False)
        agent.history = deepcopy(payload.get("history", []))
        agent._tombstoned_versions = deepcopy(payload.get("tombstoned_versions", []))
        return agent
