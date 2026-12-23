"""Xavier 12 Core — Zero-forgetting orthogonal subspace trunk, exact SFPE growth,
and algebraic Fast Delta-KV associative memory with single-pass tombstone erasure.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class OrthogonalSubspaceLinear(nn.Module):
    """Linear layer with consolidated input-subspace nullspace gradient projection
    (`NullspaceGNP`) and exact function-preserving expansion (`SFPE`).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        self.register_buffer("u_old", torch.empty(self.in_features, 0))
        self.register_buffer("frozen_mask", torch.zeros(self.out_features, self.in_features, dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    @property
    def consolidated_rank(self) -> int:
        return int(self.u_old.shape[1])

    @torch.no_grad()
    def consolidate_inputs(
        self,
        x: torch.Tensor,
        *,
        energy_threshold: float = 0.99,
        max_rank: int | None = None,
    ) -> int:
        """Fold residual directions of `x [N, in_features]` into orthonormal `u_old`."""
        if x.ndim != 2 or x.shape[1] != self.in_features or len(x) == 0:
            return self.consolidated_rank
        xf = x.detach().to(device=self.u_old.device, dtype=torch.float32)
        if self.u_old.shape[1] > 0:
            xf = xf - (xf @ self.u_old) @ self.u_old.T
        if float(xf.norm().item()) < 1e-6:
            return self.consolidated_rank

        _, s, vh = torch.linalg.svd(xf, full_matrices=False)
        energy = s.square()
        total = float(energy.sum().item())
        if total <= 1e-10:
            return self.consolidated_rank

        nonzero_count = int((s > 1e-6 * s[0]).sum().item())
        if energy_threshold >= 1.0:
            keep = nonzero_count
        else:
            cum = torch.cumsum(energy, dim=0) / total
            keep = int((cum < energy_threshold).sum().item()) + 1
            keep = min(keep, nonzero_count)
        if max_rank is None:
            max_rank = self.in_features
        avail = max(0, int(max_rank) - self.consolidated_rank)
        keep = min(keep, avail)
        if keep <= 0:
            return self.consolidated_rank

        new_basis = vh[:keep].T
        combined = torch.cat([self.u_old, new_basis], dim=1)
        # Re-orthonormalize via reduced QR for numerical exactness
        q, _ = torch.linalg.qr(combined, mode="reduced")
        self.u_old = q[:, : min(q.shape[1], int(max_rank))].contiguous()
        return self.consolidated_rank

    @torch.no_grad()
    def project_grad_nullspace(self) -> float:
        """Project `weight.grad` strictly onto `I - u_old @ u_old.T` and zero SFPE-locked entries."""
        if self.weight.grad is None:
            return 0.0
        g = self.weight.grad
        norm_val = 0.0
        if self.u_old.shape[1] > 0:
            proj = (g @ self.u_old) @ self.u_old.T
            g.sub_(proj)
            norm_val = float(proj.norm().item())
        if bool(self.frozen_mask.any().item()):
            g.masked_fill_(self.frozen_mask, 0.0)
        return norm_val

    @torch.no_grad()
    def expand_sfpe(
        self,
        *,
        add_out: int = 0,
        add_in: int = 0,
        init_scale: float = 0.25,
    ) -> None:
        """Function-Preserving Orthogonal Expansion:
        - `add_out`: appends new output neurons (small random orthogonal-ish init).
        - `add_in`: appends new input columns initialized to exact `0.0` AND permanently
          locks `[:old_out, old_in:]` via `frozen_mask` so future training can NEVER
          leak new neuron activity into consolidated old neurons.
        """
        add_out = int(add_out)
        add_in = int(add_in)
        if add_out == 0 and add_in == 0:
            return
        dev = self.weight.device
        dtype = self.weight.dtype
        old_out, old_in = self.out_features, self.in_features
        new_out = old_out + add_out
        new_in = old_in + add_in

        w_new = torch.zeros(new_out, new_in, device=dev, dtype=dtype)
        w_new[:old_out, :old_in] = self.weight.data
        if add_out > 0:
            fresh = torch.empty(add_out, old_in, device=dev, dtype=dtype)
            nn.init.kaiming_uniform_(fresh, a=5**0.5)
            w_new[old_out:, :old_in] = fresh * init_scale
            if add_in > 0:
                fresh_blk = torch.empty(add_out, add_in, device=dev, dtype=dtype)
                nn.init.kaiming_uniform_(fresh_blk, a=5**0.5)
                w_new[old_out:, old_in:] = fresh_blk * init_scale
        # Top-right block w_new[:old_out, old_in:] stays EXACT ZERO forever!
        fm_new = torch.zeros(new_out, new_in, device=dev, dtype=torch.bool)
        fm_new[:old_out, :old_in] = self.frozen_mask
        if add_in > 0:
            fm_new[:old_out, old_in:] = True

        self.weight = nn.Parameter(w_new)
        self.frozen_mask = fm_new
        if self.bias is not None:
            b_new = torch.zeros(new_out, device=dev, dtype=dtype)
            b_new[:old_out] = self.bias.data
            self.bias = nn.Parameter(b_new)
        if add_in > 0:
            u_new = torch.zeros(new_in, self.u_old.shape[1], device=dev, dtype=self.u_old.dtype)
            if self.u_old.shape[1] > 0:
                u_new[:old_in, :] = self.u_old
            self.u_old = u_new

        self.in_features = new_in
        self.out_features = new_out


class FastDeltaKVBank(nn.Module):
    """Exact algebraic Delta-Rule episodic memory with single-pass tombstone erasure.

    Stores linear associative mappings `S @ k ≈ v` for unit-norm keys `k`.
    Write: `S <- S + beta * (v - S @ k) @ k^T`.
    Erase: exact tombstone write with `v = 0, beta = 1` giving `S_new @ k = 0`.
    """

    def __init__(self, d_key: int = 16, d_val: int = 16):
        super().__init__()
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.register_buffer("state", torch.zeros(self.d_val, self.d_key))
        self.register_buffer("write_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("erase_count", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _unit_key(key: torch.Tensor) -> torch.Tensor:
        k = key.detach().float().reshape(-1)
        if k.numel() == 0:
            raise ValueError("empty key")
        n = k.norm()
        if float(n.item()) < 1e-8:
            raise ValueError("zero-norm key")
        return k / n

    @torch.no_grad()
    def write(self, key: torch.Tensor, value: torch.Tensor, beta: float = 1.0) -> None:
        k = self._unit_key(key).to(self.state.device)
        v = value.detach().float().reshape(self.d_val).to(self.state.device)
        pred = self.state @ k
        self.state.add_(float(beta) * torch.outer(v - pred, k))
        self.write_count.add_(1)

    @torch.no_grad()
    def erase(self, key: torch.Tensor) -> float:
        """Exact single-pass tombstone erasure. Returns post-erase residual norm."""
        k = self._unit_key(key).to(self.state.device)
        pred = self.state @ k
        self.state.sub_(torch.outer(pred, k))
        self.erase_count.add_(1)
        return float((self.state @ k).norm().item())

    @torch.no_grad()
    def query(self, key: torch.Tensor) -> torch.Tensor:
        k = self._unit_key(key).to(self.state.device)
        return self.state @ k

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()
        self.write_count.zero_()
        self.erase_count.zero_()


class ConceptSkillModule(nn.Module):
    """Lightweight standalone neural skill module with linear residual skip supporting
    binary, multiclass, or continuous regression.
    """

    def __init__(
        self,
        in_dim: int = 16,
        hidden1: int = 96,
        hidden2: int = 48,
        out_dim: int = 2,
        dropout: float = 0.0,
        use_linear_skip: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.out_dim = int(out_dim)
        self.dropout_p = float(dropout)
        self.use_linear_skip = bool(use_linear_skip)
        self.fc1 = nn.Linear(self.in_dim, self.hidden1)
        self.fc2 = nn.Linear(self.hidden1, self.hidden2)
        self.fc3 = nn.Linear(self.hidden2, self.out_dim)
        self.skip = nn.Linear(self.in_dim, self.out_dim) if self.use_linear_skip else None
        self.drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = F.pad(x[:, : self.in_dim].float() / 128.0 - 0.5, (0, max(0, self.in_dim - x.shape[1])))
        h = F.silu(self.fc1(self.drop(x)))
        h = self.drop(h)
        h = F.silu(self.fc2(h))
        out = self.fc3(h)
        if self.skip is not None:
            out = out + self.skip(x)
        return out

    @torch.no_grad()
    def numeric(self, prompts: list[str]) -> list[int]:
        dev = next(self.parameters()).device
        x = torch.tensor(
            [list(p.encode()[: self.in_dim].ljust(self.in_dim, b"\0")) for p in prompts],
            device=dev,
        )
        return self(x).argmax(dim=1).tolist()

    def config(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "out_dim": self.out_dim,
            "dropout": self.dropout_p,
            "use_linear_skip": self.use_linear_skip,
        }


class DualSkillEnsemble(nn.Module):
    """Frozen ensemble wrapper for co-taught autonomous skills (or single skill)."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [m(x) for m in self.members]
        return torch.stack(outs, dim=0).mean(dim=0)

    @torch.no_grad()
    def numeric(self, prompts: list[str]) -> list[int]:
        dev = next(self.parameters()).device
        x = torch.tensor(
            [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts],
            device=dev,
        )
        return self(x).argmax(dim=1).tolist()


@dataclass
class SkillReadoutEntry:
    """Consolidated skill entry bound to a shared continual trunk or standalone head."""

    skill_id: int
    task_type: str  # "binary" | "multiclass" | "regression"
    out_dim: int
    trunk_width_at_commit: int
    version: int = 1
    meta: dict[str, Any] = field(default_factory=dict)


class UnifiedContinualTrunk(nn.Module):
    """Shared continual neural trunk with `NullspaceGNP` + exact `0.0`-drift `SFPE` growth.

    Readouts attach to the shared hidden representation. When `expand_sfpe(add_h)` is called,
    every previously committed readout is zero-padded along the newly added dimensions so
    every existing prediction stays mathematically invariant (drift < 1e-6).
    """

    def __init__(self, in_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = OrthogonalSubspaceLinear(self.in_dim, self.hidden_dim)
        self.fc2 = OrthogonalSubspaceLinear(self.hidden_dim, self.hidden_dim)
        self.readouts = nn.ModuleList()
        self.entries: list[SkillReadoutEntry] = []

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        return F.silu(self.fc2(h))

    def encode_with_intermediate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1))
        return h1, h2

    def forward_skill(self, x: torch.Tensor, skill_id: int) -> torch.Tensor:
        return self.readouts[skill_id](self.encode(x))

    @torch.no_grad()
    def expand_sfpe(self, add_hidden: int = 16, init_scale: float = 0.20) -> int:
        """Grow shared trunk width by `add_hidden` with ZERO drift on all existing skills."""
        add_hidden = int(add_hidden)
        if add_hidden <= 0:
            return self.hidden_dim
        self.fc1.expand_sfpe(add_out=add_hidden, add_in=0, init_scale=init_scale)
        self.fc2.expand_sfpe(add_out=add_hidden, add_in=add_hidden, init_scale=init_scale)
        for i, ro in enumerate(self.readouts):
            dev = ro.weight.device
            dtype = ro.weight.dtype
            w_new = torch.zeros(ro.out_features, self.hidden_dim + add_hidden, device=dev, dtype=dtype)
            w_new[:, : self.hidden_dim] = ro.weight.data
            ro.weight = nn.Parameter(w_new)
            ro.in_features = self.hidden_dim + add_hidden
        self.hidden_dim += add_hidden
        return self.hidden_dim

    @torch.no_grad()
    def consolidate_skill(
        self,
        skill_id: int,
        x_sample: torch.Tensor,
        *,
        energy_threshold: float = 1.0,
    ) -> dict[str, int]:
        h1, _ = self.encode_with_intermediate(x_sample)
        r1 = self.fc1.consolidate_inputs(x_sample, energy_threshold=energy_threshold)
        r2 = self.fc2.consolidate_inputs(h1, energy_threshold=energy_threshold)
        self.readouts[skill_id].requires_grad_(False)
        return {"fc1_rank": r1, "fc2_rank": r2, "hidden_dim": self.hidden_dim}

    def project_grads_nullspace(self) -> float:
        return self.fc1.project_grad_nullspace() + self.fc2.project_grad_nullspace()

    @torch.no_grad()
    def _retract_nullspace(
        self,
        w1_old: torch.Tensor,
        b1_old: torch.Tensor,
        w2_old: torch.Tensor,
        b2_old: torch.Tensor,
    ) -> None:
        """Exact post-step retraction guaranteeing `layer(x_old)` is invariant even under AdamW."""
        for layer, w_old, b_old in (
            (self.fc1, w1_old, b1_old),
            (self.fc2, w2_old, b2_old),
        ):
            if layer.u_old.shape[1] > 0:
                dw = layer.weight.data - w_old
                dw.sub_((dw @ layer.u_old) @ layer.u_old.T)
                layer.weight.data.copy_(w_old + dw)
                layer.bias.data.copy_(b_old)
            if bool(layer.frozen_mask.any().item()):
                layer.weight.data.masked_fill_(layer.frozen_mask, 0.0)

    def add_and_train_skill(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        task_type: str = "binary",
        out_dim: int = 2,
        steps: int = 60,
        lr: float = 0.008,
        sfpe_grow: int = 0,
        consolidate: bool = True,
    ) -> dict[str, Any]:
        """Add a new skill readout to the shared trunk without changing prior skill outputs."""
        dev = self.fc1.weight.device
        x = x.detach().to(dev, dtype=torch.float32)
        if task_type == "regression":
            yt = y.detach().to(dev, dtype=torch.float32)
            if yt.ndim == 1:
                yt = yt.unsqueeze(-1)
            out_dim = int(yt.shape[1])
        else:
            yt = y.detach().to(dev, dtype=torch.long)

        # Optionally grow fresh zero-drift neurons so nullspace stays rich
        if sfpe_grow > 0:
            self.expand_sfpe(sfpe_grow)

        ro = nn.Linear(self.hidden_dim, int(out_dim)).to(dev)
        sid = len(self.readouts)
        self.readouts.append(ro)
        entry = SkillReadoutEntry(
            skill_id=sid,
            task_type=task_type,
            out_dim=int(out_dim),
            trunk_width_at_commit=self.hidden_dim,
        )
        self.entries.append(entry)

        # Snapshot consolidated trunk tensors so AdamW adaptive scaling / weight decay
        # cannot drift ANY consolidated input direction!
        w1_old = self.fc1.weight.data.detach().clone()
        b1_old = self.fc1.bias.data.detach().clone()
        w2_old = self.fc2.weight.data.detach().clone()
        b2_old = self.fc2.bias.data.detach().clone()

        param_groups = [
            {"params": [self.fc1.weight, self.fc2.weight], "weight_decay": 0.0 if (self.fc1.consolidated_rank > 0 or self.fc2.consolidated_rank > 0) else 0.01},
            {"params": [self.fc1.bias, self.fc2.bias], "weight_decay": 0.0},
            {"params": [ro.weight, ro.bias], "weight_decay": 0.01},
        ]
        all_params = [self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, ro.weight, ro.bias]
        opt = torch.optim.AdamW(param_groups, lr=lr, foreach=False)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = self.forward_skill(x, sid)
            if task_type == "regression":
                loss = F.mse_loss(pred, yt)
            else:
                loss = F.cross_entropy(pred, yt)
            loss.backward()
            self.project_grads_nullspace()
            nn.utils.clip_grad_norm_(all_params, 2.0, error_if_nonfinite=True)
            opt.step()
            self._retract_nullspace(w1_old, b1_old, w2_old, b2_old)

        info = {"skill_id": sid, "hidden_dim": self.hidden_dim, "fc1_rank": self.fc1.consolidated_rank, "fc2_rank": self.fc2.consolidated_rank}
        if consolidate:
            info.update(self.consolidate_skill(sid, x))
        return info

    def export_state(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "fc1": {
                "weight": self.fc1.weight.detach().cpu().clone(),
                "bias": self.fc1.bias.detach().cpu().clone(),
                "u_old": self.fc1.u_old.detach().cpu().clone(),
                "frozen_mask": self.fc1.frozen_mask.detach().cpu().clone(),
            },
            "fc2": {
                "weight": self.fc2.weight.detach().cpu().clone(),
                "bias": self.fc2.bias.detach().cpu().clone(),
                "u_old": self.fc2.u_old.detach().cpu().clone(),
                "frozen_mask": self.fc2.frozen_mask.detach().cpu().clone(),
            },
            "readouts": [
                {
                    "out_features": int(r.out_features),
                    "in_features": int(r.in_features),
                    "weight": r.weight.detach().cpu().clone(),
                    "bias": r.bias.detach().cpu().clone(),
                }
                for r in self.readouts
            ],
            "entries": [
                {
                    "skill_id": e.skill_id,
                    "task_type": e.task_type,
                    "out_dim": e.out_dim,
                    "trunk_width_at_commit": e.trunk_width_at_commit,
                    "version": e.version,
                    "meta": deepcopy(e.meta),
                }
                for e in self.entries
            ],
        }

    @classmethod
    def restore_state(cls, data: dict[str, Any], device: str = "cpu") -> "UnifiedContinualTrunk":
        trunk = cls(in_dim=int(data["in_dim"]), hidden_dim=int(data["hidden_dim"])).to(device)
        for layer, key in ((trunk.fc1, "fc1"), (trunk.fc2, "fc2")):
            d = data[key]
            layer.weight = nn.Parameter(d["weight"].to(device))
            layer.bias = nn.Parameter(d["bias"].to(device))
            layer.u_old = d["u_old"].to(device)
            if "frozen_mask" in d:
                layer.frozen_mask = d["frozen_mask"].to(device, dtype=torch.bool)
            else:
                layer.frozen_mask = torch.zeros_like(layer.weight, dtype=torch.bool)
            layer.in_features = int(layer.weight.shape[1])
            layer.out_features = int(layer.weight.shape[0])
        for rd in data["readouts"]:
            lin = nn.Linear(int(rd["in_features"]), int(rd["out_features"])).to(device)
            lin.weight = nn.Parameter(rd["weight"].to(device))
            lin.bias = nn.Parameter(rd["bias"].to(device))
            lin.requires_grad_(False)
            trunk.readouts.append(lin)
        for ed in data["entries"]:
            trunk.entries.append(SkillReadoutEntry(**ed))
        return trunk


def load_xavier12_head(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    """Official GAUNTLET v4.0 cold-rescore loader for a Xavier 12 continual skill head."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = payload["cfg"]
    model = ConceptSkillModule(**cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return {"module": model, "predict_numeric_fn": model.numeric}
