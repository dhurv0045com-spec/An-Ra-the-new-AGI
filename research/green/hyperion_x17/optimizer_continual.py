"""Continual Optimization & Hierarchical Memory Consolidation for Hyperion X17.

Provides three standalone, checkpoint-resumable building blocks designed for
mixed-precision FP16 (`sm_75` T4 safe — zero BF16 usage) continual learning:

1. ``newton_schulz_5`` & ``HyperionMuonHybrid``:
   Hybrid optimizer automatically partitioning 2D hidden matrices (and optionally
   3D ``[E, Out, In]`` MoE expert tensors via batched ``torch.bmm``) into
   FP32 5-step quintic Newton-Schulz Muon groups with RMS-matched aspect-ratio
   scaling ``sqrt(max(1, rows / cols))`` and decoupled weight decay, while
   routing embeddings, LM heads, 1D norms/biases, conv kernels, and centroids
   to FP32-state AdamW. Fully compatible with ``torch.amp.GradScaler("cuda")``
   and bit-exact L10-RESUME checkpoint save/load.

2. ``HierarchicalContinualGuard``:
   Combines (a) multi-block Orthogonal Nullspace Projection (GNP) across
   ``local_block``, ``global_block``, and ``reasoner`` using twice-reorthogonalized
   Gram-Schmidt in ``float64`` (verified ``||U^T U - I|| < 1e-12``),
   (b) online diagonal MAS / Fisher soft-anchor penalty for non-projected weights,
   and (c) expert-usage-aware sparse protection driven by ``meta["routes"]``.

3. ``SurpriseReplayBuffer``:
   Bounded deterministic episodic replay buffer combining stage-balanced
   reservoir coverage (preventing rare-stage starvation) with surprise-weighted
   hard-example rehearsal and exact RNG checkpoint persistence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
from typing import Any, Callable

import torch
from torch import nn

__all__ = [
    "NS_A",
    "NS_B",
    "NS_C",
    "newton_schulz_5",
    "HyperionMuonHybrid",
    "HierarchicalContinualGuard",
    "ReplayItem",
    "SurpriseReplayBuffer",
]

# Quintic Newton-Schulz orthogonalization coefficients (Jordan / Muon).
NS_A: float = 3.4445
NS_B: float = -4.7750
NS_C: float = 2.0315


# ==============================================================================
# 1. Quintic Newton-Schulz & HyperionMuonHybrid Optimizer
# ==============================================================================


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute 5-step quintic Newton-Schulz polar orthogonalization in FP32.

    Supports 2D ``[M, N]`` matrices (via ``torch.mm``), 3D ``[E, M, N]`` batched
    MoE expert matrices (via ``torch.bmm``), and higher-rank ``[..., M, N]``
    tensors. Always executes in FP32 so FP16 AMP never overflows and never
    relies on BF16. Zero slices remain exact zeros without producing NaN/Inf.
    """
    if G.ndim < 2:
        raise ValueError(f"newton_schulz_5 requires ndim >= 2, got shape={tuple(G.shape)}")
    if steps < 1:
        raise ValueError(f"newton_schulz_5 requires steps >= 1, got steps={steps}")
    if G.numel() == 0:
        return G.clone()

    orig_dtype = G.dtype
    orig_shape = G.shape
    X = G.float()

    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + float(eps))

    if X.ndim == 2:
        X = X.contiguous()
        for _ in range(steps):
            A = torch.mm(X, X.t())
            B = NS_B * A + NS_C * torch.mm(A, A)
            X = NS_A * X + torch.mm(B, X)
    elif X.ndim == 3:
        X = X.contiguous()
        for _ in range(steps):
            A = torch.bmm(X, X.transpose(1, 2))
            B = NS_B * A + NS_C * torch.bmm(A, A)
            X = NS_A * X + torch.bmm(B, X)
    else:
        rows, cols = X.size(-2), X.size(-1)
        Xf = X.reshape(-1, rows, cols).contiguous()
        for _ in range(steps):
            A = torch.bmm(Xf, Xf.transpose(1, 2))
            B = NS_B * A + NS_C * torch.bmm(A, A)
            Xf = NS_A * Xf + torch.bmm(B, Xf)
        X = Xf.reshape(*orig_shape[:-2], rows, cols)

    if transposed:
        X = X.transpose(-2, -1)

    return X.to(dtype=orig_dtype)


class HyperionMuonHybrid(torch.optim.Optimizer):
    """Muon (2D + optional batched 3D MoE experts) + AdamW Hybrid Optimizer.

    Automatically partitions parameters into:
      - ``muon_2d``: 2D matrices not matching ``exclude_names`` and with
        ``min(shape) >= min_matrix_dim``.
      - ``muon_3d_experts`` (when ``muon_3d_experts=True``): 3D ``[E, Out, In]``
        expert weight tensors not matching ``exclude_names`` or ``exclude_3d_names``,
        orthogonalized in parallel via batched ``torch.bmm`` Newton-Schulz.
      - ``adamw_decay``: excluded 2D/3D+ parameters (embeddings, LM heads,
        centroids, conv kernels, scalar linear heads, or 3D MoE tensors when
        ``muon_3d_experts=False``).
      - ``adamw_no_decay``: 1D parameters, norms, and biases (weight decay = 0).

    All optimizer states and updates run strictly in FP32 for ``sm_75`` T4 FP16
    AMP ``GradScaler`` safety and bit-exact L10-RESUME checkpointing.
    """

    _FP32_STATE_KEYS: tuple[str, ...] = ("momentum_buffer", "exp_avg", "exp_avg_sq")

    def __init__(
        self,
        params: nn.Module | Iterable[Any],
        *,
        lr: float = 3e-4,
        muon_lr: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        ns_steps: int = 5,
        muon_3d_experts: bool = True,
        exclude_names: tuple[str, ...] = ("emb", "lm_head", "norm", "bias", "centroids"),
        exclude_3d_names: tuple[str, ...] = ("conv",),
        min_matrix_dim: int = 2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr={lr}")
        eff_muon_lr = float(lr if muon_lr is None else muon_lr)
        if eff_muon_lr < 0.0:
            raise ValueError(f"Invalid muon_lr={eff_muon_lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum={momentum}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas={betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps={eps}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps={ns_steps}")
        if min_matrix_dim < 1:
            raise ValueError(f"Invalid min_matrix_dim={min_matrix_dim}")

        self.exclude_names = tuple(exclude_names)
        self.exclude_3d_names = tuple(exclude_3d_names)
        self.muon_3d_experts = bool(muon_3d_experts)
        self.min_matrix_dim = int(min_matrix_dim)

        param_groups = self._partition_params(
            params,
            lr=float(lr),
            muon_lr=eff_muon_lr,
            weight_decay=float(weight_decay),
            muon_3d_experts=bool(muon_3d_experts),
            exclude_names=self.exclude_names,
            exclude_3d_names=self.exclude_3d_names,
            min_matrix_dim=self.min_matrix_dim,
        )

        defaults: dict[str, Any] = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "weight_decay": float(weight_decay),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "ns_steps": int(ns_steps),
            "use_muon": False,
            "is_3d_expert": False,
            "group_name": "custom",
        }
        super().__init__(param_groups, defaults)

    @staticmethod
    def _partition_params(
        params: nn.Module | Iterable[Any],
        *,
        lr: float,
        muon_lr: float,
        weight_decay: float,
        muon_3d_experts: bool,
        exclude_names: tuple[str, ...],
        exclude_3d_names: tuple[str, ...],
        min_matrix_dim: int,
    ) -> list[dict[str, Any]]:
        if isinstance(params, nn.Module):
            items: list[Any] = list(params.named_parameters())
        else:
            items = list(params)

        if not items:
            raise ValueError("HyperionMuonHybrid received an empty parameter list")

        # Case 1: Explicit list of param_group dicts.
        if isinstance(items[0], dict):
            groups: list[dict[str, Any]] = []
            for idx, g in enumerate(items):
                if not isinstance(g, dict):
                    raise TypeError("Cannot mix param group dicts with raw parameters")
                g_copy = dict(g)
                g_copy.setdefault("group_name", f"custom_{idx}")
                g_copy.setdefault("use_muon", False)
                g_copy.setdefault("is_3d_expert", False)
                if g_copy["use_muon"] and "lr" not in g_copy:
                    g_copy["lr"] = muon_lr
                groups.append(g_copy)
            return groups

        # Case 2: (name, Parameter) pairs or bare Parameter objects.
        named_pairs: list[tuple[str, nn.Parameter]] = []
        seen_ids: set[int] = set()
        for idx, item in enumerate(items):
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                name, p = item
            elif isinstance(item, torch.Tensor):
                name, p = f"param_{idx}", item  # type: ignore[assignment]
            else:
                raise TypeError(
                    f"Expected nn.Module, (name, Parameter) pairs, Parameters, or param_group dicts; got {type(item)}"
                )
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            named_pairs.append((name, p))

        if not named_pairs:
            raise ValueError("HyperionMuonHybrid found zero parameters with requires_grad=True")

        excl_lower = tuple(k.lower() for k in exclude_names)
        excl3_lower = tuple(k.lower() for k in exclude_3d_names)

        muon_2d: list[nn.Parameter] = []
        muon_3d: list[nn.Parameter] = []
        adamw_decay: list[nn.Parameter] = []
        adamw_no_decay: list[nn.Parameter] = []

        for name, p in named_pairs:
            lname = name.lower()
            is_excluded = any(k in lname for k in excl_lower)
            is_no_decay = (p.ndim < 2) or ("norm" in lname) or ("bias" in lname)

            if p.ndim == 2 and not is_excluded and min(p.shape) >= min_matrix_dim:
                muon_2d.append(p)
            elif (
                muon_3d_experts
                and p.ndim == 3
                and not is_excluded
                and not any(k in lname for k in excl3_lower)
                and min(p.size(-2), p.size(-1)) >= min_matrix_dim
            ):
                muon_3d.append(p)
            elif is_no_decay:
                adamw_no_decay.append(p)
            else:
                adamw_decay.append(p)

        groups = []
        if muon_2d:
            groups.append(
                {
                    "params": muon_2d,
                    "lr": muon_lr,
                    "weight_decay": weight_decay,
                    "use_muon": True,
                    "is_3d_expert": False,
                    "group_name": "muon_2d",
                }
            )
        if muon_3d:
            groups.append(
                {
                    "params": muon_3d,
                    "lr": muon_lr,
                    "weight_decay": weight_decay,
                    "use_muon": True,
                    "is_3d_expert": True,
                    "group_name": "muon_3d_experts",
                }
            )
        if adamw_decay:
            groups.append(
                {
                    "params": adamw_decay,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                    "is_3d_expert": False,
                    "group_name": "adamw_decay",
                }
            )
        if adamw_no_decay:
            groups.append(
                {
                    "params": adamw_no_decay,
                    "lr": lr,
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "is_3d_expert": False,
                    "group_name": "adamw_no_decay",
                }
            )
        return groups

    def group_summary(self) -> dict[str, dict[str, Any]]:
        """Return an auditable per-group summary of tensor counts and parameter totals."""
        out: dict[str, dict[str, Any]] = {}
        for g in self.param_groups:
            gname = str(g.get("group_name", "unnamed"))
            ps = g["params"]
            out[gname] = {
                "use_muon": bool(g.get("use_muon", False)),
                "is_3d_expert": bool(g.get("is_3d_expert", False)),
                "lr": float(g["lr"]),
                "weight_decay": float(g["weight_decay"]),
                "n_tensors": len(ps),
                "n_params": int(sum(p.numel() for p in ps)),
            }
        return out

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            use_muon = bool(group.get("use_muon", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("HyperionMuonHybrid does not support sparse gradients")

                st = self.state[p]
                gf = g.detach().float()

                if use_muon and p.ndim in (2, 3):
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(gf, dtype=torch.float32)
                    buf = st["momentum_buffer"]
                    buf.mul_(mom).add_(gf)
                    update = gf.add(buf, alpha=mom) if nesterov else buf
                    orth = newton_schulz_5(update, steps=ns_steps, eps=1e-7)

                    rows = int(p.size(-2))
                    cols = max(1, int(p.size(-1)))
                    scale = math.sqrt(max(1.0, float(rows) / float(cols)))
                    eff_alpha = -lr * scale

                    if p.dtype == torch.float32:
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=eff_alpha)
                    else:
                        pf = p.float()
                        if wd > 0.0:
                            pf.mul_(1.0 - lr * wd)
                        pf.add_(orth, alpha=eff_alpha)
                        p.copy_(pf.to(dtype=p.dtype))
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(gf, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(gf, dtype=torch.float32)

                    st["step"] = int(st["step"]) + 1
                    step_n = st["step"]
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1 ** step_n)
                    bc2 = 1.0 - (beta2 ** step_n)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = -lr / bc1

                    if p.dtype == torch.float32:
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.addcdiv_(exp_avg, denom, value=step_size)
                    else:
                        pf = p.float()
                        if wd > 0.0:
                            pf.mul_(1.0 - lr * wd)
                        pf.addcdiv_(exp_avg, denom, value=step_size)
                        p.copy_(pf.to(dtype=p.dtype))

        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state bit-exactly, preserving FP32 moments even for FP16 params."""
        # Snapshot raw FP32 state tensors before PyTorch's base loader casts them to param.dtype.
        raw_state: dict[Any, dict[str, Any]] = {}
        for k, st in state_dict.get("state", {}).items():
            raw_state[k] = {
                sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in st.items()
            }
        saved_groups = state_dict.get("param_groups", [])

        super().load_state_dict(state_dict)

        for saved_g, cur_g in zip(saved_groups, self.param_groups, strict=True):
            for saved_id, param in zip(saved_g["params"], cur_g["params"], strict=True):
                if saved_id not in raw_state:
                    continue
                src = raw_state[saved_id]
                dst = self.state[param]
                for key in self._FP32_STATE_KEYS:
                    if key in src and isinstance(src[key], torch.Tensor):
                        dst[key] = src[key].to(device=param.device, dtype=torch.float32).clone()
                if "step" in src:
                    dst["step"] = int(src["step"])


# ==============================================================================
# 2. HierarchicalContinualGuard (Multi-Block GNP + Online MAS/EWC + Expert Guard)
# ==============================================================================


def _resolve_submodule(model: nn.Module, path: str) -> nn.Module | None:
    """Resolve dotted module paths like ``global_block`` or ``layers.0`` safely."""
    cur: Any = model
    for part in path.split("."):
        if part.isdigit() and isinstance(cur, (nn.ModuleList, nn.Sequential)):
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return None
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return None
    return cur if isinstance(cur, nn.Module) else None


def _mgs2_update_basis(
    u_old: torch.Tensor | None,
    activations: torch.Tensor,
    *,
    max_rank: int,
    max_rank_per_stage: int,
    max_rank_ratio: float,
    sv_tol: float,
    ortho_tol: float,
    max_samples: int = 2048,
) -> tuple[torch.Tensor, float]:
    """Expand an orthonormal basis ``U`` in ``float64`` via residual-SVD + twice-reorthogonalized GS."""
    if activations.ndim < 2:
        raise ValueError(f"Expected activations with ndim >= 2, got shape={tuple(activations.shape)}")
    d_in = int(activations.size(-1))
    device = activations.device

    cols: list[torch.Tensor] = []
    if u_old is not None and u_old.numel() > 0:
        u64 = u_old.detach().to(device=device, dtype=torch.float64)
        if u64.size(0) != d_in:
            raise ValueError(f"Basis dimension mismatch: u_old has d={u64.size(0)}, activations have d={d_in}")
        cols = [u64[:, i].clone() for i in range(u64.size(1))]

    ratio_cap = max(1, int(math.floor(d_in * max_rank_ratio))) if max_rank_ratio < 1.0 else d_in
    rank_cap = min(max_rank, ratio_cap, d_in)

    X = activations.detach().reshape(-1, d_in).to(device=device, dtype=torch.float64)
    if X.size(0) > max_samples:
        stride = max(1, X.size(0) // max_samples)
        X = X[::stride][:max_samples]

    if X.size(0) > 0 and len(cols) < rank_cap and max_rank_per_stage > 0:
        R = X
        if cols:
            U_cur = torch.stack(cols, dim=1)
            # Twice-projected residual removes old span to float64 machine precision.
            for _ in range(2):
                R = R - (R @ U_cur) @ U_cur.T

        # SVD on residual extracts highest-energy orthogonal directions first.
        _, S, Vh = torch.linalg.svd(R, full_matrices=False)
        if S.numel() > 0 and float(S[0].item()) > sv_tol:
            thresh = sv_tol * max(1.0, float(S[0].item()))
            budget = min(int(max_rank_per_stage), rank_cap - len(cols))
            added = 0
            for idx in range(Vh.size(0)):
                if added >= budget:
                    break
                if float(S[idx].item()) <= thresh:
                    break
                v = Vh[idx].clone()
                # Twice-reorthogonalized Modified Gram-Schmidt (MGS2) in float64.
                for _ in range(2):
                    for c in cols:
                        v = v - torch.dot(v, c) * c
                nrm = float(v.norm().item())
                if nrm > sv_tol:
                    cols.append(v / nrm)
                    added += 1

    if not cols:
        return torch.zeros(d_in, 0, device=device, dtype=torch.float64), 0.0

    U = torch.stack(cols, dim=1).contiguous()
    gram = U.T @ U
    eye = torch.eye(U.size(1), device=device, dtype=torch.float64)
    ortho_err = float((gram - eye).abs().max().item())
    if ortho_err >= ortho_tol:
        raise RuntimeError(
            f"Orthonormal basis precision check failed: ||U^T U - I||_max={ortho_err:.3e} >= {ortho_tol:.3e}"
        )
    return U, ortho_err


class HierarchicalContinualGuard:
    """Unified multi-block GNP + online MAS/Fisher EWC + expert-usage-aware protection."""

    def __init__(
        self,
        *,
        protected_blocks: tuple[str, ...] = ("local_block", "global_block", "reasoner"),
        protected_linear_names: tuple[str, ...] = ("wq", "wk", "wv"),
        max_rank: int = 32,
        max_rank_ratio: float = 0.5,
        ortho_tol: float = 1e-12,
        sv_tol: float = 1e-10,
        lambda_ewc: float = 1.0,
        ema_decay: float = 0.7,
        ewc_exclude_names: tuple[str, ...] = (),
        expert_param_names: tuple[str, ...] = ("w_gate", "w_up", "w_down", "expert", "centroids"),
        expert_grad_protection: float = 0.85,
        expert_ewc_scale: float = 1.0,
        usage_ema_decay: float = 0.7,
        pad_token_id: int = 256,
    ) -> None:
        if not 0.0 <= expert_grad_protection <= 1.0:
            raise ValueError(f"expert_grad_protection must be in [0, 1], got {expert_grad_protection}")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if not 0.0 <= usage_ema_decay < 1.0:
            raise ValueError(f"usage_ema_decay must be in [0, 1), got {usage_ema_decay}")

        self.protected_blocks = tuple(protected_blocks)
        self.protected_linear_names = tuple(protected_linear_names)
        self.max_rank = int(max_rank)
        self.max_rank_ratio = float(max_rank_ratio)
        self.ortho_tol = float(ortho_tol)
        self.sv_tol = float(sv_tol)
        self.lambda_ewc = float(lambda_ewc)
        self.ema_decay = float(ema_decay)
        self.ewc_exclude_names = tuple(ewc_exclude_names)
        self.expert_param_names = tuple(expert_param_names)
        self.expert_grad_protection = float(expert_grad_protection)
        self.expert_ewc_scale = float(expert_ewc_scale)
        self.usage_ema_decay = float(usage_ema_decay)
        self.pad_token_id = int(pad_token_id)

        # Persistent continual state (fully serialized by state_dict / load_state_dict).
        self.bases: dict[str, torch.Tensor] = {}       # block_name -> [d_in, rank] float64
        self.ewc_omega: dict[str, torch.Tensor] = {}   # param_name -> float32 importance
        self.ewc_anchor: dict[str, torch.Tensor] = {}  # param_name -> float32 anchor theta*
        self.expert_usage: torch.Tensor | None = None  # [E] float64 historical routing mass
        self._stage_route_sum: torch.Tensor | None = None
        self._stage_route_count: int = 0
        self.consolidated_stages: list[str] = []

    # ------------------------------------------------------------------
    # Discovery helpers
    # ------------------------------------------------------------------

    def discover_protected_blocks(self, model: nn.Module) -> dict[str, list[tuple[str, nn.Linear]]]:
        """Find all ``(param_name, nn.Linear)`` targets per configured protected block."""
        param_id_to_name = {id(p): n for n, p in model.named_parameters()}
        found: dict[str, list[tuple[str, nn.Linear]]] = {}
        for bname in self.protected_blocks:
            block = _resolve_submodule(model, bname)
            if block is None:
                continue
            linears: list[tuple[str, nn.Linear]] = []
            for lname in self.protected_linear_names:
                mod = getattr(block, lname, None)
                if isinstance(mod, nn.Linear):
                    pname = param_id_to_name.get(id(mod.weight), f"{bname}.{lname}.weight")
                    linears.append((pname, mod))
            if linears:
                found[bname] = linears
        return found

    def protected_param_names(self, model: nn.Module) -> set[str]:
        """Return full parameter names covered by hard GNP nullspace projection."""
        names: set[str] = set()
        for linears in self.discover_protected_blocks(model).values():
            for pname, _ in linears:
                names.add(pname)
        return names

    def _is_expert_param(self, name: str, param: torch.Tensor, num_experts: int) -> bool:
        if param.ndim < 2 or int(param.size(0)) != num_experts:
            return False
        lname = name.lower()
        return any(kw.lower() in lname for kw in self.expert_param_names)

    def block_ranks(self) -> dict[str, int]:
        return {b: int(u.size(1)) for b, u in sorted(self.bases.items())}

    # ------------------------------------------------------------------
    # Part A: Multi-Block Orthogonal Nullspace Projection (GNP)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_subspace(
        self,
        block_name: str,
        activations: torch.Tensor,
        *,
        max_rank_per_stage: int = 16,
    ) -> tuple[int, float]:
        """Update a single block's orthonormal ``float64`` basis and verify ``||U^T U - I|| < ortho_tol``."""
        u_new, ortho_err = _mgs2_update_basis(
            self.bases.get(block_name),
            activations,
            max_rank=self.max_rank,
            max_rank_per_stage=max_rank_per_stage,
            max_rank_ratio=self.max_rank_ratio,
            sv_tol=self.sv_tol,
            ortho_tol=self.ortho_tol,
        )
        self.bases[block_name] = u_new
        return int(u_new.size(1)), ortho_err

    @torch.no_grad()
    def snapshot_protected(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Snapshot protected weights before an optimizer step."""
        saved: dict[str, torch.Tensor] = {}
        blocks = self.discover_protected_blocks(model)
        for bname, linears in blocks.items():
            u = self.bases.get(bname)
            if u is None or u.size(1) == 0:
                continue
            for pname, lin in linears:
                saved[pname] = lin.weight.detach().clone()
        return saved

    @torch.no_grad()
    def apply_protected_projection(
        self,
        model: nn.Module,
        saved: Mapping[str, torch.Tensor],
    ) -> dict[str, float]:
        """Project parameter deltas ``(W_new - W_old)`` onto ``(I - U U^T)`` per block."""
        if not saved:
            return {"max_drift": 0.0}

        blocks = self.discover_protected_blocks(model)
        metrics: dict[str, float] = {}
        max_drift = 0.0

        for bname, linears in blocks.items():
            u_base = self.bases.get(bname)
            if u_base is None or u_base.size(1) == 0:
                continue
            block_drift = 0.0
            for pname, lin in linears:
                old_w = saved.get(pname)
                if old_w is None:
                    continue
                w = lin.weight
                u = u_base.to(device=w.device, dtype=torch.float64)
                old64 = old_w.to(device=w.device, dtype=torch.float64)
                delta = w.detach().double() - old64
                if float(delta.abs().max().item()) == 0.0:
                    continue
                # Twice-applied projection guarantees machine-epsilon orthogonality in float64.
                delta_proj = delta - (delta @ u) @ u.T
                delta_proj = delta_proj - (delta_proj @ u) @ u.T
                w.copy_((old64 + delta_proj).to(dtype=w.dtype))
                drift = float(((w.detach().double() - old64) @ u).abs().max().item())
                if drift > block_drift:
                    block_drift = drift
            metrics[f"drift/{bname}"] = block_drift
            if block_drift > max_drift:
                max_drift = block_drift

        metrics["max_drift"] = max_drift
        return metrics

    # ------------------------------------------------------------------
    # Part B: Online Diagonal MAS / Fisher Importance Penalty
    # ------------------------------------------------------------------

    def _ewc_target_params(self, model: nn.Module) -> list[tuple[str, nn.Parameter]]:
        proj_names = self.protected_param_names(model)
        excl_lower = tuple(k.lower() for k in self.ewc_exclude_names)
        targets: list[tuple[str, nn.Parameter]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad or name in proj_names:
                continue
            if excl_lower and any(k in name.lower() for k in excl_lower):
                continue
            targets.append((name, p))
        return targets

    def _merge_importance(self, model: nn.Module, stage_omega: Mapping[str, torch.Tensor], *, commit_anchor: bool) -> int:
        param_map = dict(model.named_parameters())
        count = 0
        for name, sens in stage_omega.items():
            s32 = sens.detach().float()
            if name not in self.ewc_omega:
                self.ewc_omega[name] = s32.clone()
            else:
                prev = self.ewc_omega[name].to(device=s32.device, dtype=torch.float32)
                self.ewc_omega[name] = self.ema_decay * prev + (1.0 - self.ema_decay) * s32
            if commit_anchor and name in param_map:
                self.ewc_anchor[name] = param_map[name].detach().float().clone()
            count += 1
        return count

    @torch.no_grad()
    def update_importance_from_grads(self, model: nn.Module, *, commit_anchor: bool = False) -> int:
        """Online diagonal Fisher EMA update from current ``p.grad`` on non-projected weights."""
        stage_omega: dict[str, torch.Tensor] = {}
        for name, p in self._ewc_target_params(model):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            if torch.isfinite(g).all():
                stage_omega[name] = g.pow(2)
        return self._merge_importance(model, stage_omega, commit_anchor=commit_anchor)

    def accumulate_mas_importance(
        self,
        model: nn.Module,
        batches: torch.Tensor | Sequence[torch.Tensor],
        *,
        doc_ids: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        mas_loss_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None,
        pad_token_id: int | None = None,
        commit_anchor: bool = True,
    ) -> int:
        """Compute squared output-norm sensitivity (MAS) via autograd without mutating ``p.grad``."""
        batch_list = [batches] if isinstance(batches, torch.Tensor) else list(batches)
        if not batch_list:
            return 0
        if doc_ids is None:
            doc_list: list[torch.Tensor | None] = [None] * len(batch_list)
        elif isinstance(doc_ids, torch.Tensor):
            doc_list = [doc_ids]
        else:
            doc_list = list(doc_ids)

        pad_id = self.pad_token_id if pad_token_id is None else pad_token_id
        targets = self._ewc_target_params(model)
        if not targets:
            return 0
        target_names = [n for n, _ in targets]
        target_params = [p for _, p in targets]
        accum: dict[str, torch.Tensor] = {
            n: torch.zeros_like(p, dtype=torch.float32) for n, p in targets
        }

        was_training = model.training
        model.eval()
        try:
            with torch.enable_grad():
                for tok, d_id in zip(batch_list, doc_list, strict=True):
                    if mas_loss_fn is not None:
                        obj = mas_loss_fn(model, tok)
                    else:
                        if hasattr(model, "forward_with_meta"):
                            try:
                                meta = model.forward_with_meta(tok, doc_ids=d_id)
                            except TypeError:
                                meta = model.forward_with_meta(tok)
                            logits = meta["logits"]
                        else:
                            logits = model(tok)
                        lf = logits.float()
                        sq_norm = lf.pow(2).sum(dim=-1)
                        if tok.ndim == 2 and tok.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                            valid = (tok != pad_id).float()
                            denom = valid.sum().clamp_min(1.0)
                            obj = (sq_norm * valid).sum() / denom
                        else:
                            obj = sq_norm.mean()

                    grads = torch.autograd.grad(
                        obj,
                        target_params,
                        retain_graph=False,
                        create_graph=False,
                        allow_unused=True,
                    )
                    for name, g in zip(target_names, grads, strict=True):
                        if g is not None:
                            gf = g.detach().float()
                            if torch.isfinite(gf).all():
                                accum[name].add_(gf.pow(2))
        finally:
            model.train(was_training)

        inv_n = 1.0 / float(len(batch_list))
        for name in accum:
            accum[name].mul_(inv_n)

        return self._merge_importance(model, accum, commit_anchor=commit_anchor)

    def ewc_penalty(self, model: nn.Module) -> torch.Tensor:
        """Differentiable FP32 soft-anchor penalty ``lambda_ewc * sum_i omega_i * (theta_i - theta*_i)^2``."""
        first_p = next(model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        if not self.ewc_omega or self.lambda_ewc <= 0.0:
            return torch.zeros((), device=dev, dtype=torch.float32)

        prot_vec = self.expert_protection_weights(device=dev, dtype=torch.float32)
        total = torch.zeros((), device=dev, dtype=torch.float32)
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in self.ewc_omega or name not in self.ewc_anchor:
                continue
            omega = self.ewc_omega[name].to(device=p.device, dtype=torch.float32)
            anchor = self.ewc_anchor[name].to(device=p.device, dtype=torch.float32)
            weighted = omega * (p.float() - anchor).pow(2)
            if prot_vec is not None and self.expert_ewc_scale > 0.0 and self._is_expert_param(name, p, prot_vec.numel()):
                shape = [prot_vec.numel()] + [1] * (p.ndim - 1)
                exp_mult = (1.0 + self.expert_ewc_scale * prot_vec.to(device=p.device)).view(*shape)
                weighted = weighted * exp_mult
            total = total + weighted.sum()
        return total * float(self.lambda_ewc)

    # ------------------------------------------------------------------
    # Part C: Expert-Usage-Aware Sparse Protection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def observe_routes(self, routes: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Accumulate per-expert routing mass ``usage[e]`` from ``meta['routes']``."""
        if routes.ndim < 1:
            raise ValueError(f"Expected routes with ndim >= 1, got shape={tuple(routes.shape)}")
        r = routes.detach().to(dtype=torch.float64)
        E = int(r.size(-1))
        if mask is not None:
            m = mask.detach().to(device=r.device, dtype=torch.float64)
            while m.ndim < r.ndim - 1:
                m = m.unsqueeze(0)
            m = m.unsqueeze(-1)
            denom = (m.expand_as(r[..., :1]).sum()).clamp_min(1.0)
            batch_mass = (r * m).sum(dim=tuple(range(r.ndim - 1))) / denom
        elif r.ndim == 1:
            batch_mass = r
        else:
            batch_mass = r.mean(dim=tuple(range(r.ndim - 1)))

        batch_mass = batch_mass.clamp_min(0.0).cpu()
        if self._stage_route_sum is None or self._stage_route_sum.numel() != E:
            self._stage_route_sum = batch_mass.clone()
            self._stage_route_count = 1
        else:
            self._stage_route_sum.add_(batch_mass)
            self._stage_route_count += 1
        return batch_mass

    @torch.no_grad()
    def commit_expert_usage(self) -> torch.Tensor | None:
        """Merge accumulated stage routing mass into persistent historical ``expert_usage[e]``."""
        if self._stage_route_sum is None or self._stage_route_count <= 0:
            return self.expert_usage
        stage_u = (self._stage_route_sum / float(self._stage_route_count)).clamp_min(0.0)
        if self.expert_usage is None or self.expert_usage.numel() != stage_u.numel():
            self.expert_usage = stage_u.clone()
        else:
            ema_u = self.usage_ema_decay * self.expert_usage + (1.0 - self.usage_ema_decay) * stage_u
            # Preserve peak usage of both earlier and freshly consolidated stages while leaving unused experts open.
            self.expert_usage = torch.maximum(ema_u, stage_u)
        self._stage_route_sum = None
        self._stage_route_count = 0
        return self.expert_usage

    def expert_protection_weights(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        """Normalized protection strength in ``[0, 1]`` proportional to old-stage ``usage[e]``."""
        if self.expert_usage is None or self.expert_usage.numel() == 0:
            return None
        max_u = float(self.expert_usage.max().item())
        if max_u <= 1e-12:
            prot = torch.zeros_like(self.expert_usage, dtype=dtype)
        else:
            prot = (self.expert_usage / max_u).clamp(0.0, 1.0).to(dtype=dtype)
        return prot.to(device=device) if device is not None else prot

    def expert_grad_scales(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        """Per-expert gradient multiplier ``1 - alpha * prot[e]`` in ``[1 - alpha, 1]``."""
        prot = self.expert_protection_weights(device=device, dtype=dtype)
        if prot is None:
            return None
        return (1.0 - self.expert_grad_protection * prot).clamp(0.0, 1.0)

    @torch.no_grad()
    def scale_expert_gradients(self, model: nn.Module) -> dict[str, Any]:
        """Scale gradients of MoE expert slices inversely with old-stage ``usage[e]``."""
        scales = self.expert_grad_scales(dtype=torch.float32)
        if scales is None:
            return {"scaled_tensors": 0, "min_scale": 1.0, "max_scale": 1.0}
        E = int(scales.numel())
        scaled = 0
        for name, p in model.named_parameters():
            if p.grad is None or not self._is_expert_param(name, p, E):
                continue
            shape = [E] + [1] * (p.ndim - 1)
            s_dev = scales.to(device=p.grad.device, dtype=p.grad.dtype).view(*shape)
            p.grad.mul_(s_dev)
            scaled += 1
        return {
            "scaled_tensors": scaled,
            "min_scale": float(scales.min().item()),
            "max_scale": float(scales.max().item()),
        }

    # ------------------------------------------------------------------
    # End-to-End Stage Consolidation & Protected Step
    # ------------------------------------------------------------------

    def consolidate_stage(
        self,
        model: nn.Module,
        tokens: torch.Tensor,
        *,
        stage_id: str | None = None,
        doc_ids: torch.Tensor | None = None,
        routes: torch.Tensor | None = None,
        pad_token_id: int | None = None,
        max_rank_per_stage: int = 16,
        mas_loss_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Consolidate one continual stage across GNP blocks, MAS/EWC anchors, and MoE routes."""
        pad_id = self.pad_token_id if pad_token_id is None else pad_token_id
        blocks = self.discover_protected_blocks(model)
        captured: dict[str, list[torch.Tensor]] = {b: [] for b in blocks}
        handles: list[Any] = []

        valid_mask: torch.Tensor | None = None
        if tokens.ndim == 2 and tokens.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            valid_mask = tokens != pad_id

        def _make_pre_hook(bname: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...]], None]:
            def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                x = inputs[0].detach()
                if valid_mask is not None and x.ndim == 3 and x.shape[:2] == valid_mask.shape:
                    x = x[valid_mask.to(x.device)]
                else:
                    x = x.reshape(-1, x.size(-1))
                if x.numel() > 0:
                    captured[bname].append(x.to(dtype=torch.float64))

            return _hook

        for bname, linears in blocks.items():
            # First linear in each block (e.g. wq) receives the shared pre-attention input n1.
            handles.append(linears[0][1].register_forward_pre_hook(_make_pre_hook(bname)))

        was_training = model.training
        model.eval()
        meta: dict[str, Any] | None = None
        try:
            with torch.no_grad():
                if hasattr(model, "forward_with_meta"):
                    try:
                        meta = model.forward_with_meta(tokens, doc_ids=doc_ids)
                    except TypeError:
                        meta = model.forward_with_meta(tokens)
                else:
                    _ = model(tokens)
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)

        ranks: dict[str, int] = {}
        ortho_errors: dict[str, float] = {}
        for bname, chunks in captured.items():
            if not chunks:
                ranks[bname] = int(self.bases[bname].size(1)) if bname in self.bases else 0
                ortho_errors[bname] = 0.0
                continue
            acts = torch.cat(chunks, dim=0)
            rk, oerr = self.update_subspace(bname, acts, max_rank_per_stage=max_rank_per_stage)
            ranks[bname] = rk
            ortho_errors[bname] = oerr

        # Observe & commit expert routing mass.
        route_tensor = routes
        if route_tensor is None and isinstance(meta, Mapping) and "routes" in meta and isinstance(meta["routes"], torch.Tensor):
            route_tensor = meta["routes"]
        if route_tensor is not None:
            self.observe_routes(route_tensor, mask=valid_mask)
        usage = self.commit_expert_usage()

        # Compute online diagonal MAS sensitivity and anchor non-projected parameters.
        n_ewc = self.accumulate_mas_importance(
            model,
            tokens,
            doc_ids=doc_ids,
            mas_loss_fn=mas_loss_fn,
            pad_token_id=pad_id,
            commit_anchor=True,
        )

        label = str(stage_id) if stage_id is not None else f"stage_{len(self.consolidated_stages)}"
        self.consolidated_stages.append(label)

        return {
            "stage_id": label,
            "ranks": ranks,
            "ortho_errors": ortho_errors,
            "ewc_params_tracked": n_ewc,
            "expert_usage": usage.tolist() if usage is not None else None,
        }

    def protected_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler | None = None,
    ) -> dict[str, float]:
        """Execute expert-usage gradient scaling, optimizer step, and exact post-step GNP projection."""
        saved = self.snapshot_protected(model)
        self.scale_expert_gradients(model)
        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
        else:
            optimizer.step()
        return self.apply_protected_projection(model, saved)

    # ------------------------------------------------------------------
    # Full Checkpoint Persistence
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "protected_blocks": self.protected_blocks,
                "protected_linear_names": self.protected_linear_names,
                "max_rank": self.max_rank,
                "max_rank_ratio": self.max_rank_ratio,
                "ortho_tol": self.ortho_tol,
                "sv_tol": self.sv_tol,
                "lambda_ewc": self.lambda_ewc,
                "ema_decay": self.ema_decay,
                "ewc_exclude_names": self.ewc_exclude_names,
                "expert_param_names": self.expert_param_names,
                "expert_grad_protection": self.expert_grad_protection,
                "expert_ewc_scale": self.expert_ewc_scale,
                "usage_ema_decay": self.usage_ema_decay,
                "pad_token_id": self.pad_token_id,
            },
            "bases": {k: v.detach().to(device="cpu", dtype=torch.float64).clone() for k, v in self.bases.items()},
            "ewc_omega": {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in self.ewc_omega.items()},
            "ewc_anchor": {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in self.ewc_anchor.items()},
            "expert_usage": (
                self.expert_usage.detach().to(device="cpu", dtype=torch.float64).clone()
                if self.expert_usage is not None
                else None
            ),
            "stage_route_sum": (
                self._stage_route_sum.detach().to(device="cpu", dtype=torch.float64).clone()
                if self._stage_route_sum is not None
                else None
            ),
            "stage_route_count": int(self._stage_route_count),
            "consolidated_stages": list(self.consolidated_stages),
        }

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        cfg = state_dict.get("config", {})
        if cfg:
            self.protected_blocks = tuple(cfg.get("protected_blocks", self.protected_blocks))
            self.protected_linear_names = tuple(cfg.get("protected_linear_names", self.protected_linear_names))
            self.max_rank = int(cfg.get("max_rank", self.max_rank))
            self.max_rank_ratio = float(cfg.get("max_rank_ratio", self.max_rank_ratio))
            self.ortho_tol = float(cfg.get("ortho_tol", self.ortho_tol))
            self.sv_tol = float(cfg.get("sv_tol", self.sv_tol))
            self.lambda_ewc = float(cfg.get("lambda_ewc", self.lambda_ewc))
            self.ema_decay = float(cfg.get("ema_decay", self.ema_decay))
            self.ewc_exclude_names = tuple(cfg.get("ewc_exclude_names", self.ewc_exclude_names))
            self.expert_param_names = tuple(cfg.get("expert_param_names", self.expert_param_names))
            self.expert_grad_protection = float(cfg.get("expert_grad_protection", self.expert_grad_protection))
            self.expert_ewc_scale = float(cfg.get("expert_ewc_scale", self.expert_ewc_scale))
            self.usage_ema_decay = float(cfg.get("usage_ema_decay", self.usage_ema_decay))
            self.pad_token_id = int(cfg.get("pad_token_id", self.pad_token_id))

        target_dev = torch.device(device) if device is not None else None
        self.bases = {
            str(k): v.detach().to(device=target_dev or torch.device("cpu"), dtype=torch.float64).clone()
            for k, v in state_dict.get("bases", {}).items()
        }
        self.ewc_omega = {
            str(k): v.detach().to(device=target_dev or torch.device("cpu"), dtype=torch.float32).clone()
            for k, v in state_dict.get("ewc_omega", {}).items()
        }
        self.ewc_anchor = {
            str(k): v.detach().to(device=target_dev or torch.device("cpu"), dtype=torch.float32).clone()
            for k, v in state_dict.get("ewc_anchor", {}).items()
        }
        eu = state_dict.get("expert_usage")
        self.expert_usage = (
            eu.detach().to(device="cpu", dtype=torch.float64).clone() if isinstance(eu, torch.Tensor) else None
        )
        srs = state_dict.get("stage_route_sum")
        self._stage_route_sum = (
            srs.detach().to(device="cpu", dtype=torch.float64).clone() if isinstance(srs, torch.Tensor) else None
        )
        self._stage_route_count = int(state_dict.get("stage_route_count", 0))
        self.consolidated_stages = [str(s) for s in state_dict.get("consolidated_stages", [])]


# ==============================================================================
# 3. SurpriseReplayBuffer (Stage-Balanced Reservoir + Surprise Priority Replay)
# ==============================================================================


@dataclass(frozen=True)
class ReplayItem:
    """Single compact CPU packed sequence stored inside ``SurpriseReplayBuffer``."""

    tokens: torch.Tensor       # 1D int32 [L]
    weights: torch.Tensor      # 1D float32 [L]
    answer_mask: torch.Tensor  # 1D uint8 [L]
    doc_ids: torch.Tensor      # 1D int32 [L]
    stage_id: str
    surprise_score: float


class SurpriseReplayBuffer:
    """Bounded deterministic episodic replay buffer with rare-stage preservation.

    Combines:
      - **Fair-floor stage-balanced reservoir eviction**: every historical stage
        is guaranteed up to ``floor(max_items / num_stages)`` slots, evicting
        from the most over-represented stage when a rare stage arrives so rare
        stages are never starved.
      - **Hard-exception surprise retention**: within a stage, tournament
        eviction preferentially preserves high-surprise examples while keeping
        reservoir diversity.
      - **Stratified surprise-weighted sampling**: ``sample_mix`` balances across
        all stored stages and weights within each stage by a mixture of uniform
        coverage and ``(surprise + eps)^alpha``.
    """

    def __init__(
        self,
        max_items: int = 1024,
        *,
        seed: int = 17001,
        surprise_alpha: float = 1.0,
        surprise_mix_ratio: float = 0.7,
        surprise_evict_bias: float = 0.7,
        tournament_size: int = 3,
        pad_token_id: int = 256,
    ) -> None:
        if max_items < 1:
            raise ValueError(f"max_items must be >= 1, got {max_items}")
        if not 0.0 <= surprise_mix_ratio <= 1.0:
            raise ValueError(f"surprise_mix_ratio must be in [0, 1], got {surprise_mix_ratio}")
        if not 0.0 <= surprise_evict_bias <= 1.0:
            raise ValueError(f"surprise_evict_bias must be in [0, 1], got {surprise_evict_bias}")
        if surprise_alpha < 0.0:
            raise ValueError(f"surprise_alpha must be >= 0, got {surprise_alpha}")

        self.max_items = int(max_items)
        self.seed = int(seed)
        self.surprise_alpha = float(surprise_alpha)
        self.surprise_mix_ratio = float(surprise_mix_ratio)
        self.surprise_evict_bias = float(surprise_evict_bias)
        self.tournament_size = max(1, int(tournament_size))
        self.pad_token_id = int(pad_token_id)

        self.rng = random.Random(self.seed)
        self._by_stage: dict[str, list[ReplayItem]] = {}
        self._seen_per_stage: dict[str, int] = {}
        self._total_items: int = 0

    def __len__(self) -> int:
        return self._total_items

    def stage_counts(self) -> dict[str, int]:
        """Return item count per stage sorted by stage ID."""
        return {s: len(self._by_stage[s]) for s in sorted(self._by_stage) if self._by_stage[s]}

    def _select_eviction_index(self, stage_items: list[ReplayItem]) -> int:
        n = len(stage_items)
        if n <= 1:
            return 0
        if self.surprise_evict_bias > 0.0 and self.rng.random() < self.surprise_evict_bias:
            k = min(self.tournament_size, n)
            candidates = self.rng.sample(range(n), k)
            # Evict the lowest-surprise item among sampled candidates (deterministic tie-break by index).
            return min(candidates, key=lambda i: (stage_items[i].surprise_score, i))
        return self.rng.randrange(n)

    def _add_one(self, item: ReplayItem) -> bool:
        sid = item.stage_id
        seen = self._seen_per_stage.get(sid, 0) + 1
        self._seen_per_stage[sid] = seen

        if sid not in self._by_stage:
            self._by_stage[sid] = []
        stage_items = self._by_stage[sid]

        # Fast path: buffer below capacity.
        if self._total_items < self.max_items:
            stage_items.append(item)
            self._total_items += 1
            return True

        active_stages = [s for s, lst in self._by_stage.items() if lst or s == sid]
        n_stages = max(1, len(active_stages))
        fair_floor = max(1, self.max_items // n_stages)

        # Rare-stage protection: if this stage is below its fair quota, evict from the largest stage.
        if len(stage_items) < fair_floor:
            donor_candidates = [s for s in sorted(self._by_stage) if s != sid and len(self._by_stage[s]) > 0]
            if donor_candidates:
                victim_sid = max(donor_candidates, key=lambda s: len(self._by_stage[s]))
                victim_list = self._by_stage[victim_sid]
                v_idx = self._select_eviction_index(victim_list)
                victim_list[v_idx] = victim_list[-1]
                victim_list.pop()
                if not victim_list:
                    del self._by_stage[victim_sid]
                stage_items.append(item)
                return True

        # Stage already at/above fair quota: within-stage reservoir + hard-exception admission.
        k = len(stage_items)
        if k == 0:
            # Edge case: max_items < num_stages; evict globally from largest stage with reservoir prob.
            donor_candidates = [s for s in sorted(self._by_stage) if len(self._by_stage[s]) > 0]
            victim_sid = max(donor_candidates, key=lambda s: len(self._by_stage[s]))
            victim_list = self._by_stage[victim_sid]
            v_idx = self._select_eviction_index(victim_list)
            victim_list[v_idx] = victim_list[-1]
            victim_list.pop()
            if not victim_list:
                del self._by_stage[victim_sid]
            stage_items.append(item)
            return True

        p_reservoir = float(k) / float(seen)
        if self.rng.random() < p_reservoir:
            v_idx = self._select_eviction_index(stage_items)
            stage_items[v_idx] = item
            return True

        # Hard-exception second chance (BALAH DIA-11/34 rare high-surprise preservation).
        if self.surprise_evict_bias > 0.0:
            v_idx = self._select_eviction_index(stage_items)
            if (
                item.surprise_score > stage_items[v_idx].surprise_score
                and self.rng.random() < 0.5 * self.surprise_evict_bias
            ):
                stage_items[v_idx] = item
                return True

        return False

    @torch.no_grad()
    def add_batch(
        self,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        answer_mask: torch.Tensor,
        doc_ids: torch.Tensor,
        stage_id: str | int | Sequence[str | int],
        surprise_scores: torch.Tensor | Sequence[float] | float,
    ) -> int:
        """Insert a packed batch (or single 1D sequence) into the replay buffer."""
        t = tokens.detach().to(device="cpu", dtype=torch.int32)
        w = weights.detach().to(device="cpu", dtype=torch.float32)
        a = answer_mask.detach().to(device="cpu", dtype=torch.uint8)
        d = doc_ids.detach().to(device="cpu", dtype=torch.int32)

        if t.ndim == 1:
            t, w, a, d = t.unsqueeze(0), w.unsqueeze(0), a.unsqueeze(0), d.unsqueeze(0)
        if not (t.ndim == 2 and t.shape == w.shape == a.shape == d.shape):
            raise ValueError(
                f"Expected matching [B, L] tensors; got tokens={tuple(t.shape)}, "
                f"weights={tuple(w.shape)}, answer_mask={tuple(a.shape)}, doc_ids={tuple(d.shape)}"
            )

        B = int(t.size(0))
        if isinstance(stage_id, (str, int)):
            sids = [str(stage_id)] * B
        else:
            sids = [str(s) for s in stage_id]
            if len(sids) != B:
                raise ValueError(f"Expected {B} stage_ids, got {len(sids)}")

        if isinstance(surprise_scores, torch.Tensor):
            sc_flat = surprise_scores.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()
            if len(sc_flat) == 1 and B > 1:
                sc_flat = sc_flat * B
        elif isinstance(surprise_scores, (int, float)):
            sc_flat = [float(surprise_scores)] * B
        else:
            sc_flat = [float(x) for x in surprise_scores]

        if len(sc_flat) != B:
            raise ValueError(f"Expected {B} surprise_scores, got {len(sc_flat)}")

        accepted = 0
        for i in range(B):
            raw_sc = float(sc_flat[i])
            clean_sc = max(0.0, raw_sc) if math.isfinite(raw_sc) else 0.0
            item = ReplayItem(
                tokens=t[i].clone(),
                weights=w[i].clone(),
                answer_mask=a[i].clone(),
                doc_ids=d[i].clone(),
                stage_id=sids[i],
                surprise_score=clean_sc,
            )
            if self._add_one(item):
                accepted += 1
        return accepted

    def _sample_from_stage(self, stage_items: list[ReplayItem], k: int) -> list[ReplayItem]:
        n = len(stage_items)
        if k <= 0 or n == 0:
            return []
        prios = [(it.surprise_score + 1e-4) ** self.surprise_alpha for it in stage_items]
        prio_sum = sum(prios)
        u_w = (1.0 - self.surprise_mix_ratio) / float(n)
        if prio_sum > 0.0:
            weights = [u_w + self.surprise_mix_ratio * (pr / prio_sum) for pr in prios]
        else:
            weights = [1.0 / float(n)] * n
        return self.rng.choices(stage_items, weights=weights, k=k)

    def sample_mix(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        *,
        stage_balance: float = 1.0,
    ) -> dict[str, Any]:
        """Draw a stage-balanced, surprise-prioritized replay batch on ``device``."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if self._total_items == 0:
            raise RuntimeError("Cannot sample from an empty SurpriseReplayBuffer")

        stages = sorted(s for s, lst in self._by_stage.items() if lst)
        chosen: list[ReplayItem] = []

        bal = max(0.0, min(1.0, float(stage_balance)))
        n_strat = int(round(batch_size * bal))
        n_global = batch_size - n_strat

        if n_strat > 0:
            n_s = len(stages)
            base = n_strat // n_s
            rem = n_strat % n_s
            extra = set(self.rng.sample(stages, rem)) if rem > 0 else set()
            for s in stages:
                cnt = base + (1 if s in extra else 0)
                if cnt > 0:
                    chosen.extend(self._sample_from_stage(self._by_stage[s], cnt))

        if n_global > 0:
            flat_pool: list[ReplayItem] = []
            for s in stages:
                flat_pool.extend(self._by_stage[s])
            chosen.extend(self._sample_from_stage(flat_pool, n_global))

        self.rng.shuffle(chosen)

        max_len = max(int(it.tokens.numel()) for it in chosen)
        B = len(chosen)
        tok_out = torch.full((B, max_len), self.pad_token_id, dtype=torch.long)
        wt_out = torch.zeros((B, max_len), dtype=torch.float32)
        am_out = torch.zeros((B, max_len), dtype=torch.float32)
        doc_out = torch.full((B, max_len), -1, dtype=torch.long)
        stage_ids: list[str] = []
        scores: list[float] = []

        for i, it in enumerate(chosen):
            L = int(it.tokens.numel())
            tok_out[i, :L] = it.tokens.to(dtype=torch.long)
            wt_out[i, :L] = it.weights
            am_out[i, :L] = it.answer_mask.to(dtype=torch.float32)
            doc_out[i, :L] = it.doc_ids.to(dtype=torch.long)
            stage_ids.append(it.stage_id)
            scores.append(it.surprise_score)

        dev = torch.device(device)
        return {
            "tokens": tok_out.to(dev),
            "weights": wt_out.to(dev),
            "answer_mask": am_out.to(dev),
            "doc_ids": doc_out.to(dev),
            "stage_ids": stage_ids,
            "surprise_scores": torch.tensor(scores, dtype=torch.float32, device=dev),
        }

    def sample_shifted_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        *,
        stage_balance: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        """Convenience wrapper returning ``(inp, tgt, wt, ans_mask, doc_ids_inp, stage_ids)``."""
        batch = self.sample_mix(batch_size, device=device, stage_balance=stage_balance)
        t = batch["tokens"]
        if t.size(1) < 2:
            raise ValueError(f"sample_shifted_batch requires sequence length >= 2, got {t.size(1)}")
        return (
            t[:, :-1],
            t[:, 1:],
            batch["weights"][:, 1:],
            batch["answer_mask"][:, 1:],
            batch["doc_ids"][:, :-1],
            batch["stage_ids"],
        )

    def state_dict(self) -> dict[str, Any]:
        serialized: dict[str, list[dict[str, Any]]] = {}
        for s in sorted(self._by_stage):
            serialized[s] = [
                {
                    "tokens": it.tokens.clone(),
                    "weights": it.weights.clone(),
                    "answer_mask": it.answer_mask.clone(),
                    "doc_ids": it.doc_ids.clone(),
                    "stage_id": it.stage_id,
                    "surprise_score": float(it.surprise_score),
                }
                for it in self._by_stage[s]
            ]
        return {
            "config": {
                "max_items": self.max_items,
                "seed": self.seed,
                "surprise_alpha": self.surprise_alpha,
                "surprise_mix_ratio": self.surprise_mix_ratio,
                "surprise_evict_bias": self.surprise_evict_bias,
                "tournament_size": self.tournament_size,
                "pad_token_id": self.pad_token_id,
            },
            "rng_state": self.rng.getstate(),
            "seen_per_stage": dict(self._seen_per_stage),
            "items_by_stage": serialized,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        cfg = state_dict.get("config", {})
        if cfg:
            self.max_items = int(cfg.get("max_items", self.max_items))
            self.seed = int(cfg.get("seed", self.seed))
            self.surprise_alpha = float(cfg.get("surprise_alpha", self.surprise_alpha))
            self.surprise_mix_ratio = float(cfg.get("surprise_mix_ratio", self.surprise_mix_ratio))
            self.surprise_evict_bias = float(cfg.get("surprise_evict_bias", self.surprise_evict_bias))
            self.tournament_size = int(cfg.get("tournament_size", self.tournament_size))
            self.pad_token_id = int(cfg.get("pad_token_id", self.pad_token_id))

        self._by_stage = {}
        total = 0
        for s, records in state_dict.get("items_by_stage", {}).items():
            sid = str(s)
            lst: list[ReplayItem] = []
            for rec in records:
                lst.append(
                    ReplayItem(
                        tokens=rec["tokens"].detach().to(device="cpu", dtype=torch.int32).clone(),
                        weights=rec["weights"].detach().to(device="cpu", dtype=torch.float32).clone(),
                        answer_mask=rec["answer_mask"].detach().to(device="cpu", dtype=torch.uint8).clone(),
                        doc_ids=rec["doc_ids"].detach().to(device="cpu", dtype=torch.int32).clone(),
                        stage_id=str(rec["stage_id"]),
                        surprise_score=float(rec["surprise_score"]),
                    )
                )
            if lst:
                self._by_stage[sid] = lst
                total += len(lst)

        self._total_items = total
        self._seen_per_stage = {str(k): int(v) for k, v in state_dict.get("seen_per_stage", {}).items()}
        if "rng_state" in state_dict:
            self.rng.setstate(state_dict["rng_state"])


# ==============================================================================
# Self-Test Verification Suite
# ==============================================================================


class _MiniBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm1 = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).type_as(x) * self.norm1.type_as(x)
        q, k, v = self.wq(n), self.wk(n), self.wv(n)
        # Lightweight gated attention proxy so inputs flow cleanly through wq, wk, wv.
        scores = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(float(x.size(-1))))
        return x + self.wo(scores * v)


class _MiniReasonerBlock(_MiniBlock):
    def __init__(self, d_model: int, d_ff: int, n_experts: int) -> None:
        super().__init__(d_model)
        self.centroids = nn.Parameter(torch.randn(n_experts, d_model) * (0.5 / math.sqrt(d_model)))
        self.w_gate = nn.Parameter(torch.randn(n_experts, d_ff, d_model) * (0.4 / math.sqrt(d_model)))
        self.w_up = nn.Parameter(torch.randn(n_experts, d_ff, d_model) * (0.4 / math.sqrt(d_model)))
        self.w_down = nn.Parameter(torch.randn(n_experts, d_model, d_ff) * (0.3 / math.sqrt(d_ff)))
        self.belief_in = nn.Linear(d_model, d_model // 2, bias=True)
        self.belief_o = nn.Linear(d_model // 2, d_model, bias=False)

    def forward_reason(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = super().forward(x)
        b_out = self.belief_o(torch.tanh(self.belief_in(h)))
        mid = h + b_out
        rlogits = torch.nn.functional.linear(mid.float(), self.centroids.float()) / math.sqrt(float(mid.size(-1)))
        routes = torch.softmax(rlogits, dim=-1)  # [B, T, E]
        B, T, D = mid.shape
        E = self.centroids.size(0)
        flat = mid.reshape(B * T, D)
        # Batched expert evaluation for clean gradient flow to every routed expert.
        x_exp = flat.unsqueeze(0).expand(E, B * T, D)
        g = torch.bmm(x_exp, self.w_gate.to(mid.dtype).transpose(1, 2))
        u = torch.bmm(x_exp, self.w_up.to(mid.dtype).transpose(1, 2))
        y = torch.bmm(torch.nn.functional.silu(g) * u, self.w_down.to(mid.dtype).transpose(1, 2))  # [E, B*T, D]
        y = y.permute(1, 0, 2).reshape(B, T, E, D)
        f_out = (routes.to(y.dtype).unsqueeze(-1) * y).sum(dim=2)
        return mid + f_out, routes


class _MiniHyperionModel(nn.Module):
    def __init__(self, vocab: int = 260, d_model: int = 32, d_ff: int = 48, n_experts: int = 4) -> None:
        super().__init__()
        self.byte_emb = nn.Embedding(vocab, d_model)
        self.conv3_w = nn.Parameter(torch.randn(d_model, 3, 4) * 0.1)
        self.local_block = _MiniBlock(d_model)
        self.global_block = _MiniBlock(d_model)
        self.reasoner = _MiniReasonerBlock(d_model, d_ff, n_experts)
        self.final_norm = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, vocab, bias=True)

    def forward_with_meta(self, tokens: torch.Tensor, doc_ids: torch.Tensor | None = None) -> dict[str, Any]:
        del doc_ids
        h = self.byte_emb(tokens.clamp(0, self.byte_emb.num_embeddings - 1))
        h = self.local_block(h)
        h = self.global_block(h)
        routes_list: list[torch.Tensor] = []
        for _ in range(2):
            h, r = self.reasoner.forward_reason(h)
            routes_list.append(r)
        nf = h * torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).type_as(h) * self.final_norm.type_as(h)
        logits = self.lm_head(nf)
        return {"logits": logits, "routes": torch.stack(routes_list, dim=0)}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_with_meta(tokens)["logits"]


def _run_self_tests() -> None:
    import io

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    print(f"[Hyperion X17 optimizer_continual self-test] devices={[str(d) for d in devices]}")

    # ------------------------------------------------------------------
    # Test 1: newton_schulz_5 on 2D and 3D [E, Out, In] (CPU & CUDA)
    # ------------------------------------------------------------------
    print("\n--- Test 1: newton_schulz_5 orthogonality & 2D/3D/CPU/CUDA parity ---")
    shapes = [(64, 64), (96, 48), (48, 96), (6, 96, 48), (6, 48, 96)]
    cpu_ref: dict[tuple[int, ...], torch.Tensor] = {}

    for dev in devices:
        gen = torch.Generator(device="cpu").manual_seed(1701)
        for shp in shapes:
            G_cpu = torch.randn(shp, generator=gen, dtype=torch.float32)
            # Inject a dead expert slice on one 3D test to verify zero-slice safety.
            if shp == (6, 96, 48):
                G_cpu[2].zero_()
            G = G_cpu.to(dev)
            O = newton_schulz_5(G, steps=5)
            assert O.shape == G.shape and O.dtype == G.dtype
            assert torch.isfinite(O).all(), f"Non-finite values in NS5 output on {dev} {shp}"

            # Check FP16 input safety (computed internally in FP32).
            O_fp16 = newton_schulz_5(G.half(), steps=5)
            assert O_fp16.dtype == torch.float16 and torch.isfinite(O_fp16).all()

            # Check dead slice remains exact zero.
            if shp == (6, 96, 48):
                assert float(O[2].abs().max().item()) == 0.0, "Zero expert slice must stay exact 0"
                active = [0, 1, 3, 4, 5]
                O_eval = O[active]
                G_eval = G[active]
            else:
                O_eval = O
                G_eval = G

            if O_eval.size(-2) >= O_eval.size(-1):
                gram = O_eval.transpose(-2, -1) @ O_eval
            else:
                gram = O_eval @ O_eval.transpose(-2, -1)
            eye = torch.eye(gram.size(-1), device=dev, dtype=torch.float32).expand_as(gram)
            rel_frob_err = float(
                ((gram - eye).norm(dim=(-2, -1)) / eye.norm(dim=(-2, -1))).max().item()
            )
            max_gram_err = float((gram - eye).abs().max().item())
            sv = torch.linalg.svdvals(O_eval.float())
            U_svd, S_svd, Vh_svd = torch.linalg.svd(G_eval.float(), full_matrices=False)
            polar = U_svd @ Vh_svd
            polar_cos = float(
                (
                    (O_eval.float() * polar).sum(dim=(-2, -1))
                    / (O_eval.float().norm(dim=(-2, -1)) * polar.norm(dim=(-2, -1))).clamp_min(1e-12)
                )
                .min()
                .item()
            )
            # Exact analytical parity check: NS5(U diag(S) V^T) == U diag(p_5(S / (||S||_2 + eps))) V^T.
            s_poly = S_svd / (S_svd.norm(dim=-1, keepdim=True) + 1e-7)
            for _ in range(5):
                s_poly = NS_A * s_poly + NS_B * (s_poly ** 3) + NS_C * (s_poly ** 5)
            O_exact = (U_svd * s_poly.unsqueeze(-2)) @ Vh_svd
            poly_parity = float((O_eval.float() - O_exact).abs().max().item())

            # Quintic NS5 (3.4445, -4.7750, 2.0315) maps singular values into ~[0.68, 1.15] (< 1.25 certified gain)
            # with cosine similarity > 0.96 to exact polar factor U V^T and relative ||O^T O - I||_F / ||I||_F < 0.45.
            assert float(sv.max().item()) < 1.25, f"Singular value ceiling violated: {sv.max().item()}"
            assert polar_cos > 0.96, f"Polar cosine too low: {polar_cos}"
            assert rel_frob_err < 0.45, f"Relative orthogonality error too high: {rel_frob_err}"
            assert poly_parity < 1e-4, f"Analytical SVD polynomial parity mismatch: {poly_parity}"

            # 3D batched bmm vs per-slice 2D exact parity.
            if G.ndim == 3:
                sliced = torch.stack([newton_schulz_5(G[e], steps=5) for e in range(G.size(0))], dim=0)
                bmm_parity = float((O - sliced).abs().max().item())
                assert bmm_parity < 1e-5, f"3D bmm vs 2D loop mismatch: {bmm_parity}"
            else:
                bmm_parity = 0.0

            if dev.type == "cpu":
                cpu_ref[shp] = O.detach().cpu()
            else:
                dev_parity = float((O.detach().cpu() - cpu_ref[shp]).abs().max().item())
                assert dev_parity < 1e-4, f"CPU vs CUDA NS5 mismatch: {dev_parity}"

            print(
                f"  dev={str(dev):4s} shape={str(shp):12s} "
                f"rel||O^TO-I||_F={rel_frob_err:.4f} max|O^TO-I|={max_gram_err:.4f} "
                f"sv=[{sv.min():.3f},{sv.max():.3f}] polar_cos={polar_cos:.4f} "
                f"svd_parity={poly_parity:.2e} bmm_diff={bmm_parity:.2e}"
            )

    # ------------------------------------------------------------------
    # Test 2: HyperionMuonHybrid Partitioning + Bit-Exact L10-RESUME under FP16 GradScaler
    # ------------------------------------------------------------------
    print("\n--- Test 2: HyperionMuonHybrid partitioning & bit-exact FP16 GradScaler resume ---")
    test_dev = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    use_amp = test_dev.type == "cuda"

    def _make_model_and_opt(seed: int, muon_3d: bool = True) -> tuple[_MiniHyperionModel, HyperionMuonHybrid]:
        torch.manual_seed(seed)
        m = _MiniHyperionModel(vocab=64, d_model=32, d_ff=48, n_experts=4).to(test_dev)
        o = HyperionMuonHybrid(m.named_parameters(), lr=5e-4, muon_lr=1e-3, weight_decay=0.01, muon_3d_experts=muon_3d)
        return m, o

    # Verify parameter partitioning for both muon_3d_experts=True and False.
    m_check, o_3d = _make_model_and_opt(42, muon_3d=True)
    _, o_2d = _make_model_and_opt(42, muon_3d=False)
    sum_3d = o_3d.group_summary()
    sum_2d = o_2d.group_summary()
    assert "muon_2d" in sum_3d and "muon_3d_experts" in sum_3d
    assert sum_3d["muon_3d_experts"]["n_tensors"] == 3, f"Expected 3 MoE 3D tensors, got {sum_3d}"
    assert "muon_3d_experts" not in sum_2d
    assert sum_2d["adamw_decay"]["n_tensors"] == sum_3d["adamw_decay"]["n_tensors"] + 3
    # Verify conv3_w, byte_emb, lm_head, centroids are NOT in Muon groups.
    muon_ids = {id(p) for g in o_3d.param_groups if g["use_muon"] for p in g["params"]}
    assert id(m_check.byte_emb.weight) not in muon_ids
    assert id(m_check.lm_head.weight) not in muon_ids
    assert id(m_check.conv3_w) not in muon_ids
    assert id(m_check.reasoner.centroids) not in muon_ids
    assert id(m_check.reasoner.w_gate) in muon_ids
    assert id(m_check.global_block.wq.weight) in muon_ids
    print(f"  group_summary(muon_3d=True): { {k: v['n_tensors'] for k, v in sum_3d.items()} }")

    # Prepare deterministic mini-batches (including an injected Inf overflow step at step 3!).
    batch_gen = torch.Generator(device="cpu").manual_seed(999)
    step_batches = [
        (
            torch.randint(0, 64, (4, 16), generator=batch_gen, dtype=torch.long).to(test_dev),
            torch.randint(0, 64, (4, 16), generator=batch_gen, dtype=torch.long).to(test_dev),
        )
        for _ in range(10)
    ]

    def _run_step(
        model: _MiniHyperionModel,
        opt: HyperionMuonHybrid,
        scaler: torch.amp.GradScaler,
        x: torch.Tensor,
        y: torch.Tensor,
        inject_inf: bool = False,
    ) -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=test_dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        scaler.scale(loss).backward()
        if inject_inf and use_amp:
            model.local_block.wq.weight.grad.fill_(float("inf"))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    # Continuous reference run: 10 steps.
    m_ref, o_ref = _make_model_and_opt(2026, muon_3d=True)
    sc_ref = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=256.0)
    for step_idx, (xb, yb) in enumerate(step_batches):
        _run_step(m_ref, o_ref, sc_ref, xb, yb, inject_inf=(step_idx == 3))

    # Split run: 5 steps -> serialize to BytesIO -> fresh objects -> load -> 5 steps.
    m_res, o_res = _make_model_and_opt(2026, muon_3d=True)
    sc_res = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=256.0)
    for step_idx in range(5):
        xb, yb = step_batches[step_idx]
        _run_step(m_res, o_res, sc_res, xb, yb, inject_inf=(step_idx == 3))

    buf_io = io.BytesIO()
    torch.save(
        {
            "model": m_res.state_dict(),
            "opt": o_res.state_dict(),
            "scaler": sc_res.state_dict(),
        },
        buf_io,
    )
    buf_io.seek(0)
    ckpt = torch.load(buf_io, map_location="cpu", weights_only=False)

    m_res2, o_res2 = _make_model_and_opt(7777, muon_3d=True)  # Different init seed!
    m_res2.load_state_dict(ckpt["model"])
    o_res2.load_state_dict(ckpt["opt"])
    sc_res2 = torch.amp.GradScaler("cuda", enabled=use_amp)
    sc_res2.load_state_dict(ckpt["scaler"])

    for step_idx in range(5, 10):
        xb, yb = step_batches[step_idx]
        _run_step(m_res2, o_res2, sc_res2, xb, yb, inject_inf=False)

    max_param_diff = 0.0
    all_bit_exact = True
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_res2.named_parameters(), strict=True):
        assert n1 == n2
        if not torch.equal(p1, p2):
            all_bit_exact = False
        diff = float((p1 - p2).abs().max().item())
        max_param_diff = max(max_param_diff, diff)
    assert all_bit_exact and max_param_diff == 0.0, f"Resume not bit-exact! max_diff={max_param_diff}"
    if use_amp:
        assert sc_ref.get_scale() == sc_res2.get_scale() == 128.0, (
            f"GradScaler scale mismatch: ref={sc_ref.get_scale()}, res={sc_res2.get_scale()}"
        )
    print(
        f"  dev={test_dev} amp_fp16={use_amp} overflow_step_handled={use_amp} "
        f"scaler_scale={sc_res2.get_scale() if use_amp else 'disabled'} "
        f"bit_exact_resume={all_bit_exact} max_param_diff={max_param_diff:.1e}"
    )

    # Also verify FP16-parameter state dtype preservation across load_state_dict.
    fp16_p = nn.Parameter(torch.randn(8, 8, device=test_dev, dtype=torch.float16))
    opt_fp16 = HyperionMuonHybrid([("proj.weight", fp16_p)], lr=1e-3)
    fp16_p.grad = torch.randn_like(fp16_p)
    opt_fp16.step()
    sd_fp16 = opt_fp16.state_dict()
    fp16_p2 = nn.Parameter(fp16_p.detach().clone())
    opt_fp16_2 = HyperionMuonHybrid([("proj.weight", fp16_p2)], lr=1e-3)
    opt_fp16_2.load_state_dict(sd_fp16)
    assert opt_fp16_2.state[fp16_p2]["momentum_buffer"].dtype == torch.float32
    assert torch.equal(opt_fp16.state[fp16_p]["momentum_buffer"], opt_fp16_2.state[fp16_p2]["momentum_buffer"])

    # ------------------------------------------------------------------
    # Test 3: HierarchicalContinualGuard (Multi-block GNP fp64/fp32 + EWC + Expert Protection)
    # ------------------------------------------------------------------
    print("\n--- Test 3: HierarchicalContinualGuard GNP drift + EWC + expert-usage protection ---")

    # 3A: Exact FP64 nullspace retention drift (< 1e-12) across all 3 protected blocks.
    torch.manual_seed(314)
    m64 = _MiniHyperionModel(vocab=64, d_model=32, d_ff=48, n_experts=4).double()
    guard64 = HierarchicalContinualGuard(max_rank=16, max_rank_ratio=0.5, lambda_ewc=0.5)
    tok_s1 = torch.randint(0, 60, (6, 20), dtype=torch.long)
    c64 = guard64.consolidate_stage(m64, tok_s1, stage_id="stage_A", max_rank_per_stage=10)
    for bname in ("local_block", "global_block", "reasoner"):
        assert c64["ranks"][bname] > 0, f"Empty basis for {bname}"
        assert c64["ortho_errors"][bname] < 1e-12, f"Ortho error too high for {bname}: {c64['ortho_errors'][bname]}"

    saved64 = guard64.snapshot_protected(m64)
    with torch.no_grad():
        for bname, linears in guard64.discover_protected_blocks(m64).items():
            for _, lin in linears:
                lin.weight.add_(torch.randn_like(lin.weight) * 0.25)
    proj64 = guard64.apply_protected_projection(m64, saved64)
    assert proj64["max_drift"] < 1e-12, f"FP64 nullspace drift >= 1e-12: {proj64}"
    # Verify plasticity in orthogonal complement (weights actually moved!).
    moved64 = max(
        float((lin.weight - saved64[pname]).abs().max().item())
        for linears in guard64.discover_protected_blocks(m64).values()
        for pname, lin in linears
    )
    assert moved64 > 0.05, f"Protected weights were frozen instead of plastic in nullspace: {moved64}"

    # 3B: FP32 nullspace retention drift (< 1e-6) + EWC penalty + Expert-usage protection + checkpoint round-trip.
    torch.manual_seed(2718)
    m32 = _MiniHyperionModel(vocab=64, d_model=32, d_ff=48, n_experts=4).to(test_dev)
    guard32 = HierarchicalContinualGuard(
        max_rank=16,
        max_rank_ratio=0.5,
        lambda_ewc=1.0,
        expert_grad_protection=0.80,
        expert_ewc_scale=2.0,
    )
    tok_dev = torch.randint(0, 60, (6, 20), dtype=torch.long, device=test_dev)
    # Supply skewed old-stage expert routes: expert 0 heavy (0.80), expert 1 light (0.20), experts 2 & 3 unused (0.0).
    skewed_routes = torch.tensor([0.80, 0.20, 0.00, 0.00], device=test_dev).view(1, 1, 1, 4).expand(2, 6, 20, 4)
    c32 = guard32.consolidate_stage(m32, tok_dev, stage_id="stage_A", routes=skewed_routes, max_rank_per_stage=10)

    # Check EWC penalty starts at exact 0 at anchor, becomes > 0 with finite non-zero gradients when moved.
    pen_at_anchor = float(guard32.ewc_penalty(m32).item())
    assert pen_at_anchor == 0.0, f"Expected 0 EWC penalty at anchor, got {pen_at_anchor}"
    with torch.no_grad():
        m32.byte_emb.weight.add_(0.1)
        m32.reasoner.w_gate.add_(0.05)
    pen_moved = guard32.ewc_penalty(m32)
    assert float(pen_moved.item()) > 0.0 and pen_moved.requires_grad
    pen_moved.backward()
    assert m32.byte_emb.weight.grad is not None and float(m32.byte_emb.weight.grad.abs().sum().item()) > 0.0
    # Verify GNP-protected weights are NOT penalized by EWC.
    assert m32.global_block.wq.weight.grad is None

    # Check expert-usage gradient protection: expert 0 gets 0.20x scale, expert 1 gets 0.80x, experts 2&3 get 1.00x.
    m32.zero_grad(set_to_none=True)
    m32.reasoner.w_gate.grad = torch.ones_like(m32.reasoner.w_gate)
    m32.reasoner.centroids.grad = torch.ones_like(m32.reasoner.centroids)
    gscale_stats = guard32.scale_expert_gradients(m32)
    assert gscale_stats["scaled_tensors"] == 2
    g_e0 = float(m32.reasoner.w_gate.grad[0].mean().item())
    g_e1 = float(m32.reasoner.w_gate.grad[1].mean().item())
    g_e2 = float(m32.reasoner.w_gate.grad[2].mean().item())
    g_e3 = float(m32.reasoner.w_gate.grad[3].mean().item())
    assert abs(g_e0 - 0.20) < 1e-5 and abs(g_e1 - 0.80) < 1e-5 and abs(g_e2 - 1.0) < 1e-5 and abs(g_e3 - 1.0) < 1e-5, (
        f"Unexpected expert grad scales: {(g_e0, g_e1, g_e2, g_e3)}"
    )

    # Check FP32 protected_step with HyperionMuonHybrid -> drift < 1e-6.
    opt32 = HyperionMuonHybrid(m32.named_parameters(), lr=1e-3, muon_lr=2e-3, weight_decay=0.05)
    opt32.zero_grad(set_to_none=True)
    out32 = m32.forward_with_meta(tok_dev)["logits"]
    loss32 = out32.float().pow(2).mean() + guard32.ewc_penalty(m32)
    loss32.backward()
    proj32 = guard32.protected_step(m32, opt32)
    assert proj32["max_drift"] < 1e-6, f"FP32 nullspace drift >= 1e-6: {proj32}"

    # Stage B multi-stage expansion: verify basis stays ||U^T U - I|| < 1e-12, EMA omega updates,
    # and BOTH stage_A (expert 0) and stage_B (expert 2) stay protected while expert 3 stays open!
    omega_before_s2 = guard32.ewc_omega["byte_emb.weight"].clone()
    tok_dev_s2 = torch.randint(0, 60, (6, 20), dtype=torch.long, device=test_dev)
    routes_s2 = torch.tensor([0.00, 0.00, 0.90, 0.10], device=test_dev).view(1, 1, 1, 4).expand(2, 6, 20, 4)
    c32_s2 = guard32.consolidate_stage(m32, tok_dev_s2, stage_id="stage_B", routes=routes_s2, max_rank_per_stage=6)
    for bname in ("local_block", "global_block", "reasoner"):
        assert c32_s2["ranks"][bname] > c32["ranks"][bname], f"Basis did not grow on stage_B for {bname}"
        assert c32_s2["ortho_errors"][bname] < 1e-12
    assert not torch.equal(guard32.ewc_omega["byte_emb.weight"], omega_before_s2), "Online EMA omega did not update"
    scales_s2 = guard32.expert_grad_scales()
    assert scales_s2 is not None
    assert float(scales_s2[0]) < float(scales_s2[3]) and float(scales_s2[2]) < float(scales_s2[3]), (
        f"Expected experts 0 & 2 more protected than expert 3, got scales={scales_s2.tolist()}"
    )

    # Verify guard checkpoint round-trip.
    g_sd = guard32.state_dict()
    guard32_rt = HierarchicalContinualGuard()
    guard32_rt.load_state_dict(g_sd, device=test_dev)
    assert guard32_rt.block_ranks() == guard32.block_ranks()
    assert torch.equal(guard32_rt.bases["global_block"], guard32.bases["global_block"])
    assert torch.equal(guard32_rt.expert_usage, guard32.expert_usage)
    assert abs(float(guard32_rt.ewc_penalty(m32).item()) - float(guard32.ewc_penalty(m32).item())) < 1e-7

    print(
        f"  fp64_ranks={c64['ranks']} max_ortho_err={max(c64['ortho_errors'].values()):.2e} "
        f"fp64_drift={proj64['max_drift']:.2e} fp64_nullspace_move={moved64:.3f}"
    )
    print(
        f"  fp32_dev={test_dev} fp32_drift={proj32['max_drift']:.2e} "
        f"stageB_ranks={c32_s2['ranks']} stageB_ortho={max(c32_s2['ortho_errors'].values()):.2e} "
        f"ewc_params={c32['ewc_params_tracked']} ewc_moved={float(pen_moved.item()):.4f} "
        f"s1_scales=[{g_e0:.2f},{g_e1:.2f},{g_e2:.2f},{g_e3:.2f}] "
        f"s2_scales={[round(float(x), 2) for x in scales_s2.tolist()]}"
    )

    # ------------------------------------------------------------------
    # Test 4: SurpriseReplayBuffer (Stage Balance, Hard-Example Priority & Determinism)
    # ------------------------------------------------------------------
    print("\n--- Test 4: SurpriseReplayBuffer stage balance, surprise priority & determinism ---")
    rb = SurpriseReplayBuffer(max_items=60, seed=17001, surprise_alpha=1.5, surprise_mix_ratio=0.8)

    # Stage A: rare stage (only 12 items!) with 2 extreme high-surprise items.
    for i in range(12):
        sc = 10.0 if i < 2 else 0.1
        rb.add_batch(
            torch.full((16,), 10 + i, dtype=torch.int32),
            torch.ones(16),
            torch.ones(16, dtype=torch.uint8),
            torch.zeros(16, dtype=torch.int32),
            stage_id="A_rare",
            surprise_scores=sc,
        )
    # Stages B and C: massive stages (400 items each -> 33x larger than Stage A!).
    for stage_name, base_tok in (("B_large", 50), ("C_large", 120)):
        toks = torch.full((400, 16), base_tok, dtype=torch.int32)
        wts = torch.ones((400, 16), dtype=torch.float32)
        ams = torch.ones((400, 16), dtype=torch.uint8)
        docs = torch.zeros((400, 16), dtype=torch.int32)
        scores = torch.full((400,), 0.2, dtype=torch.float32)
        scores[:10] = 8.0
        rb.add_batch(toks, wts, ams, docs, stage_id=stage_name, surprise_scores=scores)

    counts = rb.stage_counts()
    assert len(rb) == 60
    # Rare stage A_rare has 12 < fair_floor (60 // 3 = 20), so ALL 12 items MUST survive!
    assert counts["A_rare"] == 12, f"Rare stage starved! counts={counts}"
    assert counts["B_large"] >= 20 and counts["C_large"] >= 20, f"Large stages unbalanced: {counts}"

    # Verify stratified sampling balances all 3 stages equally AND oversamples high-surprise items.
    sampled_stage_hits = {"A_rare": 0, "B_large": 0, "C_large": 0}
    high_surprise_hits = 0
    total_drawn = 0
    for _ in range(50):
        mix = rb.sample_mix(12, device=test_dev)
        assert mix["tokens"].device == test_dev
        for sid in mix["stage_ids"]:
            sampled_stage_hits[sid] += 1
        high_surprise_hits += int((mix["surprise_scores"] >= 5.0).sum().item())
        total_drawn += 12

    assert sampled_stage_hits == {"A_rare": 200, "B_large": 200, "C_large": 200}, (
        f"Expected exact 200/200/200 stratified balance, got {sampled_stage_hits}"
    )
    high_frac = high_surprise_hits / float(total_drawn)
    assert high_frac > 0.50, f"Expected surprise-weighted oversampling > 0.50, got {high_frac:.3f}"

    # Verify exact checkpoint determinism of SurpriseReplayBuffer.
    rb_sd = rb.state_dict()
    draw_before = rb.sample_mix(16, device="cpu")
    rb_restored = SurpriseReplayBuffer(max_items=10, seed=0)
    rb_restored.load_state_dict(rb_sd)
    draw_after = rb_restored.sample_mix(16, device="cpu")
    assert torch.equal(draw_before["tokens"], draw_after["tokens"])
    assert torch.equal(draw_before["weights"], draw_after["weights"])
    assert torch.equal(draw_before["answer_mask"], draw_after["answer_mask"])
    assert torch.equal(draw_before["doc_ids"], draw_after["doc_ids"])
    assert torch.equal(draw_before["surprise_scores"], draw_after["surprise_scores"])
    assert draw_before["stage_ids"] == draw_after["stage_ids"]

    # Verify shifted batch convenience helper.
    inp, tgt, wt, am, doc_inp, sids = rb_restored.sample_shifted_batch(8, device=test_dev)
    assert inp.shape == (8, 15) and tgt.shape == (8, 15) and wt.shape == (8, 15) and am.shape == (8, 15)
    assert doc_inp.shape == (8, 15) and len(sids) == 8

    print(
        f"  capacity={len(rb)}/{rb.max_items} stage_counts={counts} "
        f"stratified_hits={sampled_stage_hits} high_surprise_frac={high_frac:.3f} "
        f"ckpt_replay_bit_exact=True"
    )
    print("\nALL HYPERION X17 OPTIMIZER & CONTINUAL TESTS PASSED!")


if __name__ == "__main__":
    _run_self_tests()
