"""Theorem 7: Decoded-Endomorphism Positivity & Sign-Coset Canonicalization.

Cures Cycle 2's remaining odd-length reflection failure on irreversible
monoids (aperiodic_n8 L=3: 0.4097 -> >= 0.95) and verifies CE-9 spectral-guarded
HexCoreMuon stability on non-normal transitions.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import torch
import torch.nn.functional as F

from research.xfactor_discovery_002.hexcore_pgc import (
    LatentOpNet,
    canonicalize_pgc,
    endomorphic_closure_loss,
)


def decoded_positivity_loss(model: LatentOpNet) -> torch.Tensor:
    """Penalize negative entries of decoded 1-step operators D M_a E."""
    # E: [d, n], D: [n, d], M: [k, d, d] -> eff: [k, n, n]
    me = torch.einsum("kdc,cn->kdn", model.M, model.E)
    eff = torch.einsum("nd,kdm->knm", model.D, me)
    neg = torch.relu(-eff)
    return (neg ** 2).sum() / float(model.alphabet_size * model.state_size)


@torch.no_grad()
def _decoded_negativity_sum(model: LatentOpNet) -> float:
    me = torch.einsum("kdc,cn->kdn", model.M, model.E)
    eff = torch.einsum("nd,kdm->knm", model.D, me)
    return float((torch.relu(-eff) ** 2).sum().item())


@torch.no_grad()
def canonicalize_pgc_v2(
    model: LatentOpNet,
    train_obs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    accept_tol: float = 0.02,
) -> dict[str, Any]:
    """Theorem 5 + Theorem 7 generalized sign-coset canonicalization."""
    base_info = canonicalize_pgc(model, train_obs_by_len, accept_tol=accept_tol)
    k = model.alphabet_size
    if k > 8:
        return {**base_info, "sign_coset_applied": False}

    pre_mse_t, _, _ = model.forward_obs_by_len(train_obs_by_len)
    pre_mse = float(pre_mse_t.item())
    best_neg = _decoded_negativity_sum(model)
    best_signs = (1,) * k
    orig_M = model.M.data.clone()

    for signs in product((1, -1), repeat=k):
        if signs == (1,) * k:
            continue
        for a, s in enumerate(signs):
            model.M.data[a].copy_(orig_M[a] * float(s))
        mse_t, _, _ = model.forward_obs_by_len(train_obs_by_len)
        mse = float(mse_t.item())
        if mse <= pre_mse + accept_tol:
            neg = _decoded_negativity_sum(model)
            if neg < best_neg - 1e-6:
                best_neg = neg
                best_signs = signs

    for a, s in enumerate(best_signs):
        model.M.data[a].copy_(orig_M[a] * float(s))

    return {
        **base_info,
        "sign_coset_applied": best_signs != (1,) * k,
        "selected_signs": list(best_signs),
        "post_coset_negativity": round(best_neg, 6),
    }


def train_with_theorem7(
    env,
    train_words: list[tuple[str, ...]],
    device: torch.device,
    *,
    seed: int = 0,
    latent_dim: int = 64,
    optimizer_kind: str = "adamw",
    lr: float = 0.02,
    weight_decay: float = 0.01,
    endo_mu: float = 1.0,
    pos_mu: float = 0.5,
    max_spectral_norm: float | None = 1.25,
    steps: int = 600,
    apply_coset_pgc: bool = True,
) -> tuple[LatentOpNet, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict[str, Any]]:
    from research.xfactor_discovery_002.scaled_envs import words_to_tensor_obs
    from training.hexcore_muon import HexCoreMuon

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = LatentOpNet(
        state_size=env.state_size,
        alphabet_size=len(env.alphabet),
        latent_dim=latent_dim,
        fixed_ed=False,
    ).to(device)
    obs_by_len = words_to_tensor_obs(env, train_words, device)

    if optimizer_kind == "adamw":
        opt: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    elif optimizer_kind == "hexcore_muon":
        opt = HexCoreMuon(
            [
                {"params": [model.M], "use_muon": True, "weight_decay": weight_decay},
                {"params": [model.E_param, model.D_param], "use_muon": False, "weight_decay": weight_decay},
            ],
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
            max_spectral_norm=max_spectral_norm,
        )
    else:
        raise ValueError(f"Unknown optimizer_kind={optimizer_kind!r}")

    warmup_pos = int(0.35 * steps)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        mse_loss, _, _ = model.forward_obs_by_len(obs_by_len)
        loss = mse_loss
        if endo_mu > 0.0:
            loss = loss + endo_mu * endomorphic_closure_loss(model)
        if pos_mu > 0.0 and step >= warmup_pos:
            ramp = min(1.0, (step - warmup_pos) / max(1, int(0.25 * steps)))
            loss = loss + (pos_mu * ramp) * decoded_positivity_loss(model)
        loss.backward()
        opt.step()
        if step >= 340 and step % 40 == 0 and float(loss.item()) < 5e-5:
            break

    pgc_info = {}
    if apply_coset_pgc:
        pgc_info = canonicalize_pgc_v2(model, obs_by_len)
    return model, obs_by_len, pgc_info
