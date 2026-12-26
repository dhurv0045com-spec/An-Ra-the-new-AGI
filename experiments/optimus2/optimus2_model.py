"""Optimus-2 unified continuous latent causal-DAG architecture (branch BALAH).

Zero `[61, 61]` discrete transition tables! Every operator is a continuous residual
neural map `ContinuousLatentOp` inside a shared orthonormal symbol space `R^d`, organized
in a LIVE causal dependency DAG (`PRIMITIVE` / `COMPOSED` / `LOCAL_OVERRIDE`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.dia.dia_model import MetacogControllerDIA, RMSNorm
from experiments.optimus2 import OP2_MODEL_NAME
from experiments.optimus2.world_op2 import ACTIVE_MODULUS, NUM_SLOTS, OP2_MODULUS
from experiments.v11.briareus_v5 import RoPESpanParserV5

NODE_PRIMITIVE = 0
NODE_COMPOSED = 1
NODE_LOCAL_OVERRIDE = 2


class ContinuousLatentOp(nn.Module):
    """Low-rank continuous residual operator in `R^d` with exact zero-col rank widening."""

    def __init__(self, d_model: int = 64, rank: int = 12) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.norm = RMSNorm(d_model)
        self.w_up = nn.Linear(d_model, rank, bias=False)
        self.w_down = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.w_up.weight, std=0.08)
        nn.init.normal_(self.w_down.weight, std=0.08)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.w_down(F.silu(self.w_up(self.norm(z))))

    @torch.no_grad()
    def expand_rank(self, new_rank: int, *, noise_std: float = 0.04, seed: int = 0) -> None:
        if new_rank <= self.rank:
            return
        dev = self.w_up.weight.device
        dtype = self.w_up.weight.dtype
        old = self.rank
        g = torch.Generator(device=dev)
        g.manual_seed(seed)

        new_up = nn.Linear(self.d_model, new_rank, bias=False, device=dev, dtype=dtype)
        new_down = nn.Linear(new_rank, self.d_model, bias=False, device=dev, dtype=dtype)
        new_up.weight[:old].copy_(self.w_up.weight)
        new_up.weight[old:].normal_(0.0, noise_std, generator=g)
        new_down.weight[:, :old].copy_(self.w_down.weight)
        new_down.weight[:, old:].zero_()
        self.w_up = new_up
        self.w_down = new_down
        self.rank = int(new_rank)


class LatentInterfaceBridge(nn.Module):
    """Sinkhorn doubly-stochastic alphabet alignment around a frozen continuous latent core."""

    def __init__(self, num_values: int = OP2_MODULUS, sinkhorn_iters: int = 20) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.align_logits = nn.Parameter(torch.eye(self.num_values) * 4.0)

    def reset_for_new_alphabet(self, seed: int = 0) -> None:
        g = torch.Generator(device=self.align_logits.device)
        g.manual_seed(seed)
        with torch.no_grad():
            noise = torch.randn((self.num_values, self.num_values), generator=g, device=self.align_logits.device, dtype=self.align_logits.dtype)
            self.align_logits.copy_(noise * 0.05)

    def reset_identity(self) -> None:
        with torch.no_grad():
            self.align_logits.copy_(torch.eye(self.num_values, device=self.align_logits.device, dtype=self.align_logits.dtype) * 4.0)

    def matrix(self) -> torch.Tensor:
        log_u = self.align_logits.float()
        for _ in range(self.sinkhorn_iters):
            log_u = log_u - torch.logsumexp(log_u, dim=-1, keepdim=True)
            log_u = log_u - torch.logsumexp(log_u, dim=-2, keepdim=True)
        return log_u.exp()


class CausalDAGSkillCore(nn.Module):
    """Continuous latent compositional core with LIVE causal dependency DAG & expandable slots."""

    def __init__(
        self,
        num_values: int = OP2_MODULUS,
        d_model: int = 64,
        init_slots: int = 8,
        max_slots: int = 36,
        init_rank: int = 16,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.d_model = int(d_model)
        self.active_slots = int(init_slots)
        self.max_slots = int(max_slots)
        self.rank = int(init_rank)
        assert self.d_model >= self.num_values, "Orthonormal symbol basis requires d_model >= num_values"

        # Fixed orthonormal QR symbol basis (ZERO learnable [M, M] tables!)
        g = torch.Generator().manual_seed(seed + 1337)
        q, _ = torch.linalg.qr(torch.randn(self.d_model, self.d_model, generator=g))
        self.register_buffer("symbol_basis", q[: self.num_values].contiguous().float())  # [M, d]
        self.log_scale = nn.Parameter(torch.tensor(math.log(8.0)))

        # Continuous latent residual operators (one per slot)
        self.ops = nn.ModuleList([ContinuousLatentOp(d_model, init_rank) for _ in range(max_slots)])
        self.comp_left_logits = nn.Parameter(torch.zeros(max_slots, max_slots))
        self.comp_right_logits = nn.Parameter(torch.zeros(max_slots, max_slots))
        self.comp_gate_logit = nn.Parameter(torch.full((max_slots,), 1.5))

        # Live causal dependency DAG metadata
        self.register_buffer("consolidated_mask", torch.zeros(max_slots, dtype=torch.bool))
        self.register_buffer("disable_compose_mask", torch.zeros(max_slots, dtype=torch.bool))
        self.register_buffer("node_mode", torch.full((max_slots,), NODE_PRIMITIVE, dtype=torch.long))
        self.register_buffer("dag_left", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("dag_right", torch.full((max_slots,), -1, dtype=torch.long))

        self.bridge = LatentInterfaceBridge(num_values=num_values)
        self.lifetime_flops: float = 0.0

    def _readout_logits(self, z: torch.Tensor) -> torch.Tensor:
        scale = self.log_scale.float().exp().clamp(2.0, 24.0)
        return (z.float() @ self.symbol_basis.float().T) * scale

    def _snap_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Project intermediate latent cleanly onto expected symbol embedding when routing."""
        probs = F.softmax(self._readout_logits(z), dim=-1)
        return probs @ self.symbol_basis.float()

    def apply_skill_latent(self, skill_id: int, z0: torch.Tensor, *, _depth: int = 0) -> torch.Tensor:
        """Execute skill `skill_id` LIVE through the causal dependency DAG (zero tables!)."""
        k = int(skill_id)
        if _depth > 8:
            return self.ops[k](z0.float())

        if bool(self.consolidated_mask[k].item()):
            mode = int(self.node_mode[k].item())
            if mode == NODE_COMPOSED:
                li = int(self.dag_left[k].item())
                ri = int(self.dag_right[k].item())
                # LIVE recursion through current parent operators -> causal revision propagates instantly!
                z_mid = self._snap_latent(self.apply_skill_latent(li, z0, _depth=_depth + 1))
                return self.apply_skill_latent(ri, z_mid, _depth=_depth + 1)
            # PRIMITIVE or LOCAL_OVERRIDE: execute operator directly (frozen weights protect unrelated skills)
            return self.ops[k](z0.float())

        # Unconsolidated skill: differentiable compositional routing over consolidated prior skills!
        res_z = self.ops[k](z0.float())
        prior_mask = self.consolidated_mask.clone()
        prior_mask[k] = False
        prior_mask[self.active_slots :] = False
        if not bool(prior_mask.any().item()):
            return res_z

        prior_ids = torch.nonzero(prior_mask, as_tuple=False).squeeze(-1).tolist()
        neg_inf = -1e4
        l_logits = self.comp_left_logits[k].float().masked_fill(~prior_mask, neg_inf)
        r_logits = self.comp_right_logits[k].float().masked_fill(~prior_mask, neg_inf)
        a_l = F.softmax(l_logits, dim=-1)
        a_r = F.softmax(r_logits, dim=-1)

        # Compute weighted latent step 1 -> snap -> weighted latent step 2 (strictly using prior DAG)
        z_mids = []
        for pid in prior_ids:
            with torch.no_grad():
                zp = self.apply_skill_latent(pid, z0, _depth=_depth + 1).detach()
            z_mids.append(a_l[pid] * zp)
        z1 = self._snap_latent(torch.stack(z_mids, dim=0).sum(dim=0))

        z_outs = []
        for pid in prior_ids:
            with torch.no_grad():
                zp2 = self.apply_skill_latent(pid, z1, _depth=_depth + 1).detach()
            z_outs.append(a_r[pid] * zp2)
        z_comp = torch.stack(z_outs, dim=0).sum(dim=0)

        g = torch.sigmoid(self.comp_gate_logit[k].float())
        return g * z_comp + (1.0 - g) * res_z

    def _effective_op_params(self) -> int:
        # Count active operator parameters (used for lifetime FLOP accounting)
        return self.active_slots * (2 * self.d_model * self.rank + self.d_model)

    def eval_op_distribution(self, skill_id: int, *, _depth: int = 0, _memo: dict[int, torch.Tensor] | None = None) -> torch.Tensor:
        """Evaluate skill `skill_id` LIVE from continuous neural ops over `symbol_basis` -> `[M, M]`.

        Zero stored `[M, M]` tables: recomputed on-the-fly from `ContinuousLatentOp` weights and
        live DAG edges (with a per-call memo dict only to avoid duplicate DAG traversals).
        """
        k = int(skill_id)
        if _memo is not None and k in _memo:
            return _memo[k]
        z0 = self.symbol_basis.float()
        if _depth > 8 or not (bool(self.consolidated_mask[k].item()) and int(self.node_mode[k].item()) == NODE_COMPOSED):
            res = F.softmax(self._readout_logits(self.ops[k](z0)), dim=-1)
        else:
            li = int(self.dag_left[k].item())
            ri = int(self.dag_right[k].item())
            p_l = self.eval_op_distribution(li, _depth=_depth + 1, _memo=_memo)
            p_r = self.eval_op_distribution(ri, _depth=_depth + 1, _memo=_memo)
            res = (p_l @ p_r).clamp_min(1e-7)
        if _memo is not None:
            _memo[k] = res
        return res

    @torch.no_grad()
    def build_prior_P(self) -> torch.Tensor | None:
        """Compute live `[max_slots, M, M]` distribution tensor for consolidated active prior skills."""
        m = self.num_values
        dev = self.symbol_basis.device
        prior_mask = self.consolidated_mask.clone()
        prior_mask[self.active_slots :] = False
        if not bool(prior_mask.any().item()):
            return None
        call_memo: dict[int, torch.Tensor] = {}
        p_list = []
        for pid in range(self.max_slots):
            if bool(prior_mask[pid].item()):
                p_list.append(self.eval_op_distribution(pid, _memo=call_memo).detach())
            else:
                p_list.append(torch.zeros((m, m), device=dev, dtype=torch.float32))
        return torch.stack(p_list, dim=0)

    def forward_single(
        self,
        skill_ids: torch.Tensor,
        xs: torch.Tensor,
        *,
        use_bridge: bool = False,
        return_latent: bool = False,
        track_flops: bool = False,
        _cached_prior_P: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        m = self.num_values
        dev = xs.device
        x_oh = F.one_hot(xs.clamp(0, m - 1).long(), m).float()
        if use_bridge:
            u = self.bridge.matrix().to(device=dev, dtype=torch.float32)
            x_eff = x_oh @ u.T
            z0 = x_eff @ self.symbol_basis.float()
        else:
            x_eff = x_oh
            z0 = x_oh @ self.symbol_basis.float()

        uniq = sorted({int(s) for s in skill_ids.detach().tolist()})
        # Check if any unconsolidated skill in this batch needs live prior composition distributions
        need_prior = any(
            (not bool(self.consolidated_mask[s].item())) and (not bool(self.disable_compose_mask[s].item()))
            for s in uniq
        )
        prior_mask = self.consolidated_mask.clone()
        prior_mask[self.active_slots :] = False
        has_prior = bool(prior_mask.any().item())
        call_memo: dict[int, torch.Tensor] = {}
        prior_P: torch.Tensor | None = None
        if need_prior and has_prior:
            if _cached_prior_P is not None:
                prior_P = _cached_prior_P
            else:
                with torch.no_grad():
                    p_list = []
                    for pid in range(self.max_slots):
                        if bool(prior_mask[pid].item()):
                            p_list.append(self.eval_op_distribution(pid, _memo=call_memo).detach())
                        else:
                            p_list.append(torch.zeros((m, m), device=dev, dtype=torch.float32))
                    prior_P = torch.stack(p_list, dim=0)  # [max_slots, M, M], computed live (NO stored tables!)

        probs_out = torch.empty((xs.shape[0], m), device=dev, dtype=torch.float32)
        lp_direct = torch.empty((xs.shape[0], m), device=dev, dtype=torch.float32)
        z_out = torch.empty_like(z0)
        for sid in uniq:
            mask = skill_ids == sid
            if bool(self.consolidated_mask[sid].item()):
                if use_bridge or int(self.node_mode[sid].item()) == NODE_COMPOSED:
                    p_mat = self.eval_op_distribution(sid, _memo=call_memo)
                    pr = x_eff[mask] @ p_mat
                    probs_out[mask] = pr
                    lp_direct[mask] = pr.clamp_min(1e-7).log()
                    z_out[mask] = pr @ self.symbol_basis.float()
                else:
                    zl = self.ops[sid](z0[mask])
                    lg = self._readout_logits(zl)
                    probs_out[mask] = F.softmax(lg, dim=-1)
                    lp_direct[mask] = F.log_softmax(lg, dim=-1)
                    z_out[mask] = zl
            else:
                zl = self.ops[sid](z0[mask])
                lg = self._readout_logits(zl)
                p_res = F.softmax(lg, dim=-1)
                if prior_P is not None and (not bool(self.disable_compose_mask[sid].item())):
                    p_mask_k = prior_mask.clone()
                    p_mask_k[sid] = False
                    if bool(p_mask_k.any().item()):
                        a_l = F.softmax(self.comp_left_logits[sid].float().masked_fill(~p_mask_k, -1e4), dim=-1)
                        a_r = F.softmax(self.comp_right_logits[sid].float().masked_fill(~p_mask_k, -1e4), dim=-1)
                        p_l = torch.einsum("h,hmn->mn", a_l, prior_P)
                        p_r = torch.einsum("h,hmn->mn", a_r, prior_P)
                        p_comp = (p_l @ p_r).clamp_min(1e-7)
                        p_comp = p_comp / p_comp.sum(dim=-1, keepdim=True)
                        pr_c = x_eff[mask] @ p_comp
                        g = torch.sigmoid(self.comp_gate_logit[sid].float())
                        pr = g * pr_c + (1.0 - g) * p_res
                        probs_out[mask] = pr
                        lp_direct[mask] = pr.clamp_min(1e-7).log()
                        z_out[mask] = pr @ self.symbol_basis.float()
                        continue
                probs_out[mask] = p_res
                lp_direct[mask] = F.log_softmax(lg, dim=-1)
                z_out[mask] = zl

        if track_flops and self.training:
            self.lifetime_flops += 6.0 * float(self._effective_op_params()) * float(xs.shape[0])

        if use_bridge:
            probs_b = probs_out @ self.bridge.matrix().to(device=dev, dtype=torch.float32)
            lp = probs_b.clamp_min(1e-7).log()
        else:
            lp = lp_direct
        return (lp, z_out) if return_latent else lp

    def loss_single(
        self,
        skill_ids: torch.Tensor,
        xs: torch.Tensor,
        ys: torch.Tensor,
        *,
        use_bridge: bool = False,
        track_flops: bool = False,
        _cached_prior_P: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lp, z_out = self.forward_single(
            skill_ids,
            xs,
            use_bridge=use_bridge,
            return_latent=True,
            track_flops=track_flops,
            _cached_prior_P=_cached_prior_P,
        )
        ce = F.nll_loss(lp, ys.clamp(0, self.num_values - 1).long())
        if use_bridge:
            u = self.bridge.matrix()
            ent = -(u * u.clamp_min(1e-8).log()).sum(dim=-1).mean()
            return ce + 0.05 * ent
        target_z = self.symbol_basis[ys.clamp(0, self.num_values - 1).long()].float()
        loss = ce + 0.5 * F.mse_loss(z_out, target_z)
        # Encourage sharp single-pair DAG routing for unconsolidated compositional skills
        prior_mask = self.consolidated_mask.clone()
        prior_mask[self.active_slots :] = False
        if bool(prior_mask.any().item()):
            uniq = sorted({int(s) for s in skill_ids.detach().tolist()})
            ent_terms = []
            for sid in uniq:
                if (not bool(self.consolidated_mask[sid].item())) and (not bool(self.disable_compose_mask[sid].item())):
                    pm = prior_mask.clone()
                    pm[sid] = False
                    if int(pm.sum().item()) > 1:
                        al = F.softmax(self.comp_left_logits[sid].float().masked_fill(~pm, -1e4), dim=-1)
                        ar = F.softmax(self.comp_right_logits[sid].float().masked_fill(~pm, -1e4), dim=-1)
                        hl = -(al * al.clamp_min(1e-8).log()).sum()
                        hr = -(ar * ar.clamp_min(1e-8).log()).sum()
                        ent_terms.append(hl + hr)
            if ent_terms:
                loss = loss + 0.02 * torch.stack(ent_terms).mean()
        return loss

    @torch.no_grad()
    def consolidate_skills(self, skill_ids: list[int], *, allow_compose: bool = True, eval_xs: list[int] | None = None) -> dict[int, tuple[int, int, int]]:
        """Atomic two-phase consolidation committing exact DAG edges `(left, right)` or frozen primitives."""
        dev = self.symbol_basis.device
        xs_t = torch.tensor(eval_xs if eval_xs is not None else list(range(self.num_values)), dtype=torch.long, device=dev)
        z0 = self.symbol_basis[xs_t].float()
        prior_mask = self.consolidated_mask.clone()
        prior_mask[self.active_slots :] = False
        has_prior = bool(prior_mask.any().item())

        if allow_compose and has_prior:
            memo_c: dict[int, torch.Tensor] = {}
            with torch.no_grad():
                p_list = [
                    (self.eval_op_distribution(pid, _memo=memo_c).detach() if bool(prior_mask[pid].item()) else torch.zeros((self.num_values, self.num_values), device=dev))
                    for pid in range(self.max_slots)
                ]
                prior_P = torch.stack(p_list, dim=0)
        else:
            prior_P = None

        # Phase 1: Snapshot ALL decisions & targets before mutating ANY mask bit!
        decisions: list[tuple[int, int, int, int]] = []
        for sid in skill_ids:
            k = int(sid)
            if bool(self.consolidated_mask[k].item()):
                continue
            if allow_compose and has_prior and prior_P is not None and float(torch.sigmoid(self.comp_gate_logit[k]).item()) >= 0.40:
                l_mask = self.comp_left_logits[k].float().masked_fill(~prior_mask, -1e4)
                r_mask = self.comp_right_logits[k].float().masked_fill(~prior_mask, -1e4)
                li = int(l_mask.argmax().item())
                ri = int(r_mask.argmax().item())
                p_l = torch.einsum("h,hmn->mn", F.softmax(l_mask, dim=-1), prior_P)
                p_r = torch.einsum("h,hmn->mn", F.softmax(r_mask, dim=-1), prior_P)
                soft_pred = (p_l @ p_r)[xs_t].argmax(dim=-1)
                hard_pred = (prior_P[li] @ prior_P[ri])[xs_t].argmax(dim=-1)
                agr = float((soft_pred == hard_pred).float().mean().item())
                if agr >= 0.90:
                    decisions.append((k, NODE_COMPOSED, li, ri))
                    continue
            decisions.append((k, NODE_PRIMITIVE, -1, -1))

        # Phase 2: Commit atomically
        out: dict[int, tuple[int, int, int]] = {}
        for k, mode, li, ri in decisions:
            self.node_mode[k] = mode
            self.dag_left[k] = li
            self.dag_right[k] = ri
            self.consolidated_mask[k] = True
            self.disable_compose_mask[k] = False
            for p in self.ops[k].parameters():
                p.requires_grad_(False)
            out[k] = (mode, li, ri)
        return out

    @torch.no_grad()
    def unlock_for_causal_revision(self, parent_id: int) -> None:
        """Unlock ONLY the parent primitive operator — dependent children propagate LIVE!"""
        k = int(parent_id)
        nn.init.normal_(self.ops[k].w_up.weight, std=0.08)
        nn.init.normal_(self.ops[k].w_down.weight, std=0.08)
        self.ops[k].norm.weight.fill_(1.0)
        self.consolidated_mask[k] = False
        self.disable_compose_mask[k] = True
        self.node_mode[k] = NODE_PRIMITIVE
        self.dag_left[k] = -1
        self.dag_right[k] = -1
        self.comp_gate_logit[k].fill_(-4.0)
        for p in self.ops[k].parameters():
            p.requires_grad_(True)

    @torch.no_grad()
    def unlock_for_local_override(self, child_id: int) -> None:
        """Detach ONLY `child_id` into LOCAL_OVERRIDE; parent & siblings stay 100% untouched!"""
        k = int(child_id)
        nn.init.normal_(self.ops[k].w_up.weight, std=0.08)
        nn.init.normal_(self.ops[k].w_down.weight, std=0.08)
        self.ops[k].norm.weight.fill_(1.0)
        self.consolidated_mask[k] = False
        self.disable_compose_mask[k] = True
        self.node_mode[k] = NODE_LOCAL_OVERRIDE
        self.dag_left[k] = -1
        self.dag_right[k] = -1
        self.comp_gate_logit[k].fill_(-4.0)
        for p in self.ops[k].parameters():
            p.requires_grad_(True)

    @torch.no_grad()
    def lock_local_override(self, child_id: int) -> None:
        k = int(child_id)
        self.node_mode[k] = NODE_LOCAL_OVERRIDE
        self.dag_left[k] = -1
        self.dag_right[k] = -1
        self.consolidated_mask[k] = True
        self.disable_compose_mask[k] = False
        for p in self.ops[k].parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def expand_capacity(self, new_slots: int, new_rank: int, *, seed: int = 0) -> None:
        """Expand active operator slots & rank with EXACT 0.00e+00 function preservation."""
        self.active_slots = min(self.max_slots, max(self.active_slots, int(new_slots)))
        if new_rank > self.rank:
            for i in range(self.max_slots):
                self.ops[i].expand_rank(new_rank, seed=seed + i * 19)
            self.rank = int(new_rank)


class RawTokenBridgeOP2(nn.Module):
    """Fuses Briareus V5's `RoPESpanParserV5` directly into Optimus-2's continuous latent core."""

    def __init__(self, width: int = 64, max_skills: int = 36, num_slots: int = NUM_SLOTS) -> None:
        super().__init__()
        self.parser = RoPESpanParserV5(width=width, n_layers=2, n_heads=4)
        self.dst_head = nn.Linear(width, num_slots)
        self.src_head = nn.Linear(width, num_slots)
        self.skill_head = nn.Linear(width, max_skills)

    def forward_program(
        self,
        dag_core: CausalDAGSkillCore,
        initial: torch.Tensor,
        raw_tokens: torch.Tensor,
        n_steps: int,
        *,
        allowed_skills: list[int] | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        b, s = initial.shape
        device = initial.device
        enc_seq, enc_k, pad_mask, non_pad_pos = self.parser.encode_sequence(raw_tokens)
        valid_f = (~pad_mask).float().unsqueeze(-1)
        ctx = ((enc_seq.float() * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)).to(enc_seq.dtype)
        cursor_h = ctx.clone()
        valid_len = (~pad_mask).float().sum(dim=-1).clamp_min(1.0)
        base_stride = (valid_len / float(max(1, n_steps))).clamp(4.0, 36.0)
        mu_prev = torch.full((b,), -1.0, device=device, dtype=torch.float32)

        # Continuous probability-over-orthonormal-basis state [B, S, M] executed LIVE via continuous ops!
        m = dag_core.num_values
        s_ids = allowed_skills if allowed_skills is not None else list(range(dag_core.active_slots))
        memo_r: dict[int, torch.Tensor] = {}
        with torch.no_grad():
            op_mats = torch.stack(
                [dag_core.eval_op_distribution(sid, _memo=memo_r).detach() for sid in s_ids], dim=0
            )  # [K, M, M], computed live from continuous ops!
        state_p = F.one_hot(initial.clamp(0, m - 1).long(), m).float()
        aux_dst, aux_src, aux_sk = [], [], []

        for t in range(n_steps):
            sp = self.parser.step_cursor(enc_seq, enc_k, pad_mask, non_pad_pos, cursor_h, mu_prev, step_index=t, base_stride=base_stride)
            cursor_h, mu_prev = sp["cursor_h"], sp["mu_t"]
            dl = self.dst_head(sp["span_dst_h"])[:, :s].float()
            sl = self.src_head(sp["span_src_h"])[:, :s].float()
            kl = self.skill_head(sp["span_op_a_h"]).float()
            if allowed_skills is not None:
                mask = torch.ones(kl.shape[-1], dtype=torch.bool, device=device)
                mask[s_ids] = False
                kl_exec = kl.masked_fill(mask.unsqueeze(0), -1e4)
            else:
                kl_exec = kl

            dw = dl.softmax(dim=-1)
            sw = sl.softmax(dim=-1)
            kw_sub = kl_exec[:, s_ids].softmax(dim=-1)  # [B, K]

            read_p = torch.einsum("bs,bsm->bm", sw, state_p)
            mix_mat = torch.einsum("bk,kmn->bmn", kw_sub, op_mats)
            nxt_p = torch.einsum("bm,bmn->bn", read_p, mix_mat)
            state_p = state_p * (1.0 - dw.unsqueeze(-1)) + nxt_p.unsqueeze(1) * dw.unsqueeze(-1)
            if return_aux:
                aux_dst.append(dl)
                aux_src.append(sl)
                aux_sk.append(kl)

        out: dict[str, Any] = {"final_logits": state_p.clamp_min(1e-7).log()}
        if return_aux:
            out["step_aux"] = {
                "dst_logits": torch.stack(aux_dst, dim=1),
                "src_logits": torch.stack(aux_src, dim=1),
                "skill_logits": torch.stack(aux_sk, dim=1),
            }
        return out


class NoisyActiveBayesLearner(nn.Module):
    """Noise-aware learned `[H, M, M]` EM hypothesis bank with zero-oracle EIG querying."""

    def __init__(self, num_values: int = ACTIVE_MODULUS, num_hypotheses: int = 64, assumed_noise: float = 0.15) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.num_hypotheses = int(num_hypotheses)
        self.assumed_noise = float(assumed_noise)
        self.bank_logits = nn.Parameter(torch.randn(self.num_hypotheses, self.num_values, self.num_values) * 0.8)
        self.log_tau = nn.Parameter(torch.tensor(1.5))
        self.register_buffer("slot_usage_ema", torch.full((self.num_hypotheses,), 1.0 / self.num_hypotheses))

    def _tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_clean = F.softmax(self.bank_logits.float(), dim=-1)
        eps = self.assumed_noise
        p_obs = (1.0 - eps) * p_clean + eps / float(self.num_values)
        return p_clean, p_obs, p_obs.clamp_min(1e-9).log()

    def posterior(self, obs_x: torch.Tensor, obs_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deduplicated noise-aware posterior (order- & duplicate-padding-invariant!)."""
        m = self.num_values
        h_cnt = self.num_hypotheses
        device = obs_x.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            p_clean, _, log_p_obs = self._tables()
            if obs_x.shape[1] == 0:
                q = torch.full((obs_x.shape[0], h_cnt), 1.0 / h_cnt, device=device, dtype=torch.float32)
            else:
                xs = obs_x.clamp(0, m - 1).long()
                ys = obs_y.clamp(0, m - 1).long()
                same = (xs.unsqueeze(2) == xs.unsqueeze(1)) & (ys.unsqueeze(2) == ys.unsqueeze(1))
                pair_w = 1.0 / same.float().sum(dim=-1).clamp_min(1.0)
                ll = log_p_obs.reshape(h_cnt, m * m)[:, xs * m + ys].permute(1, 2, 0)
                ell = (ll * pair_w.unsqueeze(-1)).sum(dim=1)
                tau = (F.softplus(self.log_tau.float()) + 1.0).clamp(1.0, 12.0)
                q = F.softmax(tau * ell, dim=-1)
            ent = -(q * q.clamp_min(1e-12).log()).sum(dim=-1)
            pred_clean = torch.einsum("bh,hmn->bmn", q, p_clean).clamp_min(1e-8)
            pred_clean = pred_clean / pred_clean.sum(dim=-1, keepdim=True)
            return q, ent, pred_clean

    @torch.no_grad()
    def select_query_eig(self, obs_x: list[int], obs_y: list[int], device: torch.device) -> int:
        m = self.num_values
        used = set(obs_x)
        bx = torch.tensor([obs_x], dtype=torch.long, device=device)
        by = torch.tensor([obs_y], dtype=torch.long, device=device)
        q, h_cur, _ = self.posterior(bx, by)
        q0 = q[0]
        h_now = float(h_cur[0].item())
        _, p_obs, _ = self._tables()
        pred_obs = torch.einsum("h,hmn->mn", q0, p_obs)
        best_x, best_eig = -1, -1e9
        for x in range(m):
            if x in used:
                continue
            py = pred_obs[x]
            joint = q0.unsqueeze(1) * p_obs[:, x, :]
            marg = joint.sum(dim=0).clamp_min(1e-12)
            post = joint / marg.unsqueeze(0)
            post_ent = -(post * post.clamp_min(1e-12).log()).sum(dim=0)
            eig = h_now - float((py * post_ent).sum().item())
            if eig > best_eig:
                best_eig, best_x = eig, x
        return best_x if best_x >= 0 else 0

    def em_discovery_loss(self, all_x: torch.Tensor, all_y: torch.Tensor) -> torch.Tensor:
        m = self.num_values
        h_cnt = self.num_hypotheses
        log_p = F.log_softmax(self.bank_logits.float(), dim=-1)
        all_ll = log_p.reshape(h_cnt, m * m)[:, all_x.long() * m + all_y.long()].permute(1, 2, 0).sum(dim=1)
        with torch.no_grad():
            usage = self.slot_usage_ema.float().to(all_x.device)
            scores = all_ll - 2.5 * (usage * float(h_cnt)).unsqueeze(0)
            resp = F.softmax(2.0 * scores, dim=-1)
            if self.training:
                self.slot_usage_ema.mul_(0.98).add_(0.02 * resp.mean(dim=0).to(self.slot_usage_ema.dtype))
        return -(resp * all_ll).sum(dim=-1).mean() / float(all_x.shape[1])


class Optimus2(nn.Module):
    """Optimus-2: continuous latent causal-DAG mind fused with RoPESpanParserV5 & noisy EIG."""

    MODEL_NAME = OP2_MODEL_NAME

    def __init__(self, d_model: int = 64, init_slots: int = 8, max_slots: int = 36, init_rank: int = 16, seed: int = 0) -> None:
        super().__init__()
        self.dag_core = CausalDAGSkillCore(OP2_MODULUS, d_model, init_slots, max_slots, init_rank, seed=seed)
        self.raw_bridge = RawTokenBridgeOP2(width=d_model, max_skills=max_slots, num_slots=NUM_SLOTS)
        self.active_learner = NoisyActiveBayesLearner(ACTIVE_MODULUS, num_hypotheses=64, assumed_noise=0.15)
        self.metacog = MetacogControllerDIA(in_dim=8, hidden=64)


__all__ = [
    "CausalDAGSkillCore",
    "ContinuousLatentOp",
    "LatentInterfaceBridge",
    "NODE_COMPOSED",
    "NODE_LOCAL_OVERRIDE",
    "NODE_PRIMITIVE",
    "NoisyActiveBayesLearner",
    "Optimus2",
    "RawTokenBridgeOP2",
]
