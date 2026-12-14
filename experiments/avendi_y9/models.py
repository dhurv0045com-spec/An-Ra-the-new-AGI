"""Shared FP16-safe neural architectures, causal ablations, and function-preserving growth for Avendi V8-Y9."""
from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Iterator

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.palantiri import amp_autocast_context
from experiments.avendi_y4.models import ENT_TO_IDX
from experiments.avendi_y7.models import AvendiY7Executor
from experiments.avendi_y8.scale import HybridExecutor, MultiHeadExecutor, TransformerReference


class TemperatureExecutorV9(AvendiY7Executor):
    """Categorical executor supporting native and fixed-gain cosine addressing with FP16-safe softmax."""

    def __init__(self, width: int = 96, seed: int = 7, treatment: str = "native") -> None:
        arch = "continuous" if treatment == "continuous_unrepaired" else (
            "dense" if treatment == "hybrid_unrepaired" else "categorical"
        )
        super().__init__(arch=arch, width=width, seed=seed, halt_mode="learned_evidence")
        self.treatment = str(treatment)
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "zero_proj") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def address(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        qf = q.float()
        kf = k.float()
        if self.treatment in {"cosine", "cosine_lr1e4", "cosine_log"}:
            qf = F.normalize(qf, dim=-1, eps=1e-8)
            kf = F.normalize(kf, dim=-1, eps=1e-8)
            gain = math.sqrt(96.0)
        else:
            gain = 1.0 / math.sqrt(max(1, self.width))
        if self._ablation_mode == "shuffle_address":
            perm = torch.randperm(kf.shape[1], device=kf.device) if kf.shape[1] > 1 else torch.zeros(1, dtype=torch.long, device=kf.device)
            kf = kf[:, perm]
        with amp_autocast_context(qf.device, use_amp=False):
            return torch.bmm(qf, kf.transpose(-1, -2)) * gain

    def _step(self, cur: torch.Tensor, edge_k: torch.Tensor, edge_v_oh: torch.Tensor, edge_mask: torch.Tensor):
        if not edge_k.shape[1]:
            return cur, cur.new_full((cur.shape[0],), -10.0), self._to_logits(cur)
        if self.treatment in {"native", "cosine", "cosine_lr1e4", "cosine_log", "lr_1e4", "width_aware",
                              "expanded_unfrozen", "expanded_gradual"}:
            cur_e = self._state_emb(cur)
            q = self.q_proj(cur_e).float().unsqueeze(1)
            all_emb = self.emb.weight[: self.vocab_size].float()
            ke = torch.matmul(edge_k.float(), all_emb)
            k = self.k_proj(ke.to(self.k_proj.weight.dtype)).float()
            with amp_autocast_context(q.device, use_amp=False):
                logits = self.address(q, k).squeeze(1)
                logits = logits.masked_fill(~edge_mask, -1e9)
                has = edge_mask.any(-1)
                max_match = torch.where(has, logits.max(-1).values, logits.new_full((logits.shape[0],), -10.0)).clamp(-20.0, 20.0)
                attn = F.softmax(logits, dim=-1) * edge_mask.float()
                attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
                nxt = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
                return nxt, max_match, self._to_logits(nxt).float()
        return super()._step(cur, edge_k, edge_v_oh, edge_mask)


class IndependentHeadsRepaired(MultiHeadExecutor):
    """Multi-head executor repaired with per-head cosine addressing and learned head gating."""

    def __init__(self, width: int = 96, seed: int = 7, *, heads: int = 4, sham_gate: bool = False) -> None:
        super().__init__(width=width, seed=seed)
        self.heads = heads
        self.head_gate = nn.Linear(width, heads)
        self.sham_gate = sham_gate
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "drop_head0") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        if not edge_k.shape[1]:
            return super()._step(cur, edge_k, edge_v_oh, edge_mask)
        cur_e = self._state_emb(cur)
        q = self.q_proj(cur_e).float()
        all_emb = self.emb.weight[: self.vocab_size].float()
        ke = torch.matmul(edge_k.float(), all_emb)
        k = self.k_proj(ke.to(self.k_proj.weight.dtype)).float()
        with amp_autocast_context(q.device, use_amp=False):
            q_h = F.normalize(q.unsqueeze(1) * self.head_gain.unsqueeze(0), dim=-1, eps=1e-8)  # (B, H, W)
            k_h = F.normalize(k.unsqueeze(1) * self.head_gain.unsqueeze(0).unsqueeze(2), dim=-1, eps=1e-8)  # (B, H, N, W)
            scores = torch.einsum("bhw,bhnw->bhn", q_h, k_h) * math.sqrt(96.0)
            gate_w = F.softmax(self.head_gate(cur_e.float()), dim=-1)  # (B, H)
            if self.sham_gate:
                gate_w = torch.full_like(gate_w, 1.0 / max(1, self.heads))
            if self._ablation_mode == "drop_head0" and self.heads > 1:
                gate_w = gate_w.clone()
                gate_w[:, 0] = 0.0
                gate_w = gate_w / gate_w.sum(-1, keepdim=True).clamp_min(1e-9)
            masked = scores.masked_fill(~edge_mask[:, None, :], -1e9)
            attn = F.softmax(masked, dim=-1) * edge_mask[:, None, :].float()
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
            pooled_h = torch.einsum("bhn,bnv->bhv", attn, edge_v_oh.float())
            pooled = torch.einsum("bh,bhv->bv", gate_w, pooled_h)
            max_match = masked.amax((1, 2)).clamp(-20.0, 20.0)
            return pooled, max_match, self._to_logits(pooled).float()


class NormalizedRecurrentRepaired(AvendiY7Executor):
    """Continuous executor repaired with cosine addressing + residual RMSNorm."""

    def __init__(self, width: int = 96, seed: int = 7) -> None:
        super().__init__(arch="continuous", width=width, seed=seed, halt_mode="learned_evidence")
        self.res_scale = nn.Parameter(torch.tensor(0.25))
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "zero_residual") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        if not edge_k.shape[1]:
            return super()._step(cur, edge_k, edge_v_oh, edge_mask)
        cur_e = self._state_emb(cur)
        q = F.normalize(self.q_proj(cur_e).float(), dim=-1, eps=1e-8).unsqueeze(1)
        all_emb = self.emb.weight[: self.vocab_size].float()
        ke = torch.matmul(edge_k.float(), all_emb)
        k = F.normalize(self.k_proj(ke.to(self.k_proj.weight.dtype)).float(), dim=-1, eps=1e-8)
        with amp_autocast_context(q.device, use_amp=False):
            logits = torch.bmm(q, k.transpose(-1, -2)).squeeze(1) * math.sqrt(96.0)
            logits = logits.masked_fill(~edge_mask, -1e9)
            attn = F.softmax(logits, dim=-1) * edge_mask.float()
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
            proposal_oh = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
            proposal = torch.matmul(proposal_oh, all_emb)
            # RMS-normalize delta while keeping residual scale bounded so state norm isn't destroyed
            rms = proposal.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            normed = proposal / rms
            if self._ablation_mode == "zero_residual":
                state = normed
            else:
                state = normed + self.res_scale.tanh() * cur_e.float()
            return state, logits.max(-1).values.clamp(-20.0, 20.0), self._to_logits(state).float()


class GatedHybridRepaired(HybridExecutor):
    """Hybrid executor repaired with cosine proposal and gated recurrent residual."""

    def __init__(self, width: int = 96, seed: int = 7) -> None:
        super().__init__(width=width, seed=seed)
        self.gate = nn.Parameter(torch.tensor(-2.0))
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_gru") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        if not edge_k.shape[1]:
            return super()._step(cur, edge_k, edge_v_oh, edge_mask)
        cur_e = self._state_emb(cur)
        q = F.normalize(self.q_proj(cur_e).float(), dim=-1, eps=1e-8).unsqueeze(1)
        all_emb = self.emb.weight[: self.vocab_size].float()
        ke = torch.matmul(edge_k.float(), all_emb)
        k = F.normalize(self.k_proj(ke.to(self.k_proj.weight.dtype)).float(), dim=-1, eps=1e-8)
        with amp_autocast_context(q.device, use_amp=False):
            logits = torch.bmm(q, k.transpose(-1, -2)).squeeze(1) * math.sqrt(96.0)
            logits = logits.masked_fill(~edge_mask, -1e9)
            attn = F.softmax(logits, dim=-1) * edge_mask.float()
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
            proposal_oh = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
            proposal = torch.matmul(proposal_oh, all_emb)
            if self._ablation_mode == "disable_gru":
                state = proposal
            else:
                corrected = self.correction(proposal, cur_e.float())
                state = proposal + self.gate.sigmoid() * (corrected - proposal)
            return state, logits.max(-1).values.clamp(-20.0, 20.0), self._to_logits(state).float()


class BoundTransformerRepaired(TransformerReference):
    """Transformer repaired with iterative hop-state propagation and cosine-scaled role attention."""

    def __init__(self, width: int = 128, layers: int = 2, heads: int = 4, *, max_hops: int = 4) -> None:
        super().__init__(width=width, layers=layers, heads=heads)
        self.roles = nn.Embedding(4, width)
        self.query_link = nn.Parameter(torch.zeros(width))
        self.hop_proj = nn.Linear(width, width)
        self.hop_gate = nn.Linear(width * 2, width)
        self.max_hops = max_hops
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "single_hop") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.shape[1], device=ids.device)
        roles = torch.where(pos < 4, (pos != 0).long(), 2 + pos.remainder(2))
        with amp_autocast_context(ids.device, use_amp=False):
            linked = ((ids == ids[:, :1]) & (roles == 2) & mask).float()
            x = self.embed(ids).float() + self.pos(pos)[None].float() + self.roles(roles)[None].float()
            x = x + linked[:, :, None] * self.query_link.float()
            # Iterative multi-hop refinement over the encoder CLS state
            hops = 1 if self._ablation_mode == "single_hop" else self.max_hops
            h_state = x[:, 0]
            for _ in range(hops):
                x_in = torch.cat([(x[:, 0] + self.hop_proj(h_state)).unsqueeze(1), x[:, 1:]], dim=1)
                enc = self.encoder(x_in, src_key_padding_mask=~mask)
                g = torch.sigmoid(self.hop_gate(torch.cat([h_state, enc[:, 0]], dim=-1)))
                h_state = g * enc[:, 0] + (1.0 - g) * h_state
            return self.head(self.norm(h_state))


class FactorizedModularCore(nn.Module):
    """Useful-capacity modular executor: multi-head cosine addressing + op bank + working memory + router."""

    def __init__(
        self,
        *,
        num_entities: int = 128,
        num_relations: int = 16,
        width: int = 96,
        num_heads: int = 4,
        mem_slots: int = 4,
        num_ops: int = 4,
        seed: int = 7,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.width = width
        self.num_heads = num_heads
        self.mem_slots = mem_slots
        self.num_ops = num_ops
        self.head_dim = max(16, width // max(1, num_heads))

        self.entities = nn.Embedding(num_entities, width)
        self.relations = nn.Embedding(num_relations, width)
        self.q_heads = nn.ModuleList([nn.Linear(width, self.head_dim, bias=False) for _ in range(num_heads)])
        self.k_heads = nn.ModuleList([nn.Linear(width, self.head_dim, bias=False) for _ in range(num_heads)])
        self.rq_heads = nn.ModuleList([nn.Linear(width, self.head_dim, bias=False) for _ in range(num_heads)])
        self.rk_heads = nn.ModuleList([nn.Linear(width, self.head_dim, bias=False) for _ in range(num_heads)])

        # Learned operation router and modular op bank (0: follow, 1: bind_slot, 2: cond_branch, 3: read_slot_join)
        self.op_emb = nn.Embedding(num_ops, width)
        self.router = nn.Linear(width * 2, num_heads)
        self.mem_gate = nn.Linear(width * 2, mem_slots)
        self.cond_proj = nn.Linear(width * 2, num_relations)
        self.scale = nn.Parameter(torch.tensor(math.log(math.sqrt(96.0))))
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "shuffle_router") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(
        self,
        edges: torch.Tensor,
        query: torch.Tensor,
        ops: torch.Tensor,
        op_modes: torch.Tensor | None = None,
        cond_slots: torch.Tensor | None = None,
        return_telemetry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Execute typed compositional graph program with optional conditional branching & memory slots.

        edges: (B, E, 3) -> [src, rel, dst]
        query: (B,)
        ops: (B, T) -> primary relation index
        op_modes: (B, T) -> 0=follow, 1=write_mem_follow, 2=cond_branch_on_mem, 3=read_mem_hop
        cond_slots: (B, T) -> alternate relation index when branch condition fires
        """
        bsz = query.shape[0]
        dev = query.device
        src, relation, dst = edges.unbind(-1)
        state = F.one_hot(query, self.num_entities).float()
        mem = torch.zeros((bsz, self.mem_slots, self.num_entities), device=dev, dtype=torch.float32)

        if op_modes is None:
            op_modes = torch.zeros_like(ops)
        if cond_slots is None:
            cond_slots = ops

        with amp_autocast_context(dev, use_amp=False):
            ent_w = self.entities.weight.float()
            rel_w = self.relations.weight.float()
            gain = self.scale.clamp(max=4.6).exp()
            router_entropies = []
            head_usage = torch.zeros(self.num_heads, device=dev)

            ek_heads = [F.normalize(kh(ent_w), dim=-1, eps=1e-8) for kh in self.k_heads]
            rk_heads = [F.normalize(rkh(rel_w), dim=-1, eps=1e-8) for rkh in self.rk_heads]

            for t in range(ops.shape[1]):
                op_t = ops[:, t]
                mode_t = op_modes[:, t]
                alt_op_t = cond_slots[:, t]

                # Conditional relation selection using working-memory parity/state readout
                mem_summary = torch.matmul(mem[:, 0], ent_w)
                cur_emb = torch.matmul(state, ent_w)
                cond_logits = self.cond_proj(torch.cat([cur_emb, mem_summary], dim=-1))
                cond_prob = torch.sigmoid(cond_logits.gather(1, op_t.unsqueeze(1)).squeeze(1))
                is_branch = (mode_t == 2).float()
                eff_rel_emb = (1.0 - is_branch.unsqueeze(-1)) * rel_w[op_t] + is_branch.unsqueeze(-1) * (
                    (1.0 - cond_prob.unsqueeze(-1)) * rel_w[op_t] + cond_prob.unsqueeze(-1) * rel_w[alt_op_t]
                )

                # If mode == 3 (read_mem_hop), hop from memory slot 0 instead of current state
                is_mem_read = (mode_t == 3).float().unsqueeze(-1)
                active_state = (1.0 - is_mem_read) * state + is_mem_read * mem[:, 0]
                active_emb = torch.matmul(active_state, ent_w)

                r_in = torch.cat([active_emb, eff_rel_emb], dim=-1)
                route_logits = self.router(r_in)
                route_w = F.softmax(route_logits, dim=-1)
                if self._ablation_mode == "shuffle_router" and bsz > 1:
                    perm = torch.randperm(bsz, device=dev)
                    route_w = route_w[perm]
                elif self._ablation_mode == "drop_new_heads" and self.num_heads > 2:
                    mask_h = torch.ones_like(route_w)
                    mask_h[:, self.num_heads // 2 :] = 0.0
                    route_w = (route_w * mask_h)
                    route_w = route_w / route_w.sum(-1, keepdim=True).clamp_min(1e-9)

                head_usage = head_usage + route_w.mean(0).detach()
                router_entropies.append(float(-(route_w.detach() * route_w.detach().clamp_min(1e-12).log()).sum(-1).mean()))

                step_logits = torch.zeros((bsz, edges.shape[1]), device=dev, dtype=torch.float32)
                for h in range(self.num_heads):
                    eq_h = F.normalize(self.q_heads[h](active_emb), dim=-1, eps=1e-8)
                    rq_h = F.normalize(self.rq_heads[h](eff_rel_emb), dim=-1, eps=1e-8)
                    ek_src = ek_heads[h][src]
                    rk_rel = rk_heads[h][relation]
                    ent_score = (ek_src * eq_h[:, None, :]).sum(-1)
                    rel_score = (rk_rel * rq_h[:, None, :]).sum(-1)
                    h_score = (ent_score + rel_score) * (0.5 ** 0.5)
                    step_logits = step_logits + route_w[:, h : h + 1] * h_score

                mass = F.softmax(step_logits * gain, dim=-1)
                next_state = torch.zeros_like(state).scatter_add(1, dst, mass)

                # Differentiable working-memory write (mode == 1 writes current/next state into slot)
                if self._ablation_mode != "erase_memory":
                    is_write = (mode_t == 1).float().unsqueeze(-1)
                    slot_w = F.softmax(self.mem_gate(torch.cat([cur_emb, self.op_emb(mode_t)], dim=-1)), dim=-1)
                    write_vec = next_state.unsqueeze(1) * slot_w.unsqueeze(-1)
                    keep_w = 1.0 - is_write.unsqueeze(-1) * slot_w.unsqueeze(-1)
                    mem = keep_w * mem + is_write.unsqueeze(-1) * write_vec

                state = next_state

            if return_telemetry:
                return state, {
                    "router_entropy_mean": sum(router_entropies) / max(1, len(router_entropies)),
                    "head_usage": (head_usage / max(1, ops.shape[1])).tolist(),
                }
            return state


def expand_modular_fmc(small: FactorizedModularCore, large: FactorizedModularCore) -> dict[str, float]:
    """Function-preserving modular structural growth: embeds small FMC exactly inside larger FMC.

    Preserves Stage-A behavior (max_abs_diff < 1e-6) while initializing new heads & op capacity
    with zero router weight initially and nonzero key/value projections so new paths get gradients.
    """
    if small.num_entities != large.num_entities or small.num_relations > large.num_relations:
        raise ValueError("incompatible entity/relation dims for modular growth")
    if large.width < small.width or large.num_heads < small.num_heads:
        raise ValueError("target FMC must be strictly >= small FMC in width and heads")

    with torch.no_grad():
        # 1. Embed entity, relation, and op embeddings in [:small.width]
        for emb_name in ("entities", "relations", "op_emb"):
            s_w = getattr(small, emb_name).weight
            l_w = getattr(large, emb_name).weight
            l_w.zero_()
            l_w[: s_w.shape[0], : small.width].copy_(s_w)

        # 2. Copy shared heads exactly in [:small.width] and [:small.head_dim]
        for h in range(small.num_heads):
            for proj_name in ("q_heads", "k_heads", "rq_heads", "rk_heads"):
                sp = getattr(small, proj_name)[h].weight
                lp = getattr(large, proj_name)[h].weight
                lp.zero_()
                lp[: sp.shape[0], : small.width].copy_(sp)

        # 3. Copy router for old heads; zero router output rows for newly added heads
        #    so initial routing weights on new heads are near zero, while keeping
        #    new head projections nonzero for gradient flow once router logits shift.
        large.router.weight.zero_()
        large.router.bias.fill_(-30.0)
        large.router.weight[: small.num_heads, : small.width].copy_(small.router.weight[:, : small.width])
        large.router.weight[: small.num_heads, large.width : large.width + small.width].copy_(
            small.router.weight[:, small.width :]
        )
        large.router.bias[: small.num_heads].copy_(small.router.bias)

        # 4. Copy mem_gate and cond_proj into first slice
        large.mem_gate.weight.zero_()
        large.mem_gate.bias.zero_()
        sm_rows = small.mem_slots
        large.mem_gate.weight[:sm_rows, : small.width].copy_(small.mem_gate.weight[:, : small.width])
        large.mem_gate.weight[:sm_rows, large.width : large.width + small.width].copy_(
            small.mem_gate.weight[:, small.width :]
        )
        large.mem_gate.bias[:sm_rows].copy_(small.mem_gate.bias)

        large.cond_proj.weight.zero_()
        large.cond_proj.bias.zero_()
        sr = small.num_relations
        large.cond_proj.weight[:sr, : small.width].copy_(small.cond_proj.weight[:, : small.width])
        large.cond_proj.weight[:sr, large.width : large.width + small.width].copy_(
            small.cond_proj.weight[:, small.width :]
        )
        large.cond_proj.bias[:sr].copy_(small.cond_proj.bias)

        large.scale.copy_(small.scale)

    return {"small_heads": float(small.num_heads), "large_heads": float(large.num_heads)}


class RegisterSlotExecutor(nn.Module):
    """Differentiable 6-slot binary register machine with op-conditioned transition heads."""

    def __init__(self, *, vocab_size: int = 32, width: int = 64, num_regs: int = 6, seed: int = 7) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.width = width
        self.num_regs = num_regs
        self.emb = nn.Embedding(vocab_size, width)
        self.encoder = nn.GRU(width, width, batch_first=True)
        # Op-conditioned state update over 6 register slots (each holds soft probability of bit=1)
        self.op_mlp = nn.Sequential(nn.Linear(width + num_regs * 2, width), nn.GELU(), nn.Linear(width, num_regs))
        self.gate_mlp = nn.Sequential(nn.Linear(width + num_regs, width // 2), nn.GELU(), nn.Linear(width // 2, num_regs))
        self.state_head = nn.Linear(width, num_regs * 2)
        self.answer_head = nn.Linear(width + num_regs, 2)
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "bypass_slots") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        init_bits: torch.Tensor,
        query_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """tokens: (B, L), lengths: (B,), init_bits: (B, 6) float, query_idx: (B,) long."""
        dev = tokens.device
        with amp_autocast_context(dev, use_amp=False):
            x = self.emb(tokens).float()
            h_seq, _ = self.encoder(x)
            bsz = tokens.shape[0]
            reg_state = init_bits.float().clamp(0.0, 1.0)
            step_states = []
            # Evolve differentiable register slots sequentially over token steps
            for t in range(h_seq.shape[1]):
                valid = (t < lengths).float().unsqueeze(-1)
                h_t = h_seq[:, t]
                feats = torch.cat([h_t, reg_state, 1.0 - reg_state], dim=-1)
                cand = torch.sigmoid(self.op_mlp(feats))
                gate = torch.sigmoid(self.gate_mlp(torch.cat([h_t, reg_state], dim=-1)))
                if self._ablation_mode == "bypass_slots":
                    gate = torch.zeros_like(gate)
                upd = (1.0 - gate) * reg_state + gate * cand
                reg_state = valid * upd + (1.0 - valid) * reg_state
                step_states.append(reg_state)

            last_idx = (lengths - 1).clamp_min(0)
            h_last = h_seq[torch.arange(bsz, device=dev), last_idx]
            final_regs = reg_state
            queried_prob = final_regs.gather(1, query_idx.unsqueeze(1)).squeeze(1)
            ans_logits = self.answer_head(torch.cat([h_last, final_regs], dim=-1))
            if self._ablation_mode != "bypass_slots":
                # Combine slot-readout logit bias with encoder readout
                slot_logit = torch.logit(queried_prob.clamp(1e-4, 1.0 - 1e-4))
                ans_logits = ans_logits + torch.stack([-0.5 * slot_logit, 0.5 * slot_logit], dim=-1)
            return {
                "answer_logits": ans_logits,
                "final_reg_probs": final_regs,
                "reg_logits": self.state_head(h_last).view(bsz, self.num_regs, 2),
                "step_states": torch.stack(step_states, dim=1),
            }


class CanonicalReader(nn.Module):
    """Canonical slot-aligned graph reader projecting multiple syntax surfaces to shared edge slots."""

    def __init__(self, vocab_size: int = 128, width: int = 96, max_edges: int = 8, num_entities: int = 64) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.width = width
        self.max_edges = max_edges
        self.num_entities = num_entities
        self.emb = nn.Embedding(vocab_size, width)
        self.enc = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.slot_queries = nn.Parameter(torch.randn(max_edges + 1, width * 2) * 0.05)
        self.src_head = nn.Linear(width * 2, num_entities)
        self.dst_head = nn.Linear(width * 2, num_entities)
        self.query_head = nn.Linear(width * 2, num_entities)
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "shuffle_slots") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        with amp_autocast_context(token_ids.device, use_amp=False):
            h, _ = self.enc(self.emb(token_ids).float())
            q = F.normalize(self.slot_queries.float(), dim=-1, eps=1e-8).unsqueeze(0).expand(token_ids.shape[0], -1, -1)
            k = F.normalize(h, dim=-1, eps=1e-8)
            scores = torch.bmm(q, k.transpose(1, 2)) * math.sqrt(self.width)
            scores = scores.masked_fill(~mask.unsqueeze(1), -1e9)
            attn = F.softmax(scores, dim=-1) * mask.unsqueeze(1).float()
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
            slots = torch.bmm(attn, h)  # (B, max_edges + 1, 2W)
            if self._ablation_mode == "shuffle_slots":
                slots = slots.roll(1, dims=1)
            return {
                "slots": slots,
                "query_logits": self.query_head(slots[:, 0]),
                "src_logits": self.src_head(slots[:, 1:]),
                "dst_logits": self.dst_head(slots[:, 1:]),
            }


class ExecutiveControllerV9(nn.Module):
    """5-action executive controller with state-consistency verifier and REVISE_RESTART."""

    ACTIONS = ("CONTINUE", "ANSWER", "QUERY", "ABSTAIN", "REVISE_RESTART")

    def __init__(self, feat_dim: int = 10, hidden: int = 48) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(feat_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.action_head = nn.Linear(hidden, len(self.ACTIONS))
        self.consistency_head = nn.Linear(hidden, 2)  # 0=consistent, 1=corrupted/contradictory
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "mask_consistency") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with amp_autocast_context(features.device, use_amp=False):
            h = self.backbone(features.float())
            act = self.action_head(h)
            cons = self.consistency_head(h)
            if self._ablation_mode == "mask_consistency":
                cons = torch.zeros_like(cons)
            return act, cons


class TemporalAbsentMemory(nn.Module):
    """65-class (64 entities + ABSENT=64) associative memory with learned temporal recency bias."""

    ABSENT_ID = 64

    def __init__(self, num_entities: int = 64, width: int = 64) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.width = width
        self.key = nn.Embedding(num_entities, width)
        self.query = nn.Embedding(num_entities, width)
        self.value = nn.Embedding(num_entities, width)
        self.recency_scale = nn.Parameter(torch.tensor(2.0))
        self.match_gate = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))
        self.out = nn.Linear(width + 1, num_entities + 1)
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_recency") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(self, keys: torch.Tensor, vals: torch.Tensor, ages: torch.Tensor, q_ids: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        """keys, vals, ages: (B, M); q_ids: (B,); valid_mask: (B, M) bool. ages=0 is newest."""
        dev = keys.device
        with amp_autocast_context(dev, use_amp=False):
            k_emb = F.normalize(self.key(keys).float(), dim=-1, eps=1e-8)
            q_emb = F.normalize(self.query(q_ids).float(), dim=-1, eps=1e-8).unsqueeze(1)
            sim = torch.bmm(q_emb, k_emb.transpose(1, 2)).squeeze(1) * math.sqrt(self.width)
            if self._ablation_mode == "disable_recency":
                rec = torch.zeros_like(ages.float())
            else:
                rec = -self.recency_scale.clamp(-10.0, 10.0) * ages.float()
            scores = (sim + rec).masked_fill(~valid_mask, -1e9)
            has_valid = valid_mask.any(dim=-1, keepdim=True)
            max_sim = torch.where(has_valid, sim.masked_fill(~valid_mask, -1e9).max(dim=-1, keepdim=True).values,
                                  sim.new_full((sim.shape[0], 1), -10.0))
            attn = F.softmax(scores, dim=-1) * valid_mask.float()
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
            val_vec = torch.bmm(attn.unsqueeze(1), self.value(vals).float()).squeeze(1)
            present_logit = self.match_gate(torch.cat([max_sim, has_valid.float()], dim=-1))
            logits = self.out(torch.cat([val_vec, present_logit], dim=-1))
            return logits


class LearnedBeliefAcquisition(nn.Module):
    """End-to-end learned belief state + active information-acquisition policy (no external posterior oracle)."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.belief_net = nn.Sequential(
            nn.Linear(4 + 3 + 3 + 3 + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )
        self.policy_net = nn.Sequential(
            nn.Linear(4 + 3 + 3 + 3 + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "freeze_belief") -> Iterator[None]:
        prev = self._ablation_mode
        self._ablation_mode = mode
        try:
            yield
        finally:
            self._ablation_mode = prev

    def forward(self, features: torch.Tensor, avail_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        with amp_autocast_context(features.device, use_amp=False):
            belief_logits = self.belief_net(features.float())
            if self._ablation_mode == "freeze_belief":
                belief_logits = torch.zeros_like(belief_logits)
            action_logits = self.policy_net(features.float()).masked_fill(~avail_mask, -1e9)
            return {"belief_logits": belief_logits, "action_logits": action_logits}
