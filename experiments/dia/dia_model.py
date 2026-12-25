"""Core ANRQ · DIA-01 Stage 0.5 & DIA-02 architectures and baselines (branch BALAH)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from experiments.dia.world_dia import ACTIVE_MODULUS, MODULUS, NUM_SLOTS


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class InterfaceBridge(nn.Module):
    """Differentiable Sinkhorn doubly-stochastic alignment bridge between symbol alphabets."""

    def __init__(self, num_values: int = MODULUS, sinkhorn_iters: int = 16) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.align_logits = nn.Parameter(torch.eye(self.num_values) * 4.0)

    def reset_for_new_alphabet(self, seed: int = 0) -> None:
        g = torch.Generator(device=self.align_logits.device)
        g.manual_seed(seed)
        with torch.no_grad():
            noise = torch.randn(
                (self.num_values, self.num_values), generator=g, device=self.align_logits.device, dtype=self.align_logits.dtype
            )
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

    def apply_forward(self, x_dist: torch.Tensor, core_table: torch.Tensor) -> torch.Tensor:
        u = self.matrix().to(device=x_dist.device, dtype=torch.float32)
        x_canon = x_dist.float() @ u.T
        y_canon = x_canon @ core_table.float()
        return y_canon @ u


class CompositionalSkillCore(nn.Module):
    """Developmental procedural core supporting consolidation, composition & targeted revision."""

    def __init__(
        self,
        num_values: int = MODULUS,
        max_skills: int = 32,
        *,
        compositional: bool = True,
        consolidate: bool = True,
    ) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.max_skills = int(max_skills)
        self.compositional = bool(compositional)
        self.consolidate_enabled = bool(consolidate)

        self.bridge = InterfaceBridge(self.num_values)
        self.skill_logits = nn.Parameter(torch.randn(self.max_skills, self.num_values, self.num_values) * 0.1)
        self.comp_left_logits = nn.Parameter(torch.zeros(self.max_skills, self.max_skills))
        self.comp_right_logits = nn.Parameter(torch.zeros(self.max_skills, self.max_skills))
        # Initialize gate slightly toward composition once prior skills exist (+1.5 -> ~0.82)
        self.comp_gate_logit = nn.Parameter(torch.full((self.max_skills,), 1.5))

        self.register_buffer("consolidated_mask", torch.zeros(self.max_skills, dtype=torch.bool))
        self.register_buffer(
            "consolidated_tables",
            torch.full((self.max_skills, self.num_values, self.num_values), 1.0 / self.num_values, dtype=torch.float32),
        )

    def skill_table(self, skill_id: int) -> torch.Tensor:
        k = int(skill_id)
        if self.consolidate_enabled and bool(self.consolidated_mask[k].item()):
            return self.consolidated_tables[k].float()

        res_mat = F.softmax(self.skill_logits[k].float(), dim=-1)
        if not self.compositional:
            return res_mat

        prior_mask = self.consolidated_mask.clone()
        prior_mask[k] = False
        if not bool(prior_mask.any().item()):
            return res_mat

        neg_inf = -1e4
        l_logits = self.comp_left_logits[k].float().masked_fill(~prior_mask, neg_inf)
        r_logits = self.comp_right_logits[k].float().masked_fill(~prior_mask, neg_inf)
        a_l = F.softmax(l_logits, dim=-1)
        a_r = F.softmax(r_logits, dim=-1)
        tables = self.consolidated_tables.float().detach()
        m1 = torch.einsum("h,hmn->mn", a_l, tables)
        m2 = torch.einsum("h,hmn->mn", a_r, tables)
        comp_mat = (m1 @ m2).clamp_min(1e-7)
        comp_mat = comp_mat / comp_mat.sum(dim=-1, keepdim=True)
        g = torch.sigmoid(self.comp_gate_logit[k].float())
        out = g * comp_mat + (1.0 - g) * res_mat
        return out.clamp_min(1e-7) / out.clamp_min(1e-7).sum(dim=-1, keepdim=True)

    def get_all_tables(self, skill_ids: list[int]) -> torch.Tensor:
        return torch.stack([self.skill_table(sid) for sid in skill_ids], dim=0)

    def forward_single(self, skill_ids: torch.Tensor, xs: torch.Tensor, *, use_bridge: bool = False) -> torch.Tensor:
        m = self.num_values
        unique_sids = sorted({int(s) for s in skill_ids.detach().tolist()})
        tbl_cache = {sid: self.skill_table(sid) for sid in unique_sids}
        mats = torch.stack([tbl_cache[int(s)] for s in skill_ids.detach().tolist()], dim=0)
        x_oh = F.one_hot(xs.clamp(0, m - 1).long(), m).float()
        if use_bridge:
            u = self.bridge.matrix().to(device=xs.device, dtype=torch.float32)
            x_canon = x_oh @ u.T
            y_canon = torch.einsum("bm,bmn->bn", x_canon, mats)
            probs = y_canon @ u
        else:
            probs = torch.einsum("bm,bmn->bn", x_oh, mats)
        return probs.clamp_min(1e-7).log()

    def forward_program(
        self,
        initial: torch.Tensor,
        skill_seq: torch.Tensor,
        src_seq: torch.Tensor,
        dst_seq: torch.Tensor,
        *,
        use_bridge: bool = False,
    ) -> torch.Tensor:
        b, s = initial.shape
        m = self.num_values
        t_len = skill_seq.shape[1]
        state = F.one_hot(initial.clamp(0, m - 1).long(), m).float()
        u = self.bridge.matrix().to(device=initial.device, dtype=torch.float32) if use_bridge else None
        if u is not None:
            state = state @ u.T

        unique_sids = sorted({int(sid) for sid in skill_seq.detach().reshape(-1).tolist()})
        tbl_cache = {sid: self.skill_table(sid) for sid in unique_sids}
        for t in range(t_len):
            sids_t = skill_seq[:, t].detach().tolist()
            mats = torch.stack([tbl_cache[int(sid)] for sid in sids_t], dim=0)
            src_oh = F.one_hot(src_seq[:, t].clamp(0, s - 1).long(), s).float()
            dst_oh = F.one_hot(dst_seq[:, t].clamp(0, s - 1).long(), s).float()
            read_d = torch.einsum("bs,bsm->bm", src_oh, state)
            nxt = torch.einsum("bm,bmn->bn", read_d, mats)
            state = state * (1.0 - dst_oh.unsqueeze(-1)) + nxt.unsqueeze(1) * dst_oh.unsqueeze(-1)

        if u is not None:
            state = state @ u
        return state.clamp_min(1e-7).log()

    @torch.no_grad()
    def consolidate_skills(self, skill_ids: list[int]) -> None:
        if not self.consolidate_enabled:
            return
        pending = [int(sid) for sid in skill_ids if not bool(self.consolidated_mask[int(sid)].item())]
        # Snapshot ALL tables BEFORE flipping any mask bit so intra-stage skills don't contaminate each other!
        snaps = [(k, self.skill_table(k).detach().clone()) for k in pending]
        for k, tbl in snaps:
            self.consolidated_tables[k].copy_(tbl)
            self.consolidated_mask[k] = True

    @torch.no_grad()
    def consolidate_single_skill(self, skill_id: int, table_tensor: torch.Tensor) -> None:
        """Directly consolidate an externally inferred operator table into procedural memory."""
        k = int(skill_id)
        t = table_tensor.detach().float().clamp_min(1e-7).to(self.consolidated_tables.device)
        t = t / t.sum(dim=-1, keepdim=True)
        self.consolidated_tables[k].copy_(t)
        self.consolidated_mask[k] = True

    @torch.no_grad()
    def unlock_skill_for_revision(self, skill_id: int) -> None:
        """Unlock & clear ONLY the invalidated skill's own parameters; zero collateral touch."""
        k = int(skill_id)
        self.consolidated_mask[k] = False
        self.skill_logits[k].zero_()
        self.comp_left_logits[k].zero_()
        self.comp_right_logits[k].zero_()
        self.comp_gate_logit[k].fill_(1.5)


class FlatContinualBaseline(nn.Module):
    def __init__(self, num_values: int = MODULUS, max_skills: int = 32, width: int = 64) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.skill_emb = nn.Embedding(max_skills, width)
        self.val_emb = nn.Embedding(num_values, width)
        self.net = nn.Sequential(
            nn.Linear(width * 2, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, num_values),
        )

    def forward_single(self, skill_ids: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        h = torch.cat((self.skill_emb(skill_ids.long()), self.val_emb(xs.clamp(0, self.num_values - 1).long())), dim=-1)
        return F.log_softmax(self.net(h).float(), dim=-1)


class EpisodicMemoryBaseline:
    def __init__(self, num_values: int = MODULUS) -> None:
        self.num_values = int(num_values)
        self.counts: dict[tuple[int, int], list[int]] = {}

    def observe(self, skill_ids: list[int], xs: list[int], ys: list[int]) -> None:
        for sid, x, y in zip(skill_ids, xs, ys):
            key = (int(sid), int(x))
            buf = self.counts.get(key)
            if buf is None:
                buf = [0] * self.num_values
                self.counts[key] = buf
            buf[int(y)] += 1

    def predict_acc(self, skill_ids: list[int], xs: list[int], ys: list[int]) -> float:
        ok = 0
        for sid, x, y in zip(skill_ids, xs, ys):
            buf = self.counts.get((int(sid), int(x)))
            pred = 0 if buf is None else max(range(self.num_values), key=lambda i: buf[i])
            if pred == int(y):
                ok += 1
        return ok / float(max(1, len(ys)))


class ActiveBayesLearner(nn.Module):
    """Learned `[H, M, M]` Bayesian hypothesis bank with zero-oracle EIG active querying."""

    def __init__(self, num_values: int = ACTIVE_MODULUS, num_hypotheses: int = 64) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.num_hypotheses = int(num_hypotheses)
        self.bank_logits = nn.Parameter(torch.randn(self.num_hypotheses, self.num_values, self.num_values) * 0.8)
        self.log_tau = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("slot_usage_ema", torch.full((self.num_hypotheses,), 1.0 / self.num_hypotheses))

    def _tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        log_p = F.log_softmax(self.bank_logits.float(), dim=-1)
        return log_p, log_p.exp()

    def posterior(self, obs_x: torch.Tensor, obs_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.num_values
        h_cnt = self.num_hypotheses
        device = obs_x.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            log_p, p = self._tables()
            if obs_x.shape[1] == 0:
                q = torch.full((obs_x.shape[0], h_cnt), 1.0 / h_cnt, device=device, dtype=torch.float32)
            else:
                xs = obs_x.clamp(0, m - 1).long()
                ys = obs_y.clamp(0, m - 1).long()
                same = (xs.unsqueeze(2) == xs.unsqueeze(1)) & (ys.unsqueeze(2) == ys.unsqueeze(1))
                pair_w = 1.0 / same.float().sum(dim=-1).clamp_min(1.0)
                flat_idx = xs * m + ys
                ll = log_p.reshape(h_cnt, m * m)[:, flat_idx].permute(1, 2, 0)
                ell = (ll * pair_w.unsqueeze(-1)).sum(dim=1)
                tau = (F.softplus(self.log_tau.float()) + 2.0).clamp(1.0, 24.0)
                q = F.softmax(tau * ell, dim=-1)
            ent = -(q * q.clamp_min(1e-12).log()).sum(dim=-1)
            pred_mats = torch.einsum("bh,hmn->bmn", q, p).clamp_min(1e-8)
            pred_mats = pred_mats / pred_mats.sum(dim=-1, keepdim=True)
            return q, ent, pred_mats

    @torch.no_grad()
    def select_query_eig(self, obs_x: list[int], obs_y: list[int], device: torch.device) -> int:
        m = self.num_values
        used = set(obs_x)
        bx = torch.tensor([obs_x], dtype=torch.long, device=device)
        by = torch.tensor([obs_y], dtype=torch.long, device=device)
        q, h_cur, pred_mats = self.posterior(bx, by)
        q0 = q[0]
        h_now = float(h_cur[0].item())
        _, p_tables = self._tables()
        best_x, best_eig = -1, -1e9
        for x in range(m):
            if x in used:
                continue
            py = pred_mats[0, x]
            joint = q0.unsqueeze(1) * p_tables[:, x, :]
            marg = joint.sum(dim=0).clamp_min(1e-12)
            post = joint / marg.unsqueeze(0)
            post_ent = -(post * post.clamp_min(1e-12).log()).sum(dim=0)
            eig = h_now - float((py * post_ent).sum().item())
            if eig > best_eig:
                best_eig, best_x = eig, x
        return best_x if best_x >= 0 else 0

    @torch.no_grad()
    def select_query_naive_entropy(self, obs_x: list[int], obs_y: list[int], device: torch.device) -> int:
        used = set(obs_x)
        bx = torch.tensor([obs_x], dtype=torch.long, device=device)
        by = torch.tensor([obs_y], dtype=torch.long, device=device)
        _, _, pred_mats = self.posterior(bx, by)
        py = pred_mats[0]
        ent = -(py * py.clamp_min(1e-12).log()).sum(dim=-1)
        for ux in used:
            ent[ux] = -1e9
        return int(ent.argmax().item())

    @torch.no_grad()
    def select_query_learning_progress(self, obs_x: list[int], obs_y: list[int], device: torch.device) -> int:
        m = self.num_values
        used = set(obs_x)
        bx = torch.tensor([obs_x], dtype=torch.long, device=device)
        by = torch.tensor([obs_y], dtype=torch.long, device=device)
        q, _, pred_mats = self.posterior(bx, by)
        q0 = q[0]
        _, p_tables = self._tables()
        cur_conf = float(pred_mats[0].max(dim=-1).values.mean().item())
        best_x, best_gain = -1, -1e9
        for x in range(m):
            if x in used:
                continue
            py = pred_mats[0, x]
            joint = q0.unsqueeze(1) * p_tables[:, x, :]
            marg = joint.sum(dim=0).clamp_min(1e-12)
            post = joint / marg.unsqueeze(0)
            next_pred = torch.einsum("hy,hmn->ymn", post, p_tables)
            gain = float((py * next_pred.max(dim=-1).values.mean(dim=-1)).sum().item()) - cur_conf
            if gain > best_gain:
                best_gain, best_x = gain, x
        return best_x if best_x >= 0 else 0

    def em_discovery_loss(self, all_x: torch.Tensor, all_y: torch.Tensor) -> torch.Tensor:
        m = self.num_values
        h_cnt = self.num_hypotheses
        log_p, _ = self._tables()
        all_ll = log_p.reshape(h_cnt, m * m)[:, all_x.long() * m + all_y.long()].permute(1, 2, 0).sum(dim=1)
        with torch.no_grad():
            usage = self.slot_usage_ema.float().to(all_x.device)
            scores = all_ll - 2.5 * (usage * float(h_cnt)).unsqueeze(0)
            resp = F.softmax(2.0 * scores, dim=-1)
            if self.training:
                batch_u = resp.mean(dim=0)
                self.slot_usage_ema.mul_(0.98).add_(0.02 * batch_u.to(self.slot_usage_ema.dtype))
        return -(resp * all_ll).sum(dim=-1).mean() / float(all_x.shape[1])


class ExpandableSwiGLUBlock(nn.Module):
    """Residual SwiGLU block with exact zero-output-column function-preserving FFN widening."""

    def __init__(self, d_model: int, ff_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ff_dim = int(ff_dim)
        self.norm = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, ff_dim, bias=False)
        self.w_up = nn.Linear(d_model, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))

    @torch.no_grad()
    def expand_ff(self, new_ff_dim: int, *, noise_std: float = 0.02, seed: int = 0) -> None:
        if new_ff_dim <= self.ff_dim:
            return
        dev = self.w_gate.weight.device
        dtype = self.w_gate.weight.dtype
        old = self.ff_dim
        g = torch.Generator(device=dev)
        g.manual_seed(seed)

        new_gate = nn.Linear(self.d_model, new_ff_dim, bias=False, device=dev, dtype=dtype)
        new_up = nn.Linear(self.d_model, new_ff_dim, bias=False, device=dev, dtype=dtype)
        new_down = nn.Linear(new_ff_dim, self.d_model, bias=False, device=dev, dtype=dtype)

        new_gate.weight[:old].copy_(self.w_gate.weight)
        new_up.weight[:old].copy_(self.w_up.weight)
        new_gate.weight[old:].normal_(0.0, noise_std, generator=g)
        new_up.weight[old:].normal_(0.0, noise_std, generator=g)

        new_down.weight[:, :old].copy_(self.w_down.weight)
        new_down.weight[:, old:].zero_()

        self.w_gate = new_gate
        self.w_up = new_up
        self.w_down = new_down
        self.ff_dim = int(new_ff_dim)


class ExpandableDIACore(nn.Module):
    """Multi-layer residual register-skill processor with exact function-preserving expansion."""

    def __init__(
        self,
        num_values: int = MODULUS,
        max_skills: int = 32,
        d_model: int = 32,
        init_ff: int = 16,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.d_model = int(d_model)
        self.ff_dim = int(init_ff)
        self.n_layers = int(n_layers)
        self.skill_emb = nn.Embedding(max_skills, d_model)
        self.val_emb = nn.Embedding(num_values, d_model)
        self.slot_emb = nn.Embedding(NUM_SLOTS, d_model)
        self.in_proj = nn.Linear(d_model * 2, d_model)
        self.in_proj_multi = nn.Linear(d_model * 10, d_model)
        self.blocks = nn.ModuleList([ExpandableSwiGLUBlock(d_model, init_ff) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_values)
        self.head_multi = nn.Linear(d_model, NUM_SLOTS * num_values)
        self.lifetime_flops: float = 0.0

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_forward(self, batch_size: int) -> float:
        return 6.0 * float(self.param_count()) * float(batch_size)

    def forward_single(self, skill_ids: torch.Tensor, xs: torch.Tensor, *, track_flops: bool = False) -> torch.Tensor:
        h = self.in_proj(torch.cat((self.skill_emb(skill_ids.long()), self.val_emb(xs.clamp(0, self.num_values - 1).long())), dim=-1))
        for blk in self.blocks:
            h = blk(h)
        if track_flops and self.training:
            self.lifetime_flops += self.flops_per_forward(int(skill_ids.shape[0]))
        return F.log_softmax(self.head(self.out_norm(h)).float(), dim=-1)

    def forward_multistep(
        self,
        initial: torch.Tensor,
        sid1: torch.Tensor,
        src1: torch.Tensor,
        dst1: torch.Tensor,
        sid2: torch.Tensor,
        src2: torch.Tensor,
        dst2: torch.Tensor,
        *,
        track_flops: bool = False,
    ) -> torch.Tensor:
        b = initial.shape[0]
        v_emb = self.val_emb(initial.clamp(0, self.num_values - 1).long()).reshape(b, NUM_SLOTS * self.d_model)
        feats = torch.cat(
            (
                v_emb,
                self.skill_emb(sid1.long()),
                self.slot_emb(src1.long()),
                self.slot_emb(dst1.long()),
                self.skill_emb(sid2.long()),
                self.slot_emb(src2.long()),
                self.slot_emb(dst2.long()),
            ),
            dim=-1,
        )
        h = self.in_proj_multi(feats)
        for blk in self.blocks:
            h = blk(h)
        if track_flops and self.training:
            self.lifetime_flops += self.flops_per_forward(b)
        logits = self.head_multi(self.out_norm(h)).reshape(b, NUM_SLOTS, self.num_values)
        return F.log_softmax(logits.float(), dim=-1)

    @torch.no_grad()
    def expand_ff(self, new_ff_dim: int, *, seed: int = 0) -> None:
        for i, blk in enumerate(self.blocks):
            blk.expand_ff(new_ff_dim, seed=seed + i * 17)
        self.ff_dim = int(new_ff_dim)


class MetacogControllerDIA(nn.Module):
    """Normalized residual 4-action controller trained directly on utility regret."""

    def __init__(self, in_dim: int = 8, hidden: int = 64) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, hidden)
        self.res_norm = nn.LayerNorm(hidden)
        self.res_fc1 = nn.Linear(hidden, hidden)
        self.res_fc2 = nn.Linear(hidden, hidden)
        self.out_head = nn.Linear(hidden, 4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.in_proj(self.in_norm(features.float())))
        x = x + self.res_fc2(F.silu(self.res_fc1(self.res_norm(x))))
        return self.out_head(x)


__all__ = [
    "ActiveBayesLearner",
    "CompositionalSkillCore",
    "EpisodicMemoryBaseline",
    "ExpandableDIACore",
    "ExpandableSwiGLUBlock",
    "FlatContinualBaseline",
    "InterfaceBridge",
    "MetacogControllerDIA",
    "RMSNorm",
]
