"""Bank adapted from hyperion-x17 @ 982b692d, model_x17.py. Cap outgoing merge mass."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class _MultiHypothesisBeliefBank(nn.Module):
    """Differentiable Multi-Hypothesis Belief Bank (`M` competing neural hypotheses).

    Maintains per-token hypothesis bank `H: [..., M, d_hyp]` and log-posterior
    `log_w: [..., M]`:
      - Per-hypothesis observation prediction & conflict/surprise scoring.
      - Causal log-Bayes posterior accumulation.
      - Conflict-driven routing: high prediction error on active hypotheses recruits
        the lowest-weight / dormant hypothesis slot instead of overwriting active slots.
      - Soft hypothesis merging when two slots exceed cosine similarity `> 0.85`.
      - Split linear projections avoid materializing `[B, T, M, d_model]`.
    """

    def __init__(self, cfg):
        super().__init__()
        D, Dh = cfg.d_model, cfg.d_hyp
        M = cfg.n_hypotheses if cfg.use_multi_hyp else 1
        self.n_hyp = M
        self.d_hyp = Dh
        self.cfg = cfg

        # Diverse near-orthogonal slot prototypes so competing slots break symmetry cleanly
        proto = torch.randn(M, Dh)
        if Dh >= M and M > 1:
            q_mat, _ = torch.linalg.qr(proto.T)
            proto = q_mat[:, :M].T * 0.25
        else:
            proto = proto * (0.25 / math.sqrt(Dh))
        self.init_prototypes = nn.Parameter(proto.contiguous())
        init_lw = torch.linspace(0.0, -1.5, steps=M) if M > 1 else torch.zeros(1)
        self.init_log_w = nn.Parameter(init_lw)

        self.obs_proj = nn.Linear(D, Dh, bias=False)
        self.cand_proj = nn.Linear(D, Dh, bias=True)
        self.pred_proj = nn.Linear(Dh, Dh, bias=True)
        self.evid_q = nn.Linear(Dh, Dh, bias=False)
        self.gate_x = nn.Linear(D, Dh, bias=True)
        self.gate_h = nn.Linear(Dh, Dh, bias=False)
        self.out_proj = nn.Linear(Dh, D, bias=False)

        self.err_weight = nn.Parameter(torch.tensor([1.0]))
        self.log_w_retain = nn.Parameter(torch.tensor([1.0]))
        self.conflict_scale = nn.Parameter(torch.tensor([3.0]))
        self.conflict_thresh = nn.Parameter(torch.tensor([0.35]))
        self.dormant_temp = nn.Parameter(torch.tensor([2.5]))
        self.recruit_boost = nn.Parameter(torch.tensor([0.75]))

    def init_state(self, B: int, T: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.init_prototypes.to(device=device, dtype=dtype)[None, None].expand(B, T, self.n_hyp, self.d_hyp).contiguous()
        lw = self.init_log_w.to(device=device, dtype=torch.float32)[None, None].expand(B, T, self.n_hyp).contiguous()
        return H, lw

    def summarize(self, H: torch.Tensor, log_w: torch.Tensor) -> torch.Tensor:
        w = F.softmax(log_w.float(), dim=-1).type_as(H)
        return (w.unsqueeze(-1) * H).sum(dim=-2)

    def forward(
        self,
        n1: torch.Tensor,
        H: torch.Tensor,
        log_w: torch.Tensor,
        *,
        ablation_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update hypothesis bank strictly elementwise across leading dims `[..., D]`.

        Returns:
            `(b_out, H_new, log_w_new, hyp_summary, active_conflict)`
        """
        M, Dh = self.n_hyp, self.d_hyp
        obs = torch.tanh(self.obs_proj(n1))                                 # [..., Dh]
        cand = torch.tanh(self.cand_proj(n1))                               # [..., Dh]
        pred = self.pred_proj(H)                                            # [..., M, Dh]

        err = obs.unsqueeze(-2) - pred
        err_norm = (err.float() * err.float()).mean(dim=-1)                 # [..., M]
        obs_q = self.evid_q(obs)                                            # [..., Dh]
        compat = (obs_q.unsqueeze(-2).float() * pred.float()).sum(dim=-1) * (1.0 / math.sqrt(Dh))
        step_ll = compat - self.err_weight.float().abs() * err_norm         # [..., M]

        lw_f = log_w.float()
        w_prev = F.softmax(lw_f, dim=-1)                                    # [..., M]
        retain = 0.5 + 0.48 * torch.sigmoid(self.log_w_retain.float())
        log_w_post = F.log_softmax(retain * lw_f + step_ll, dim=-1)
        w_post = F.softmax(log_w_post, dim=-1)

        # Conflict-driven routing: high prediction error on active slots recruits dormant slot
        active_conflict = (w_prev * err_norm).sum(dim=-1, keepdim=True)     # [..., 1]
        conflict_gate = torch.sigmoid(
            self.conflict_scale.float().abs() * (active_conflict - self.conflict_thresh.float())
        )
        if M > 1:
            dormant_route = F.softmax(-self.dormant_temp.float().abs() * lw_f, dim=-1)
            route_w = (1.0 - conflict_gate) * w_post + conflict_gate * dormant_route
            boost = self.recruit_boost.float().clamp(0.0, 3.0)
            log_w_new = F.log_softmax(log_w_post + conflict_gate * dormant_route * boost, dim=-1)
        else:
            route_w = w_post
            log_w_new = log_w_post

        # Split linear gating: avoids materializing [..., M, D]
        u_gate = torch.sigmoid(self.gate_h(H) + self.gate_x(n1).unsqueeze(-2))
        eff_gate = route_w.unsqueeze(-1).type_as(H) * u_gate
        H_upd = (1.0 - eff_gate) * H + eff_gate * cand.unsqueeze(-2)

        # Soft hypothesis merging when two slots exceed high cosine similarity (> 0.85)
        if M > 1:
            H_f = H_upd.float()
            H_norm = F.normalize(H_f, dim=-1, eps=1e-6)
            sim = torch.matmul(H_norm, H_norm.transpose(-1, -2))            # [..., M, M]
            eye = torch.eye(M, device=H.device, dtype=torch.float32)
            merge_aff = F.relu(sim - 0.85) * (1.0 - eye)
            w_cur = F.softmax(log_w_new, dim=-1)
            # Only merge lower-weight slot into stronger partner (exact mass conservation)
            higher = (w_cur.unsqueeze(-2) > w_cur.unsqueeze(-1)).float()
            merge_w = (merge_aff * higher).clamp(0.0, 0.5)
            merge_w = merge_w / (2 * merge_w.sum(dim=-1, keepdim=True)).clamp_min(1.)
            stay = (1.0 - merge_w.sum(dim=-1, keepdim=True)).clamp(0.5, 1.0)
            H_upd = (stay * H_f + torch.matmul(merge_w, H_f)).type_as(H)
            mass_flow = merge_w * w_cur.unsqueeze(-1)
            w_merged = (w_cur - mass_flow.sum(dim=-1) + mass_flow.sum(dim=-2)).clamp_min(1e-6)
            log_w_new = torch.log(w_merged / w_merged.sum(dim=-1, keepdim=True))

        w_fin = F.softmax(log_w_new, dim=-1).type_as(H_upd)
        hyp_summary = (w_fin.unsqueeze(-1) * H_upd).sum(dim=-2)             # [..., Dh]
        if ablation_mode == 1:
            hyp_eff = torch.zeros_like(hyp_summary)
        elif ablation_mode == 2:
            hyp_eff = torch.roll(hyp_summary, shifts=-1, dims=-1)
        else:
            hyp_eff = hyp_summary
        b_out = self.out_proj(hyp_eff)
        return b_out, H_upd, log_w_new, hyp_summary, active_conflict
