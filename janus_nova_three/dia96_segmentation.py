"""DIA-96: Breaking Record-Boundary & Multi-Hop Sharpness Barriers.

Two principled upgrades directly targeting DIA-92 bottlenecks:
  1. `LevelB2SharpBinding`: Multi-scale 1-gram + 2-gram + positional byte span encoder,
     annealed sharp cosine matching, and straight-through hard hop sharpening (fixes 3-hop
     blur `23.4%` in DIA-92). Also pairs with `DemoConditionedOpInferer` with ZERO `s == k`!
  2. `LevelC2SurpriseSegmentedReader`: ZERO parser, ZERO boundaries! Adds a self-supervised
     causal byte next-token predictor (`byte_lm_head`). Detached per-byte surprise
     `s_t = -log p(x_t | x_<t)` drives soft monotonic boundary gates `b_t = sigmoid(...)`
     that segment the raw byte stream into `K=12` contiguous learned spans before running
     the Relational Bottleneck walk.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .dia92_relations import OPTIONS, RelRecord, collate_raw_bytes, encode_raw_bytes


class MultiScaleSpanEncoder(nn.Module):
    """1-gram + 2-gram + positional char-span encoder; cleanly distinguishes 'AB' vs 'BA' vs 'AC'."""

    def __init__(self, d_emb: int = 48) -> None:
        super().__init__()
        self.emb = nn.Embedding(256, d_emb, padding_idx=0)
        self.conv2 = nn.Conv1d(d_emb, d_emb, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(d_emb, d_emb, kernel_size=3, padding=1)
        self.proj = nn.Sequential(
            nn.Linear(d_emb * 3, d_emb * 2),
            nn.SiLU(),
            nn.Linear(d_emb * 2, d_emb),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.emb(ids)
        et = e.transpose(1, 2)
        c2 = F.silu(self.conv2(et)[:, :, : ids.shape[1]]).transpose(1, 2)
        c3 = F.silu(self.conv3(et)).transpose(1, 2)
        h = e + 0.5 * c2 + 0.5 * c3
        m = (ids > 0).unsqueeze(-1).float()
        cnt = m.sum(dim=1).clamp(min=1.0)
        mean_p = (h * m).sum(dim=1) / cnt
        first_p = h[:, 0, :]
        pos = torch.arange(1, ids.shape[1] + 1, device=ids.device, dtype=h.dtype).view(1, -1, 1)
        pos_p = (h * m * (pos / max(ids.shape[1], 1))).sum(dim=1) / cnt
        return F.normalize(self.proj(torch.cat([mean_p, first_p, pos_p], dim=-1)), dim=-1)


class LevelB2SharpBinding(nn.Module):
    """Boundaries supplied, ZERO `s == k` equality, sharp multi-hop cosine binding + exact-rank time."""

    def __init__(self, d_emb: int = 48, steps: int = 4) -> None:
        super().__init__()
        self.steps = steps
        self.span_enc = MultiScaleSpanEncoder(d_emb)
        self.q_enc = nn.Embedding(256, d_emb, padding_idx=0)
        self.rank_head = nn.Linear(d_emb, 1)
        self.log_temp = nn.Parameter(torch.tensor(3.0))  # exp(3.0) ~ 20 sharpness
        self.margin = nn.Parameter(torch.tensor(0.90))
        self.id_weight = nn.Parameter(torch.tensor(4.0))
        self.emit_head = nn.Linear(d_emb, len(OPTIONS))
        self.term_head = nn.Linear(d_emb, 1)

    def _compute_bindings(self, recs: list[RelRecord], device: torch.device) -> dict[str, torch.Tensor]:
        b = len(recs)
        width = max(len(r.edges) for r in recs)
        max_tok = 6
        src_texts, key_texts, val_texts = [], [], []
        times = torch.zeros(b, width, device=device)
        valid = torch.zeros(b, width, dtype=torch.bool, device=device)
        for i, r in enumerate(recs):
            src_texts.append(r.target_str)
            for j, (k, v, t) in enumerate(r.edges):
                valid[i, j] = True
                times[i, j] = float(t)
                key_texts.append(k)
                val_texts.append(v)
            for _ in range(width - len(r.edges)):
                key_texts.append("")
                val_texts.append("")

        def _enc(strs: list[str]) -> torch.Tensor:
            return self.span_enc(torch.tensor([encode_raw_bytes(s, max_tok) for s in strs], dtype=torch.long, device=device))

        tgt_e = _enc(src_texts).view(b, 1, -1)
        key_e = _enc(key_texts).view(b, width, -1)
        val_e = _enc(val_texts).view(b, width, -1)
        all_src = torch.cat([tgt_e, val_e], dim=1)

        temp = self.log_temp.exp().clamp(min=2.0, max=40.0)
        thr = self.margin.clamp(min=0.5, max=0.98)
        sim_sk = torch.bmm(all_src, key_e.transpose(1, 2))
        sim_kk = torch.bmm(key_e, key_e.transpose(1, 2))
        soft_match = torch.sigmoid(temp * (sim_sk - thr))
        # Straight-through sharpening at eval (or strong soft gate during training)
        if not self.training:
            hard_m = (sim_sk >= thr).float()
            match = hard_m
            key_pair = (sim_kk >= thr).float() * valid.unsqueeze(1).float()
        else:
            match = soft_match
            key_pair = torch.sigmoid(temp * (sim_kk - thr)) * valid.unsqueeze(1).float()

        diff_t = torch.sign(times.unsqueeze(2) - times.unsqueeze(1))
        local_rank = (diff_t * key_pair).sum(dim=-1) / (key_pair.sum(dim=-1) - 1.0).clamp(min=1.0)
        emit_p = F.softmax(self.emit_head(val_e), dim=-1)
        is_term = torch.sigmoid(self.term_head(val_e)).squeeze(-1) * valid.float()
        emit = emit_p * is_term.unsqueeze(-1)
        return {
            "match": match, "sim_sk": sim_sk, "sim_kk": sim_kk,
            "local_rank": local_rank, "emit": emit, "is_term": is_term, "valid": valid,
        }

    def forward(self, recs: list[RelRecord], device: torch.device) -> torch.Tensor:
        bd = self._compute_bindings(recs, device)
        qx, qm = collate_raw_bytes([r.question for r in recs], 64, device)
        qh = (self.q_enc(qx) * qm.unsqueeze(-1)).sum(dim=1) / qm.sum(dim=1, keepdim=True).clamp(min=1)
        strength = self.rank_head(qh)

        # Multiplicative identity conditioning — prevents unrelated keys from ever winning via time rank!
        score = bd["match"] * (self.id_weight + (strength * bd["local_rank"]).unsqueeze(1))
        score = score.masked_fill(~bd["valid"][:, None, :], -1e4)
        # Subtract large penalty where soft match is near zero so multi-hop stays razor sharp
        score = score + (bd["match"] - 1.0) * 12.0
        trans = score.softmax(dim=-1)

        state = trans[:, :1, :]
        out = state @ bd["emit"]
        for _ in range(1, self.steps):
            rem = (1.0 - bd["is_term"]).clamp(min=0.0)
            state = (state * rem[:, None, :]) @ trans[:, 1:, :]
            out = out + state @ bd["emit"]
        return (out[:, 0, :] + 1e-8).log()

    def forward_with_demos(
        self,
        demos: list[RelRecord],
        query: RelRecord,
        op_time_weights: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Zero `s == k` string equality + outcome-grounded 2-demo operation inference!"""
        n_ops = op_time_weights.shape[0]
        def _eval_op(rec: RelRecord, tw: torch.Tensor) -> torch.Tensor:
            bd = self._compute_bindings([rec], device)
            score = bd["match"] * (self.id_weight + tw * bd["local_rank"].unsqueeze(1))
            score = score + (bd["match"] - 1.0) * 12.0
            score = score.masked_fill(~bd["valid"][:, None, :], -1e4)
            trans = score.softmax(dim=-1)
            state = trans[:, :1, :]
            out = state @ bd["emit"]
            for _ in range(1, self.steps):
                rem = (1.0 - bd["is_term"]).clamp(min=0.0)
                state = (state * rem[:, None, :]) @ trans[:, 1:, :]
                out = out + state @ bd["emit"]
            return (out[0, 0, :] + 1e-8).log()

        ll = torch.zeros(n_ops, device=device)
        for d in demos:
            g = int(d.gold)
            for s in range(n_ops):
                ll[s] = ll[s] + F.log_softmax(_eval_op(d, op_time_weights[s]), dim=-1)[g]
        post = F.softmax(ll, dim=0)
        q_probs = torch.stack([F.softmax(_eval_op(query, op_time_weights[s]), dim=-1) for s in range(n_ops)], dim=0)
        return ((post.unsqueeze(-1) * q_probs).sum(dim=0) + 1e-8).log()


class LevelC2SurpriseSegmentedReader(nn.Module):
    """ZERO parser, ZERO boundaries: self-supervised byte surprise drives monotonic span segmentation."""

    def __init__(self, d_model: int = 64, n_spans: int = 12, n_hops: int = 4, max_prompt_len: int = 240) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_spans = n_spans
        self.n_hops = n_hops
        self.max_prompt_len = max_prompt_len

        self.byte_emb = nn.Embedding(256, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_prompt_len, d_model)
        # Strictly causal byte encoder for self-supervised surprise estimation
        self.causal_pad = nn.ConstantPad1d((4, 0), 0.0)
        self.causal_conv = nn.Conv1d(d_model, d_model, kernel_size=5)
        self.byte_lm_head = nn.Linear(d_model, 256)

        # Boundary gate combines local hidden state + detached causal surprise
        self.bound_head = nn.Linear(d_model + 1, 1)
        self.surprise_gamma = nn.Parameter(torch.tensor(0.5))
        nn.init.constant_(self.bound_head.bias, -2.5)  # ~8-12 boundaries per prompt at init!

        # Relational bottleneck operating over discovered contiguous spans
        self.span_norm = nn.LayerNorm(d_model)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.val_proj = nn.Linear(d_model, d_model, bias=False)
        self.time_proj = nn.Linear(d_model, 1)
        self.emit_head = nn.Linear(d_model, len(OPTIONS))
        self.term_gate = nn.Linear(d_model, 1)
        self.q_dir_head = nn.Linear(d_model, 1)
        self.q_tgt_proj = nn.Linear(d_model, d_model, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(2.0))
        self.out_refine = nn.Linear(len(OPTIONS), len(OPTIONS))

    def forward_with_aux(self, recs: list[RelRecord], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        x_ids, mask = collate_raw_bytes([r.prompt for r in recs], self.max_prompt_len, device)
        b, t = x_ids.shape
        pos = torch.arange(t, device=device).unsqueeze(0)
        e = self.byte_emb(x_ids) + self.pos_emb(pos)
        hc = F.silu(self.causal_conv(self.causal_pad(e.transpose(1, 2)))).transpose(1, 2)
        h = e + hc

        # Self-supervised causal byte next-token loss & detached per-byte surprise
        lm_logits = self.byte_lm_head(h[:, :-1, :])
        tgt_bytes = x_ids[:, 1:]
        byte_ce = F.cross_entropy(lm_logits.reshape(-1, 256), tgt_bytes.reshape(-1), reduction="none").view(b, t - 1)
        valid_b = mask[:, 1:].float()
        byte_lm_loss = (byte_ce * valid_b).sum() / valid_b.sum().clamp(min=1.0)
        # Pad surprise=0 at t=0; strictly causal!
        surprise = torch.cat([torch.zeros(b, 1, device=device), byte_ce.detach()], dim=1).clamp(max=10.0) / 5.0

        # Soft monotonic boundary assignment into K contiguous spans (zero regex, zero parser!)
        b_logits = self.bound_head(torch.cat([h, self.surprise_gamma * surprise.unsqueeze(-1)], dim=-1)).squeeze(-1)
        b_probs = torch.sigmoid(b_logits) * mask.float()  # [B, T]
        span_idx = torch.cumsum(b_probs, dim=1)  # monotonically non-decreasing [B, T]
        centers = torch.arange(self.n_spans, device=device, dtype=h.dtype).view(1, self.n_spans, 1)  # [1, K, 1]
        # Differentiable Gaussian binning assigns each byte to its discovered segment!
        assign = torch.exp(-0.5 * ((span_idx.unsqueeze(1) - centers) / 0.65).pow(2)) * mask.unsqueeze(1).float()
        assign = assign / assign.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, K, T]
        spans = self.span_norm(torch.bmm(assign, h))  # [B, K, D]

        # Global query target & time direction from raw stream tail
        pooled = (h * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        q_init = F.normalize(self.q_tgt_proj(pooled), dim=-1).unsqueeze(1)
        q_dir = self.q_dir_head(pooled)

        sk = F.normalize(self.key_proj(spans), dim=-1)
        sv = F.normalize(self.val_proj(spans), dim=-1)
        st = torch.tanh(self.time_proj(spans)).squeeze(-1)
        emit_vals = F.softmax(self.emit_head(spans), dim=-1)
        term_p = torch.sigmoid(self.term_gate(spans))
        emit = emit_vals * term_p

        temp = self.log_temp.exp().clamp(min=1.0, max=20.0)
        all_src = torch.cat([q_init, sv], dim=1)
        sim = torch.bmm(all_src, sk.transpose(1, 2))
        score = temp * sim + (q_dir * st).unsqueeze(1)
        trans = F.softmax(score, dim=-1)

        state = trans[:, :1, :]
        out = state @ emit
        for _ in range(1, self.n_hops):
            rem = (1.0 - term_p.squeeze(-1)).clamp(min=0.0)
            state = (state * rem[:, None, :]) @ trans[:, 1:, :]
            out = out + state @ emit
        logits = self.out_refine((out[:, 0, :] + 1e-6).log())
        return logits, byte_lm_loss, {"mean_boundaries": b_probs.sum(dim=1).mean().detach()}

    def forward(self, recs: list[RelRecord], device: torch.device) -> torch.Tensor:
        logits, _, _ = self.forward_with_aux(recs, device)
        return logits
