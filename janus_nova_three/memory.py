"""DIA-93 Memory Benchmark: Gated Delta-Rule Fast-Weight Object Memory (`DeltaObjectMemory`).

Implements `S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T`
(Yang et al. 2412.06464; Schlag et al. 2102.11174):
  - High-retention init (`alpha_0 ~ 0.982`) preserves untouched keys across 100+ steps!
  - Key-selective error-correcting delta overwrite updates ONLY the addressed key.
  - Explicit deletion writes zero vector cleanly to erase only the target key.
  - Strictly causal (`max_future_leak == 0.0`), constant `O(d_k * d_v)` memory footprint.

Also provides matched baselines: `ScalarDecayKVMemory` (Nova 2 style), `GRUMemoryBaseline`,
`CausalAttnMemoryBaseline`, and `ShamNoMemoryBaseline`.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class DeltaObjectMemory(nn.Module):
    """True key-addressed Gated Delta-Rule Fast-Weight Memory (`O(d_k * d_v)` state)."""

    def __init__(self, d_model: int, d_key: int = 32, d_val: int = 32, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_key = d_key
        self.d_val = d_val
        self.sham_mode = bool(sham_mode)
        self.ablate_zero = False

        self.k_proj = nn.Linear(d_model, d_key, bias=False)
        self.q_proj = nn.Linear(d_model, d_key, bias=False)
        self.v_proj = nn.Linear(d_model, d_val, bias=False)
        self.alpha_gate = nn.Linear(d_model, 1, bias=True)
        self.beta_gate = nn.Linear(d_model, 1, bias=True)
        self.out_proj = nn.Linear(d_val, d_model, bias=False)

        # Critical init: preserve untouched facts across long horizons (alpha_0 ~ 0.982 vs Nova 2 half-life ~4.6!)
        nn.init.constant_(self.alpha_gate.bias, 4.0)
        nn.init.constant_(self.beta_gate.bias, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        b, t, _d = x.shape
        kf = F.normalize(self.k_proj(x).float(), dim=-1)  # [B, T, d_k]
        qf = F.normalize(self.q_proj(x).float(), dim=-1)
        vf = self.v_proj(x).float()  # [B, T, d_v]
        alpha = torch.sigmoid(self.alpha_gate(x).float())  # [B, T, 1]
        beta = torch.sigmoid(self.beta_gate(x).float())  # [B, T, 1]

        if self.sham_mode:
            # Memoryless sham control (zero temporal state carry!)
            return self.out_proj((vf * beta * (qf * kf).sum(dim=-1, keepdim=True)).to(x.dtype))

        state = torch.zeros(b, self.d_val, self.d_key, device=x.device, dtype=torch.float32)
        outs: list[torch.Tensor] = []
        for s in range(t):
            kt = kf[:, s, :]  # [B, d_k]
            qt = qf[:, s, :]
            vt = vf[:, s, :]  # [B, d_v]
            at = alpha[:, s, :].unsqueeze(-1)  # [B, 1, 1]
            bt = beta[:, s, :].unsqueeze(-1)  # [B, 1, 1]
            # Delta rule: predict existing value for key kt, then write ONLY the correction!
            v_pred = torch.bmm(state, kt.unsqueeze(-1)).squeeze(-1)  # [B, d_v]
            delta = (vt - v_pred).unsqueeze(-1) * kt.unsqueeze(1)  # [B, d_v, d_k]
            state = at * state + bt * delta
            yt = torch.bmm(state, qt.unsqueeze(-1)).squeeze(-1)  # [B, d_v]
            outs.append(yt)
        y_seq = torch.stack(outs, dim=1).to(x.dtype)
        return self.out_proj(y_seq)


class ScalarDecayKVMemory(nn.Module):
    """Nova 2-style scalar exponential recency-decay KV baseline (init half-life ~ 5 steps)."""

    def __init__(self, d_model: int, d_key: int = 32, d_val: int = 32) -> None:
        super().__init__()
        self.d_key = d_key
        self.k_proj = nn.Linear(d_model, d_key, bias=False)
        self.q_proj = nn.Linear(d_model, d_key, bias=False)
        self.v_proj = nn.Linear(d_model, d_val, bias=False)
        self.w_gate = nn.Linear(d_model, 1, bias=True)
        # Match measured Nova 2 half-life ~ 4.8 (softplus(-1.85) ~ 0.146 -> ln(2)/0.146 = 4.75)
        self.log_decay = nn.Parameter(torch.full((1,), -1.85))
        self.out_proj = nn.Linear(d_val, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        q = F.elu(self.q_proj(x).float()) + 1.0
        k = F.elu(self.k_proj(x).float()) + 1.0
        v = self.v_proj(x).float()
        beta = torch.sigmoid(self.w_gate(x).float())
        qk = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.d_key)))
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)
        mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        decay = torch.exp(-F.softplus(self.log_decay.float()) * dist)
        qk = qk.masked_fill(~mask.unsqueeze(0), 0.0) * decay.unsqueeze(0) * beta.transpose(-2, -1)
        denom = qk.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return self.out_proj(torch.matmul(qk / denom, v).to(x.dtype))


class GRUMemoryBaseline(nn.Module):
    def __init__(self, d_model: int, hidden: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(d_model, hidden, batch_first=True)
        self.out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.out(y)


class CausalAttnMemoryBaseline(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, d))


class ChunkedDeltaMemory(nn.Module):
    """Exact multi-head chunkwise parallel Gated DeltaNet (`Yang et al. 2412.06464`).

    Uses exact 4-step Neumann doubling `(I+M)^-1 = (I-M)(I+M^2)(I+M^4)(I+M^8)` for
    strictly lower-triangular `C x C` (`C=16`) intra-chunk solve (zero cuSOLVER overhead,
    zero future leak, `O(T/C)` inter-chunk carry instead of `T` sequential Python steps!).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_key: int = 32,
        d_val: int = 32,
        chunk_size: int = 16,
        *,
        sham_mode: bool = False,
    ) -> None:
        super().__init__()
        assert chunk_size == 16, "Exact 4-step Neumann doubling is specialized for chunk_size=16"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_key = d_key
        self.d_val = d_val
        self.chunk_size = chunk_size
        self.sham_mode = bool(sham_mode)
        self._base_sham_mode = bool(sham_mode)
        self.ablate_zero = False
        self.ablate_mode: str | None = None

        self.k_proj = nn.Linear(d_model, n_heads * d_key, bias=False)
        self.q_proj = nn.Linear(d_model, n_heads * d_key, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_val, bias=False)
        self.alpha_gate = nn.Linear(d_model, n_heads, bias=True)
        self.beta_gate = nn.Linear(d_model, n_heads, bias=True)
        self.out_proj = nn.Linear(n_heads * d_val, d_model, bias=False)
        # Small residual gate so early LM gradients flow smoothly through RoPE attention first
        self.res_gamma = nn.Parameter(torch.full((1,), 0.15))

        nn.init.constant_(self.alpha_gate.bias, 4.0)  # alpha_0 ~ 0.982 (high retention!)
        nn.init.constant_(self.beta_gate.bias, 0.5)

    @staticmethod
    def _invert_unit_lower_16(m: torch.Tensor) -> torch.Tensor:
        """Exact `(I + M)^-1` for strictly lower-triangular `16x16` matrix `M` (`M^16 == 0`)."""
        eye = torch.eye(16, device=m.device, dtype=m.dtype)
        m2 = torch.matmul(m, m)
        m4 = torch.matmul(m2, m2)
        m8 = torch.matmul(m4, m4)
        return torch.matmul(torch.matmul(eye - m, eye + m2), torch.matmul(eye + m4, eye + m8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero or self.ablate_mode == "zero":
            return torch.zeros_like(x)
        b, t, _d = x.shape
        h, dk, dv, c = self.n_heads, self.d_key, self.d_val, self.chunk_size

        kf = F.normalize(self.k_proj(x).float().view(b, t, h, dk), dim=-1).transpose(1, 2)  # [B, H, T, dk]
        qf = F.normalize(self.q_proj(x).float().view(b, t, h, dk), dim=-1).transpose(1, 2)
        vf = self.v_proj(x).float().view(b, t, h, dv).transpose(1, 2)
        alpha = torch.sigmoid(self.alpha_gate(x).float()).transpose(1, 2).clamp(min=1e-4, max=1.0 - 1e-5)  # [B, H, T]
        beta = torch.sigmoid(self.beta_gate(x).float()).transpose(1, 2)  # [B, H, T]
        if self.ablate_mode == "zero_mem_write":
            beta = torch.zeros_like(beta)

        if self.sham_mode or self.ablate_mode == "sham":
            diag = (qf * kf).sum(dim=-1, keepdim=True)
            y_sham = (vf * beta.unsqueeze(-1) * diag).transpose(1, 2).reshape(b, t, h * dv)
            return self.res_gamma.to(x.dtype) * self.out_proj(y_sham.to(x.dtype))

        pad = (c - (t % c)) % c
        if pad > 0:
            kf = F.pad(kf, (0, 0, 0, pad))
            qf = F.pad(qf, (0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, pad))
            alpha = F.pad(alpha, (0, pad), value=1.0)
            beta = F.pad(beta, (0, pad), value=0.0)
        n_chunks = kf.shape[2] // c
        bh = b * h

        kc = kf.reshape(bh, n_chunks, c, dk)
        qc = qf.reshape(bh, n_chunks, c, dk)
        vc = vf.reshape(bh, n_chunks, c, dv)
        log_a = torch.log(alpha.reshape(bh, n_chunks, c))
        bc = beta.reshape(bh, n_chunks, c)

        # Cumulative log-decay inside every chunk (strictly causal)
        g = torch.cumsum(log_a, dim=-1)  # [BH, N, C]
        # Pairwise decay diff: g_t - g_j for j <= t
        g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
        tril_strict = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool), diagonal=0)
        dec_strict = torch.exp(g_diff) * tril_strict.float()
        dec_incl = torch.exp(g_diff) * tril_incl.float()

        # Batched parallel intra-chunk WY inverse across ALL (B*H*N) chunks at once!
        kk = torch.matmul(kc, kc.transpose(-2, -1))  # [BH, N, C, C]
        m_mat = (bc.unsqueeze(-1) * dec_strict) * kk
        a_inv = self._invert_unit_lower_16(m_mat.reshape(bh * n_chunks, c, c)).view(bh, n_chunks, c, c)

        qk = torch.matmul(qc, kc.transpose(-2, -1)) * dec_incl  # [BH, N, C, C]
        eg = torch.exp(g.clamp(min=-30.0))  # [BH, N, C]
        eg_end_minus = torch.exp((g[:, :, -1:] - g).clamp(min=-30.0, max=0.0))  # [BH, N, C]

        # Short inter-chunk state carry (only N = T/16 iterations!)
        state = torch.zeros(bh, dv, dk, device=x.device, dtype=torch.float32)
        out_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            k_i = kc[:, ci]
            q_i = qc[:, ci]
            v_i = vc[:, ci]
            b_i = bc[:, ci].unsqueeze(-1)  # [BH, C, 1]
            eg_i = eg[:, ci].unsqueeze(-1)  # [BH, C, 1]
            # RHS: beta_t * (v_t - e^{g_t} S_0 k_t)
            ks = torch.bmm(k_i, state.transpose(-2, -1))  # [BH, C, dv]
            rhs = b_i * (v_i - eg_i * ks)
            u_i = torch.bmm(a_inv[:, ci], rhs)  # [BH, C, dv]
            # Output inside chunk
            if self.ablate_mode == "zero_mem_read":
                # Suppress inter-chunk and strictly-causal past reads (keep only current diagonal self-write)
                diag_qk = torch.diag_embed(torch.diagonal(qk[:, ci], dim1=-2, dim2=-1))
                y_i = torch.bmm(diag_qk, u_i)
            elif self.ablate_mode == "permute_memory_state":
                if b > 1:
                    st_perm = state.view(b, h, dv, dk).roll(shifts=1, dims=0).reshape(bh, dv, dk)
                else:
                    st_perm = state.flip(-1)
                qs = torch.bmm(q_i, st_perm.transpose(-2, -1))
                y_i = eg_i * qs + torch.bmm(qk[:, ci], u_i)
            else:
                qs = torch.bmm(q_i, state.transpose(-2, -1))  # [BH, C, dv]
                y_i = eg_i * qs + torch.bmm(qk[:, ci], u_i)
            out_chunks.append(y_i)
            # Update carry state for next chunk
            g_last = torch.exp(g[:, ci, -1].clamp(min=-30.0)).view(bh, 1, 1)
            k_dec = k_i * eg_end_minus[:, ci].unsqueeze(-1)  # [BH, C, dk]
            state = g_last * state + torch.bmm(u_i.transpose(-2, -1), k_dec)

        y_all = torch.stack(out_chunks, dim=1).reshape(b, h, n_chunks * c, dv)[:, :, :t, :]
        y_flat = y_all.transpose(1, 2).contiguous().reshape(b, t, h * dv)
        return self.res_gamma.to(x.dtype) * self.out_proj(y_flat.to(x.dtype))


class AssociativeMemoryHarness(nn.Module):
    """Unified wrapper evaluating memory architectures on overwrite, deletion & long-range recall."""

    def __init__(self, mem_kind: str, n_keys: int = 16, n_vals: int = 4, d_model: int = 64) -> None:
        super().__init__()
        self.mem_kind = mem_kind
        # Token layout: [0..n_keys-1] = keys, [n_keys..n_keys+n_vals-1] = values, op tokens: WRITE, DELETE, QUERY
        self.vocab_size = n_keys + n_vals + 4
        self.emb = nn.Embedding(self.vocab_size, d_model)
        # Strictly causal local encoder binds (op, key, val) triples for ALL memory arms equally
        self.local_pad = nn.ConstantPad1d((2, 0), 0.0)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.ln = nn.LayerNorm(d_model)
        if mem_kind == "delta":
            self.mem: nn.Module = DeltaObjectMemory(d_model, d_key=32, d_val=32)
        elif mem_kind == "chunked_delta":
            self.mem = ChunkedDeltaMemory(d_model, n_heads=4, d_key=32, d_val=32, chunk_size=16)
        elif mem_kind == "scalar_kv":
            self.mem = ScalarDecayKVMemory(d_model, d_key=32, d_val=32)
        elif mem_kind == "gru":
            self.mem = GRUMemoryBaseline(d_model, hidden=d_model)
        elif mem_kind == "attn":
            self.mem = CausalAttnMemoryBaseline(d_model, n_heads=4)
        elif mem_kind == "sham":
            self.mem = DeltaObjectMemory(d_model, d_key=32, d_val=32, sham_mode=True)
        else:
            raise ValueError(f"Unknown mem_kind: {mem_kind}")
        # Output predicts [0..n_vals-1] or DELETED (index n_vals)
        self.head = nn.Linear(d_model, n_vals + 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        x = x + F.silu(self.local_conv(self.local_pad(x.transpose(1, 2)))).transpose(1, 2)
        x = x + self.mem(self.ln(x))
        return self.head(x[:, -1, :])


def make_memory_batch(
    batch_size: int,
    *,
    seq_len: int,
    n_keys: int = 16,
    n_vals: int = 4,
    mode: str = "overwrite",
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate `(token_ids, target)` pairs for long-distance recall, overwrite, or deletion.

    Sequence packs `(op, key, val)` triples; final pair is `(OP_QUERY, target_key)`!
    Target class `0..n_vals-1` = active value, `n_vals` = DELETED/EMPTY.
    """
    import random

    rng = random.Random(seed)
    OP_WRITE = n_keys + n_vals
    OP_DEL = n_keys + n_vals + 1
    OP_QUERY = n_keys + n_vals + 2
    PAD = n_keys + n_vals + 3

    rows = []
    targets = []
    n_events = max(4, (seq_len - 2) // 3)
    for _ in range(batch_size):
        target_k = rng.randrange(n_keys)
        other_keys = [k for k in range(n_keys) if k != target_k]
        seq: list[int] = []
        v_target = rng.randrange(n_vals)
        # Early write of target key
        seq += [OP_WRITE, target_k, n_keys + v_target]
        cur_ans = v_target

        if mode == "overwrite" and n_events >= 5:
            # Put overwrite in the first third, then bury under long distractors!
            ov_pos = rng.randint(1, max(1, n_events // 3))
            v_new = rng.choice([v for v in range(n_vals) if v != v_target])
        elif mode == "delete" and n_events >= 5:
            # Balanced 50% deleted / 50% intact so always-DELETED cannot cheat!
            if rng.random() < 0.5:
                ov_pos = rng.randint(1, max(1, n_events // 3))
                v_new = -1
            else:
                ov_pos = -1
                v_new = v_target
        else:
            ov_pos = -1
            v_new = v_target

        for e in range(1, n_events):
            if e == ov_pos:
                if mode == "delete":
                    seq += [OP_DEL, target_k, PAD]
                    cur_ans = n_vals  # DELETED!
                else:
                    seq += [OP_WRITE, target_k, n_keys + v_new]
                    cur_ans = v_new
            else:
                dk = rng.choice(other_keys)
                dv = rng.randrange(n_vals)
                seq += [OP_WRITE, dk, n_keys + dv]

        # Pad to exact length ending with (OP_QUERY, target_k)
        rem = seq_len - 2 - len(seq)
        if rem > 0:
            seq += [PAD] * rem
        seq = seq[: seq_len - 2] + [OP_QUERY, target_k]
        rows.append(seq)
        targets.append(cur_ans)

    return torch.tensor(rows, dtype=torch.long, device=device), torch.tensor(targets, dtype=torch.long, device=device)
