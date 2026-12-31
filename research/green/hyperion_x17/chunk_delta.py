"""Exact Chunkwise WY-Factorized Gated Delta-State Memory (ZERO `solve_triangular`).

Recurrence convention (Gated DeltaNet with clean document-boundary reset):
    S_dec  = lam_t * S_{t-1}
    S_t    = S_dec + beta_t * (v_t - S_dec @ k_t) @ k_t^T
    y_t    = S_t @ q_t

Properties:
  - When `lam_t == 0` (e.g. `doc_reset` at a document boundary), `S_dec == 0` so
    `S_t = beta_t * v_t @ k_t^T` with ZERO cross-document leakage.
  - Intra-chunk unit lower-triangular inversion `(I + L)^{-1}` uses exact
    pure-matmul hybrid 8x8 nilpotent doubling + block-recursive Schur complement
    inversion, paired with exact 2-matmul analytic backward `dL = -tril(A^T dA A^T, -1)`
    (supporting higher-order `create_graph=True` Hessian-vector products):
    zero `torch.linalg.solve_triangular`, zero cuSOLVER, 100% thread-safe,
    Tensor-Core friendly, and numerically exact (`0.0` error) even when all keys
    are identical (`k_t == k_0`, `lam == 1`, `beta == 1`).
  - Matches sequential `delta_state_step` in outputs, final state, `doc_reset`,
    and autograd gradients to FP32 machine precision (`< 1e-5`).
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

_MASK_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(
    C: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (C, device)
    in_inf = torch.is_inference_mode_enabled()
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        return cached
    tril_inc = torch.ones((C, C), device=device, dtype=torch.bool).tril().unsqueeze(0)
    tril_strict = torch.ones((C, C), device=device, dtype=torch.bool).tril(-1).unsqueeze(0)
    eye8 = torch.eye(8, device=device, dtype=torch.float32).unsqueeze(0)
    neg_big = torch.tensor(-1000.0, device=device, dtype=torch.float32)
    zero_sc = torch.tensor(0.0, device=device, dtype=torch.float32)
    val = (tril_inc, tril_strict, eye8, neg_big, zero_sc)
    if not in_inf:
        _MASK_CACHE[key] = val
    return val


def _inv_strict_tril_pure_matmul(L: torch.Tensor, eye8: torch.Tensor | None = None) -> torch.Tensor:
    """Compute `(I + L)^{-1}` for strictly lower-triangular `L: [M, C, C]` via pure matmuls.

    Uses exact nilpotent doubling `(I - L)(I + L^2)(I + L^4)` on 8x8 diagonal blocks
    (max intermediate entry <= 35 even for all-ones L, zero precision loss!) followed
    by exact block-recursive Schur complements up to `C_pad = next_pow2(C)`.
    Runs inside `Function.forward` (no_grad) so in-place block assembly avoids `cat` copies.
    """
    M, C, _ = L.shape
    if C == 1:
        return torch.ones((M, 1, 1), device=L.device, dtype=L.dtype)

    C_pad = 1 << (C - 1).bit_length()
    if C_pad != C:
        L = F.pad(L, (0, C_pad - C, 0, C_pad - C))

    if C_pad <= 8:
        eye = torch.eye(C_pad, device=L.device, dtype=L.dtype).unsqueeze(0)
        A = eye - L
        if C_pad >= 4:
            L2 = torch.bmm(L, L)
            A = torch.bmm(A, eye + L2)
            if C_pad == 8:
                L4 = torch.bmm(L2, L2)
                A = torch.bmm(A, eye + L4)
        return A[:, :C, :C] if C_pad != C else A

    # Base 8x8 diagonal blocks: 4 batched bmm ops for ALL blocks in parallel
    nb8 = C_pad // 8
    I8 = eye8.to(dtype=L.dtype) if (eye8 is not None and eye8.device == L.device) else torch.eye(8, device=L.device, dtype=L.dtype).unsqueeze(0)
    L8 = torch.stack([L[:, 8 * i : 8 * (i + 1), 8 * i : 8 * (i + 1)] for i in range(nb8)], dim=1).reshape(M * nb8, 8, 8)
    L2 = torch.bmm(L8, L8)
    L4 = torch.bmm(L2, L2)
    inv8 = torch.bmm(torch.bmm(I8 - L8, I8 + L2), I8 + L4).view(M, nb8, 8, 8)

    # Assemble directly into single output buffer A (zero intermediate torch.cat allocations!)
    A = torch.zeros((M, C_pad, C_pad), device=L.device, dtype=L.dtype)
    for i in range(nb8):
        A[:, 8 * i : 8 * (i + 1), 8 * i : 8 * (i + 1)] = inv8[:, i]

    # Level 8 -> 16: all nb8//2 off-diagonal 8x8 blocks in parallel
    b16 = nb8 // 2
    inv11_8 = inv8[:, 0::2].reshape(M * b16, 8, 8)
    inv22_8 = inv8[:, 1::2].reshape(M * b16, 8, 8)
    M21_8 = torch.stack([L[:, (2 * b + 1) * 8 : (2 * b + 2) * 8, (2 * b) * 8 : (2 * b + 1) * 8] for b in range(b16)], dim=1).reshape(M * b16, 8, 8)
    inv21_8 = -torch.bmm(inv22_8, torch.bmm(M21_8, inv11_8)).view(M, b16, 8, 8)
    for b in range(b16):
        A[:, (2 * b + 1) * 8 : (2 * b + 2) * 8, (2 * b) * 8 : (2 * b + 1) * 8] = inv21_8[:, b]

    # Higher levels 16 -> 32 -> ... -> C_pad directly inside A
    m = 16
    while m < C_pad:
        B_m = C_pad // (2 * m)
        if B_m == 1:
            inv11 = A[:, 0:m, 0:m]
            inv22 = A[:, m : 2 * m, m : 2 * m]
            M21 = L[:, m : 2 * m, 0:m]
            A[:, m : 2 * m, 0:m] = -torch.bmm(inv22, torch.bmm(M21, inv11))
        else:
            inv11 = torch.stack([A[:, 2 * b * m : (2 * b + 1) * m, 2 * b * m : (2 * b + 1) * m] for b in range(B_m)], dim=1).reshape(M * B_m, m, m)
            inv22 = torch.stack([A[:, (2 * b + 1) * m : (2 * b + 2) * m, (2 * b + 1) * m : (2 * b + 2) * m] for b in range(B_m)], dim=1).reshape(M * B_m, m, m)
            M21 = torch.stack([L[:, (2 * b + 1) * m : (2 * b + 2) * m, 2 * b * m : (2 * b + 1) * m] for b in range(B_m)], dim=1).reshape(M * B_m, m, m)
            inv21 = -torch.bmm(inv22, torch.bmm(M21, inv11)).view(M, B_m, m, m)
            for b in range(B_m):
                A[:, (2 * b + 1) * m : (2 * b + 2) * m, 2 * b * m : (2 * b + 1) * m] = inv21[:, b]
        m *= 2

    return A[:, :C, :C].contiguous() if C_pad != C else A


class _UnitLowerTriangularInvFn(torch.autograd.Function):
    """Exact pure-matmul `(I + L)^{-1}` with 2-bmm analytic backward (HVP / double-backward safe)."""

    @staticmethod
    def forward(ctx: Any, L: torch.Tensor) -> torch.Tensor:
        _, _, eye8, _, _ = _get_chunk_masks(int(L.size(-1)), L.device)
        A = _inv_strict_tril_pure_matmul(L, eye8=eye8)
        ctx.save_for_backward(A)
        return A

    @staticmethod
    def backward(ctx: Any, grad_A: torch.Tensor) -> torch.Tensor:
        (A,) = ctx.saved_tensors
        At = A.transpose(-1, -2)
        return -torch.bmm(torch.bmm(At, grad_A), At).tril(-1)


def invert_unit_lower_triangular(mat: torch.Tensor) -> torch.Tensor:
    """Invert a batch of unit lower-triangular matrices `[..., C, C]` using pure matmuls.

    Takes `M = I + L` (unit diagonal, strictly upper entries zero) and returns `M^{-1}`
    without calling `torch.linalg.solve_triangular` or cuSOLVER.
    """
    if mat.ndim < 2 or mat.size(-1) != mat.size(-2):
        raise ValueError(f"Expected square matrices [..., C, C], got {tuple(mat.shape)}")
    C = int(mat.size(-1))
    if C == 1:
        return torch.ones_like(mat)
    orig_batch = mat.shape[:-2]
    N = int(mat[..., 0, 0].numel())
    L = mat.reshape(N, C, C).tril(-1)
    A = _UnitLowerTriangularInvFn.apply(L)
    return A.reshape(*orig_batch, C, C)


def delta_state_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
    *,
    doc_reset: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(1)-memory online gated delta-state recurrence step (FP32).

    Args:
        q: `[..., K]` query vector.
        k: `[..., K]` key vector.
        v: `[..., V]` value vector (typically `V == K`).
        lam: `[...]` or `[..., 1]` state decay factor (`0` resets cleanly).
        beta: `[...]` or `[..., 1]` write gate.
        state: Optional `[..., V, K]` prior state matrix `S_{t-1}`.
        doc_reset: Optional boolean mask `[...]` (True forces `lam = 0`).

    Returns:
        `(y_t, S_t)` with `y_t: [..., V]` and `S_t: [..., V, K]`.
    """
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q_f = q.float()
        k_f = k.float()
        v_f = v.float()
        lam_f = lam.float()
        beta_f = beta.float()

        if lam_f.ndim == q_f.ndim:
            lam_f = lam_f.squeeze(-1)
        if beta_f.ndim == q_f.ndim:
            beta_f = beta_f.squeeze(-1)
        if doc_reset is not None:
            rst = doc_reset.bool()
            if rst.ndim == q_f.ndim:
                rst = rst.squeeze(-1)
            lam_f = torch.where(rst, torch.zeros_like(lam_f), lam_f)

        K = q_f.size(-1)
        V = v_f.size(-1)
        if state is None:
            S_prev = torch.zeros(*q_f.shape[:-1], V, K, device=q_f.device, dtype=torch.float32)
        else:
            S_prev = state.float()

        S_dec = lam_f.unsqueeze(-1).unsqueeze(-1) * S_prev          # [..., V, K]
        pred = torch.matmul(S_dec, k_f.unsqueeze(-1)).squeeze(-1)   # [..., V]
        delta = beta_f.unsqueeze(-1) * (v_f - pred)                 # [..., V]
        S_new = S_dec + delta.unsqueeze(-1) * k_f.unsqueeze(-2)     # [..., V, K]
        y = torch.matmul(S_new, q_f.unsqueeze(-1)).squeeze(-1)      # [..., V]
        return y, S_new


def chunk_delta_read(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 32,
    init_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    doc_reset: torch.Tensor | None = None,
    allow_zero_decay: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise WY-factorized gated delta-state memory (ZERO `solve_triangular`).

    Args:
        query: `[..., T, K]` queries.
        key: `[..., T, K]` keys.
        value: `[..., T, V]` values (typically `V == K`).
        decay: `[..., T]` state decay factors `lam_t >= 0` (`0` resets state cleanly).
        beta: `[..., T]` write gates.
        chunk_size: Intra-chunk block size `C` (default 32).
        init_state: Optional `[..., V, K]` initial state `S_{-1}`.
        return_final_state: If True, returns `(y, S_final)`.
        doc_reset: Optional boolean mask `[..., T]` (True forces `decay = 0`).
        allow_zero_decay: If True (default), uses zero-safe segmented decay products so
            exact `decay == 0` resets have zero floating-point cancellation. Set False
            only when caller guarantees strictly positive `decay > 1e-12` everywhere.

    Returns:
        `y: [..., T, V]` (or `(y, S_final: [..., V, K])` when `return_final_state=True`).
    """
    if query.ndim < 2:
        raise ValueError(f"Expected query [..., T, K], got {tuple(query.shape)}")
    batch_shape = query.shape[:-2]
    T = int(query.size(-2))
    K = int(query.size(-1))
    V = int(value.size(-1))
    N = int(query[..., 0, 0].numel())

    with torch.amp.autocast(device_type=query.device.type, enabled=False):
        q = query.reshape(N, T, K).float()
        k = key.reshape(N, T, K).float()
        v = value.reshape(N, T, V).float()
        lam = decay.reshape(N, T).float()
        b = beta.reshape(N, T).float()
        if doc_reset is not None:
            lam = torch.where(doc_reset.reshape(N, T).bool(), torch.zeros_like(lam), lam)
            allow_zero_decay = True

        if T == 1:
            s0 = None if init_state is None else init_state.reshape(N, V, K).float()
            y1, s_fin = delta_state_step(q[:, 0], k[:, 0], v[:, 0], lam[:, 0], b[:, 0], s0)
            y_out = y1.unsqueeze(1).reshape(*batch_shape, 1, V)
            if return_final_state:
                return y_out, s_fin.reshape(*batch_shape, V, K)
            return y_out

        # Effective chunk size <= chunk_size (avoids excess padding on short T)
        C = max(2, int(chunk_size))
        if T < C:
            C = max(2, 1 << (T - 1).bit_length())
        Nc = (T + C - 1) // C
        T_pad = Nc * C
        pad_len = T_pad - T
        if pad_len > 0:
            # Pad with lam=1, beta=0, q=k=v=0 so S_final is preserved identically at t = T - 1!
            q = F.pad(q, (0, 0, 0, pad_len), value=0.0)
            k = F.pad(k, (0, 0, 0, pad_len), value=0.0)
            v = F.pad(v, (0, 0, 0, pad_len), value=0.0)
            lam = F.pad(lam, (0, pad_len), value=1.0)
            b = F.pad(b, (0, pad_len), value=0.0)

        dev = q.device
        M = N * Nc
        tril_inc, tril_strict, _, neg_big, zero_sc = _get_chunk_masks(C, dev)
        q_c = q.reshape(M, C, K)
        k_c = k.reshape(M, C, K)
        v_c = v.reshape(M, C, V)
        lam_c = lam.reshape(M, C)
        b_c = b.reshape(M, C)

        if allow_zero_decay:
            # Zero-safe segmented intra-chunk cumulative decay products (exact across lam == 0 resets!)
            is_zero = lam_c <= 1e-20
            lam_safe = torch.where(is_zero, torch.ones_like(lam_c), lam_c)
            g = lam_safe.log().cumsum(dim=-1)                                   # [M, C]
            seg = is_zero.to(torch.int32).cumsum(dim=-1)                        # [M, C]
            valid_inc = tril_inc & (seg.unsqueeze(-1) == seg.unsqueeze(-2))     # [M, C, C]
            gamma = torch.where(valid_inc, g.unsqueeze(-1) - g.unsqueeze(-2), neg_big).exp()
            gamma0 = torch.where(seg == 0, g, neg_big).exp()                    # [M, C]
        else:
            # Strictly positive decay fast path (skips int32 segment broadcast!)
            g = lam_c.clamp_min(1e-20).log().cumsum(dim=-1)                     # [M, C]
            gamma = torch.where(tril_inc, g.unsqueeze(-1) - g.unsqueeze(-2), neg_big).exp()
            gamma0 = g.exp()                                                    # [M, C]

        gamma_end = gamma0[:, -1].view(N, Nc)                                   # [N, Nc]
        gamma_tail = gamma[:, -1, :]                                            # [M, C]

        # Build strictly lower-triangular intra-chunk WY operator L and compute A = (I + L)^{-1}
        L = torch.where(tril_strict, gamma, zero_sc) * torch.bmm(k_c, k_c.transpose(-1, -2)) * b_c.unsqueeze(-1)
        A = _UnitLowerTriangularInvFn.apply(L)                                  # [M, C, C]
        QK_intra_m = gamma * torch.bmm(q_c, k_c.transpose(-1, -2))              # [M, C, C]

        # Fast path: single chunk with zero init_state and no final_state requested
        if Nc == 1 and init_state is None and not return_final_state:
            U_m = torch.bmm(A, b_c.unsqueeze(-1) * v_c)
            Y = torch.bmm(QK_intra_m, U_m)[:, :T, :]
            return Y.reshape(*batch_shape, T, V)

        # Fuse U and P into one batched matmul against A
        rhs_up = torch.cat([b_c.unsqueeze(-1) * v_c, (b_c * gamma0).unsqueeze(-1) * k_c], dim=-1)
        UP = torch.bmm(A, rhs_up)                                               # [M, C, V + K]
        U = UP[:, :, :V].view(N, Nc, C, V)
        P = UP[:, :, V:].view(N, Nc, C, K)
        Q_dec = (gamma0.unsqueeze(-1) * q_c).view(N, Nc, C, K)
        PQ_u = torch.cat([P, Q_dec], dim=2).unbind(dim=1)                       # Nc x [N, 2C, K]
        U_u = U.unbind(dim=1)
        Kt_u = (gamma_tail.unsqueeze(-1) * k_c).view(N, Nc, C, K).transpose(-1, -2).unbind(dim=1)
        ge_u = gamma_end.unsqueeze(-1).unsqueeze(-1).unbind(dim=1)

        # Inter-chunk recurrence on H = S^T of shape [N, K, V] (only O(T/C) steps!)
        W_chunks: list[torch.Tensor] = []
        Y_inter_chunks: list[torch.Tensor] = []
        if init_state is None:
            W_0 = U_u[0]
            W_chunks.append(W_0)
            Y_inter_chunks.append(torch.zeros_like(W_0))
            H = torch.bmm(Kt_u[0], W_0) if (Nc > 1 or return_final_state) else torch.zeros((N, K, V), device=dev, dtype=torch.float32)
            start_c = 1
        else:
            H = init_state.reshape(N, V, K).float().transpose(-1, -2).contiguous()
            start_c = 0

        for c in range(start_c, Nc):
            pq_h = torch.bmm(PQ_u[c], H)                                        # [N, 2C, V]
            W_c = U_u[c] - pq_h[:, :C, :]
            Y_inter_chunks.append(pq_h[:, C:, :])
            W_chunks.append(W_c)
            if (c + 1 < Nc) or return_final_state:
                H = ge_u[c] * H + torch.bmm(Kt_u[c], W_c)

        W_all = torch.stack(W_chunks, dim=1).reshape(M, C, V)
        Y_inter = torch.stack(Y_inter_chunks, dim=1)                            # [N, Nc, C, V]
        Y_intra = torch.bmm(QK_intra_m, W_all).view(N, Nc, C, V)
        Y = (Y_inter + Y_intra).reshape(N, T_pad, V)[:, :T, :]
        y_out = Y.reshape(*batch_shape, T, V)

        if return_final_state:
            s_fin = H.transpose(-1, -2).contiguous().reshape(*batch_shape, V, K)
            return y_out, s_fin
        return y_out


__all__ = [
    "invert_unit_lower_triangular",
    "delta_state_step",
    "chunk_delta_read",
]
