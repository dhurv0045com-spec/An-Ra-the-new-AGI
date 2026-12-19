"""Exact FP32-safe O(log T) parallel associative affine scan for multiplicative state cores."""
from __future__ import annotations

import torch


def _fp32_dev_type(tensor: torch.Tensor) -> str:
    return "cuda" if tensor.device.type == "cuda" and torch.cuda.is_available() else "cpu"


def sequential_affine_scan(
    A: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference O(T) recurrence h_t = A_t @ h_{t-1} + b_t computed strictly in FP32.

    Args:
        A: [..., T, d, d] transition matrices.
        b: [..., T, d] additive state injections.
        h0: Optional [..., d] initial state before t=0.
    Returns:
        states: [..., T, d] in A.dtype.
    """
    out_dtype = A.dtype
    with torch.amp.autocast(device_type=_fp32_dev_type(A), enabled=False):
        A_f = A.float()
        b_f = b.float()
        prefix_shape = A_f.shape[:-3]
        T, d = A_f.shape[-3], A_f.shape[-1]
        h = (
            torch.zeros((*prefix_shape, d), dtype=torch.float32, device=A_f.device)
            if h0 is None
            else h0.float()
        )
        outs = []
        for t in range(T):
            h = torch.einsum("...ij,...j->...i", A_f[..., t, :, :], h) + b_f[..., t, :]
            outs.append(h)
        stacked = torch.stack(outs, dim=-2)
    return stacked.to(out_dtype)


def associative_affine_scan(
    A: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hillis-Steele O(log2 T) parallel prefix scan for h_t = A_t h_{t-1} + b_t in FP32.

    Every element is a pair (M_t, v_t) composed under:
        (M2, v2) (*) (M1, v1) = (M2 @ M1, M2 @ v1 + v2).
    """
    T = A.shape[-3]
    if T == 0:
        return torch.empty_like(b)
    if T == 1:
        with torch.amp.autocast(device_type=_fp32_dev_type(A), enabled=False):
            A_f, b_f = A.float(), b.float()
            out = b_f if h0 is None else (torch.matmul(A_f[..., 0, :, :], h0.float().unsqueeze(-1)).squeeze(-1) + b_f[..., 0, :])
            if h0 is not None:
                out = out.unsqueeze(-2)
        return out.to(A.dtype)

    out_dtype = A.dtype
    with torch.amp.autocast(device_type=_fp32_dev_type(A), enabled=False):
        M = A.float().clone()
        v = b.float().clone()
        if h0 is not None:
            v0 = torch.matmul(M[..., 0, :, :], h0.float().unsqueeze(-1)).squeeze(-1) + v[..., 0, :]
            v = torch.cat([v0.unsqueeze(-2), v[..., 1:, :]], dim=-2)

        stride = 1
        while stride < T:
            M_prev = M[..., :-stride, :, :]
            v_prev = v[..., :-stride, :]
            M_curr = M[..., stride:, :, :]
            v_curr = v[..., stride:, :]

            M_new = torch.matmul(M_curr, M_prev)
            v_new = torch.matmul(M_curr, v_prev.unsqueeze(-1)).squeeze(-1) + v_curr

            M = torch.cat([M[..., :stride, :, :], M_new], dim=-3)
            v = torch.cat([v[..., :stride, :], v_new], dim=-2)
            stride *= 2
    return v.to(out_dtype)


def multiplicative_reset_scan(
    M: torch.Tensor,
    g: torch.Tensor,
    u: torch.Tensor,
    h0: torch.Tensor | None = None,
    use_parallel: bool = True,
) -> torch.Tensor:
    """Execute h_t = M_t @ ((1 - g_t) * h_{t-1} + g_t * u_t) via affine scan.

    Args:
        M: [B, H, T, d, d] operator sequence.
        g: [B, H, T, 1] reset/injection gate in [0, 1].
        u: [B, H, T, d] candidate state initialization vector.
        h0: Optional [B, H, d] initial state.
    """
    with torch.amp.autocast(device_type=_fp32_dev_type(M), enabled=False):
        M_f = M.float()
        g_f = g.float()
        u_f = u.float()
        A = (1.0 - g_f).unsqueeze(-1) * M_f
        b = g_f * torch.matmul(M_f, u_f.unsqueeze(-1)).squeeze(-1)
        fn = associative_affine_scan if use_parallel else sequential_affine_scan
        out = fn(A, b, h0=h0)
    return out.to(M.dtype)
