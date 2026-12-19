"""Test O(log T) parallel scan parity, all 8 operator geometries, and CE-25 spectral guard."""
from __future__ import annotations

import pytest
import torch

from research.neon_hexcore_program.core.geometries import (
    ALL_GEOMETRIES,
    ContractiveOperatorBank,
    certified_spectral_clip_,
    exact_spectral_norm,
    holder_spectral_upper_bound,
    verify_geometry_invariants,
)
from research.neon_hexcore_program.core.parallel_scan import (
    associative_affine_scan,
    multiplicative_reset_scan,
    sequential_affine_scan,
)


@pytest.mark.parametrize("seq_len", [1, 2, 7, 16, 33])
def test_parallel_affine_scan_forward_and_backward_parity(seq_len: int) -> None:
    gen = torch.Generator().manual_seed(100 + seq_len)
    A = (torch.randn(2, 3, seq_len, 4, 4, generator=gen) * 0.25).requires_grad_(True)
    b = torch.randn(2, 3, seq_len, 4, generator=gen, requires_grad=True)
    h0 = torch.randn(2, 3, 4, generator=gen, requires_grad=True)

    A_ref = A.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    h0_ref = h0.detach().clone().requires_grad_(True)

    y_par = associative_affine_scan(A, b, h0=h0)
    y_seq = sequential_affine_scan(A_ref, b_ref, h0=h0_ref)
    assert float((y_par - y_seq).abs().max().item()) < 1e-4

    w = torch.randn_like(y_par)
    (y_par * w).sum().backward()
    (y_seq * w).sum().backward()
    assert float((A.grad - A_ref.grad).abs().max().item()) < 1e-4
    assert float((b.grad - b_ref.grad).abs().max().item()) < 1e-4
    assert float((h0.grad - h0_ref.grad).abs().max().item()) < 1e-4


def test_multiplicative_reset_scan_parity() -> None:
    gen = torch.Generator().manual_seed(77)
    M = torch.softmax(torch.randn(2, 2, 12, 5, 5, generator=gen), dim=-2)
    g = torch.sigmoid(torch.randn(2, 2, 12, 1, generator=gen))
    u = torch.randn(2, 2, 12, 5, generator=gen)
    y_par = multiplicative_reset_scan(M, g, u, use_parallel=True)
    y_seq = multiplicative_reset_scan(M, g, u, use_parallel=False)
    assert float((y_par - y_seq).abs().max().item()) < 1e-4


@pytest.mark.parametrize("geometry", ALL_GEOMETRIES)
def test_all_8_geometries_maintain_invariants_and_gradient_flow(geometry: str) -> None:
    torch.manual_seed(7)
    bank = ContractiveOperatorBank(num_ops=4, num_heads=2, head_dim=6, geometry=geometry)
    ops = bank.effective_operators()
    assert ops.shape == (4, 2, 6, 6)
    ops.pow(2).sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0 for p in bank.parameters())
    bank.retract_()
    inv = verify_geometry_invariants(bank)
    assert inv["valid"], f"Geometry {geometry} invariant failed: {inv}"


def test_ce25_orthogonal_spike_caught_by_holder_svd_guard() -> None:
    w = torch.zeros(6, 6)
    w[0, 0], w[0, 1], w[1, 0], w[1, 1] = 5.0, -5.0, -5.0, 5.0
    # 1-vector orthogonality trap
    assert float((w.t() @ torch.ones(6)).norm().item()) < 1e-6
    assert abs(float(holder_spectral_upper_bound(w).item()) - 10.0) < 1e-4
    assert abs(float(exact_spectral_norm(w).item()) - 10.0) < 1e-4
    certified_spectral_clip_(w, max_norm=1.5)
    assert abs(float(exact_spectral_norm(w).item()) - 1.5) < 1e-4
