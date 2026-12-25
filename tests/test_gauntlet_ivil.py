"""Comprehensive tests for GAUNTLET IVIL (28/28 calibration, math diagnostics, CLI & notebook)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gauntlet.ivil import (
    IVIL_PROBE_SPECS,
    IvilStatus,
    audit_activation_interchange,
    audit_causal_future_mask,
    audit_noncommutative_separation,
    audit_objective_cancellation,
    audit_optimizer_invariants,
    audit_signal_propagation,
    build_ivil_notebook,
    build_ivil_subject_from_torch_module,
    compute_gradient_conflict_matrix,
    estimate_hessian_top_eigenvalue,
    run_ivil_self_calibration,
    run_ivil_suite,
)


def test_ivil_full_28_probe_self_calibration() -> None:
    cal = run_ivil_self_calibration()
    assert cal["passed"] is True, f"Calibration failures: {cal['failures']}"
    assert cal["total_probes"] == 28
    assert cal["calibrated_count"] == 28
    assert len(IVIL_PROBE_SPECS) == 28
    assert all(d["calibrated"] is True for d in cal["details"].values())


def test_ivil_zero_top_level_experiment_or_research_imports() -> None:
    ivil_dir = Path("gauntlet/ivil")
    bad = []
    for p in ivil_dir.rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(("experiments", "research")):
                    bad.append((str(p), node.module))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("experiments", "research")):
                        bad.append((str(p), alias.name))
    assert bad == [], f"Forbidden top-level imports in gauntlet/ivil: {bad}"


def test_hessian_top_eigenvalue_exact_quadratic() -> None:
    # f(w) = 0.5 * (10*w0^2 + 2*w1^2 + 0.5*w2^2) -> exact lambda_max = 10.0, trace = 12.5
    w = nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    coeffs = torch.tensor([10.0, 2.0, 0.5], dtype=torch.float64)
    res = estimate_hessian_top_eigenvalue(
        lambda: 0.5 * (coeffs * w.square()).sum(),
        [w],
        n_iters=40,
        seed=7,
        learning_rate=0.05,
        trace_samples=16,
    )
    assert math.isclose(res["lambda_max"], 10.0, rel_tol=1e-2)
    assert math.isclose(res["eta_lambda_max"], 0.5, rel_tol=1e-2)
    assert math.isclose(res["edge_of_stability_lr_bound"], 0.2, rel_tol=1e-2)
    assert res["converged"] is True


def test_gradient_conflict_matrix_aligned_vs_opposing() -> None:
    w = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    aligned = compute_gradient_conflict_matrix({"a": (w * 2.0).sum(), "b": (w * 3.0).sum()}, [w])
    assert math.isclose(aligned["min_cosine"], 1.0, abs_tol=1e-5)
    assert aligned["conflict_fraction"] == 0.0

    opposing = compute_gradient_conflict_matrix({"a": w.sum(), "b": (-w).sum()}, [w])
    assert math.isclose(opposing["min_cosine"], -1.0, abs_tol=1e-5)
    assert opposing["conflict_fraction"] == 1.0


def test_optimizer_invariants_clean_vs_wd_leak() -> None:
    def _make():
        torch.manual_seed(99)
        m = nn.Linear(4, 2)
        x = torch.randn(32, 4)
        y = (x[:, 0] > 0).long()
        return m, lambda a, b: F.cross_entropy(m(x[a:b]), y[a:b])

    clean = audit_optimizer_invariants(_make, lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0))
    assert clean["accum_max_diff"] < 1e-5
    assert clean["zero_grad_wd_drift"] == 0.0
    assert clean["scale_step_cosine"] > 0.99

    leaky = audit_optimizer_invariants(_make, lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.5))
    assert leaky["zero_grad_wd_drift"] > 1e-5


def test_objective_cancellation_n08_detector() -> None:
    w = nn.Parameter(torch.tensor([1.0, -1.0, 0.5, 2.0]))
    losses = torch.tensor([0.2, 0.8, 0.4, 1.0])

    # Cancels because uniform scalar factor divides out identically!
    def _canceling(ws):
        wt = torch.tensor(list(ws))
        return (wt.sum() * (w * losses).sum()) / wt.sum()

    c_res = audit_objective_cancellation(_canceling, [w], targets=[0, 0, 0, 0])
    assert c_res["cancels_after_norm"] is True
    assert c_res["target_entropy"] == 0.0

    # Does NOT cancel because weights genuinely reweight distinct examples
    def _good(ws):
        wt = torch.tensor(list(ws))
        return ((w * losses) * wt).sum() / wt.sum()

    g_res = audit_objective_cancellation(_good, [w], targets=[0, 1, 0, 1])
    assert g_res["cancels_after_norm"] is False
    assert g_res["weight_grad_cosine"] < 0.99
    assert g_res["target_entropy"] > 0.5


def test_causal_mask_signal_prop_noncomm_and_interchange() -> None:
    class _CausalNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)
            self.proj = nn.Linear(16, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.emb(x)
            seq = h.shape[1]
            mask = torch.tril(torch.ones(seq, seq, device=h.device))
            ctx = torch.einsum("ts,bsd->btd", mask, h) / mask.sum(dim=1, keepdim=True)
            return self.proj(ctx)

    class _LeakyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)
            self.proj = nn.Linear(16, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.emb(x)
            return self.proj(h.mean(dim=1, keepdim=True).expand_as(h))

    assert audit_causal_future_mask(_CausalNet())["max_future_leak"] <= 1e-6
    assert audit_causal_future_mask(_LeakyNet())["max_future_leak"] > 1e-3

    # Signal propagation (well-behaved vs exploding)
    h0 = torch.randn(8, 16, requires_grad=True)
    h1 = h0 * 1.1
    h2 = h1 * 1.1
    sp_ok = audit_signal_propagation([h0, h1, h2], h2.pow(2).mean(), [h0, h2])
    assert 0.5 <= sp_ok["max_fwd_ratio"] <= 2.0

    # Non-commutative separation
    enc_order = lambda seq: torch.tensor([seq[0] * 3.0 + seq[1], seq[1] * 2.0 - seq[0]])
    enc_bag = lambda seq: torch.tensor([float(seq[0] + seq[1]), float(seq[0] + seq[1])])
    assert audit_noncommutative_separation(enc_order, [((1, 2), (2, 1))])["mean_rel_sep"] > 0.1
    assert audit_noncommutative_separation(enc_bag, [((1, 2), (2, 1))])["mean_rel_sep"] < 1e-6

    # Directional activation interchange
    clean_a = torch.tensor([[5.0, -5.0]])
    clean_b = torch.tensor([[-5.0, 5.0]])
    patched_good = torch.tensor([[-4.0, 4.0]])
    patched_bad = torch.tensor([[4.5, -4.5]])
    assert audit_activation_interchange(clean_a, clean_b, patched_good, [0], [1])["mediation_score"] > 0.8
    assert audit_activation_interchange(clean_a, clean_b, patched_bad, [0], [1])["mediation_score"] < 0.2


def test_build_subject_suite_report_cli_and_notebook(tmp_path: Path) -> None:
    torch.manual_seed(55)
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
    x = torch.randn(16, 8)
    y = torch.randint(0, 4, (16,))
    subj = build_ivil_subject_from_torch_module(
        subject_id="tiny_mlp",
        model=model,
        model_family="TinyMLP",
        loss_factory=lambda: (
            F.cross_entropy(model(x), y),
            {"ce": F.cross_entropy(model(x), y)},
            lambda: F.cross_entropy(model(x), y),
        ),
        sample_inputs=x,
        learning_rate=1e-2,
    )
    rep = run_ivil_suite([subj], out_dir=tmp_path / "ivil_out")
    assert rep["totals"]["ADAPTER_ERROR"] == 0
    assert rep["totals"]["PASS"] >= 5
    assert (tmp_path / "ivil_out" / "IVIL_RESULTS.json").is_file()
    assert (tmp_path / "ivil_out" / "IVIL_REPORT.md").is_file()
    assert any(p["probe_id"] == "IVIL-ALG06" and p["status"] == IvilStatus.PASS.value for p in rep["subjects"][0]["probes"])
    assert any(f["finding_id"] == "ALG-03-HESSIAN-STABILITY" for f in rep["findings"])

    # CLI checks
    c1 = subprocess.run([sys.executable, "-m", "gauntlet", "calibrate-ivil"], capture_output=True, text=True, check=True)
    assert json.loads(c1.stdout)["passed"] is True
    c2 = subprocess.run([sys.executable, "-m", "gauntlet", "ivil", "--list-probes"], capture_output=True, text=True, check=True)
    assert len(json.loads(c2.stdout)) == 28

    # Notebook builder check
    nb_path = tmp_path / "nb.ipynb"
    nb = build_ivil_notebook(gauntlet_sha="a" * 40, hexcore_sha="b" * 40, elendril_sha="c" * 40, out_path=nb_path)
    assert nb["nbformat"] == 4
    assert nb_path.is_file()
    parsed = json.loads(nb_path.read_text(encoding="utf-8"))
    assert parsed["metadata"]["gauntlet_ivil_pins"]["hexcore_sha"] == "b" * 40
    assert any("calibrate-ivil" in "".join(c["source"]) for c in parsed["cells"])
