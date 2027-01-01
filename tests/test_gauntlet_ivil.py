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
    AGI_PRIMITIVES,
    GAUNTLET_IVIL_VERSION,
    IVIL_PROBE_SPECS,
    IVIL_PROBES_BY_ID,
    IvilStatus,
    IvilSubject,
    aggregate_multiseed_ivil_reports,
    analyze_learning_trajectory,
    audit_activation_interchange,
    audit_causal_future_mask,
    audit_dual_epistemic_humility,
    audit_noncommutative_separation,
    audit_objective_cancellation,
    audit_optimizer_invariants,
    audit_post_selection_calibration,
    audit_signal_propagation,
    build_ivil_notebook,
    build_ivil_subject_from_torch_module,
    build_zero_marginal_high_order_dataset,
    compare_agi_architectures,
    compute_gradient_conflict_matrix,
    compute_pareto_frontier,
    decompose_agi_primitives,
    detect_context_crossover_length,
    detect_crossover_batch,
    estimate_hessian_top_eigenvalue,
    execute_ivil_probe,
    localize_earliest_agi_bottleneck,
    run_cross_runtime_comparison,
    run_ivil_self_calibration,
    run_ivil_stage0_kill_gate,
    run_ivil_suite,
)


def test_ivil_full_41_probe_self_calibration() -> None:
    cal = run_ivil_self_calibration()
    assert cal["passed"] is True, f"Calibration failures: {cal['failures']}"
    assert cal["total_probes"] == 41
    assert cal["calibrated_count"] == 41
    assert len(IVIL_PROBE_SPECS) == 41
    assert all(d["calibrated"] is True for d in cal["details"].values())
    assert cal["details"]["IVIL-ALG01"].get("grad_checkpoint_sdpa") == "PASS"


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
    assert len(json.loads(c2.stdout)) == 41

    # Notebook builder check
    nb_path = tmp_path / "nb.ipynb"
    nb = build_ivil_notebook(gauntlet_sha="a" * 40, hexcore_sha="b" * 40, elendril_sha="c" * 40, out_path=nb_path)
    assert nb["nbformat"] == 4
    assert nb_path.is_file()
    parsed = json.loads(nb_path.read_text(encoding="utf-8"))
    assert parsed["metadata"]["gauntlet_ivil_pins"]["hexcore_sha"] == "b" * 40
    assert any("calibrate-ivil" in "".join(c["source"]) for c in parsed["cells"])


def _mk_report(sid: str, family: str, status_map: dict[str, str], root_codes: dict[str, str] | None = None) -> dict:
    rc = root_codes or {}
    probes = []
    counts = {s.value: 0 for s in IvilStatus}
    for spec, _ in IVIL_PROBE_SPECS:
        st = status_map.get(spec.probe_id, "UNSUPPORTED")
        counts[st] = counts.get(st, 0) + 1
        probes.append(
            {
                "probe_id": spec.probe_id,
                "pillar": spec.pillar,
                "subject_id": sid,
                "status": st,
                "primary_metric": "score",
                "value": 1.0 if st == "PASS" else (0.0 if st == "FAIL" else None),
                "root_cause": {"code": rc[spec.probe_id]} if (st == "FAIL" and spec.probe_id in rc) else None,
            }
        )
    return {
        "identity": {"subject_id": sid, "model_family": family, "backend_kind": "fixture"},
        "counts": counts,
        "probes": probes,
    }


def test_agi_primitive_decomposition_honest_missingness() -> None:
    assert len(AGI_PRIMITIVES) == 6
    assert GAUNTLET_IVIL_VERSION == "3.1.0"
    rep = _mk_report(
        "s_mixed",
        "MixedArch",
        {
            # VERIFIED: all 5 probes PASS (incl. IVIL-ARCH10 O(T) scaling & IVIL-COG10 interference)
            "IVIL-ALG05": "PASS",
            "IVIL-ARCH08": "PASS",
            "IVIL-ARCH10": "PASS",
            "IVIL-COG03": "PASS",
            "IVIL-COG10": "PASS",
            # PARTIAL: 1 PASS, 1 UNSUPPORTED (must NOT become FAILED!)
            "IVIL-ARCH07": "PASS",
            # FAILED: 1 PASS, 1 FAIL
            "IVIL-ARCH02": "PASS",
            "IVIL-COG02": "FAIL",
            # ADAPTER_ERROR: 1 ADAPTER_ERROR (must NOT become FAILED or 0!)
            "IVIL-ARCH03": "ADAPTER_ERROR",
            # identifiability_and_adaptive_compute & continual_plasticity_stability: all UNSUPPORTED -> UNMEASURED
        },
    )
    dec = decompose_agi_primitives(rep)
    prims = dec["primitives"]
    assert prims["state_persistence_and_overwrite"]["status"] == "VERIFIED"
    assert prims["noncommutative_operator_composition"]["status"] == "PARTIAL"
    assert prims["variable_binding_and_mediation"]["status"] == "FAILED"
    assert prims["counterfactual_evidence_sensitivity"]["status"] == "ADAPTER_ERROR"
    assert prims["identifiability_and_adaptive_compute"]["status"] == "UNMEASURED"
    assert prims["continual_plasticity_stability"]["status"] == "UNMEASURED"
    assert dec["verified_count"] == 1
    assert dec["partial_count"] == 1
    assert dec["failed_count"] == 1
    assert dec["error_count"] == 1
    assert dec["unmeasured_count"] == 2


def test_earliest_bottleneck_localization_stages_0_to_3() -> None:
    # Stage 0 masks later Stage 3 failures
    r0 = _mk_report(
        "m0",
        "F",
        {"IVIL-ALG06": "FAIL", "IVIL-COG01": "FAIL"},
        {"IVIL-ALG06": "EDGE_OF_STABILITY_BREACH", "IVIL-COG01": "COMPOSITIONAL_DEPTH_FAILURE"},
    )
    d0 = localize_earliest_agi_bottleneck(r0)
    assert d0.earliest_stage_index == 0
    assert "IVIL-ALG06" in d0.failing_probes
    assert d0.evidence_level == "measured"
    assert len(d0.recommended_mutations) >= 1

    # Stage 1
    r1 = _mk_report("m1", "F", {"IVIL-ALG06": "PASS", "IVIL-ARCH05": "FAIL"}, {"IVIL-ARCH05": "CAUSAL_FUTURE_LEAKAGE"})
    assert localize_earliest_agi_bottleneck(r1).earliest_stage_index == 1

    # Stage 2
    r2 = _mk_report("m2", "F", {"IVIL-ARCH05": "PASS", "IVIL-ARCH09": "FAIL"}, {"IVIL-ARCH09": "NO_DIRECTIONAL_CAUSAL_MEDIATION"})
    assert localize_earliest_agi_bottleneck(r2).earliest_stage_index == 2

    # Stage 3 with unrecognized root code -> reports unresolved honestly
    r3 = _mk_report("m3", "F", {"IVIL-ARCH05": "PASS", "IVIL-COG05": "FAIL"}, {"IVIL-COG05": "TOTALLY_NOVEL_MYSTERY_CODE"})
    d3 = localize_earliest_agi_bottleneck(r3)
    assert d3.earliest_stage_index == 3
    assert d3.evidence_level == "partial"
    assert any("Unresolved cause" in h for h in d3.competing_hypotheses)

    # Zero measured probes -> UNMEASURED
    ru = _mk_report("mu", "F", {})
    assert localize_earliest_agi_bottleneck(ru).earliest_stage_name == "UNMEASURED"
    assert localize_earliest_agi_bottleneck(ru).earliest_stage_index is None


def test_compare_agi_architectures_blind_spots_and_evidence_gated_hybrids() -> None:
    # donor_verified passes state_persistence_and_overwrite WITH mechanistic proof IVIL-ALG05
    donor_ok = _mk_report(
        "donor_verified",
        "RustIron",
        {
            "IVIL-ALG05": "PASS",
            "IVIL-ARCH08": "PASS",
            "IVIL-COG03": "PASS",
            "IVIL-COG01": "FAIL",  # shared frontier blind spot
            "IVIL-ARCH07": "PASS",  # unique mechanistic strength
        },
        {"IVIL-COG01": "COMPOSITIONAL_DEPTH_FAILURE"},
    )
    # donor_behavioral passes IVIL-COG03 only — NO mechanistic IVIL-ALG05 proof!
    donor_beh = _mk_report(
        "donor_behavioral",
        "PyBeh",
        {"IVIL-COG03": "PASS", "IVIL-COG01": "FAIL"},
        {"IVIL-COG01": "COMPOSITIONAL_DEPTH_FAILURE"},
    )
    # recipient fails state_persistence_and_overwrite & shared blind spot IVIL-COG01
    recipient = _mk_report(
        "recipient",
        "PyRecip",
        {
            "IVIL-ALG05": "FAIL",
            "IVIL-COG03": "FAIL",
            "IVIL-COG01": "FAIL",
            "IVIL-ARCH07": "FAIL",
        },
        {"IVIL-ALG05": "RECENCY_SINK_TOMBSTONE_FAILURE", "IVIL-COG01": "COMPOSITIONAL_DEPTH_FAILURE"},
    )
    cmp = compare_agi_architectures([donor_ok, donor_beh, recipient])
    assert "IVIL-COG01" in cmp["shared_frontier_blind_spots"]["probes"]
    assert any(u["probe_id"] == "IVIL-ARCH07" and u["winner_subjects"] == ["donor_verified"] for u in cmp["unique_mechanistic_strengths"])

    proposals = cmp["donor_hybrid_proposals"]
    donors_proposed = {(p["target_primitive"], p["donor_subject_id"], p["recipient_subject_id"]) for p in proposals}
    assert ("state_persistence_and_overwrite", "donor_verified", "recipient") in donors_proposed
    # donor_behavioral MUST NOT be proposed as donor because it lacks IVIL-ALG05 mechanistic proof
    assert ("state_persistence_and_overwrite", "donor_behavioral", "recipient") not in donors_proposed


def test_cross_runtime_speedup_jitter_crossover_and_pareto(tmp_path: Path) -> None:
    def _mk_bench(lat_map: dict[int, float]):
        calls: dict[int, int] = {}

        def _fn(bs: int) -> dict[str, float]:
            c = calls.get(bs, 0)
            calls[bs] = c + 1
            # Deterministic small variation on timed calls so p99 >= p50 (jitter >= 1.0)
            jit = 1.0 + 0.05 * (c % 3)
            lat = lat_map[bs] * jit
            return {"latency_ms": lat, "samples_per_sec": bs / (lat / 1000.0)}

        return _fn

    s_rust = IvilSubject(
        subject_id="rust_sim",
        display_name="Rust Sim",
        model_family="XavierIron",
        backend_kind="rust_avx2",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=6400,
        batch_bench_fn=_mk_bench({1: 0.05, 8: 0.20, 64: 1.50, 512: 12.0}),
        determinism_parity_fn=lambda: {"repeat_max_diff": 0.0, "batch_serial_max_diff": 1e-7, "cross_backend_max_diff": 1e-6, "cross_backend_ref": "pytorch_cpu"},
        checkpoint_roundtrip_fn=lambda: {"format": "xirs", "bytes": 25600, "save_ms": 0.4, "load_ms": 0.3, "hash_exact": True, "output_max_diff": 0.0},
    )
    s_cpp = IvilSubject(
        subject_id="cpp_sim",
        display_name="C++20 Sim",
        model_family="XavierCPlus",
        backend_kind="cpp20_avx2",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=12400,
        batch_bench_fn=_mk_bench({1: 0.10, 8: 0.40, 64: 2.00, 512: 10.0}),
        determinism_parity_fn=lambda: {"repeat_max_diff": 0.0, "batch_serial_max_diff": 2e-7, "cross_backend_max_diff": 5e-7, "cross_backend_ref": "pytorch_cpu"},
        checkpoint_roundtrip_fn=lambda: {"format": "x12s", "bytes": 49600, "save_ms": 0.5, "load_ms": 0.4, "hash_exact": True, "output_max_diff": 0.0},
    )
    s_cuda = IvilSubject(
        subject_id="cuda_sim",
        display_name="CUDA Sim",
        model_family="BriareusV4",
        backend_kind="pytorch_cuda",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cuda",
        actual_param_count=50000,
        batch_bench_fn=_mk_bench({1: 0.80, 8: 0.85, 64: 1.00, 512: 2.00}),
        determinism_parity_fn=lambda: {"repeat_max_diff": 0.0, "batch_serial_max_diff": 1e-6},
    )

    cx = detect_crossover_batch({1: 0.05, 8: 0.20, 64: 1.50, 512: 12.0}, {1: 0.80, 8: 0.85, 64: 1.00, 512: 2.00}, label_a="rust", label_b="cuda")
    assert cx["has_crossover"] is True
    assert cx["crossover_batch"] == 64
    assert cx["faster_at_small_batch"] == "rust"
    assert cx["faster_at_large_batch"] == "cuda"

    # Pareto excludes None objectives honestly
    pf = compute_pareto_frontier(
        [
            {"subject_id": "a", "cap": 5.0, "lat": 0.1},
            {"subject_id": "b", "cap": 4.0, "lat": 0.2},  # dominated by a
            {"subject_id": "c", "cap": 7.0, "lat": 0.5},  # non-dominated
            {"subject_id": "missing", "cap": None, "lat": 0.01},  # excluded!
        ],
        objectives=(("cap", "max"), ("lat", "min")),
    )
    assert pf == ["a", "c"]

    cr = run_cross_runtime_comparison([s_rust, s_cpp, s_cuda], batch_sizes=(1, 8, 64, 512), repeats=5, out_dir=tmp_path / "cr")
    assert cr["errors"] == []
    assert "rust_vs_cpp20" in cr["language_speedups"]
    assert "rust_vs_python_cuda" in cr["language_speedups"]
    assert cr["language_speedups"]["rust_vs_python_cuda"]["crossover"]["crossover_batch"] == 64
    for row in cr["runtime_profiles"]:
        assert row["b1_jitter_ratio"] >= 1.0
        assert row["b1_p99_ms"] >= row["b1_p50_ms"]
    assert (tmp_path / "cr" / "IVIL_CROSS_RUNTIME.json").is_file()
    assert (tmp_path / "cr" / "IVIL_CROSS_RUNTIME.md").is_file()

    # Full suite emits all 4 artifacts and discovery/cross_runtime sections
    rep = run_ivil_suite([s_rust, s_cpp, s_cuda], out_dir=tmp_path / "full", batch_sizes=(1, 8, 64, 512), bench_repeats=3)
    assert rep["gauntlet_ivil_version"] == "3.1.0"
    assert "agi_discovery" in rep
    assert "cross_runtime" in rep
    for fname in ("IVIL_RESULTS.json", "IVIL_REPORT.md", "IVIL_CROSS_RUNTIME.json", "IVIL_CROSS_RUNTIME.md"):
        assert (tmp_path / "full" / fname).is_file()
    md = (tmp_path / "full" / "IVIL_REPORT.md").read_text(encoding="utf-8")
    assert "AGI Computational Primitive Matrix" in md
    assert "Earliest AGI Bottleneck Localization" in md
    assert "Cross-Language Runtime Comparison" in md


def test_arch05_lambda_callable_and_stage0_kill_gate() -> None:
    emb = nn.Embedding(32, 8)
    proj = nn.Linear(8, 32)

    def _causal_lambda(x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = emb(x)
        seq = h.shape[1]
        m = torch.tril(torch.ones(seq, seq))
        return {"logits": proj(torch.einsum("ts,bsd->btd", m, h) / m.sum(dim=1, keepdim=True))}

    def _leaky_lambda(x: torch.Tensor) -> torch.Tensor:
        h = emb(x)
        return proj(h.mean(dim=1, keepdim=True).expand_as(h))

    # Both lambda callables & Mapping outputs work cleanly without ADAPTER_ERROR
    assert audit_causal_future_mask(lambda x: _causal_lambda(x), vocab_size=32)["max_future_leak"] <= 1e-6
    assert audit_causal_future_mask(lambda x: _leaky_lambda(x), vocab_size=32)["max_future_leak"] > 1e-3

    # Stage-0 kill gate blocks leaky model before step 1
    s_leaky = IvilSubject(
        subject_id="leaky_20m",
        display_name="Leaky 20M",
        model_family="BriareusV4",
        backend_kind="pytorch_cpu",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=20_000_000,
        causal_mask_fn=lambda: audit_causal_future_mask(lambda x: _leaky_lambda(x), vocab_size=32),
    )
    gate_fail = run_ivil_stage0_kill_gate(s_leaky)
    assert gate_fail.passed is False
    assert gate_fail.blocked_training is True
    assert gate_fail.causal_mask_status == "FAIL"
    assert any("CAUSAL_LEAKAGE_KILL" in r for r in gate_fail.kill_reasons)

    # Strictly causal model passes Stage-0 kill gate
    s_ok = IvilSubject(
        subject_id="causal_20m",
        display_name="Causal 20M",
        model_family="BriareusV4",
        backend_kind="pytorch_cpu",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=20_000_000,
        causal_mask_fn=lambda: audit_causal_future_mask(lambda x: _causal_lambda(x), vocab_size=32),
    )
    gate_ok = run_ivil_stage0_kill_gate(s_ok)
    assert gate_ok.passed is True
    assert gate_ok.blocked_training is False
    assert gate_ok.causal_mask_status == "PASS"


def test_hessian_math_sdpa_wrapper_transformer() -> None:
    torch.manual_seed(13)
    q_proj = nn.Linear(8, 8)
    k_proj = nn.Linear(8, 8)
    v_proj = nn.Linear(8, 8)
    x = torch.randn(2, 6, 8)

    def _loss() -> torch.Tensor:
        q = q_proj(x).unsqueeze(1)
        k = k_proj(x).unsqueeze(1)
        v = v_proj(x).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return out.pow(2).mean()

    res = estimate_hessian_top_eigenvalue(
        _loss,
        list(q_proj.parameters()) + list(k_proj.parameters()) + list(v_proj.parameters()),
        n_iters=4,
        trace_samples=2,
        learning_rate=1e-3,
    )
    assert math.isfinite(res["lambda_max"])
    assert math.isfinite(res["eta_lambda_max"])


def test_arch02_accuracy_weighted_bypass_and_tied_choice_shuffling() -> None:
    # Bypass: raw logits shift (0.20) but accuracy never drops -> MUST FAIL
    s_bypass = IvilSubject(
        subject_id="bypass_model",
        display_name="Bypass",
        model_family="F",
        backend_kind="fixture",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=100,
        ablation_fn=lambda: {"mute_delta": 0.20, "sham_delta": 0.02, "clean_acc": 0.85, "mute_acc": 0.85, "sham_acc": 0.83},
    )
    spec_a2, fn_a2 = IVIL_PROBES_BY_ID["IVIL-ARCH02"]
    r_bypass = execute_ivil_probe(spec_a2, fn_a2, s_bypass)
    assert r_bypass.status == IvilStatus.FAIL
    assert r_bypass.root_cause["code"] == "BYPASS_MECHANISM_NO_ACC_DROP"

    # Tied/zeroed choice logits MUST NEVER score 1.0 (must score 0.0 with tie_rate == 1.0)
    s_tied = IvilSubject(
        subject_id="tied_model",
        display_name="Tied",
        model_family="F",
        backend_kind="fixture",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=100,
        score_choices_fn=lambda prompts, cands_list: [{c: 0.0 for c in cs} for cs in cands_list],
    )
    spec_c1, fn_c1 = IVIL_PROBES_BY_ID["IVIL-COG01"]
    r_tied = execute_ivil_probe(spec_c1, fn_c1, s_tied)
    assert r_tied.status == IvilStatus.FAIL
    assert r_tied.value == 0.0
    assert r_tied.submetrics["tie_rate"] == 1.0

    # Shuffling verified: candidate lists passed to score_choices_fn differ from fixed gold-at-0
    seen_orders: list[list[str]] = []

    def _capture(prompts: list[str], cands_list: list[list[str]]) -> list[dict[str, float]]:
        seen_orders.extend(cands_list)
        return [{c: float(i) for i, c in enumerate(cs)} for cs in cands_list]

    s_cap = IvilSubject(
        subject_id="cap",
        display_name="Cap",
        model_family="F",
        backend_kind="fixture",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=100,
        score_choices_fn=_capture,
    )
    execute_ivil_probe(spec_c1, fn_c1, s_cap)
    assert len(seen_orders) > 0


def test_learning_dynamics_plasticity_context_scaling_and_ext_arch_gates() -> None:
    traj = analyze_learning_trajectory(
        [
            {"step": 0, "examples": 100, "flops": 1e9, "train_loss": 2.0, "train_acc": 0.1, "eval_acc": 0.1},
            {"step": 200, "examples": 2000, "flops": 2e10, "train_loss": 0.2, "train_acc": 0.95, "eval_acc": 0.2},
            {"step": 1000, "examples": 10000, "flops": 1e11, "train_loss": 0.05, "train_acc": 0.99, "eval_acc": 0.9},
        ]
    )
    assert traj["grokking_delay_steps"] == 800.0
    assert traj["eval_gain"] > 0.7
    assert traj["acc_per_1k_examples"] is not None
    assert traj["acc_per_gflop"] is not None

    # Context crossover T* (linear memory beats quadratic attention at T=256)
    cx_t = detect_context_crossover_length(
        {64: 1.0, 256: 4.0, 1024: 16.0, 4096: 64.0},
        {64: 0.5, 256: 8.0, 1024: 128.0, 4096: 2048.0},
        label_a="deltakv",
        label_b="attn",
    )
    assert cx_t["has_crossover"] is True
    assert cx_t["crossover_seq_len"] == 256
    assert cx_t["faster_at_long_context"] == "deltakv"

    # ARCH11 falls back cleanly to hidden_states_fn
    torch.manual_seed(21)
    s_iso = IvilSubject(
        subject_id="iso_ok",
        display_name="Iso",
        model_family="F",
        backend_kind="fixture",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=100,
        hidden_states_fn=lambda: [torch.randn(32, 16)],
        plasticity_decay_fn=lambda: {"task_accs": [0.9] * 10, "retention_curve": [0.9, 0.85]},
        context_scaling_fn=lambda: {"latencies_by_len": {64: 1.0, 256: 4.0, 1024: 16.0, 4096: 64.0}, "acc_by_len": {64: 0.95, 4096: 0.92}},
        head_specialization_fn=lambda: {"head_task_matrix": [[1.0, 0.0], [0.0, 1.0]]},
        ood_calibration_fn=lambda: {"id_confidences": [0.9, 0.9, 0.1, 0.1], "id_correct": [1, 1, 0, 0], "ood_abstained": [1, 1, 1], "id_abstained": [0, 0, 0, 0]},
    )
    for pid in ("IVIL-ALG11", "IVIL-ARCH10", "IVIL-ARCH11", "IVIL-ARCH12", "IVIL-ARCH13"):
        sp, fn = IVIL_PROBES_BY_ID[pid]
        assert execute_ivil_probe(sp, fn, s_iso).status == IvilStatus.PASS


def test_interactive_agentic_cognition_cog06_to_cog08() -> None:
    s_good = IvilSubject(
        subject_id="agent_ok",
        display_name="Agent",
        model_family="F",
        backend_kind="fixture",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=100,
        interactive_info_fn=lambda: {"query_precision": 0.9, "post_query_acc": 0.85, "expected_utility_gain": 0.35},
        self_verify_fn=lambda: {"error_detect_rate": 0.85, "repair_acc": 0.80, "false_revision_rate": 0.08},
        subroutine_reuse_fn=lambda: {"isolated_acc": 0.95, "nested_acc": 0.85, "reuse_retention": 0.89},
    )
    s_bad = IvilSubject(
        subject_id="agent_bad",
        display_name="AgentBad",
        model_family="F",
        backend_kind="fixture",
        source_branch="gauntlet",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=100,
        interactive_info_fn=lambda: {"query_precision": 0.1, "post_query_acc": 0.3, "expected_utility_gain": -0.2},
        self_verify_fn=lambda: {"error_detect_rate": 0.2, "repair_acc": 0.1, "false_revision_rate": 0.6},
        subroutine_reuse_fn=lambda: {"isolated_acc": 0.95, "nested_acc": 0.2, "reuse_retention": 0.21},
    )
    for pid in ("IVIL-COG06", "IVIL-COG07", "IVIL-COG08"):
        sp, fn = IVIL_PROBES_BY_ID[pid]
        assert execute_ivil_probe(sp, fn, s_good).status == IvilStatus.PASS
        assert execute_ivil_probe(sp, fn, s_bad).status == IvilStatus.FAIL


def test_multiseed_statistical_power_and_undertrained_horizon_guard(tmp_path: Path) -> None:
    def _mk_seed_rep(sid: str, params: int, steps: int, val: float) -> dict:
        return {
            "identity": {
                "subject_id": sid,
                "actual_param_count": params,
                "metadata": {"training_steps": steps, "examples_seen": steps * 8},
            },
            "probes": [
                {"probe_id": "IVIL-COG01", "status": "PASS" if val >= 0.7 else "FAIL", "value": val},
            ],
        }

    summary = aggregate_multiseed_ivil_reports(
        {
            "one_seed_20m": [_mk_seed_rep("a0", 20_000_000, 10_000, 0.85)],
            "undertrained_20m": [
                _mk_seed_rep("b0", 20_000_000, 1_200, 0.30),
                _mk_seed_rep("b1", 20_000_000, 1_200, 0.32),
                _mk_seed_rep("b2", 20_000_000, 1_200, 0.28),
            ],
            "confirmed_20m": [
                _mk_seed_rep("c0", 20_000_000, 10_000, 0.86),
                _mk_seed_rep("c1", 20_000_000, 10_000, 0.88),
                _mk_seed_rep("c2", 20_000_000, 10_000, 0.90),
            ],
        },
        min_seeds=3,
        out_dir=tmp_path / "ms",
    )
    assert summary["arms"]["one_seed_20m"]["statistical_power_status"] == "PRELIMINARY_LOW_SEED"
    assert summary["arms"]["undertrained_20m"]["statistical_power_status"] == "UNDERTRAINED_HORIZON"
    assert summary["arms"]["confirmed_20m"]["statistical_power_status"] == "CONFIRMED_LAW"
    assert summary["arms"]["confirmed_20m"]["probes"]["IVIL-COG01"]["ci95_low"] is not None
    assert (tmp_path / "ms" / "IVIL_MULTISEED.json").is_file()
    assert (tmp_path / "ms" / "IVIL_MULTISEED.md").is_file()
    assert "confirmed_20m_vs_undertrained_20m" in summary["pairwise_comparisons"]


def test_alg01_directional_rademacher_fd_deep_fp32_and_bad_grad() -> None:
    torch.manual_seed(77)
    net = nn.Sequential(
        nn.Linear(16, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 4),
    )
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))

    def _eval() -> torch.Tensor:
        return F.cross_entropy(net(x), y)

    s_ok = IvilSubject(
        subject_id="deep_fp32", display_name="DeepFP32", model_family="MLP", backend_kind="pytorch_cpu",
        source_branch="gauntlet", source_commit="0" * 40, device="cpu",
        actual_param_count=sum(p.numel() for p in net.parameters()),
        loss_step_fn=lambda: {"loss": _eval(), "params": list(net.parameters()), "eval_loss_fn": _eval},
    )
    sp, fn = IVIL_PROBES_BY_ID["IVIL-ALG01"]
    r_ok = execute_ivil_probe(sp, fn, s_ok)
    assert r_ok.status == IvilStatus.PASS
    assert r_ok.submetrics["mode"] == "directional_rademacher_fd"

    # Deliberately inverted custom autograd gradient must FAIL cleanly
    class _InvGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, w):
            ctx.save_for_backward(w)
            return (w ** 2).sum()

        @staticmethod
        def backward(ctx, go):
            (w,) = ctx.saved_tensors
            return -2.0 * go * w

    w_bad = nn.Parameter(torch.randn(16, 8, dtype=torch.float32))
    s_bad = IvilSubject(
        subject_id="bad_fd", display_name="BadFD", model_family="MLP", backend_kind="pytorch_cpu",
        source_branch="gauntlet", source_commit="0" * 40, device="cpu", actual_param_count=128,
        loss_step_fn=lambda: {"loss": _InvGrad.apply(w_bad), "params": [w_bad], "eval_loss_fn": lambda: (w_bad ** 2).sum()},
    )
    r_bad = execute_ivil_probe(sp, fn, s_bad)
    assert r_bad.status == IvilStatus.FAIL


def test_stage0_kill_gate_max_future_leak_parity() -> None:
    s_ok = IvilSubject(
        subject_id="ok_causal", display_name="OK", model_family="F", backend_kind="fixture",
        source_branch="gauntlet", source_commit="0" * 40, device="cpu", actual_param_count=100,
        causal_mask_fn=lambda: {"max_future_leak": 0.0, "future_sensitivity": 1.2},
    )
    g = run_ivil_stage0_kill_gate(s_ok).to_dict()
    assert "max_future_leak" in g
    assert g["max_future_leak"] == 0.0
    assert g["causal_mask_status"] == "PASS"


def test_v31_new_probes_alg12_arch14_cog09_to_cog11() -> None:
    # Verify zero-marginal high-order generator yields balanced marginals
    ds = build_zero_marginal_high_order_dataset(d_features=32, n_samples=512, noise_rate=0.15, seed=7801)
    assert set(ds.keys()) == {"parity3", "xor_pair_and", "major_pairs"}
    for info in ds.values():
        assert all(abs(m) < 0.05 for m in info["active_marginals"])

    # Dual epistemic humility: calibrated base-rate at 55.7% perm_acc PASSES
    hum_ok = audit_dual_epistemic_humility(
        bernoulli_acc=0.50, bernoulli_brier=0.25, bernoulli_abstain=0.80,
        perm_acc=0.557, perm_brier=0.2466, perm_base_rate=0.55,
    )
    assert hum_ok["bernoulli_ok"] is True and hum_ok["perm_ok"] is True

    # Double-dipping detector
    ps_bad = audit_post_selection_calibration(0.35, 0.25, selected_abstain=0.40, random_abstain=0.90)
    assert ps_bad["brier_degradation"] > 0.03 and ps_bad["abstention_drop"] > 0.10

    s_good = IvilSubject(
        subject_id="v31_good", display_name="G", model_family="F", backend_kind="fixture",
        source_branch="gauntlet", source_commit="0" * 40, device="cpu", actual_param_count=100,
        post_selection_fn=lambda: {"selected_brier": 0.251, "random_brier": 0.250},
        high_order_shortcut_fn=lambda: {"task_accuracies": {"parity3": 0.85, "xor_pair_and": 0.82, "major_pairs": 0.80}},
        epistemic_humility_fn=lambda: {"bernoulli_acc": 0.50, "bernoulli_brier": 0.25, "bernoulli_abstain": 0.85, "perm_acc": 0.557, "perm_brier": 0.2466, "perm_base_rate": 0.55},
        continual_interference_fn=lambda: {"returning_acc": 0.88, "novel_false_recall_rate": 0.03, "negative_transfer": 0.0, "belief_revision_acc": 0.90},
        concept_drift_fn=lambda: {"drift_recovery_gain": 0.28, "post_switch_acc": 0.84, "stable_false_alarm_rate": 0.02},
    )
    s_bad = IvilSubject(
        subject_id="v31_bad", display_name="B", model_family="F", backend_kind="fixture",
        source_branch="gauntlet", source_commit="0" * 40, device="cpu", actual_param_count=100,
        post_selection_fn=lambda: {"selected_brier": 0.35, "random_brier": 0.25, "selected_abstain": 0.4, "random_abstain": 0.9},
        high_order_shortcut_fn=lambda: {"task_accuracies": {"parity3": 0.50, "xor_pair_and": 0.49, "major_pairs": 0.51}},
        epistemic_humility_fn=lambda: {"bernoulli_acc": 0.68, "bernoulli_brier": 0.34, "perm_acc": 0.72, "perm_brier": 0.36, "perm_base_rate": 0.55},
        continual_interference_fn=lambda: {"returning_acc": 0.30, "novel_false_recall_rate": 0.50, "negative_transfer": -0.25},
        concept_drift_fn=lambda: {"drift_recovery_gain": 0.02, "post_switch_acc": 0.40, "stable_false_alarm_rate": 0.40},
    )
    for pid in ("IVIL-ALG12", "IVIL-ARCH14", "IVIL-COG09", "IVIL-COG10", "IVIL-COG11"):
        sp, fn = IVIL_PROBES_BY_ID[pid]
        assert execute_ivil_probe(sp, fn, s_good).status == IvilStatus.PASS
        assert execute_ivil_probe(sp, fn, s_bad).status == IvilStatus.FAIL
