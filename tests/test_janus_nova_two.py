"""Unit & contract tests for JANUS NOVA TWO & scaled JANUS NOVA ONE (`S20 / S50 / S100`)."""

from __future__ import annotations

from anra_v5.palantiri import GauntletBridge
from gauntlet.ivil.diagnostics import audit_causal_future_mask
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.gauntlet_wiring import weight_digest
from janus_nova_two.nova_tests import run_gauntlet_nova_suite


def test_parameter_matching_across_s20_s50_s100() -> None:
    for tier, target in (("s20", 20_000_000), ("s50", 50_000_000), ("s100", 100_000_000)):
        m1 = JanusNovaOneScaledLM(get_tier_spec(tier, "nova1"))
        m2 = JanusNovaTwoModel(get_tier_spec(tier, "nova2"))
        p1, p2 = m1.parameter_count(), m2.parameter_count()
        assert abs(p1 - target) / target <= 0.05, f"{tier} nova1={p1}"
        assert abs(p2 - target) / target <= 0.05, f"{tier} nova2={p2}"
        assert abs(p2 - p1) / p1 <= 0.025, f"{tier} mismatch: nova1={p1}, nova2={p2}"


def test_strict_causal_zero_leakage_both_models() -> None:
    for cls, arch in ((JanusNovaOneScaledLM, "nova1"), (JanusNovaTwoModel, "nova2")):
        m = cls(get_tier_spec("pilot", arch))
        m.eval()
        res = audit_causal_future_mask(m, seq_len=24, vocab_size=120, device="cpu", seed=31)
        assert float(res.get("max_future_leak", 1.0)) <= 1e-6, f"{arch} leaked future: {res}"


def test_ablations_restore_weights_and_nova_suite_runs() -> None:
    m2 = JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))
    d0 = weight_digest(m2)
    out = run_gauntlet_nova_suite(m2, seed_base=995900, n_per_pillar=4)
    assert out["T6_weights_restored_exact"] is True
    assert weight_digest(m2) == d0
    assert "zero_ssm" in out["T6_ablation_deltas_pp"]
    assert "zero_kv_memory" in out["T6_ablation_deltas_pp"]


def test_sham_mode_matches_parameter_count() -> None:
    spec = get_tier_spec("pilot", "nova2")
    full = JanusNovaTwoModel(spec, sham_mode=False)
    sham = JanusNovaTwoModel(spec, sham_mode=True)
    assert full.parameter_count() == sham.parameter_count()
    _ = GauntletBridge
