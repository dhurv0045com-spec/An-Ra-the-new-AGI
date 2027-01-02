"""Integration tests connecting Palantiri Level-9 GauntletBridge, doctor & CLI to GAUNTLET IVIL v3.0.0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from anra_v5.palantiri import GauntletBridge, Palantiri, planthir_doctor
from anra_v5.planthir.__main__ import main as planthir_cli_main


class _TinyCausalNet(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width)
        self.head = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.proj(x)))


def test_bridge_discover_and_calibrate_ivil() -> None:
    disc = GauntletBridge.discover_ivil_probes()
    assert disc["schema"] == "anra-planthir-gauntlet-ivil-discovery-v1"
    assert disc["gauntlet_ivil_version"] == "3.1.0"
    assert disc["total_probes"] == 41
    assert disc["matched_count"] == 41
    assert len(disc["agi_primitives"]) == 6

    alg_only = GauntletBridge.discover_ivil_probes(category="algorithm")
    assert alg_only["matched_count"] == 12
    assert all(p["pillar"].lower() == "algorithm" for p in alg_only["probes"])

    cal = GauntletBridge.calibrate_ivil()
    assert cal["passed"] is True
    assert cal["total_probes"] == 41


def test_bridge_run_ivil_discovery_artifacts_and_routing_honesty(tmp_path: Path) -> None:
    from gauntlet.ivil import build_ivil_subject_from_torch_module

    torch.manual_seed(7)
    model = _TinyCausalNet(width=8)
    x = torch.randn(4, 8)

    def _loss_factory():
        loss = model(x).pow(2).mean()
        return loss, {"mse": loss}, lambda inp: model(inp).pow(2).mean()

    subj = build_ivil_subject_from_torch_module(
        subject_id="tiny_palantiri_arm",
        model=model,
        model_family="TinyCausalNet",
        loss_factory=_loss_factory,
        sample_inputs=x,
        learning_rate=3e-4,
    )

    out_dir = tmp_path / "ivil_out"
    report = GauntletBridge.run_ivil_discovery(
        [subj],
        probe_ids=("IVIL-ALG01", "IVIL-ARCH05", "IVIL-INFRA02"),
        out_dir=out_dir,
        run_cross_runtime=True,
        batch_sizes=(1, 4),
        bench_repeats=1,
    )

    assert report["gauntlet_ivil_version"] == "3.1.0"
    routing = report["routing_summary"]
    assert routing["schema"] == "anra-planthir-ivil-routing-v1"
    assert "totals" in routing
    assert routing["has_adapter_error"] == bool(routing["adapter_errors"])
    assert "tiny_palantiri_arm" in routing["bottlenecks_by_subject"]
    assert isinstance(routing["shared_frontier_blind_spots"], dict)
    assert isinstance(routing["donor_hybrid_proposals"], list)

    # All 4 output artifacts written and recorded in routing_summary.artifact_files
    for name in ("IVIL_RESULTS.json", "IVIL_REPORT.md", "IVIL_CROSS_RUNTIME.json", "IVIL_CROSS_RUNTIME.md"):
        assert (out_dir / name).is_file(), f"Missing expected IVIL artifact: {name}"
    assert set(routing["artifact_files"].keys()) >= {"json", "md", "cross_runtime_json", "cross_runtime_md"}

    # Honesty invariant: UNMEASURED primitives stay UNMEASURED (never coerced to 0.0 or FAILED)
    prims = report["agi_discovery"]["primitive_profiles"]["tiny_palantiri_arm"]["primitives"]
    assert any(p["status"] == "UNMEASURED" for p in prims.values())
    for p in prims.values():
        if p["status"] == "UNMEASURED":
            assert p.get("score") is None


def test_doctor_and_cli_expose_ivil_v3(capsys) -> None:
    doc = planthir_doctor()
    assert doc["green_signal"] is True
    assert doc["status"] == "GREEN_SIGNAL"
    assert doc["platform_level"] == 10
    gi = doc["checks"]["gauntlet_integration"]
    assert gi["ivil_available"] is True
    assert gi["gauntlet_ivil_version"] == "3.1.0"
    assert gi["ivil_probes"] == 41

    capsys.readouterr()
    rc = planthir_cli_main(["gauntlet-ivil-discover"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_probes"] == 41
    assert out["gauntlet_ivil_version"] == "3.1.0"


def test_bridge_ivil_stage0_kill_gate_and_multiseed_horizon(tmp_path: Path) -> None:
    from gauntlet.ivil import build_ivil_subject_from_torch_module

    # 1. Stage-0 kill gate blocks missing causal mask when require_causal_mask=True
    torch.manual_seed(11)
    model_nomask = _TinyCausalNet(width=8)
    x = torch.randn(4, 8)
    subj_nomask = build_ivil_subject_from_torch_module(
        subject_id="no_causal_mask_arm",
        model=model_nomask,
        model_family="TinyCausalNet",
        loss_factory=lambda: (
            model_nomask(x).pow(2).mean(),
            {"mse": model_nomask(x).pow(2).mean()},
            lambda inp: model_nomask(inp).pow(2).mean(),
        ),
        sample_inputs=x,
        learning_rate=1e-3,
    )
    blocked = GauntletBridge.run_ivil_stage0_kill_gate(subj_nomask, require_causal_mask=True, fail_fast=False)
    assert blocked["blocked_training"] is True
    assert blocked["passed"] is False
    assert blocked["causal_mask_status"] == "UNSUPPORTED"
    assert blocked["kill_reasons"]
    with pytest.raises(RuntimeError, match="Stage-0 Kill Gate"):
        Palantiri.ivil_stage0_kill_gate(subj_nomask, require_causal_mask=True, fail_fast=True)

    # 2. Leaky causal mask triggers CAUSAL_LEAKAGE_KILL
    from dataclasses import replace as dc_replace

    subj_leaky = dc_replace(
        subj_nomask,
        subject_id="leaky_arm",
        causal_mask_fn=lambda: {"max_future_leak": 0.42, "future_sensitivity": 1.5},
    )
    leaky_gate = GauntletBridge.run_ivil_stage0_kill_gate(subj_leaky, require_causal_mask=True, fail_fast=False)
    assert leaky_gate["blocked_training"] is True
    assert leaky_gate["causal_mask_status"] == "FAIL"
    assert any("CAUSAL_LEAKAGE_KILL" in r for r in leaky_gate["kill_reasons"])

    # 3. Clean causal subject passes causal-mask check (gate returns structured bools)
    subj_clean = dc_replace(
        subj_nomask,
        subject_id="clean_causal_arm",
        causal_mask_fn=lambda: {"max_future_leak": 0.0, "future_sensitivity": 1.5},
    )
    clean_gate = Palantiri.ivil_stage0_kill_gate(subj_clean, require_causal_mask=True, fail_fast=False)
    assert isinstance(clean_gate["passed"], bool)
    assert isinstance(clean_gate["blocked_training"], bool)
    assert clean_gate["causal_mask_status"] == "PASS"

    # 4. Horizon adequacy check
    under = Palantiri.ivil_assess_horizon(20_000_000, 500)
    assert under["status"] == "UNDERTRAINED_HORIZON" and under["adequate"] is False
    ok_h = GauntletBridge.assess_ivil_horizon(20_000_000, 12_000, examples_seen=192_000)
    assert ok_h["status"] == "ADEQUATE_HORIZON" and ok_h["adequate"] is True

    # 5. Multi-seed aggregation distinguishes CONFIRMED_LAW / UNDERTRAINED_HORIZON / PRELIMINARY_LOW_SEED
    def _mk_rep(sid: str, params: int, steps: int, val: float) -> dict:
        return {
            "subjects": [
                {
                    "identity": {
                        "subject_id": sid,
                        "actual_param_count": params,
                        "metadata": {"training_steps": steps},
                    },
                    "probes": [{"probe_id": "IVIL-COG01", "status": "PASS", "value": val}],
                }
            ]
        }

    ms_dir = tmp_path / "ms_out"
    ms = Palantiri.ivil_aggregate_multiseed(
        {
            "confirmed_arm": [
                _mk_rep("c1", 20_000_000, 12_000, 0.85),
                _mk_rep("c2", 20_000_000, 12_000, 0.87),
                _mk_rep("c3", 20_000_000, 12_000, 0.86),
            ],
            "undertrained_arm": [
                _mk_rep("u1", 20_000_000, 500, 0.52),
                _mk_rep("u2", 20_000_000, 500, 0.54),
                _mk_rep("u3", 20_000_000, 500, 0.50),
            ],
            "low_seed_arm": [
                _mk_rep("l1", 100_000, 2_000, 0.70),
            ],
        },
        min_seeds=3,
        out_dir=ms_dir,
    )
    assert ms["arms"]["confirmed_arm"]["statistical_power_status"] == "CONFIRMED_LAW"
    assert ms["arms"]["undertrained_arm"]["statistical_power_status"] == "UNDERTRAINED_HORIZON"
    assert ms["arms"]["low_seed_arm"]["statistical_power_status"] == "PRELIMINARY_LOW_SEED"
    assert (ms_dir / "IVIL_MULTISEED.json").is_file()
    assert (ms_dir / "IVIL_MULTISEED.md").is_file()
