"""Integration tests connecting Palantiri Level-8 GauntletBridge, doctor & CLI to GAUNTLET IVIL v2.0.0."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from anra_v5.palantiri import GauntletBridge, planthir_doctor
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
    assert disc["gauntlet_ivil_version"] == "2.0.0"
    assert disc["total_probes"] == 28
    assert disc["matched_count"] == 28
    assert len(disc["agi_primitives"]) == 6

    alg_only = GauntletBridge.discover_ivil_probes(category="algorithm")
    assert alg_only["matched_count"] == 10
    assert all(p["pillar"].lower() == "algorithm" for p in alg_only["probes"])

    cal = GauntletBridge.calibrate_ivil()
    assert cal["passed"] is True
    assert cal["total_probes"] == 28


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

    assert report["gauntlet_ivil_version"] == "2.0.0"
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


def test_doctor_and_cli_expose_ivil_v2(capsys) -> None:
    doc = planthir_doctor()
    assert doc["green_signal"] is True
    assert doc["status"] == "GREEN_SIGNAL"
    gi = doc["checks"]["gauntlet_integration"]
    assert gi["ivil_available"] is True
    assert gi["gauntlet_ivil_version"] == "2.0.0"
    assert gi["ivil_probes"] == 28

    capsys.readouterr()
    rc = planthir_cli_main(["gauntlet-ivil-discover"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_probes"] == 28
    assert out["gauntlet_ivil_version"] == "2.0.0"
