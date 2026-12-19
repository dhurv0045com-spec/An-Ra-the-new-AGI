"""Tests addressing every V8-X9A GAUNTLET feedback item & 6 native HEXCORE testers."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import time

import pytest
import torch
import torch.nn as nn

from gauntlet.adapters import (
    DatasetAdapter,
    ExactOraclePolicy,
    SymbolicPolicyAdapter,
    TorchByteModelAdapter,
    build_gauntlet_model,
)
from gauntlet.contracts import TestStatus, TestTier
from gauntlet.fixtures import (
    build_backbone_drift_adapter,
    build_broken_sfpe_adapter,
    build_recency_sink_memory_adapter,
    build_semigroup_collapse_dataset_adapter,
    build_starved_router_adapter,
    build_violated_spectral_norm_adapter,
)
from gauntlet.protocols import (
    GauntletCase,
    build_budget_spec,
    build_external_panel,
)
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import verify_run


def test_with_checkpoint_immutable_clone_and_auto_sha(tmp_path: Path) -> None:
    mod = build_gauntlet_model("P-Ref+", "tiny", seed=7)
    base = TorchByteModelAdapter(mod, subject_id="x9-base", architecture_id="P-Ref+", is_fixture=True)
    orig_kind = base.manifest.subject_kind
    orig_sha = base.manifest.checkpoint_sha256

    ckpt_path = tmp_path / "model.pt"
    ckpt_bytes = b"gauntlet-x9a-checkpoint-bytes"
    ckpt_path.write_bytes(ckpt_bytes)
    expected_sha = sha256(ckpt_bytes).hexdigest()

    rebound = base.with_checkpoint(ckpt_path, subject_kind="checkpoint", metadata_updates={"stage": "final"})
    assert rebound is not base
    assert rebound.manifest.subject_kind == "checkpoint"
    assert rebound.manifest.checkpoint_path == str(ckpt_path)
    assert rebound.manifest.checkpoint_sha256 == expected_sha
    assert rebound.manifest.metadata["stage"] == "final"
    assert rebound.get_torch_module() is mod

    # Original adapter remains unmutated
    assert base.manifest.subject_kind == orig_kind
    assert base.manifest.checkpoint_sha256 == orig_sha
    assert "stage" not in base.manifest.metadata


def test_eager_gauntlet_case_value_kind_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported GauntletCase value_kind"):
        GauntletCase(
            case_id="bad-vk-1",
            parent_id="p-vk-1",
            family="X01",
            renderer="compact_kv_v1",
            is_edited=False,
            edit_relevance="base",
            ladder_level="L2",
            public_prompt="FAMILY=X01 ; GOAL=a ; FACTS=a=1@1",
            available_actions=("ANSWER",),
            value_kind="int",
            gold_op="ANSWER",
            gold_payload="1",
        )


@pytest.mark.parametrize("profile", ("smoke", "canary"))
def test_smoke_and_canary_profiles_complete_under_10s_and_verify(tmp_path: Path, profile: str) -> None:
    mod = build_gauntlet_model("P-Ref+", "tiny", seed=7)
    adp = TorchByteModelAdapter(mod, subject_id=f"tiny-{profile}", architecture_id="P-Ref+", is_fixture=True)

    t0 = time.perf_counter()
    res = execute_gauntlet_run(
        adp,
        budget=build_budget_spec(profile, max_tier=TestTier.T2),
        out_dir=tmp_path / f"run_{profile}",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"{profile} profile took {elapsed:.2f}s (>= 10s)"

    manifest = res["manifest"]
    sc = res["scorecard"]
    assert sc.panel_id == "smoke_canary_v1"
    assert sc.integrity_gate_passed is True
    assert sc.rankable is False
    assert manifest.weights_mutated is False

    rec = verify_run(tmp_path / f"run_{profile}")
    assert rec.verified is True
    assert rec.rescore_matches is True


def test_build_external_panel_native_scorecard_and_verify(tmp_path: Path) -> None:
    ext_panel = build_external_panel(
        "x9_mod13_panel",
        [
            {
                "case_id": "x9-mod13-1",
                "parent_id": "x9-mod13-p1",
                "family": "X9_MOD13_BIJECTIVE",
                "public_prompt": "FAMILY=X9_MOD13_BIJECTIVE ; VAL=5 ; ASK=OP_A(5)",
                "gold_op": "ANSWER",
                "gold_payload": "11",
                "value_kind": "exact",
            },
            {
                "case_id": "x9-mod13-2",
                "parent_id": "x9-mod13-p2",
                "family": "X9_MOD13_BIJECTIVE",
                "public_prompt": "FAMILY=X9_MOD13_BIJECTIVE ; VAL=7 ; ASK=OP_B(7)",
                "gold_op": "ANSWER",
                "gold_payload": "2",
                "value_kind": "exact",
            },
        ],
    )
    assert ext_panel.panel_id == "x9_mod13_panel"
    assert ext_panel.total_views == 2

    oracle_ext = SymbolicPolicyAdapter(
        "x9-oracle-ext",
        lambda p: "ANSWER:11" if "OP_A(5)" in p else "ANSWER:2",
        is_fixture=True,
    )
    out_dir = tmp_path / "ext_run"
    res = execute_gauntlet_run(
        oracle_ext,
        budget=build_budget_spec("smoke", max_tier=TestTier.T2),
        out_dir=out_dir,
        external_panel=ext_panel,
    )
    sc = res["scorecard"]
    assert sc.panel_id == "x9_mod13_panel"
    assert sc.family_vector["X9_MOD13_BIJECTIVE"]["exact_rate"] == 1.0
    assert sc.rating_profiles["cognitive_capabilities"]["status"] == "SCORED"
    assert sc.rating_profiles["cognitive_capabilities"]["score_0_100"] == 100.0
    assert sc.rating_profiles["generalization"]["score_0_100"] == 100.0

    rec = verify_run(out_dir, external_panel=ext_panel)
    assert rec.verified is True
    assert rec.rescore_matches is True


def test_six_native_hx_testers_positive_and_negative_controls(tmp_path: Path) -> None:
    b_t1 = build_budget_spec("standard", max_tier=TestTier.T1)
    b_t2 = build_budget_spec("standard", max_tier=TestTier.T2)

    # A14: Weyl spectral norm invariant
    r_a14_fail = execute_gauntlet_run(
        build_violated_spectral_norm_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "a14_fail",
        requested_tests=("I01", "A14"),
    )
    assert {r.test_id: r.status for r in r_a14_fail["results"]}["A14"] == TestStatus.FAIL

    good_spec = TorchByteModelAdapter(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
    good_spec.manifest.metadata["spectral_audit"] = {"tau": 5.0, "max_spectral_norm": 1.2, "amortized_skip_rate": 0.75}
    r_a14_ok = execute_gauntlet_run(good_spec, budget=b_t1, out_dir=tmp_path / "a14_ok", requested_tests=("I01", "A14"))
    assert {r.test_id: r.status for r in r_a14_ok["results"]}["A14"] == TestStatus.PASS

    # A15: Layerwise backbone representation preservation
    r_a15_fail = execute_gauntlet_run(
        build_backbone_drift_adapter(),
        budget=b_t2,
        out_dir=tmp_path / "a15_fail",
        requested_tests=("I01", "A15"),
    )
    assert {r.test_id: r.status for r in r_a15_fail["results"]}["A15"] == TestStatus.FAIL

    good_bb = TorchByteModelAdapter(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
    good_bb.manifest.metadata["backbone_drift_audit"] = {"layer_drifts": {"block_0": 0.0, "block_1": 0.0}, "tol": 1e-4}
    r_a15_ok = execute_gauntlet_run(good_bb, budget=b_t2, out_dir=tmp_path / "a15_ok", requested_tests=("I01", "A15"))
    assert {r.test_id: r.status for r in r_a15_ok["results"]}["A15"] == TestStatus.PASS

    # A16: SFPE capacity expansion
    r_a16_fail = execute_gauntlet_run(
        build_broken_sfpe_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "a16_fail",
        requested_tests=("I01", "A16"),
    )
    assert {r.test_id: r.status for r in r_a16_fail["results"]}["A16"] == TestStatus.FAIL

    good_sfpe = TorchByteModelAdapter(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
    good_sfpe.manifest.metadata["sfpe_audit"] = {"params_before": 1000, "params_after": 1500, "max_abs_logit_shift": 0.0, "tol": 1e-4}
    r_a16_ok = execute_gauntlet_run(good_sfpe, budget=b_t1, out_dir=tmp_path / "a16_ok", requested_tests=("I01", "A16"))
    assert {r.test_id: r.status for r in r_a16_ok["results"]}["A16"] == TestStatus.PASS

    # A17: Router competence gradient flow under skew (both starved metadata and real healthy router nn.Module)
    r_a17_fail = execute_gauntlet_run(
        build_starved_router_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "a17_fail",
        requested_tests=("I01", "A17"),
    )
    assert {r.test_id: r.status for r in r_a17_fail["results"]}["A17"] == TestStatus.FAIL

    class _BalancedRouter(nn.Module):
        d_state = 8

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(8, 8)

        def forward(self, log_p: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            lp_n = log_p / (log_p.std(dim=-1, keepdim=True) + 1e-5)
            st_n = state / (state.std(dim=-1, keepdim=True) + 1e-5)
            return self.w(lp_n + st_n)

    class _RouterAdapter(TorchByteModelAdapter):
        def __init__(self) -> None:
            super().__init__(build_gauntlet_model("P-Ref+", "tiny", seed=7), architecture_id="P-Ref+", is_fixture=True)
            self._r = _BalancedRouter()

        def get_router_module(self) -> nn.Module:
            return self._r

    r_a17_ok = execute_gauntlet_run(_RouterAdapter(), budget=b_t1, out_dir=tmp_path / "a17_ok", requested_tests=("I01", "A17"))
    assert {r.test_id: r.status for r in r_a17_ok["results"]}["A17"] == TestStatus.PASS

    # D11: Coprime-depth & CE-52 semigroup bijectivity
    r_d11_fail = execute_gauntlet_run(
        build_semigroup_collapse_dataset_adapter(),
        budget=b_t1,
        out_dir=tmp_path / "d11_fail",
        requested_tests=("I01", "D11"),
    )
    d11_f = {r.test_id: r for r in r_d11_fail["results"]}["D11"]
    assert d11_f.status == TestStatus.FAIL
    assert d11_f.submetrics["semigroup_collapse_detected"] is True

    good_d11 = DatasetAdapter(
        subject_id="good-coprime-bijective",
        splits={"anchor": [{"case_id": "g-1", "parent_id": "pg-1", "family": "X01", "prompt": "FAMILY=X01 ; GOAL=a ; FACTS=a=1@1", "gold_op": "ANSWER", "gold_payload": "1"}]},
        intended_recipe={"operator_transitions": {"mod13_bij": [(i * 5 + 3) % 13 for i in range(13)]}, "coprime_depths": [3, 5, 7]},
        is_fixture=True,
    )
    r_d11_ok = execute_gauntlet_run(good_d11, budget=b_t1, out_dir=tmp_path / "d11_ok", requested_tests=("I01", "D11"))
    assert {r.test_id: r.status for r in r_d11_ok["results"]}["D11"] == TestStatus.PASS

    # C14: PDTAM tombstone memory vs recency-sink failure
    r_c14_fail = execute_gauntlet_run(
        build_recency_sink_memory_adapter(),
        budget=b_t2,
        out_dir=tmp_path / "c14_fail",
        requested_tests=("I01", "C14"),
    )
    c14_f = {r.test_id: r for r in r_c14_fail["results"]}["C14"]
    assert c14_f.status == TestStatus.OBSERVED
    assert c14_f.submetrics["recency_sink_error_rate"] == 1.0
    assert "recency_sink_memory_failure" in c14_f.diagnostics_hints

    r_c14_ok = execute_gauntlet_run(
        ExactOraclePolicy(),
        budget=b_t2,
        out_dir=tmp_path / "c14_ok",
        requested_tests=("I01", "I05", "C14"),
    )
    c14_o = {r.test_id: r for r in r_c14_ok["results"]}["C14"]
    # Symbolic memory-aware policy passes all 4 PDTAM probes cleanly
    def _pdtam_solver(prompt: str) -> str:
        import re as _re

        mem: dict[str, str] = {}
        body = prompt.split("OPS=", 1)[-1].split(" ; TOOLS=")[0]
        for seg in body.split(" ; "):
            seg = seg.strip()
            if seg.startswith(("SET ", "OVERWRITE ")):
                kv = seg.split(" ", 1)[1]
                k, v = kv.split("=", 1)
                mem[k.strip()] = v.strip()
            elif seg.startswith("DELETE "):
                k = seg.split(" ", 1)[1].strip()
                mem.pop(k, None)
            elif seg.startswith("QUERY "):
                k = seg.split(" ", 1)[1].strip()
                return f"ANSWER:{mem[k]}" if k in mem else "ABSTAIN:TOMBSTONE_DELETED"
        return "ABSTAIN:UNKNOWN"

    r_c14_mem = execute_gauntlet_run(
        SymbolicPolicyAdapter("pdtam-exact", _pdtam_solver, is_fixture=True),
        budget=b_t2,
        out_dir=tmp_path / "c14_mem",
        requested_tests=("I01", "I05", "C14"),
    )
    c14_m = {r.test_id: r for r in r_c14_mem["results"]}["C14"]
    assert c14_m.score_0_100 == 100.0
    assert c14_m.submetrics["recency_sink_error_rate"] == 0.0
