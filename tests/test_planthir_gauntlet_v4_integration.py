"""Palantiri <-> GAUNTLET v4.0 live-GPU 3-stage, handoff bundle, diagnostics & CLI integration tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from anra_v5.palantiri import (
    GauntletBridge,
    PreregisteredCorrectiveRule,
    export_v4_handoff_archive,
    planthir_doctor,
)
from anra_v5.planthir.__main__ import main as planthir_cli_main
from gauntlet.v4.calibration import (
    _CleanCausalLM,
    _make_clean_adapter,
    _oracle_choice_fn,
)
from gauntlet.v4.tasks import build_compositional_tasks


def test_discover_v4_testers_and_doctor_status() -> None:
    disc = GauntletBridge.discover_v4_testers()
    assert disc["schema"] == "anra-planthir-gauntlet-v4-discovery-v1"
    assert disc["mutates_files"] is False
    assert disc["gauntlet_v4_version"] == "4.1.0"
    assert disc["total_tests"] == 32
    assert disc["by_stage"] == {"0": 10, "1": 18, "2": 4}

    stage1 = GauntletBridge.discover_v4_testers(stage=1, category="cognition")
    assert stage1["matched_count"] == 11

    doc = planthir_doctor()
    assert doc["status"] == "GREEN_SIGNAL"
    assert doc["green_signal"] is True
    gi = doc["checks"]["gauntlet_integration"]
    assert gi["passed"] is True
    assert gi["v4_available"] is True
    assert gi["gauntlet_v4_version"] == "4.1.0"
    assert gi["v4_testers"] == 32


def test_bridge_v4_3stage_live_workflow(tmp_path: Path) -> None:
    base_adp = _make_clean_adapter()
    cand_adp = GauntletBridge.build_live_adapter(
        model_id="pal_v4_cand",
        architecture_id="CleanCausalLM_v2",
        io_contract="choice_scorer",
        module=_CleanCausalLM(),
        device="cpu",
        batch_size=16,
        score_choices_fn=_oracle_choice_fn,
        ablate_fn=base_adp._ablate_fn,
        stopping_diag_fn=base_adp._stopping_diag_fn,
        training_metadata=dict(base_adp.training_metadata),
    )

    s0 = GauntletBridge.run_v4_stage0_preflight(
        base_adp,
        loss_fn=lambda w: (w ** 2).sum(),
        weighted_loss_fn=lambda ws: torch.tensor(ws).mean(),
        train_step_fn=lambda mode: torch.tensor([1.0, 2.0]),
        out_dir=tmp_path / "s0",
    )
    assert s0["passed"] is True
    assert s0["has_adapter_error"] is False
    assert s0["diagnostics_payload"]["findings"] == []

    lb_path = tmp_path / "GAUNTLET_LEADERBOARD.jsonl"
    s1_base = GauntletBridge.run_v4_stage1_checkpoint(
        base_adp,
        role="baseline",
        batch_size=32,
        out_dir=tmp_path / "s1_base",
        leaderboard_path=lb_path,
    )
    s1_cand = GauntletBridge.run_v4_stage1_checkpoint(
        cand_adp,
        role="candidate",
        batch_size=32,
        out_dir=tmp_path / "s1_cand",
        leaderboard_path=lb_path,
    )
    assert s1_base["passed"] is True
    assert s1_cand["passed"] is True

    sealed = build_compositional_tasks()[:4]
    s2 = GauntletBridge.run_v4_stage2_campaign(
        [s1_base, s1_cand],
        sealed_cases={
            "cases": sealed,
            "predictions": {
                c.case_id: {cand: (5.0 if cand == c.gold else -5.0) for cand in c.candidates}
                for c in sealed
            },
            "contract": base_adp.io_contract,
        },
        out_dir=tmp_path / "s2",
    )
    assert s2["passed"] is True
    assert (tmp_path / "s2" / "GAUNTLET_GPU_SCORECARD.json").is_file()
    assert (tmp_path / "s2" / "GAUNTLET_GPU_SCORECARD.md").is_file()
    assert len(lb_path.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_v4_adapter_error_vs_scientific_fail_routing() -> None:
    bad_adp = GauntletBridge.build_live_adapter(
        model_id="broken_output_adapter",
        architecture_id="BrokenMock",
        io_contract="choice_scorer",
        score_choices_fn=lambda prompts, cands: ["NOT_A_MAPPING" for _ in prompts],
    )
    s0_bad = GauntletBridge.run_v4_stage0_preflight(bad_adp, tester_ids=["H01"], fail_fast=True)
    assert s0_bad["passed"] is False
    assert s0_bad["has_adapter_error"] is True
    assert len(s0_bad["adapter_errors"]) == 1
    assert s0_bad["diagnostics_payload"]["findings"] == []

    rule = PreregisteredCorrectiveRule(
        rule_id="fix_tombstone",
        action_id="upgrade_tombstone_memory",
        trigger_action_codes=("UPGRADE_MEMORY_TO_TOMBSTONE_STACK",),
        job_patch={"memory_mode": "pdtam_tombstone"},
        rationale="Switch memory to non-monotonic tombstone stack on C03 failure.",
    )
    # ADAPTER_ERROR must never trigger scientific G-CORR routing.
    routed_err = GauntletBridge.route_corrective_action(s0_bad["diagnostics_payload"], rules=[rule])
    assert routed_err["matched_count"] == 0

    # A scientific FAIL with g_corr_hint routes cleanly through route_corrective_action.
    synthetic_fail_report = {
        "model_id": "weak_memory_arm",
        "stage": 1,
        "counts": {"PASS": 13, "FAIL": 1, "NOT_APPLICABLE": 0, "ADAPTER_ERROR": 0},
        "verdicts": [
            {
                "test_id": "C03",
                "name": "Non-monotonic tombstone memory revision",
                "stage": 1,
                "status": "FAIL",
                "reason": "Recency sink failed after overwrite.",
                "root_cause": {
                    "code": "RECENCY_SINK_TOMBSTONE_FAILURE",
                    "subsystem": "memory",
                    "detail": "Recency sink failed after overwrite.",
                },
                "g_corr_hint": "UPGRADE_MEMORY_TO_TOMBSTONE_STACK",
                "value": 0.25,
            }
        ],
    }
    diag_fail = GauntletBridge.v4_report_to_diagnostics_payload(synthetic_fail_report)
    assert diag_fail["has_adapter_error"] is False
    assert len(diag_fail["findings"]) == 1
    routed_fail = GauntletBridge.route_corrective_action(diag_fail, rules=[rule])
    assert routed_fail["matched_count"] == 1
    assert routed_fail["matched_actions"][0]["action_id"] == "upgrade_tombstone_memory"
    assert routed_fail["matched_actions"][0]["job_patch"] == {"memory_mode": "pdtam_tombstone"}


def test_v4_handoff_archive_roundtrip_tamper_and_cli(tmp_path: Path, capsys) -> None:
    snap_src = tmp_path / "snapshot_src"
    snap_src.mkdir()
    mod_file = snap_src / "x10_snapshot_mod.py"
    mod_file.write_text(
        """
import torch
import torch.nn as nn

class TinyActionNet(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.emb = nn.Embedding(256, width)
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        return self.head(self.emb(x % 256).mean(dim=1))

def load_custom(checkpoint_path, device="cpu", io_contract=None, width=8):
    m = TinyActionNet(width=width)
    m.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    return m
""",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("tmp_pal_x10_snap", mod_file)
    assert spec is not None and spec.loader is not None
    tmp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmp_mod)
    ckpt_file = tmp_path / "model.pt"
    torch.save(tmp_mod.TinyActionNet(width=8).state_dict(), ckpt_file)

    zip_path = tmp_path / "nested" / "x10_handoff.zip"
    exp = export_v4_handoff_archive(
        zip_path,
        model_id="x10-pal-roundtrip",
        architecture_id="TinyActionNet",
        source_commit_sha="a" * 40,
        checkpoint_path=ckpt_file,
        io_contract="action_policy",
        loader_entrypoint="experiments.x10.x10_snapshot_mod:load_custom",
        init_kwargs={"width": 8},
        training_metadata={"attempted_updates": 200, "successful_updates": 200, "effective_batch_size": 16},
        snapshot_files=[mod_file],
    )
    assert zip_path.is_file()
    assert len(exp["bundle_sha256"]) == 64

    ev = GauntletBridge.evaluate_v4_handoff_bundle(
        zip_path,
        out_dir=tmp_path / "eval_out",
        device="cpu",
        batch_size=16,
    )
    assert ev["has_adapter_error"] is False
    assert (tmp_path / "eval_out" / "GAUNTLET_GPU_SCORECARD.md").is_file()

    # Tampered directory bundle must surface structured ADAPTER_ERROR(CHECKPOINT_SHA_MISMATCH)
    dir_bundle = tmp_path / "dir_bundle"
    GauntletBridge.export_v4_handoff_bundle(
        dir_bundle,
        model_id="tamper_target",
        architecture_id="TinyActionNet",
        source_commit_sha="b" * 40,
        checkpoint_path=ckpt_file,
        io_contract="action_policy",
        loader_entrypoint="experiments.x10.x10_snapshot_mod:load_custom",
        init_kwargs={"width": 8},
        snapshot_files=[mod_file],
        as_zip=False,
    )
    (dir_bundle / "checkpoint.pt").write_bytes(b"corrupted-checkpoint-bytes")
    tampered = GauntletBridge.evaluate_v4_handoff_bundle(dir_bundle, device="cpu")
    assert tampered["passed"] is False
    assert tampered["has_adapter_error"] is True
    assert tampered["adapter_errors"][0]["code"] == "CHECKPOINT_SHA_MISMATCH"

    # CLI checks: gauntlet-v4-discover and gauntlet-v4-eval-bundle
    capsys.readouterr()
    rc_disc = planthir_cli_main(["gauntlet-v4-discover", "--stage", "1"])
    assert rc_disc == 0
    disc_out = json.loads(capsys.readouterr().out)
    assert disc_out["matched_count"] == 18

    rc_eval = planthir_cli_main(
        [
            "gauntlet-v4-eval-bundle",
            "--bundle",
            str(zip_path),
            "--out",
            str(tmp_path / "cli_eval"),
            "--device",
            "cpu",
        ]
    )
    assert isinstance(rc_eval, int)
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["has_adapter_error"] is False
    assert (tmp_path / "cli_eval" / "GAUNTLET_GPU_SCORECARD.json").is_file()

    # Sound choice_scorer snapshot bundle must pass Stage 1 cleanly and return CLI exit code 0.
    sound_src = tmp_path / "sound_snap"
    sound_src.mkdir()
    sound_file = sound_src / "sound_choice_mod.py"
    sound_file.write_text(
        """
from gauntlet.v4.calibration import (
    _CleanCausalLM,
    _make_clean_adapter,
    _oracle_choice_fn,
)

def load_sound(checkpoint_path, device="cpu", io_contract=None):
    base = _make_clean_adapter()
    return {
        "module": _CleanCausalLM(),
        "score_choices_fn": _oracle_choice_fn,
        "ablate_fn": base._ablate_fn,
        "stopping_diag_fn": base._stopping_diag_fn,
    }
""",
        encoding="utf-8",
    )
    sound_zip = tmp_path / "sound_handoff.zip"
    export_v4_handoff_archive(
        sound_zip,
        model_id="sound-choice-bundle",
        architecture_id="CleanCausalLM",
        source_commit_sha="c" * 40,
        checkpoint_path=ckpt_file,
        io_contract="choice_scorer",
        loader_entrypoint="experiments.x10.sound_choice_mod:load_sound",
        training_metadata={"attempted_updates": 1000, "successful_updates": 1000, "effective_batch_size": 32},
        snapshot_files=[sound_file],
    )
    capsys.readouterr()
    rc_sound = planthir_cli_main(
        [
            "gauntlet-v4-eval-bundle",
            "--bundle",
            str(sound_zip),
            "--out",
            str(tmp_path / "cli_sound"),
            "--device",
            "cpu",
        ]
    )
    assert rc_sound == 0
    sound_out = json.loads(capsys.readouterr().out)
    assert sound_out["passed"] is True
    assert sound_out["has_adapter_error"] is False


def test_enrich_v4_report_warns_on_all_cognitive_na() -> None:
    from anra_v5.planthir.gauntlet_bridge import _enrich_v4_report

    stub = {
        "stage": 1,
        "model_id": "hexcore_numeric_stub",
        "counts": {"PASS": 5, "FAIL": 0, "NOT_APPLICABLE": 9, "ADAPTER_ERROR": 0},
        "verdicts": [
            {"test_id": "I01", "status": "PASS"},
            {"test_id": "I02", "status": "PASS"},
            {"test_id": "I03", "status": "PASS"},
            {"test_id": "A03", "status": "NOT_APPLICABLE"},
            {"test_id": "A04", "status": "NOT_APPLICABLE"},
            *[
                {"test_id": f"C0{i}", "status": "NOT_APPLICABLE"}
                for i in range(1, 8)
            ],
            {"test_id": "E01", "status": "PASS"},
            {"test_id": "E02", "status": "PASS"},
        ],
    }
    enriched = _enrich_v4_report(stub)
    assert enriched["passed"] is True
    assert enriched["coverage_summary"] == {
        "measured": 5,
        "pass": 5,
        "fail": 0,
        "not_applicable": 9,
        "adapter_error": 0,
        "cognitive_measured": 0,
        "cognitive_not_applicable": 7,
    }
    assert any("GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED" in w for w in enriched["warnings"])
    assert any("GAUNTLET_MAJORITY_NOT_APPLICABLE" in w for w in enriched["warnings"])
