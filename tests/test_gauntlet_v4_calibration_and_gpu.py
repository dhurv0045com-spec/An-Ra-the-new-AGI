"""Self-calibration, OOM/crash isolation, IOContract handshake, 3-stage GPU API, and bundle tests for GAUNTLET v4."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gauntlet.__main__ import main as cli_main
from gauntlet.v4 import (
    SCORECARD_V4_SCHEMA,
    AdapterContractError,
    IOContract,
    IOContractKind,
    LiveModelAdapter,
    VerdictStatus,
    load_handoff_bundle,
    run_full_self_calibration,
    run_io_handshake,
    run_single_tester,
    run_stage0_preflight,
    run_stage1_checkpoint,
    run_stage2_campaign,
    strict_parse_and_score,
    write_handoff_bundle,
)
from gauntlet.v4.calibration import (
    _CleanCausalLM,
    _make_clean_adapter,
    _oracle_choice_fn,
)
from gauntlet.v4.tasks import build_compositional_tasks, solve_structured_case_oracle
from gauntlet.v4.testers import list_v4_testers


def test_v4_full_32_tester_self_calibration_passes() -> None:
    """Prove every single surviving tester separates PASS (oracle), FAIL (defect+root_cause), and ADAPTER_ERROR."""
    cal = run_full_self_calibration()
    assert cal["total_testers"] == 32
    assert cal["calibrated_count"] == 32
    assert cal["passed"] is True, f"Uncalibrated testers: {cal['failures']}"
    assert cal["failures"] == []
    assert len(list_v4_testers(stage=0)) == 10
    assert len(list_v4_testers(stage=1)) == 18
    assert len(list_v4_testers(stage=2)) == 4
    assert cal["details"]["G02"]["missing_baseline_role_guard"] == "PASS"


def test_v4_crash_and_oom_isolation_continues_remaining_testers(tmp_path: Path) -> None:
    """An OOM or crash inside one tester emits ADAPTER_ERROR without killing the rest of Stage 1."""
    adp = _make_clean_adapter()

    def _boom_tester(spec, ctx):
        raise RuntimeError("CUDA error: out of memory while probing layer")

    rep = run_stage1_checkpoint(
        adp,
        out_dir=tmp_path / "oom_isolated",
        tester_overrides={"C02": _boom_tester},
    )
    by_id = {v["test_id"]: v for v in rep["verdicts"]}
    assert len(by_id) == 18
    assert by_id["C02"]["status"] == VerdictStatus.ADAPTER_ERROR.value
    assert by_id["C02"]["root_cause"]["code"] == "CUDA_OOM"
    assert by_id["C01"]["status"] == VerdictStatus.PASS.value
    assert by_id["C05"]["status"] == VerdictStatus.PASS.value
    assert rep["counts"]["ADAPTER_ERROR"] == 1
    assert rep["counts"]["PASS"] >= 10
    assert (tmp_path / "oom_isolated" / "GAUNTLET_GPU_SCORECARD.md").is_file()
    assert (tmp_path / "oom_isolated" / "GAUNTLET_GPU_SCORECARD.json").is_file()


def test_v4_io_contracts_strict_parsing_and_handshake_all_modes() -> None:
    """Verify all 4 IOContractKinds, anti-substring scoring, truncation detection, and device guard."""
    comp_case = build_compositional_tasks()[0]

    # BYTE_LM anti-substring check (ANSWER:10 must NEVER pass ANSWER:1)
    c_case = type(comp_case)(
        case_id="sub_1", parent_id="sub_p", family="V4_COMPOSITION", view="base",
        facts={}, query="", candidates=("ANSWER:1", "ANSWER:10"), gold="ANSWER:1", value_kind="exact",
    )
    byte_c = IOContract(kind=IOContractKind.BYTE_LM)
    assert strict_parse_and_score("ANSWER:10", c_case, contract=byte_c)["correct"] is False
    assert strict_parse_and_score("ANSWER:1", c_case, contract=byte_c)["correct"] is True
    assert strict_parse_and_score("ANSWER:", c_case, contract=byte_c)["truncated"] is True
    with pytest.raises(AdapterContractError) as exc_bad_type:
        strict_parse_and_score(123, c_case, contract=byte_c)
    assert exc_bad_type.value.code == "BAD_OUTPUT_TYPE"

    # ACTION_POLICY handshake + out-of-vocab error + Stage 1 NOT_APPLICABLE accounting
    act_adp = LiveModelAdapter(
        model_id="act_model", architecture_id="ActMLP",
        io_contract=IOContract(kind=IOContractKind.ACTION_POLICY),
        predict_actions_fn=lambda ps, valid: [
            "ABSTAIN" if "9" in p else valid[0] if "HANDSHAKE" in p else solve_structured_case_oracle(comp_case) if "C04" in p else "QUERY"
            for p in ps
        ],
    )
    hs_act = run_io_handshake(act_adp)
    assert hs_act["passed"] is True and hs_act["contract_kind"] == "action_policy"
    s1_act = run_stage1_checkpoint(act_adp)
    by_id = {v["test_id"]: v for v in s1_act["verdicts"]}
    assert by_id["C01"]["status"] == VerdictStatus.NOT_APPLICABLE.value
    assert by_id["C04"]["status"] in (VerdictStatus.PASS.value, VerdictStatus.FAIL.value)

    # NUMERIC_READOUT handshake + NaN detection
    num_adp = LiveModelAdapter(
        model_id="num_model", architecture_id="NumMLP",
        io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        predict_numeric_fn=lambda ps: [5.0 if "2" in p else 9.0 for p in ps],
    )
    assert run_io_handshake(num_adp)["passed"] is True
    with pytest.raises(AdapterContractError) as exc_nan:
        strict_parse_and_score(float("nan"), c_case, contract=num_adp.io_contract)
    assert exc_nan.value.code == "NON_FINITE_NUMERIC"

    # Explicit device mismatch check
    mod = _CleanCausalLM()
    adp_dev = LiveModelAdapter(
        model_id="dev_check", architecture_id="CausalLM",
        io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER), module=mod, device="cpu",
    )
    next(mod.parameters()).data = next(mod.parameters()).data.clone()  # still cpu
    assert adp_dev.forward_logits(torch.tensor([[1, 2, 3]], dtype=torch.long)).shape[-1] == 128
    with pytest.raises(AdapterContractError) as exc_dev:
        adp_dev._check_module_device() if False else adp_dev.forward_logits(torch.tensor([[1, 2, 3]], device=torch.device("meta")))
    assert exc_dev.value.code == "DEVICE_MISMATCH"


def test_v4_3stage_live_workflow_scorecard_and_leaderboard(tmp_path: Path) -> None:
    """Test Stage 0 -> Stage 1 -> Stage 2 end-to-end with GAUNTLET_GPU_SCORECARD & leaderboard."""
    adp_base = _make_clean_adapter()
    adp_cand = LiveModelAdapter(
        model_id="candidate_arm",
        architecture_id="CleanCausalLM_v2",
        io_contract=IOContract(kind=IOContractKind.CHOICE_SCORER),
        module=_CleanCausalLM(),
        score_choices_fn=_oracle_choice_fn,
        ablate_fn=adp_base._ablate_fn,
        stopping_diag_fn=adp_base._stopping_diag_fn,
        training_metadata={"attempted_updates": 1000, "successful_updates": 1000, "effective_batch_size": 32, "n_seeds": 3},
    )

    s0 = run_stage0_preflight(
        adp_base,
        loss_fn=lambda w: (w ** 2).sum(),
        weighted_loss_fn=lambda ws: torch.tensor(ws).mean(),
        train_step_fn=lambda mode: torch.tensor([1.0, 2.0]),
        out_dir=tmp_path / "s0",
    )
    assert s0["preflight_passed"] is True
    assert s0["counts"]["ADAPTER_ERROR"] == 0

    lb_path = tmp_path / "GAUNTLET_LEADERBOARD.jsonl"
    s1_base = run_stage1_checkpoint(adp_base, role="baseline", out_dir=tmp_path / "s1_base", leaderboard_path=lb_path)
    s1_cand = run_stage1_checkpoint(adp_cand, role="candidate", out_dir=tmp_path / "s1_cand", leaderboard_path=lb_path)
    assert s1_base["preflight_passed"] is True
    assert s1_cand["preflight_passed"] is True

    sealed = build_compositional_tasks()[:6]
    s2 = run_stage2_campaign(
        [s1_base, s1_cand],
        sealed_cases={
            "cases": sealed,
            "predictions": {c.case_id: {cand: (5.0 if cand == c.gold else -5.0) for cand in c.candidates} for c in sealed},
            "contract": adp_base.io_contract,
        },
        out_dir=tmp_path / "s2",
    )
    assert s2["preflight_passed"] is True
    sc_json = json.loads((tmp_path / "s2" / "GAUNTLET_GPU_SCORECARD.json").read_text(encoding="utf-8"))
    assert sc_json["schema"] == SCORECARD_V4_SCHEMA
    assert sc_json["counts"]["FAIL"] == 0 and sc_json["counts"]["ADAPTER_ERROR"] == 0
    lb_lines = lb_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lb_lines) == 2


def test_v4_universal_handoff_bundle_snapshot_fallback_and_cli(tmp_path: Path) -> None:
    """Verify universal EVALUATION_HANDOFF_MANIFEST.json .zip, model_snapshot/ fallback, tamper check & CLI."""
    # Write a standalone snapshot module NOT on sys.path / repo to simulate cross-branch evaluation
    snap_src = tmp_path / "cross_branch_src"
    snap_src.mkdir()
    mod_file = snap_src / "x10_custom_model.py"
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
    ckpt_file = tmp_path / "x10.pt"
    import importlib.util

    spec = importlib.util.spec_from_file_location("tmp_x10", mod_file)
    tmp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmp_mod)  # type: ignore[union-attr]
    net = tmp_mod.TinyActionNet(width=8)
    torch.save(net.state_dict(), ckpt_file)

    zip_bundle = tmp_path / "x10_handoff.zip"
    write_handoff_bundle(
        zip_bundle,
        model_id="x10-tiny-seed7",
        architecture_id="TinyActionNet",
        source_commit_sha="0" * 40,
        checkpoint_path=ckpt_file,
        io_contract=IOContract(kind=IOContractKind.ACTION_POLICY),
        loader_entrypoint="experiments.x10.x10_custom_model:load_custom",
        init_kwargs={"width": 8},
        training_metadata={"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16},
        snapshot_files=[mod_file],
        as_zip=True,
    )
    adp = load_handoff_bundle(zip_bundle, device="cpu")
    assert adp.model_id == "x10-tiny-seed7"
    assert run_io_handshake(adp)["passed"] is True

    # Test CLI eval-bundle and calibrate-v4
    out_cli = tmp_path / "cli_eval"
    assert cli_main(["eval-bundle", str(zip_bundle), "--out", str(out_cli), "--device", "cpu"]) == 0
    assert (out_cli / "GAUNTLET_GPU_SCORECARD.md").is_file()
    cal_out = tmp_path / "cal.json"
    assert cli_main(["calibrate-v4", "--out", str(cal_out)]) == 0
    assert json.loads(cal_out.read_text(encoding="utf-8"))["passed"] is True

    # Verify Stage 0 failure_summary includes exact tester ID + code + detail
    s0_fail = run_stage0_preflight(_make_clean_adapter(), weighted_loss_fn=lambda ws: torch.tensor(ws).sum() / max(1e-12, float(sum(ws))))
    assert s0_fail["preflight_passed"] is False
    assert any(line.startswith("L02:OBJECTIVE_CANCELLATION_OR_DEGENERATE:") for line in s0_fail["failure_summary"])

    # Verify G02 role ordering never inverts candidate victory, and missing role -> ADAPTER_ERROR
    win_cand = {"model_id": "mi16_active", "role": "candidate", "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3}, "case_outcomes": {f"k{i}": (i < 90) for i in range(100)}, "verdicts": []}
    lose_base = {"model_id": "neuro_g1_active", "role": "baseline", "training_metadata": {"attempted_updates": 100, "successful_updates": 100, "effective_batch_size": 16, "n_seeds": 3}, "case_outcomes": {f"k{i}": (i < 65) for i in range(100)}, "verdicts": []}
    g02_win = run_single_tester("G02", arm_reports=[win_cand, lose_base])  # candidate passed FIRST!
    assert g02_win.status == VerdictStatus.PASS
    assert g02_win.value > 0.20
    assert g02_win.submetrics["baseline_arm_id"] == "neuro_g1_active"
    g02_norole = run_single_tester("G02", arm_reports=[{**win_cand, "role": ""}, {**lose_base, "role": ""}])
    assert g02_norole.status == VerdictStatus.ADAPTER_ERROR
    assert g02_norole.root_cause["code"] == "MISSING_BASELINE_ROLE"

    # Verify G02 continuous case_scores (Brier lower-is-better) & G03 non-LM domain_axes + continual metric
    b_cont = {"model_id": "b", "role": "baseline", "score_higher_is_better": False, "case_scores": {f"w{i}": 0.25 for i in range(40)}, "domain_axes": {"higher_order_acc": 0.60, "noise_brier": 0.25}, "domain_axes_higher_is_better": {"noise_brier": False}, "verdicts": []}
    c_cont_good = {"model_id": "c_good", "role": "candidate", "score_higher_is_better": False, "case_scores": {f"w{i}": 0.12 for i in range(40)}, "domain_axes": {"higher_order_acc": 0.88, "noise_brier": 0.18, "phase1_retention_delta": -0.02, "phase2_acquisition_acc": 0.85}, "verdicts": []}
    c_cont_bad = {"model_id": "c_bad", "role": "candidate", "score_higher_is_better": False, "case_scores": {f"w{i}": 0.42 for i in range(40)}, "domain_axes": {"higher_order_acc": 0.40, "noise_brier": 0.45, "phase1_retention_delta": -0.35, "phase2_acquisition_acc": 0.80}, "verdicts": []}
    assert run_single_tester("G02", arm_reports=[b_cont, c_cont_good]).status == VerdictStatus.PASS
    assert run_single_tester("G02", arm_reports=[b_cont, c_cont_bad]).status == VerdictStatus.FAIL
    g03_ok = run_single_tester("G03", arm_reports=[b_cont, c_cont_good])
    assert g03_ok.status == VerdictStatus.PASS
    assert g03_ok.submetrics["continual_retention_vs_plasticity"]["status"] == "BALANCED"
    g03_bad = run_single_tester("G03", arm_reports=[b_cont, c_cont_bad])
    assert g03_bad.status == VerdictStatus.FAIL
    assert g03_bad.submetrics["continual_retention_vs_plasticity"]["status"] == "CATASTROPHIC_FORGETTING"

    # Verify SHA-256 tamper rejection
    dir_bundle = tmp_path / "dir_bundle"
    write_handoff_bundle(
        dir_bundle,
        model_id="tamper_test",
        architecture_id="TinyActionNet",
        source_commit_sha="1" * 40,
        checkpoint_path=ckpt_file,
        io_contract=IOContract(kind=IOContractKind.ACTION_POLICY),
        loader_entrypoint="experiments.x10.x10_custom_model:load_custom",
        snapshot_files=[mod_file],
        as_zip=False,
    )
    (dir_bundle / "checkpoint.pt").write_bytes(b"CORRUPTED_BYTES")
    with pytest.raises(AdapterContractError) as exc_sha:
        load_handoff_bundle(dir_bundle, device="cpu")
    assert exc_sha.value.code == "CHECKPOINT_SHA_MISMATCH"


def test_v4_numeric_readout_stage1_i02_i03_a03_e02_no_adapter_error() -> None:
    """Verify NUMERIC_READOUT models run Stage 1 cleanly without float('ANSWER:...') ValueErrors."""
    num_adp = LiveModelAdapter(
        model_id="num_clean",
        architecture_id="NumMLP",
        io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        predict_numeric_fn=lambda ps: [1.5 + 0.1 * len(p) for p in ps],
        ablate_fn=lambda mode, cases, rend: [0.0 for _ in cases],
    )
    rep = run_stage1_checkpoint(num_adp)
    by_id = {v["test_id"]: v for v in rep["verdicts"]}
    assert rep["counts"]["ADAPTER_ERROR"] == 0
    assert by_id["I02"]["status"] == VerdictStatus.PASS.value
    assert by_id["I03"]["status"] == VerdictStatus.NOT_APPLICABLE.value
    assert by_id["A03"]["status"] == VerdictStatus.NOT_APPLICABLE.value
    assert by_id["E01"]["status"] == VerdictStatus.PASS.value
    assert by_id["E02"]["status"] == VerdictStatus.PASS.value

    # Standalone E02 warmup on NUMERIC_READOUT must also pass cleanly without ValueError
    assert run_single_tester("E02", adapter=num_adp).status == VerdictStatus.PASS

    # Parity bug on NUMERIC_READOUT must report FAIL (not ADAPTER_ERROR)
    num_parity_bug = LiveModelAdapter(
        model_id="num_parity_bug",
        architecture_id="NumMLP",
        io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        predict_numeric_fn=lambda ps: [1.0 if len(ps) == 1 else 2.0 for _ in ps],
    )
    v_parity = run_single_tester("I02", adapter=num_parity_bug)
    assert v_parity.status == VerdictStatus.FAIL
    assert (v_parity.root_cause or {}).get("code") == "BATCH_SERIAL_PARITY_VIOLATION"

    # Non-finite output on NUMERIC_READOUT must report ADAPTER_ERROR (NON_FINITE_NUMERIC)
    num_nan = LiveModelAdapter(
        model_id="num_nan",
        architecture_id="NumMLP",
        io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        predict_numeric_fn=lambda ps: [float("nan") for _ in ps],
    )
    v_nan = run_single_tester("I02", adapter=num_nan)
    assert v_nan.status == VerdictStatus.ADAPTER_ERROR
    assert (v_nan.root_cause or {}).get("code") == "NON_FINITE_NUMERIC"
