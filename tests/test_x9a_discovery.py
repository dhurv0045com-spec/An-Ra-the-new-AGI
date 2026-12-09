"""Comprehensive Tier-1/Tier-2/Level-8 verification suite for AN-RA V8-X9A."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import zipfile

import pytest
import torch

from anra_v5.palantiri import (
    GauntletBridge,
    audit_matched_exposure,
    decode_generated_bytes,
    verify_pinned_notebook_bytes,
)
from experiments.x9.data import audit_x9_split_custody, build_x9_eval_panels, infer_max_new_bytes, x9_training_batch
from experiments.x9.donors import (
    DONOR_REGISTRY,
    HexCoreMuonV3,
    run_donor_tier1_verification,
)
from experiments.x9.gauntlet_adapter import (
    X9SubjectAdapter,
    gauntlet_evaluate_x9_checkpoint,
    gauntlet_qualify_x9_subject,
)
from experiments.x9.historical import discover_and_inventory_historical_inputs
from experiments.x9.hx_pack import (
    HEXCORE_GAUNTLET_EXT_VERSION,
    run_hx01_hx13_suite,
    run_x8_defect_regression_suite,
)
from experiments.x9.launch_x9a import current_source_commit, run_campaign, run_preflight
from experiments.x9.models import (
    X9_ALL_ARCHITECTURES,
    build_x9_model,
    x9_parameter_parity_report,
)
from experiments.x9.notebook_x9a import build_x9a_notebook, write_and_verify_x9a_notebook
from experiments.x9.objectives import build_runtime_optimizer_receipt, build_x9_optimizer, compute_x9_loss
from experiments.x9.plan import (
    X9_EFFECTIVE_BATCH,
    X9_PREREGISTERED_CORRECTIVE_RULES,
    build_x9_registry,
    initialize_x9_obligation_ledger,
)


def test_all_19_donors_and_hx01_hx13_and_x8_regressions() -> None:
    assert len(DONOR_REGISTRY) == 19
    assert HEXCORE_GAUNTLET_EXT_VERSION == "2.0.0-hx13"

    donor_res = run_donor_tier1_verification()
    assert donor_res["all_passed"] is True, donor_res

    hx_res = run_hx01_hx13_suite()
    assert hx_res["all_passed"] is True, hx_res
    assert len(hx_res["tests"]) == 13

    reg_res = run_x8_defect_regression_suite()
    assert reg_res["all_passed"] is True, reg_res
    assert len(reg_res["checks"]) >= 6


def test_s9_param_scale_parity_and_split_disjointness() -> None:
    s9_ref = build_x9_model("X9-S9-Ref", scale="S9", seed=7)
    s9_params = sum(p.numel() for p in s9_ref.parameters())
    assert 6_500_000 <= s9_params <= 12_500_000, f"Unexpected S9 params: {s9_params}"

    parity = x9_parameter_parity_report("S9")
    assert parity["all_passed"] is True, parity
    for name, row in parity["pairs"].items():
        assert row["parity_delta"] <= 0.02, f"{name}: {row}"

    custody = audit_x9_split_custody()
    assert custody["passed"] is True, custody
    assert custody["split_disjointness"]["passed"] is True


def test_all_18_architectures_u0000_init_train_fp16_and_0xb5_safety() -> None:
    assert len(X9_ALL_ARCHITECTURES) == 18
    cases = x9_training_batch(7, 0, recipe="curator_v2", batch_size=2)
    b5 = decode_generated_bytes([0xB5])
    assert b5["valid_utf8"] is False
    assert isinstance(b5["text"], str) and len(b5["text"]) > 0

    for arch in X9_ALL_ARCHITECTURES:
        m = build_x9_model(arch, scale="tiny", seed=7)
        m.train()
        opt = build_x9_optimizer(m, optimizer_name="muon_v3" if arch == "X9-Triplet" else "adamw")
        rec = build_runtime_optimizer_receipt(opt)
        if arch == "X9-Triplet":
            assert rec["optimizer_class"] == "HexCoreMuonV3"
            assert isinstance(opt, HexCoreMuonV3)
        else:
            assert rec["optimizer_class"] == "AdamW"
        loss, _ = compute_x9_loss(m, cases, objective="elmol-error-localized" if "ELMOL" in arch else "pure-ce")
        assert torch.isfinite(loss), f"Non-finite loss on {arch}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        m.eval()
        preds = m.generate_bytes_batch(
            [str(cases[0]["prompt"])],
            max_new_bytes_list=[infer_max_new_bytes(cases[0])],
        )
        assert isinstance(preds, list) and len(preds) == 1 and isinstance(preds[0], str)


def test_x9_subject_adapter_gauntlet_qualify_and_frozen_t2_eval(tmp_path: Path) -> None:
    m = build_x9_model("X9-ELMOL", scale="tiny", seed=7)
    before_bytes = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())
    ).hexdigest()

    adapter = X9SubjectAdapter(
        m,
        subject_id="test_elmol",
        architecture_id="X9-ELMOL",
        algorithm_id="elmol-error-localized",
        data_id="curator_v2",
        training_exposure={"updates": 2, "effective_batch": X9_EFFECTIVE_BATCH, "scale": "tiny"},
    )
    qual = gauntlet_qualify_x9_subject(adapter, out_dir=tmp_path / "qual")
    assert qual["integrity_gate_passed"] is True, qual
    assert qual["verified"] is True, qual
    assert "rating_profiles" in qual and len(qual["rating_profiles"]) >= 1

    ev = gauntlet_evaluate_x9_checkpoint(adapter, out_dir=tmp_path / "eval", stage="final")
    assert ev["weights_mutated"] is False, ev
    assert ev["integrity_gate_passed"] is True, ev
    assert ev["verified"] is True, ev

    after_bytes = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())
    ).hexdigest()
    assert before_bytes == after_bytes


def test_historical_scanner_distinguishes_weights_vs_no_weights(tmp_path: Path) -> None:
    no_weights_zip = tmp_path / "X8_ALL_69_RESULTS.zip"
    with zipfile.ZipFile(no_weights_zip, "w") as zf:
        zf.writestr("FINAL_STATUS.json", json.dumps({"status": "COMPLETE"}))

    weights_zip = tmp_path / "ELENDRIL_V8_X7_WEIGHTS.zip"
    pt_buf = tmp_path / "tmp_ckpt.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(2, 2)}}, pt_buf)
    with zipfile.ZipFile(weights_zip, "w") as zf:
        zf.write(pt_buf, arcname="jobs/job1/checkpoint.pt")
    pt_buf.unlink()

    inv = discover_and_inventory_historical_inputs(tmp_path)
    assert inv["exists"] is True
    by_name = {Path(a["path"]).name: a for a in inv["archives"]}
    assert by_name["X8_ALL_69_RESULTS.zip"]["classification"] == "NO_WEIGHTS_ARCHIVE"
    assert by_name["ELENDRIL_V8_X7_WEIGHTS.zip"]["classification"] == "WEIGHTS_ARCHIVE"
    assert by_name["ELENDRIL_V8_X7_WEIGHTS.zip"]["weight_binary_count"] == 1


def test_x9a_registry_and_cpu_canary_end_to_end_custody(tmp_path: Path) -> None:
    jobs = build_x9_registry("X9A")
    assert len(jobs) == 54
    for j in jobs:
        assert j.effective_batch == X9_EFFECTIVE_BATCH
        assert j.microbatch * j.grad_accum == X9_EFFECTIVE_BATCH

    # Verify G-CORR job resolver contract directly with GauntletBridge
    gcorr = [j for j in jobs if j.dynamic_gauntlet_routed][0]
    resolver = GauntletBridge.build_job_resolver(X9_PREREGISTERED_CORRECTIVE_RULES)
    patched = resolver(
        gcorr.to_session_job(),
        {
            gcorr.depends_on[0]: {
                "gauntlet_diagnostics": {
                    "findings": [
                        {
                            "finding_id": "f1",
                            "evidence_ids": ["C4-01"],
                            "epistemic_status": "CAUSAL_MECHANISM_BYPASSED",
                            "symptom": "state transport bypassed",
                            "blocking": True,
                        }
                    ]
                }
            }
        },
    )
    assert patched.architecture == "X9-ELMOL"

    # Run bounded CPU canary through launch_x9a cleanly
    out_dir = tmp_path / "x9a_canary"
    preflight = run_preflight(out_dir, kaggle_input_root=tmp_path / "empty_input")
    assert preflight["passed"] is True, preflight

    final = run_campaign(
        output_dir=out_dir,
        mode="cpu_canary",
        devices=["cpu"],
        scale_override="tiny",
        updates_override=2,
        eval_per_panel=4,
        kaggle_input_root=tmp_path / "empty_input",
    )
    assert final["status"] == "PARTIAL", final  # 4 of 54 selected in cpu_canary -> PARTIAL, zero failures
    assert final["failures"] == []
    assert final["completed_jobs"] == 4
    assert final["full_zip_binary_audit"]["passed"] is True
    assert final["full_zip_binary_audit"]["verified_checkpoints"] == 4
    assert all(final["exposure_audits"].values())

    handoff = json.loads((out_dir / "X9A_TO_X9B_HANDOFF.json").read_text(encoding="utf-8"))
    assert handoff["confirm_panel_used"] is False
    assert len(handoff["selected_architectures"]) >= 1

    # Re-verify ELENDRIL_V8_X9A_FULL.zip contains binary .pt weights
    with zipfile.ZipFile(out_dir / "ELENDRIL_V8_X9A_FULL.zip", "r") as zf:
        pt_members = [n for n in zf.namelist() if n.endswith("checkpoint.pt")]
        assert len(pt_members) == 4


def test_x9a_notebook_ast_and_byte_parity(tmp_path: Path) -> None:
    commit = current_source_commit()
    nb = build_x9a_notebook(commit)
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])))
    nb_path = tmp_path / "ELENDRIL_V8_X9A_KAGGLE_T4X2.ipynb"
    info = write_and_verify_x9a_notebook(commit, output_path=nb_path)
    assert info["byte_check"]["match"] is True
    assert verify_pinned_notebook_bytes(nb_path, nb)["match"] is True
