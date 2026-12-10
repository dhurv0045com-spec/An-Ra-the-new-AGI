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
from experiments.x9.launch_x9a import current_source_commit, qualify_production_configs, run_campaign, run_preflight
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


def test_historical_strict_gauntlet_extraction_and_unbounded_screening(tmp_path: Path) -> None:
    from experiments.x6.models import build_x6_model
    from experiments.x7.models import build_x7_backbone_spec
    from experiments.x7b.models import X7BCognitiveModel
    from experiments.x8.models import build_x8_model
    from experiments.x9 import historical as hist_mod
    from experiments.x9.historical import screen_historical_checkpoints

    # 1. Verify _evaluate_gold_logp_and_exact is completely purged from historical.py
    hist_src = Path(hist_mod.__file__).read_text(encoding="utf-8")
    assert "_evaluate_gold_logp_and_exact" not in hist_src

    # 2. Build WEIGHTS_ARCHIVE zip with 10 diverse checkpoints (> old 8 cap) + 1 incompatible checkpoint
    archive_path = tmp_path / "HIST_MULTI_ARCHIVE.zip"
    specs = [
        ("x9_s9ref", "X9-S9-Ref", "tiny", build_x9_model("X9-S9-Ref", scale="tiny", seed=7)),
        ("x9_elmol", "X9-ELMOL", "tiny", build_x9_model("X9-ELMOL", scale="tiny", seed=19)),
        ("x8_hint", "H-INT+", "tiny", build_x8_model("H-INT+", scale="tiny", seed=7)),
        ("x8_href", "H-Ref+", "tiny", build_x8_model("H-Ref+", scale="tiny", seed=19)),
        ("x7_pref", "P-Ref+", "tiny", X7BCognitiveModel("P-Ref+", build_x7_backbone_spec("tiny"), seed=7)),
        ("x7_cmem", "C-MEM+", "tiny", X7BCognitiveModel("C-MEM+", build_x7_backbone_spec("tiny"), seed=19)),
        ("x6_rref", "R-Ref", "tiny", build_x6_model("R-Ref", scale="tiny", seed=7)),
        ("x6_pref", "P-Ref", "tiny", build_x6_model("P-Ref", scale="tiny", seed=19)),
        ("x9_pdtam", "X9-PDTAM", "tiny", build_x9_model("X9-PDTAM", scale="tiny", seed=7)),
        ("x9_metacog", "X9-Metacog", "tiny", build_x9_model("X9-Metacog", scale="tiny", seed=19)),
    ]
    tmp_files = tmp_path / "stage_pt"
    tmp_files.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w") as zf:
        for idx, (jid, arch, scale, mod) in enumerate(specs):
            pt = tmp_files / f"{jid}.pt"
            torch.save(
                {
                    "architecture": arch,
                    "scale": scale,
                    "model_state_dict": mod.state_dict(),
                    "optimizer_state_dict": {"state": {}},
                    "rng_state": {"torch_cpu": torch.get_rng_state()},
                },
                pt,
            )
            zf.write(pt, arcname=f"jobs/{jid}/checkpoint.pt")
            zf.writestr(
                f"jobs/{jid}/receipt.json",
                json.dumps({"job_id": jid, "architecture": arch, "scale": scale, "source_commit": f"{idx:040x}"}),
            )
        # Add 1 incompatible state-dict checkpoint that must be rejected cleanly
        bad_pt = tmp_files / "bad.pt"
        torch.save({"architecture": "X9-S9-Ref", "scale": "tiny", "model_state_dict": {"bogus": torch.zeros(2)}}, bad_pt)
        zf.write(bad_pt, arcname="jobs/bad_job/checkpoint.pt")
        zf.writestr("jobs/bad_job/receipt.json", json.dumps({"job_id": "bad_job", "architecture": "X9-S9-Ref", "scale": "tiny"}))

    inv = discover_and_inventory_historical_inputs(tmp_path)
    res = screen_historical_checkpoints(
        inv,
        extract_root=tmp_path / "extracted",
        budget_seconds=120.0,
        device="cpu",
        run_full_gauntlet_t2=False,
    )
    assert res["scorer"] == "gauntlet_v2_strict"
    # The fixture has 11 loose files AND 11 identical ZIP members. A full
    # pass must resolve all 22 references to exactly 11 byte identities.
    assert res["candidate_reference_count"] == 22
    assert res["references_examined"] == 22
    assert res["total_unique_candidates"] == 11
    assert res["unique_checkpoint_hashes_observed"] == 11
    assert res["duplicate_checkpoints_skipped"] == 11
    assert res["unresolved_identity_reference_count"] == 0
    assert res["candidate_count_is_upper_bound"] is False
    assert res["screened_count"] == 11  # Proves the old 8-checkpoint limit is gone
    screened_ok = [r for r in res["results"] if r.get("status") == "SCREENED"]
    incompat = [r for r in res["results"] if r.get("status") == "INCOMPATIBLE_STATE_DICT"]
    assert len(screened_ok) == 10
    assert len(incompat) == 1
    assert all(r["checkpoint_class"] == "exact_resume" for r in screened_ok)

    # 3. Verify budget-aware early stopping on tight budget
    tight = screen_historical_checkpoints(
        inv,
        extract_root=tmp_path / "extracted_tight",
        budget_seconds=0.0001,
        device="cpu",
        run_full_gauntlet_t2=False,
    )
    assert tight["budget_exhausted"] is True
    assert tight["screened_count"] == 1
    # A short budget leaves the duplicate identity of unread ZIP members
    # unknown. Report physical references instead of inventing a unique count.
    assert tight["skipped_for_budget_unit"] == "physical_checkpoint_references"
    assert tight["candidate_reference_count"] == 22
    assert tight["references_examined"] == 1
    assert tight["skipped_for_budget"] == 21
    assert tight["unique_checkpoint_hashes_observed"] == 1
    assert tight["unresolved_identity_reference_count"] == 21
    assert tight["candidate_count_is_upper_bound"] is True
    assert tight["duplicate_checkpoints_skipped"] == 0

    # Exercise an actual ZIP-only checkpoint: mixed inputs can otherwise
    # satisfy the full-pass assertions entirely from the loose copies.
    zip_only = {**inv, "unique_weight_files": []}
    zip_tight = screen_historical_checkpoints(
        zip_only, extract_root=tmp_path / "zip_only",
        budget_seconds=0.0001, device="cpu", run_full_gauntlet_t2=False,
    )
    assert zip_tight["candidate_reference_count"] == 11
    assert zip_tight["screened_count"] == 1
    assert zip_tight["skipped_for_budget"] == 10
    assert zip_tight["results"][0]["status"] == "SCREENED"
    assert zip_tight["results"][0]["origin_archive"].startswith("HIST_MULTI_ARCHIVE.zip:")
    assert not list((tmp_path / "zip_only").glob("one-checkpoint-*"))

    exhausted = screen_historical_checkpoints(
        zip_only, extract_root=tmp_path / "zero_budget",
        budget_seconds=0.0, device="cpu", run_full_gauntlet_t2=False,
    )
    assert exhausted["references_examined"] == 0
    assert exhausted["screened_count"] == 0
    assert exhausted["skipped_for_budget"] == 11
    assert exhausted["candidate_count_is_upper_bound"] is True


def test_production_config_qualification_covers_all_unique_x9a_sigs() -> None:
    jobs = build_x9_registry("X9A")
    expected_sigs = {(j.architecture, j.scale, j.objective, j.optimizer, j.recipe, j.continual_mode) for j in jobs}
    qual = qualify_production_configs(jobs)
    assert qual["passed"] is True, qual
    assert qual["unique_config_count"] == len(expected_sigs)
    assert len(qual["results"]) == len(expected_sigs) * len(qual["devices_qualified"])
    for device in qual["devices_qualified"]:
        assert sum(r["device"] == device for r in qual["results"]) == len(expected_sigs)
    assert all(r["passed"] for r in qual["results"])
    if not torch.cuda.is_available():
        assert qual["pending_dual_t4_preflight"] is True
        assert qual["cuda_production_qualified"] is False


def test_worker_rng_isolation_and_concurrent_determinism(tmp_path: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from experiments.x9.launch_x9a import _run_x9_job_process_entry
    from experiments.x9.worker import run_x9_job

    job = [j for j in build_x9_registry("X9A") if j.job_id == "X9A_DISC_A18_S9_7"][0]
    commit = current_source_commit()

    # 1. Caller RNG state must remain strictly untouched by run_x9_job (fork_rng protection)
    torch.manual_seed(424242)
    rng_before = torch.get_rng_state().clone()
    seq_res = run_x9_job(
        job,
        tmp_path / "seq",
        "cpu",
        source_commit=commit,
        scale_override="tiny",
        updates_override=2,
        eval_per_panel=4,
        run_gauntlet_qual=False,
        run_gauntlet_eval=False,
    )
    assert torch.equal(rng_before, torch.get_rng_state())

    # 2. Concurrent spawned worker processes produce bit-exact weights & identical final_loss
    mp_ctx = multiprocessing.get_context("spawn")
    common = {
        "job": job,
        "device_str": "cpu",
        "source_commit": commit,
        "scale_override": "tiny",
        "updates_override": 2,
        "eval_per_panel": 4,
        "run_gauntlet_qual": False,
        "run_gauntlet_eval": False,
    }
    with ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool:
        f1 = pool.submit(_run_x9_job_process_entry, {**common, "work_dir": tmp_path / "par1"})
        f2 = pool.submit(_run_x9_job_process_entry, {**common, "work_dir": tmp_path / "par2"})
        p1, p2 = f1.result(), f2.result()

    assert seq_res["rng_isolated"] is True
    assert abs(float(p1["final_loss"]) - float(seq_res["final_loss"])) <= 1e-7
    assert abs(float(p2["final_loss"]) - float(seq_res["final_loss"])) <= 1e-7
    sd_seq = torch.load(Path(str(seq_res["checkpoint_abs_path"])), map_location="cpu", weights_only=False)["model_state_dict"]
    for label, res_x in (("par1", p1), ("par2", p2)):
        sd_x = torch.load(Path(str(res_x["checkpoint_abs_path"])), map_location="cpu", weights_only=False)["model_state_dict"]
        for k in sd_seq:
            assert torch.equal(sd_seq[k], sd_x[k]), f"{label} weight drift at {k}"


def test_dynamic_expansion_and_continual_optimizer_ownership() -> None:
    from experiments.x9.objectives import sync_optimizer_ownership
    from v5_training.optimizer import validate_parameter_ownership

    cases = x9_training_batch(7, 0, recipe="curator_v2", batch_size=2)
    for opt_name in ("adamw", "muon_v3"):
        # 1. SFPE expansion retains exact ownership and trains new parameters
        m_sfpe = build_x9_model("X9-SFPE", scale="tiny", seed=7)
        assert m_sfpe.sfpe.extra_in.weight.requires_grad is False
        assert m_sfpe.sfpe.extra_out.weight.requires_grad is False
        opt = build_x9_optimizer(m_sfpe, optimizer_name=opt_name, lr=1e-3, weight_decay=0.0)
        validate_parameter_ownership(m_sfpe, opt, allow_frozen=True)

        assert m_sfpe.expand_capacity_preserving_() is True
        mig = sync_optimizer_ownership(opt, m_sfpe, optimizer_name=opt_name, lr=1e-3, weight_decay=0.0)
        assert mig["ownership_verified"] is True
        assert any("sfpe.extra_out.weight" in n for n in mig["added_param_names"])
        validate_parameter_ownership(m_sfpe, opt, allow_frozen=True)

        before_w = m_sfpe.sfpe.extra_out.weight.detach().clone()
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_x9_loss(m_sfpe, cases, objective="n07v5-residual-ce")
        loss.backward()
        assert m_sfpe.sfpe.extra_out.weight.grad is not None
        opt.step()
        assert float((m_sfpe.sfpe.extra_out.weight - before_w).abs().max().item()) > 0.0

        # 2. CSB-GSNP task consolidation prunes replaced active_coeffs and owns new ones
        m_csb = build_x9_model("X9-CSB-GSNP", scale="tiny", seed=7)
        opt_c = build_x9_optimizer(m_csb, optimizer_name=opt_name, lr=1e-3, weight_decay=0.0)
        validate_parameter_ownership(m_csb, opt_c, allow_frozen=True)
        loss_c1, _ = compute_x9_loss(m_csb, cases, objective="csb-gsnp-continual")
        loss_c1.backward()
        opt_c.step()

        assert m_csb.consolidate_continual_task_() == 1
        mig_c = sync_optimizer_ownership(opt_c, m_csb, optimizer_name=opt_name, lr=1e-3, weight_decay=0.0)
        assert mig_c["ownership_verified"] is True
        assert mig_c["pruned_stale_param_count"] == len(m_csb.csb_adapters)
        assert len(mig_c["added_param_names"]) == len(m_csb.csb_adapters)
        validate_parameter_ownership(m_csb, opt_c, allow_frozen=True)

        opt_c.zero_grad(set_to_none=True)
        loss_c2, _ = compute_x9_loss(m_csb, cases, objective="csb-gsnp-continual")
        loss_c2.backward()
        assert m_csb.csb_adapters[0].active_coeffs.grad is not None
        opt_c.step()


def test_measured_admission_safe_interruption_and_verified_continuation(tmp_path: Path) -> None:
    from experiments.x9.worker import run_x9_job

    jobs = build_x9_registry("X9A")
    sfpe_job = [j for j in jobs if j.job_id == "X9A_DISC_A14_S9_7"][0]
    csb_job = [j for j in jobs if j.job_id == "X9A_DISC_A12_S9_7"][0]
    commit = current_source_commit()

    # Compare uninterrupted 4-update run vs interrupted at 2 + resumed to 4
    for tag, j in (("sfpe", sfpe_job), ("csb", csb_job)):
        unint_dir = tmp_path / f"{tag}_unint"
        full_rec = run_x9_job(
            j,
            unint_dir,
            "cpu",
            source_commit=commit,
            scale_override="tiny",
            updates_override=4,
            eval_per_panel=4,
            run_gauntlet_qual=False,
            run_gauntlet_eval=False,
        )
        res_dir = tmp_path / f"{tag}_res"
        part_rec = run_x9_job(
            j,
            res_dir,
            "cpu",
            source_commit=commit,
            scale_override="tiny",
            updates_override=4,
            eval_per_panel=4,
            run_gauntlet_qual=False,
            run_gauntlet_eval=False,
            interrupt_after_updates=3,
        )
        assert part_rec["status"] == "INTERRUPTED"
        assert part_rec["completed_updates"] == 3
        cont_rec = run_x9_job(
            j,
            res_dir,
            "cpu",
            source_commit=commit,
            scale_override="tiny",
            updates_override=4,
            eval_per_panel=4,
            run_gauntlet_qual=False,
            run_gauntlet_eval=False,
        )
        assert cont_rec["status"] == "COMPLETED"
        assert cont_rec["resumed_from_interrupted"] is True
        assert abs(float(cont_rec["final_loss"]) - float(full_rec["final_loss"])) <= 1e-6

    # Also test launch_x9a full campaign interruption + zip export + resume continuation end-to-end
    ses1 = tmp_path / "ses1"
    s1 = run_campaign(
        output_dir=ses1,
        mode="cpu_canary",
        devices=["cpu"],
        scale_override="tiny",
        updates_override=2,
        max_jobs=1,
        eval_per_panel=4,
        kaggle_input_root=tmp_path / "empty_input",
        interrupt_after_updates=1,
    )
    assert len(s1["interrupted_jobs"]) == 1
    assert s1["completed_jobs"] == 0
    assert (ses1 / "RUNTIME_ADMISSION_PLAN.json").is_file()
    assert s1["full_zip_binary_audit"]["passed"] is True
    assert s1["full_zip_binary_audit"]["verified_checkpoints"] == 1

    ses2 = tmp_path / "ses2"
    s2 = run_campaign(
        output_dir=ses2,
        mode="cpu_canary",
        resume_inputs=[ses1 / "ELENDRIL_V8_X9A_FULL.zip"],
        devices=["cpu"],
        scale_override="tiny",
        updates_override=2,
        max_jobs=1,
        eval_per_panel=4,
        kaggle_input_root=tmp_path / "empty_input",
    )
    assert s2["completed_jobs"] == 1
    assert s2["interrupted_jobs"] == []
    rec2 = json.loads((ses2 / "jobs" / "X9A_DISC_A01_S9_7" / "receipt.json").read_text(encoding="utf-8"))
    assert rec2["resumed_from_interrupted"] is True
    assert s2["full_zip_binary_audit"]["passed"] is True


def test_metacog_controller_matches_module_device_and_meta_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.x8.hexcore import VerifierResidualStoppingController as X8StoppingController
    from experiments.x9.donors import ExecutedMetacognitiveController

    ctrl = ExecutedMetacognitiveController()
    seen_devices: list[tuple[torch.device, ...]] = []
    orig_forward = ctrl.stopping.forward

    def _spy_forward(res_t: torch.Tensor, p_t: torch.Tensor, m_t: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        seen_devices.append((res_t.device, p_t.device, m_t.device, e_t.device))
        return orig_forward(res_t, p_t, m_t, e_t)

    monkeypatch.setattr(ctrl.stopping, "forward", _spy_forward)
    action = ctrl.decide_action(
        structural_residual=0.0,
        top1_prob=0.9,
        margin=0.8,
        norm_entropy=0.1,
        step_idx=0,
        max_steps=3,
    )
    assert action in ExecutedMetacognitiveController.ACTIONS
    expected_dev = next(ctrl.stopping.parameters()).device
    assert seen_devices and all(d == expected_dev for d in seen_devices[0])

    # Move stopping controller to 'meta' device and pass CPU tensors: forward must align to module device cleanly.
    meta_stop = X8StoppingController().to("meta")
    out_meta = meta_stop(
        torch.tensor([0.0]),
        torch.tensor([0.9]),
        torch.tensor([0.8]),
        torch.tensor([0.1]),
    )
    assert out_meta.device.type == "meta"


def test_preflight_qualify_exercises_metacog_and_obligation_evidence_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import experiments.x9.launch_x9a as lx

    metacog_calls: list[str] = []
    jobs = build_x9_registry("X9A")
    sample_jobs = [j for j in jobs if j.job_id in ("X9A_DISC_A01_S9_7", "X9A_DISC_A18_S9_7")]
    orig_build_x9_model = lx.build_x9_model

    def _tracked_build(arch: str, scale: str = "S9", *, seed: int = 7):
        m = orig_build_x9_model(arch, scale=scale, seed=seed)
        if hasattr(m, "execute_metacognitive_inference"):
            orig_mc = m.execute_metacognitive_inference

            def _wrapped_mc(prompt: str, **kwargs):
                metacog_calls.append(arch)
                return orig_mc(prompt, **kwargs)

            m.execute_metacognitive_inference = _wrapped_mc  # type: ignore[method-assign]
        return m

    monkeypatch.setattr(lx, "build_x9_model", _tracked_build)
    qual = qualify_production_configs(sample_jobs, devices=["cpu"])
    assert qual["passed"] is True, qual
    assert len(metacog_calls) == len(sample_jobs)

    res = run_campaign(
        output_dir=tmp_path / "ob_canary",
        mode="cpu_canary",
        devices=["cpu"],
        scale_override="tiny",
        updates_override=1,
        max_jobs=1,
        eval_per_panel=4,
        kaggle_input_root=tmp_path / "empty_input",
        hist_budget_seconds=5.0,
    )
    ob = res["obligation_completion"]
    assert not any("CARRY_X7B_CONFIRMATION_HANDOFF" in d for d in ob.get("defects", ())), ob
    assert not any("OBLIGATION_MISSING_EVIDENCE:X9A_" in d for d in ob.get("defects", ())), ob
