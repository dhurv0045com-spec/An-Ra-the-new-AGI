"""Comprehensive verification suite for AN-RA V8-X6 (fixes D1-D7 & S0-S4 adaptive research)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from anra_v5.palantiri import (
    CampaignOrchestrator,
    SessionJob,
    dump_json_safe,
    export_session_archives,
    verify_full_mode_dispatch,
)

from experiments.x6 import (
    B1_BRIDGE_FACTORS,
    X6_22_FAMILIES,
    X6_ARCHITECTURES,
    X6_DISCOVERY_SEEDS,
    X6_OBJECTIVES,
    audit_existing_x5_donors,
    build_semantic_group,
    build_x6_b1_all_schedules,
    build_x6_campaign_ledger,
    build_x6_model,
    build_x6_split,
    build_x6_stage_schedule,
    compute_x6_objective_losses,
    evaluate_c_depth_scaling,
    evaluate_c_mem_role_reversal,
    evaluate_c_transport_interchange,
    evaluate_d_graft_controls,
    prepack_x6_batches,
    run_x6_end_to_end_canary,
    run_x6_negative_fixtures,
    run_x6_resume_and_fault_suite,
    run_x6_single_job,
    run_x6_stage_a_qualification,
    save_x6_custody_checkpoint,
    verify_x6_split_and_prompt_disjointness,
)
from experiments.x6.oracle import PublicOracleX6Decoder, X6_DEFAULT_KERNEL, parse_public_prompt
from experiments.x6.schedule import _NARROW_MOTIF_BY_SEED, counterbalanced_device_for_cell


def _oracle_typed(case: dict) -> str:
    obs = X6_DEFAULT_KERNEL.observe(X6_DEFAULT_KERNEL.initial_state(case))
    act = PublicOracleX6Decoder().propose_with_telemetry(obs)
    return f"{act.operation}:{act.argument}" if act.argument is not None else act.operation


def test_d1_d2_oracle_agreement_across_all_22_families_and_edits() -> None:
    """Fix D1 (C07 leaf mutation) & D2 (Type-E tool toggle sync): 0/N oracle disagreements."""
    total_checked = 0
    for fam in X6_22_FAMILIES:
        for motif_id in (0, 1, 2, 3):
            for et in ("B", "E"):
                ca, cb = build_semantic_group(
                    fam,
                    motif_id=motif_id,
                    instance_index=10 + motif_id,
                    split="dev",
                    edit_type=et,
                    renderer_pair=(0, 1),
                    group_ordinal=motif_id,
                )
                for case in (ca, cb):
                    parsed = parse_public_prompt(case["prompt"])
                    pred = _oracle_typed(case)
                    assert pred == case["private_gold"]["typed_target"], (
                        f"Oracle mismatch fam={fam} motif={motif_id} et={et} "
                        f"oracle={pred!r} gold={case['private_gold']['typed_target']!r} prompt={case['prompt']!r}"
                    )
                    if int(parsed["tools"].get("R", 0)) if isinstance(parsed.get("tools"), dict) else int(case["available_tools"].get("retrieve", False)) == 0:
                        assert not pred.startswith("RETRIEVE:"), f"RETRIEVE when R=0: {case['prompt']}"
                    if (not case["available_tools"].get("retrieve", False)) and pred.startswith("RETRIEVE"):
                        assert False, f"RETRIEVE when R=0: {case['prompt']}"
                    if int(parsed.get("_COST", 1)) == 1 and case["family"] in ("X05", "X09", "X11") and case["available_tools"].get("query", False) and str(case["private_gold"]["gold_op"]) == "ABSTAIN":
                        assert False, f"Unexpected ABSTAIN when query is open on {fam}: {case['prompt']}"
                    # Explicit closed-loop environment check when turn-0 is QUERY or RETRIEVE:
                    if pred in ("QUERY", "RETRIEVE"):
                        st0 = X6_DEFAULT_KERNEL.initial_state(case)
                        st1 = X6_DEFAULT_KERNEL.step(st0, pred, None)
                        assert st1["obs_notes"], f"Missing observation note after {pred}"
                        op2, arg2 = X6_DEFAULT_KERNEL.ideal_action(st1)
                        assert op2 == "ANSWER" and str(arg2) == str(case["private_gold"]["resolved_answer"])
                    total_checked += 1
    assert total_checked == 22 * 4 * 2 * 2


def test_d3_d4_counterbalancing_and_prompt_ast_disjointness() -> None:
    """Fix D3 (counterbalanced (0,1)/(1,0)) & D4 (zero prompt or AST overlap, including C04/C07 Type-B)."""
    counts = {0: 0, 1: 0}
    for ord_idx in range(16):
        ca, cb = build_semantic_group(
            "X01",
            motif_id=0,
            instance_index=ord_idx,
            split="dev",
            edit_type="B",
            group_ordinal=ord_idx,
        )
        r0 = int(ca["renderer_id"])
        r1 = int(cb["renderer_id"])
        assert {r0, r1} == {0, 1}
        counts[r0] += 1
        assert ca["private_gold"]["resolved_answer"] != cb["private_gold"]["resolved_answer"]
    assert counts[0] == counts[1] == 8

    splits = {sp: build_x6_split(split=sp, per_family=12, rng_namespace="test_disj") for sp in ("train", "dev", "confirm", "ood_transfer")}
    disj = verify_x6_split_and_prompt_disjointness(splits)
    assert disj["passed"], f"Disjointness failed: {disj}"

    for fam in ("C04_COMPOSITIONAL_SCAN", "C07_HIERARCHICAL_LISTOPS"):
        for i in range(12):
            ta, tb = build_semantic_group(fam, motif_id=0, instance_index=i, split="train", edit_type="B", group_ordinal=i)
            da, db = build_semantic_group(fam, motif_id=0, instance_index=i, split="dev", edit_type="B", group_ordinal=i)
            assert {ta["prompt"], tb["prompt"]}.isdisjoint({da["prompt"], db["prompt"]})


def test_stage_a_qualification_all_17_archs_and_negative_fixtures() -> None:
    """Verify Stage A: 0 overlaps, 0 conflicts, 8 shortcuts blocked, Bellman DP < 1e-8, 0xB5, ALL 17 archs FP16+grad."""
    neg = run_x6_negative_fixtures()
    assert neg["passed"], f"Planted X5 negative fixtures failed to trigger: {neg}"

    rep = run_x6_stage_a_qualification(canary=False)
    assert rep["all_passed"], f"Stage A qualification failed: {json.dumps(rep, indent=2)}"
    assert set(rep["arch_fp16_and_grad"].keys()) == set(X6_ARCHITECTURES)
    for arch, res in rep["arch_fp16_and_grad"].items():
        assert res["fp16_passed"], f"FP16 autocast failed on {arch}"
        assert res["grad_passed"], f"Gradient flow failed on {arch}"
    assert rep["frozen_query_answer_dp"]["bellman_residual"] < 1e-8
    assert rep["shortcut_audit"]["all_shortcuts_blocked"] is True
    assert rep["b30_grammar_norm"]["passed"] is True


def test_d6_b1_bridge_schedule_symmetry_motifs_and_byte_parity() -> None:
    """Fix D6: distinct narrow motifs (7:0, 19:1, 41:2), balanced devices, and byte-parity across 16,384 presentations."""
    assert {s: _NARROW_MOTIF_BY_SEED[s] for s in (7, 19, 41)} == {7: 0, 19: 1, 41: 2}
    sched = build_x6_b1_all_schedules(seeds=(7, 19, 41), steps=1024, batch_size=16, repeated_parent_groups=512)
    assert sched["all_audits_passed"] is True, f"Audits failed: {sched['audits_by_seed']}"
    dev_map: dict[tuple[str, str], dict[str, int]] = {}
    for s in X6_DISCOVERY_SEEDS:
        for cov, exp in B1_BRIDGE_FACTORS:
            dev = counterbalanced_device_for_cell(coverage=cov, exposure=exp, init_seed=s)
            dev_map.setdefault((cov, exp), {"cuda:0": 0, "cuda:1": 0})[dev] += 1
            cell = sched["cells"][f"{cov}:{exp}:s{s}"]
            assert cell["total_presentations"] == 1024 * 16
            assert cell["renderer_pair_counts"]["(0,1)"] == cell["renderer_pair_counts"]["(1,0)"]
            if cov == "narrow":
                assert cell["narrow_motif_used"] == _NARROW_MOTIF_BY_SEED[s]
        assert sched["audits_by_seed"][s]["passed"] is True
    for cell_key, counts in dev_map.items():
        assert counts["cuda:0"] >= 1 and counts["cuda:1"] >= 1, f"Unbalanced device assignment for {cell_key}: {counts}"


def test_downstream_non_stub_schedules_objectives_and_mechanisms() -> None:
    """Verify non-stub schedules for every downstream stage, all 9 objectives, C-DEPTH/MEM/TRANSPORT & D-GRAFT controls."""
    ledger = build_x6_campaign_ledger(source_commit="1" * 40, canary=True)
    by_stage: dict[str, list[dict]] = {}
    for j in ledger["jobs"]:
        by_stage.setdefault(str(j["stage"]), []).append(j)
    assert set(by_stage.keys()) == {"S1", "S2", "S3", "S4"}
    assert ledger["total_jobs"] >= 90

    stage_roles_seen = set()
    for j in ledger["jobs"]:
        sched = build_x6_stage_schedule(j, canary=True)
        assert sched["steps"] == int(j["updates"])
        assert len(sched["batches"]) == int(j["updates"])
        assert sched["total_target_bytes"] > 0
        stage_roles_seen.add((j["stage"], j["role"], j["objective"]))
    assert ("S2", "pair_study_A", "B2-D4-ECCO") in stage_roles_seen
    assert ("S2", "pair_study_E", "B2-D4-ECCO") in stage_roles_seen
    assert ("S2", "b2_bridge", "B2-D2-ExactCF") in stage_roles_seen
    assert ("S2", "b2_bridge", "B2-D4-ECCO") in stage_roles_seen
    assert ("S2", "b3_rule", "B3.5-PersistMem") in stage_roles_seen
    assert ("S3", "stage_c_c2", "B2-D4-ECCO") in stage_roles_seen
    assert ("S4", "d1_sham", "B2-D4-ECCO") in stage_roles_seen

    b35_job = next(j for j in ledger["jobs"] if j["objective"] == "B3.5-PersistMem")
    b35_sched = build_x6_stage_schedule(b35_job, canary=True)
    packed = prepack_x6_batches(b35_sched, device="cpu")
    for obj in X6_OBJECTIVES:
        arch = "C-MEM" if obj == "B3.5-PersistMem" else "R-Ref"
        model = build_x6_model(arch, "tiny", seed=7)
        res = compute_x6_objective_losses(model, packed[0], objective=obj)
        loss = res["total_loss_t"]
        assert torch.isfinite(loss) and float(loss.item()) > 0.0
        assert res["eligible_target_bytes"] > 0
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    m_shamop = build_x6_model("C-REL-ShamOp", "tiny", seed=7)
    m_shamop.eval()
    with torch.no_grad():
        o_before = m_shamop(packed[0]["toks"][:2], packed[0]["pos"][:2], packed[0]["attn_mask"][:2], prompt_end_positions=packed[0]["ends"][:2])
        for p in m_shamop._sham_op_head.parameters():
            p.add_(5.0)
        o_after = m_shamop(packed[0]["toks"][:2], packed[0]["pos"][:2], packed[0]["attn_mask"][:2], prompt_end_positions=packed[0]["ends"][:2])
        assert torch.allclose(o_before["log_p_unified"], o_after["log_p_unified"], atol=1e-7)
        assert not torch.allclose(o_before["telemetry"]["sham_op_logits"], o_after["telemetry"]["sham_op_logits"], atol=1e-3)

    dev_sub = build_x6_split(split="dev", per_family=1)[:8]
    m_depth = build_x6_model("C-DEPTH", "tiny", seed=7)
    depth_rep = evaluate_c_depth_scaling(m_depth, dev_sub, device="cpu")
    assert "trajectory_by_steps" in depth_rep and "4" in depth_rep["trajectory_by_steps"]

    m_mem = build_x6_model("C-MEM", "tiny", seed=7)
    mem_rep = evaluate_c_mem_role_reversal(m_mem, device="cpu")
    assert mem_rep["state_changed_on_update"] is True and mem_rep["state_reset_clean"] is True

    m_tr = build_x6_model("C-TRANSPORT", "tiny", seed=7)
    tr_rep = evaluate_c_transport_interchange(m_tr, device="cpu")
    assert "graph_pair_acc" in tr_rep and "memory_pair_acc" in tr_rep

    m_parent = build_x6_model("C-REL", "tiny", seed=7)
    m_graft = build_x6_model("D-GRAFT", "tiny", seed=7)
    m_graft_sham = build_x6_model("D-GRAFT-Sham", "tiny", seed=7)
    loaded_g = m_graft.graft_from_parent_state_dict(m_parent.state_dict())
    loaded_s = m_graft_sham.graft_from_parent_state_dict(m_parent.state_dict())
    assert loaded_g > 0 and loaded_s > 0
    d_rep = evaluate_d_graft_controls(m_graft, m_graft_sham, dev_sub, device="cpu")
    assert "active_acc" in d_rep and "donor_off_acc" in d_rep and d_rep["sham_acc"] is not None


def test_s0_x5_donor_reuse_and_custody_inheritance(tmp_path: Path) -> None:
    """Create genuine signed mock V8-X5 FULL zip with real R-Ref checkpoints and verify S0 audit + S2 inheritance."""
    donor_stage = tmp_path / "x5_stage"
    export_dir = tmp_path / "x5_export"
    full_files: dict[str, Path] = {}
    src_sha = "1" * 40

    for exp in ("repeated", "fresh"):
        jid = f"X5-B1-broad-{exp}-s7"
        m = build_x6_model("R-Ref", "tiny", seed=7)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        ck_root = donor_stage / "jobs" / jid / "c"
        ckpt_sha = save_x6_custody_checkpoint(
            ck_root,
            model=m,
            optimizer=opt,
            scaler=None,
            scheduler=None,
            update_idx=4,
            sampler_cursor=4,
            precision_policy={"device": "cpu", "amp_fp16": False, "grad_clip": 1.0},
            spec_sha256="2" * 64,
            code_sha256=src_sha,
            data_sha256="3" * 64,
            target_updates=4,
            batch_size=16,
            architecture="R-Ref",
        )
        rec_p = donor_stage / "jobs" / jid / "JOB_RECEIPT.json"
        rec_p.write_text(
            dump_json_safe({
                "job_id": jid,
                "architecture": "R-Ref",
                "scale": "tiny",
                "init_seed": 7,
                "completed_updates": 4,
                "custody_checkpoint_sha256": ckpt_sha,
            }) + "\n",
            encoding="utf-8",
        )
        for fp in sorted((donor_stage / "jobs" / jid).rglob("*")):
            if fp.is_file():
                full_files[f"jobs/{jid}/{fp.relative_to(donor_stage / 'jobs' / jid).as_posix()}"] = fp

    summary_p = donor_stage / "SUMMARY.json"
    summary_p.write_text(dump_json_safe({"status": "PARTIAL", "note": "mock x5 donor"}) + "\n", encoding="utf-8")
    exp_rep = export_session_archives(
        donor_stage,
        export_dir,
        prefix="ELENDRIL_V8_X5",
        analysis_files={"SUMMARY.json": summary_p},
        summary_files={"SUMMARY.json": summary_p},
        evidence_files={"SUMMARY.json": summary_p},
        full_files=full_files,
        status="PARTIAL",
        source_commit=src_sha,
        protocol_sha256="4" * 64,
        include_v6_manifest=True,
        write_full_zip=True,
    )
    donor_zip = Path(exp_rep["archives"]["full"])

    s0_work = tmp_path / "s0_work"
    audit_rep = audit_existing_x5_donors(donor_zip, work_dir=s0_work, canary=True)
    assert audit_rep["status"] == "AUDITED", f"S0 audit failed: {audit_rep}"
    assert audit_rep["donor_count"] == 2
    assert "X5-B1-broad-repeated-s7" in audit_rep["donors"]
    assert "X5-B1-broad-fresh-s7" in audit_rep["donors"]

    staged_root = Path(audit_rep["donors"]["X5-B1-broad-repeated-s7"]["donor_root"])
    child_job = {
        "job_id": "X6-S2-B1M-broad-repeated-s7",
        "stage": "S2",
        "architecture": "R-Ref",
        "objective": "B1-PureCE",
        "coverage": "broad",
        "exposure": "repeated",
        "init_seed": 7,
        "order_seed": 2011,
        "updates": 2,
        "step_offset": 4,
        "scale": "tiny",
        "parent_job_ids": ["X6-S1-broad-repeated-s7", "X5-B1-broad-repeated-s7"],
        "inherit_from_parent": True,
        "source_commit": "a" * 40,
        "spec_sha256": "x5_inherit_test",
    }
    rec = run_x6_single_job(
        job=child_job,
        work_root=tmp_path / "child_work",
        device="cpu",
        canary=True,
        x5_donor_root=staged_root,
    )
    assert rec["status"] == "COMPLETE"
    assert rec["inherited_from"]["source"] == "x5_donor"
    assert rec["inherited_from"]["donor_job_id"] == "X5-B1-broad-repeated-s7"
    assert rec["inherited_from"]["global_update"] == 4


def test_fault_suite_and_end_to_end_s0_to_s4_adaptive_canary(tmp_path: Path) -> None:
    """Verify mid-step resume, ConfirmLock PARTIAL guard, S0->S4 progression, invalid gating & pre-export ANALYSIS zip."""
    fault = run_x6_resume_and_fault_suite(tmp_path / "fault")
    assert fault["all_passed"], f"Fault suite failed: {fault}"

    canary = run_x6_end_to_end_canary(tmp_path / "e2e", source_commit="e" * 40)
    assert canary["passed"], f"End-to-end S0->S4 canary failed: {canary}"
    summ = canary["summary"]
    assert summ["status"] == "COMPLETE"
    assert "X6-S4-D1-D-GRAFT-Sham-s19" in summ["gated_invalid_jobs"]
    assert summ["confirm_lock"]["unlocked"] is True
    assert summ["sealed_confirmation_status"] == "COMPLETE"
    assert canary["analysis_rescored_from_zip"] is True


def test_dual_gpu_full_dispatch_deferral_and_resume(tmp_path: Path) -> None:
    """Verify dual-GPU wave dispatch, deferral under tight clock, and multi-session completion for X6."""
    ledger = build_x6_campaign_ledger(source_commit="f" * 40, canary=False)
    s1_core = [j for j in ledger["jobs"] if j["stage"] == "S1" and j["role"] == "b1_bridge"]
    assert len(s1_core) == 12

    def _dispatch(run_root: Path, *, session_minutes: float, resume_input: Path | str | None = None) -> dict:
        sjobs = [
            SessionJob(
                job_id=str(j["job_id"]),
                architecture=str(j["architecture"]),
                init_seed=int(j["init_seed"]),
                order_seed=int(j["order_seed"]),
                updates=int(j["updates"]),
                device=str(j["device"]),
                session=str(j["stage"]),
                extra=dict(j),
            )
            for j in s1_core
        ]

        def _mock_runner(job: SessionJob, wroot: Path, dev: str) -> dict:
            jdir = run_root / "jobs" / job.job_id
            jdir.mkdir(parents=True, exist_ok=True)
            rec = {
                "job_id": job.job_id,
                "source_commit": "f" * 40,
                "spec_sha256": str(job.extra["spec_sha256"]),
                "completed_updates": int(job.updates),
                "eval_rows": 16,
                "device": dev,
                "status": "COMPLETE",
            }
            (jdir / "JOB_RECEIPT.json").write_text(dump_json_safe(rec) + "\n", encoding="utf-8")
            return rec

        orch = CampaignOrchestrator(
            campaign_id="X6-MOCK-DUAL-GPU",
            source_commit="f" * 40,
            work_dir=run_root,
            max_minutes=float(session_minutes),
            reserve_minutes=5.0,
        )
        return orch.run_registered_plan(
            sjobs,
            job_runner=_mock_runner,
            devices=("cuda:0", "cuda:1"),
            resume_input=resume_input,
            measured_seconds_per_update=0.25,
            per_job_disk_bytes=1024,
            export_dir=run_root / "exports",
            write_full_zip=False,
        )

    rep = verify_full_mode_dispatch(
        _dispatch,
        expected_job_ids=[str(j["job_id"]) for j in s1_core],
        expected_seeds=(7, 19, 41),
        required_devices=("cuda:0", "cuda:1"),
        tight_session_minutes=20.0,
        full_session_minutes=300.0,
        work_root=tmp_path / "dispatch",
        require_multi_session_resume=True,
    )
    assert rep["passed"], f"Dual-GPU X6 dispatch failed: {rep}"


def test_fresh_subprocess_palantiri_cli_roundtrip_and_notebook_check(tmp_path: Path) -> None:
    """Verify Palantiri CLI init->validate->run->verify-bundle->replay-bundle & pinned X6 notebook builder."""
    cli_dir = tmp_path / "palantiri_cli"
    cli_dir.mkdir(parents=True, exist_ok=True)
    spec_p = cli_dir / "SPEC.json"
    env = dict(os.environ)
    env["PLANTHIR_BACKEND_MODULES"] = "experiments.x6.module"

    subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", "init", "--backend", "elendril_x6", "--out", str(spec_p)],
        env=env,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", "validate", "--spec", str(spec_p), "--canary"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "anra_v5.palantiri",
            "run",
            "--spec",
            str(spec_p),
            "--work-root",
            str(cli_dir / "run"),
            "--canary",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "anra_v5.palantiri",
            "verify-bundle",
            "--bundle-dir",
            str(cli_dir / "run" / "result_bundle"),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "anra_v5.palantiri",
            "replay-bundle",
            "--bundle-dir",
            str(cli_dir / "run" / "result_bundle"),
            "--output",
            str(cli_dir / "REPLAY.json"),
        ],
        env=env,
        check=True,
    )
    replay_doc = json.loads((cli_dir / "REPLAY.json").read_text(encoding="utf-8"))
    assert replay_doc["status"] == "REPLAY_VERIFIED"
    assert replay_doc["verified"] is True

    nb_p = tmp_path / "x6.ipynb"
    sha = "a" * 40
    subprocess.run([sys.executable, "tools/build_elendril_x6_notebook.py", "--source-commit", sha, "--out", str(nb_p)], check=True)
    subprocess.run([sys.executable, "tools/build_elendril_x6_notebook.py", "--source-commit", sha, "--out", str(nb_p), "--check"], check=True)
