"""Acceptance tests for V9 replication accounting, separable lineage identities, and atomic attempt CAS custody."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from anra_v5.palantiri import (
    AttemptReservationLedger,
    EstimandKind,
    EvaluationCache,
    EvaluationIdentity,
    ExecutionIdentity,
    GauntletBridge,
    ObligationKind,
    ObligationStatus,
    Palantiri,
    PreregisteredCorrectiveRule,
    SamplingIdentity,
    ScientificObligation,
    ScientificObligationLedger,
    ScientificReceiptLineage,
    StochasticAncestryIdentity,
    TreatmentIdentity,
    compute_correlated_mean_variance,
    count_independent_replication_groups,
    derive_effective_support,
    export_session_archives,
    recompute_replication_accounting_from_receipts,
    validate_exact_continuation_lineage,
)
from anra_v5.planthir.runtime import SessionJob


def _make_lineage(
    *,
    job_id: str,
    architecture: str = "Triplet",
    optimizer: str = "MuonV3",
    recipe: str = "curator_v2",
    seed: int = 7,
    init_param_digest: str | None = None,
    data_order_stream: str | None = None,
    panel_digest: str = "panel_90901_digest",
    task_commitment: str = "task_commit_v1",
    decoder_id: str = "greedy_v1",
    spent_gpu_hours: float = 0.5,
    avoided_gpu_hours: float = 0.0,
    updates_billed: int = 128,
    final_state_digest: str = "state_a",
    archive_kind: str = "exact_resume",
    stream_cursor: int | None = 128,
    accum_position: int | None = 0,
    rng_state_digest: str | None = "rng_ok",
) -> ScientificReceiptLineage:
    init_dig = init_param_digest if init_param_digest is not None else f"init_weights_{seed}"
    data_str = data_order_stream if data_order_stream is not None else f"order_stream_{seed}"
    return ScientificReceiptLineage(
        campaign_id="v9_test",
        final_state_digest=final_state_digest,
        archive_kind=archive_kind,
        treatment=TreatmentIdentity(
            architecture=architecture,
            active_param_map={"core": True},
            loss_terms={"residual": 1.0},
            optimizer_groups={"main": optimizer},
            recipe=recipe,
            curriculum="s9",
            precision="fp16",
            exposure={"updates": 128, "effective_batch": 16},
            source_commit="a" * 40,
        ),
        stochastic_ancestry=StochasticAncestryIdentity(
            initial_param_digest=init_dig,
            init_rng_seed=seed,
            data_order_stream=data_str,
            augmentation_stream="none",
            world_generator_id="gen_v1",
            draw_ids=(f"draw_{seed}",),
        ),
        sampling=SamplingIdentity(
            latent_world_digest=f"world_{seed}",
            parent_id=f"parent_{seed}",
            renderer_orbit="r0",
            intervention_group="g0",
            original_input_digest="orig_1",
            transformed_input_digest="trans_1",
        ),
        evaluation=EvaluationIdentity(
            public_prompts_digest=panel_digest,
            private_task_commitment=task_commitment,
            decoder_id=decoder_id,
            scorer_version="gauntlet-scorer-v2.0",
            eval_budget={"cases": 12},
        ),
        execution=ExecutionIdentity(
            job_id=job_id,
            attempt_id=f"att_{job_id}",
            worker_id="gpu0",
            hardware="T4",
            wall_clock_seconds=12.0,
            spent_gpu_hours=spent_gpu_hours,
            avoided_gpu_hours=avoided_gpu_hours,
            updates_billed=updates_billed,
            stream_cursor=stream_cursor,
            accum_position=accum_position,
            rng_state_digest=rng_state_digest,
        ),
    )


def test_fixture1_a15_gcorr_replay_and_paired_treatments_plus_se_math() -> None:
    """Fixture 1: A15 + G-CORR reruns yield 4 completed, 2 seed groups, 1 panel; distinct AdamW stays paired."""

    var_stats = compute_correlated_mean_variance(sigma_sq=1.0, n_groups=2, m_per_group=2, rho=1.0)
    assert math.isclose(var_stats["naive_se_underestimation_factor"], math.sqrt(2.0), rel_tol=1e-9)

    receipts = [
        _make_lineage(job_id="A15_s7", seed=7, final_state_digest="fp_a_7").to_dict(),
        _make_lineage(job_id="A15_s19", seed=19, final_state_digest="fp_a_19").to_dict(),
        _make_lineage(job_id="GCORR_1_s7", seed=7, final_state_digest="fp_b_7").to_dict(),
        _make_lineage(job_id="GCORR_2_s19", seed=19, final_state_digest="fp_b_19").to_dict(),
    ]
    summary = count_independent_replication_groups(receipts)
    assert summary["completed_jobs"] == 4
    assert summary["independent_replication_groups"] == 2
    assert summary["init_lineage_groups"] == 2
    assert summary["evaluation_panels"] == 1
    assert summary["repeatability_observations"] == 2

    # Mutating job IDs or wrapping execution metadata cannot increase independent replication count
    renamed = []
    for idx, r in enumerate(receipts):
        r_copy = json.loads(json.dumps(r))
        r_copy["execution"]["job_id"] = f"renamed_{idx}"
        r_copy["archive_compression"] = "xz_max"
        renamed.append(r_copy)
    summary_renamed = count_independent_replication_groups(renamed)
    assert summary_renamed["independent_replication_groups"] == 2

    # Adding distinct AdamW arms on the same seeds preserves paired comparisons without deduplicating treatments
    paired_receipts = receipts + [
        _make_lineage(job_id="AdamW_s7", optimizer="AdamW", seed=7).to_dict(),
        _make_lineage(job_id="AdamW_s19", optimizer="AdamW", seed=19).to_dict(),
    ]
    paired_summary = count_independent_replication_groups(paired_receipts)
    assert paired_summary["paired_comparison_groups"] == 2


def test_fixture2_fork_and_copied_init_state_detection() -> None:
    """Fixture 2: Detect forked checkpoint (1 init, 2 streams) and renamed seed over copied initial weights."""

    # Forked checkpoint: same init weights & seed name, two future data orders
    fork_1 = _make_lineage(job_id="f1", seed=7, init_param_digest="shared_ckpt_0", data_order_stream="stream_A").to_dict()
    fork_2 = _make_lineage(job_id="f2", seed=7, init_param_digest="shared_ckpt_0", data_order_stream="stream_B").to_dict()
    res_fork = count_independent_replication_groups([fork_1, fork_2])
    assert res_fork["init_lineage_groups"] == 1
    assert res_fork["data_stream_groups"] == 2
    assert res_fork["forked_into_multiple_data_streams"] is True
    assert res_fork["varied_data_order_with_fixed_seed_names"] is True

    # Vary seed names with copied initial weights & identical data order -> init group still 1 & detected
    copy_1 = _make_lineage(job_id="c1", seed=7, init_param_digest="copied_init_xyz", data_order_stream="same_stream").to_dict()
    copy_2 = _make_lineage(job_id="c2", seed=99, init_param_digest="copied_init_xyz", data_order_stream="same_stream").to_dict()
    res_copy = count_independent_replication_groups([copy_1, copy_2])
    assert res_copy["init_lineage_groups"] == 1
    assert res_copy["copied_init_state_with_varied_seed_names"] is True

    # Exact continuation checks reject optimizer owner, cursor, or RNG change; accept recovered path changes
    parent = _make_lineage(job_id="p0", optimizer="MuonV3", stream_cursor=64, accum_position=2, rng_state_digest="rng_64")
    good_child = _make_lineage(job_id="c_ok", optimizer="MuonV3", stream_cursor=64, accum_position=2, rng_state_digest="rng_64")
    bad_opt = _make_lineage(job_id="c_bad", optimizer="AdamW", stream_cursor=64, accum_position=2, rng_state_digest="rng_64")
    assert validate_exact_continuation_lineage(parent, good_child)["valid"] is True
    bad_res = validate_exact_continuation_lineage(parent, bad_opt)
    assert bad_res["valid"] is False
    assert "EXACT_CONTINUATION_OPTIMIZER_OWNER_CHANGED" in bad_res["defects"]


def test_fixture3_concurrent_workers_crash_recovery_and_cas_winner(tmp_path: Path) -> None:
    """Fixture 3: Simultaneous reservation/publish, crash before CAS, reconcile winner without double-billing."""

    ledger = AttemptReservationLedger(tmp_path / "res_ledger")
    lin = _make_lineage(job_id="gcorr_s7")

    r1 = ledger.reserve("v9", lin)
    r2 = ledger.reserve("v9", lin)
    assert r1["acquired"] is True
    assert r2["acquired"] is False
    assert r2["classification"] in ("RETRY", "PREVIOUSLY_EXECUTED_REUSE")

    # Never silently substitute a seed unless an explicit preregistered reserve queue is passed
    assert r2["seed_substituted"] is False
    assert r2["assigned_seed"] == 7

    # Publish two immutable attempts (simulating crash before select_winning_attempt was called)
    ledger.publish_attempt(
        r1["reservation_key"],
        {
            "attempt_id": "att_worker_0",
            "verified_checkpoint_sha256": "a" * 64,
            "verified_export_sha256": "b" * 64,
            "final_state_digest": "state_0",
            "updates_billed": 128,
            "spent_gpu_hours": 0.4,
            "published_utc": "2026-12-12T00:00:01Z",
        },
    )
    ledger.publish_attempt(
        r1["reservation_key"],
        {
            "attempt_id": "att_worker_1",
            "verified_checkpoint_sha256": "c" * 64,
            "verified_export_sha256": "d" * 64,
            "final_state_digest": "state_1_divergent",
            "updates_billed": 128,
            "spent_gpu_hours": 0.35,
            "published_utc": "2026-12-12T00:00:02Z",
        },
    )

    reconciled = ledger.reconcile_interrupted_attempts()
    rec = reconciled["reconciled_reservations"][r1["reservation_key"]]
    assert rec["winning_attempt_id"] == "att_worker_0"
    assert rec["traceable_attempt_ids"] == ["att_worker_0", "att_worker_1"]
    assert rec["repeatability_attempt_ids"] == ["att_worker_1"]
    assert rec["billed_updates"] == 128  # zero double-billing
    assert math.isclose(rec["raw_spent_gpu_hours"], 0.75, rel_tol=1e-9)

    # Preregistered GauntletBridge job resolver integrates classification without mutating seeds
    rules = [
        PreregisteredCorrectiveRule(
            rule_id="R1",
            action_id="ACT1",
            trigger_action_codes=("SWITCH_TO_RESIDUAL",),
            job_patch={"architecture": "Triplet"},
        )
    ]
    job = SessionJob(job_id="g1", architecture="Base", init_seed=7, order_seed=7, updates=16, extra={"depends_on": ["p0"]})
    resolver = GauntletBridge.build_job_resolver(
        rules,
        reservation_ledger=ledger,
        lineage_builder=lambda j, _rec: lin,
        campaign_id="v9",
    )
    resolved_job = resolver(job, {"p0": {"gauntlet_diagnostics": {"findings": [{"action_code": "SWITCH_TO_RESIDUAL"}]}}})
    assert resolved_job.extra["replication_classification"]["classification"] == "PREVIOUSLY_EXECUTED_REUSE"


def test_fixture4_confirmation_task_commitment_non_inheritance(tmp_path: Path) -> None:
    """Fixture 4: Swapping only task_commitment or decoder fails closed; incomplete cohort & repeat access abort."""

    class _DummySubj:
        def weight_sha256(self) -> str:
            return "deadbeef" * 8

        def generate_batch(self, prompts: list[str]) -> list[str]:
            return ["{}" for _ in prompts]

    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"weights")
    cust_dir = tmp_path / "custody"

    # Incomplete cohort aborts cleanly
    pending = GauntletBridge.execute_independent_confirmation(
        campaign_id="v9",
        cohort_id="coh1",
        custody_dir=cust_dir,
        required_job_ids=["j1", "j2"],
        completed_job_ids=["j1"],
        checkpoint_paths={"j1": ckpt},
        checkpoint_loader=lambda _jid, _p: _DummySubj(),
        panel_id="public_anchor_v1",
        task_commitment={"task_key": "mod13_v1", "parent": "p1"},
        decoder_id="greedy_v1",
    )
    assert pending.status == "PENDING_CONFIRMATION"

    # Seal + execute with commitment A on j1 only
    cust_a = tmp_path / "cust_a"
    ok_rec = GauntletBridge.execute_independent_confirmation(
        campaign_id="v9",
        cohort_id="coh_main",
        custody_dir=cust_a,
        required_job_ids=["j1"],
        completed_job_ids=["j1"],
        checkpoint_paths={"j1": ckpt},
        checkpoint_loader=lambda _jid, _p: _DummySubj(),
        panel_id="public_anchor_v1",
        task_commitment={"task_key": "mod13_v1", "parent": "p1"},
        decoder_id="greedy_v1",
    )
    assert ok_rec.status == "CONFIRMED"

    # Repeat access with allow_repeated_access=False must abort
    rep_rec = GauntletBridge.execute_independent_confirmation(
        campaign_id="v9",
        cohort_id="coh_main",
        custody_dir=cust_a,
        required_job_ids=["j1"],
        completed_job_ids=["j1"],
        checkpoint_paths={"j1": ckpt},
        checkpoint_loader=lambda _jid, _p: _DummySubj(),
        panel_id="public_anchor_v1",
        task_commitment={"task_key": "mod13_v1", "parent": "p1"},
        decoder_id="greedy_v1",
        allow_repeated_access=False,
    )
    assert rep_rec.status == "SEALED_REPEATED_ACCESS"

    # Swapping only task key or decoder even on another cohort must reject with CONFIRM_COMMITMENT_MISMATCH
    swap_task = GauntletBridge.execute_independent_confirmation(
        campaign_id="v9",
        cohort_id="coh_swap_task",
        custody_dir=cust_a,
        required_job_ids=["j1"],
        completed_job_ids=["j1"],
        checkpoint_paths={"j1": ckpt},
        checkpoint_loader=lambda _jid, _p: _DummySubj(),
        panel_id="public_anchor_v1",
        task_commitment={"task_key": "mod13_v2", "parent": "p1"},
        decoder_id="greedy_v1",
    )
    assert swap_task.status == "CONFIRM_COMMITMENT_MISMATCH"
    assert swap_task.cold_rescore_verified is False

    swap_dec = GauntletBridge.execute_independent_confirmation(
        campaign_id="v9",
        cohort_id="coh_swap_dec",
        custody_dir=cust_a,
        required_job_ids=["j1"],
        completed_job_ids=["j1"],
        checkpoint_paths={"j1": ckpt},
        checkpoint_loader=lambda _jid, _p: _DummySubj(),
        panel_id="public_anchor_v1",
        task_commitment={"task_key": "mod13_v1", "parent": "p1"},
        decoder_id="beam_4",
    )
    assert swap_dec.status == "CONFIRM_COMMITMENT_MISMATCH"


def test_fixture5_fresh_process_recompute_unknown_dependence_and_archive_parity(tmp_path: Path) -> None:
    """Fixture 5: Fresh subprocess recomputation, UNKNOWN_DEPENDENCE on missing field, and identical archive SHA-256."""

    rec_dir = tmp_path / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    r1 = _make_lineage(job_id="j1", seed=7).to_dict()
    r2 = _make_lineage(job_id="j2", seed=19).to_dict()
    # Third historical/incomplete receipt missing initial_param_digest -> UNKNOWN_DEPENDENCE
    r_incomplete = _make_lineage(job_id="j3_missing", seed=31, init_param_digest="").to_dict()
    r_incomplete["archive_kind"] = "weights_only"

    (rec_dir / "j1.json").write_text(json.dumps(r1, indent=2), encoding="utf-8")
    (rec_dir / "j2.json").write_text(json.dumps(r2, indent=2), encoding="utf-8")
    (rec_dir / "j3.json").write_text(json.dumps(r_incomplete, indent=2), encoding="utf-8")
    # Historical receipt lacking V9 lineage entirely
    (rec_dir / "legacy.json").write_text(json.dumps({"job_id": "x8_old", "architecture": "H-Ref+"}), encoding="utf-8")

    sidecar = tmp_path / "REPLICATION_MIGRATION_SIDECAR.json"
    out = recompute_replication_accounting_from_receipts(rec_dir, emit_migration_sidecar=sidecar)
    assert out["independent_replication_groups"] == 2
    assert out["unknown_dependence_claims"] == 2
    assert out["independent_replication_eligible"] is False
    assert sidecar.is_file()
    assert out["historical_records_needing_lineage_count"] == 1

    # Fresh subprocess recomputation over clean receipts
    clean_dir = tmp_path / "clean_receipts"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "j1.json").write_text(json.dumps(r1), encoding="utf-8")
    (clean_dir / "j2.json").write_text(json.dumps(r2), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys; from anra_v5.palantiri import recompute_replication_accounting_from_receipts; "
                "print(json.dumps(recompute_replication_accounting_from_receipts(sys.argv[1])))"
            ),
            str(clean_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    fresh = json.loads(proc.stdout)
    assert fresh["completed_jobs"] == 2
    assert fresh["independent_replication_groups"] == 2
    assert fresh["independent_replication_eligible"] is True

    # Identical REPLICATION_ACCOUNTING.json SHA-256 across notebook output dir, ANALYSIS.zip, and FULL.zip
    metrics_f = tmp_path / "METRICS.json"
    metrics_f.write_text('{"ok": true}\n', encoding="utf-8")
    exp_dir = tmp_path / "exports"
    delivery = export_session_archives(
        tmp_path,
        exp_dir,
        prefix="V9_TEST",
        analysis_files={"METRICS.json": metrics_f},
        full_files={"METRICS.json": metrics_f},
        replication_accounting=fresh,
    )
    out_sha = hashlib.sha256((exp_dir / "REPLICATION_ACCOUNTING.json").read_bytes()).hexdigest()
    assert delivery["replication_accounting_sha256"] == out_sha
    with zipfile.ZipFile(delivery["archives"]["analysis"], "r") as zf:
        ana_sha = hashlib.sha256(zf.read("REPLICATION_ACCOUNTING.json")).hexdigest()
    with zipfile.ZipFile(delivery["archives"]["full"], "r") as zf:
        full_sha = hashlib.sha256(zf.read("REPLICATION_ACCOUNTING.json")).hexdigest()
    assert out_sha == ana_sha == full_sha

    # Verify ScientificObligationLedger keeps 4 flags strictly distinct
    ledger = ScientificObligationLedger(tmp_path / "OBLIGATIONS.json", program="V9")
    ledger.register(
        ScientificObligation(
            obligation_id="OB_MAIN",
            program="V9",
            title="Primary test",
            kind=ObligationKind.PRIMARY_HYPOTHESIS.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("j1", "j2"),
        )
    )
    comp = ledger.evaluate_completion(
        completed_job_ids=["j1", "j2"],
        total_registered_jobs=2,
        delivery_verified=True,
        replication_receipts=[r1, r2],
        min_independent_groups=2,
    )
    assert comp["training_complete"] is True
    assert comp["delivery_verified"] is True
    assert comp["scientific_obligations_resolved"] is False
    assert comp["independent_replication_eligible"] is True


def test_effective_support_cache_preserves_sample_size() -> None:
    """89 repaired rows collapsing to 32 transformed texts yield 32 cache items while keeping denominator=89."""

    rows = [
        {"transformed_text": f"prompt_{i % 32}", "parent_id": f"parent_{i}", "charge": float(i)}
        for i in range(89)
    ]
    sup = derive_effective_support(rows)
    assert sup["raw_case_count"] == 89
    assert sup["effective_unique_count"] == 32
    assert sup["cache_size_is_not_sample_size"] is True
    assert len(sup["preserved_rows"]) == 89

    key = EvaluationCache.make_observation_key(
        checkpoint_digest="ckpt_abc",
        precision="fp16",
        decoder_id="greedy_v1",
        transformed_observation_digest=sup["unique_observations"][0]["transformed_observation_digest"],
    )
    assert len(key) == 64

    doc = Palantiri.doctor()
    assert doc["status"] == "GREEN_SIGNAL"
    assert doc["checks"]["replication_accounting_guard"]["passed"] is True
