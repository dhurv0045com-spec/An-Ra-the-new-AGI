"""End-to-end tests for Avendi Y9 feedback fixes, adaptive waves, declarative compiler, universal replay & providers."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from anra_v5.palantiri import (
    CampaignDesignSpec,
    CampaignOrchestrator,
    GenericJsonlArchiveReplayAdapter,
    Palantiri,
    SessionJob,
    StaticPromptKernel,
    V91ArchiveReplayAdapter,
    compile_campaign_plan,
    compute_incremental_invalidation,
    execute_compiled_campaign,
    generate_agent_brief,
    parse_palantiri_feedback_blocks,
    render_owner_first_page,
    replay_archive,
    restore_exact_checkpoint_with_providers,
    save_exact_checkpoint_with_providers,
    validate_paired_arm_records_preflight,
    verify_archive_bundle_integrity,
    verify_recovery_next_step_parity,
)


def _write_manifest_zip(zip_path: Path, files: dict[str, bytes], *, source_commit: str = "a" * 40, protocol_sha: str = "b" * 64, manifest_extra: dict | None = None) -> None:
    file_records = []
    for name, raw in sorted(files.items()):
        file_records.append({"name": name, "byte_size": len(raw), "sha256": sha256(raw).hexdigest()})
    manifest = {
        "schema": "elendril-v6-evidence-bundle-v1",
        "source_commit": source_commit,
        "protocol_sha256": protocol_sha,
        "files": file_records,
        **(manifest_extra or {}),
    }
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, raw in sorted(files.items()):
            zf.writestr(name, raw)
        zf.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2).encode("utf-8"))


def test_avendi_y9_feedback_regressions_signature_waves_and_preflight(tmp_path: Path) -> None:
    """Verify all Avendi Y9 PALANTIRI_FEEDBACK fixes (signature, failed_jobs, scoped preflight)."""

    kernel = StaticPromptKernel()
    assert kernel.structural_signature({"family": "horn_3hop", "hops": 1}) == "horn_3hop"
    sig_rows = kernel.structural_signature(
        {"live_rows": [{"rel": "edge", "src": "A", "dst": "B"}], "hops": 1}
    )
    assert sig_rows.startswith("graph:")
    assert kernel.structural_signature({"hops": 2}) == "hops:2"

    # run_waves exposes failed_jobs and failed_worker_details cleanly
    def _runner(job, env, cmd):
        if job.worker_id == "j_bad":
            return {"exit_code": 1, "stderr": "boom_worker_crash"}
        return {"exit_code": 0}

    orch = CampaignOrchestrator(
        campaign_id="y9_waves",
        source_commit="c" * 40,
        work_dir=tmp_path / "waves",
        in_process_runner=_runner,
    )
    res = orch.run_waves(
        [
            SessionJob("j_ok", "ArchA", 7, 7, 10),
            SessionJob("j_bad", "ArchB", 7, 7, 10),
        ],
        command_builder=lambda j, _wroot: ("echo", j.job_id),
        devices=("cpu",),
    )
    assert res["completed_jobs"] == ["j_ok"]
    assert res["failed_jobs"] == ["j_bad"]
    assert res["failed_count"] == 1
    assert res["failed_worker_details"]["j_bad"]["status"] != "SUCCEEDED"

    # validate_paired_arm_records_preflight defaults to scoped disambiguation when scope_keys are present
    scoped_rows = [
        {"stage": "S2", "arm_id": "Hybrid_S20", "init_seed": 7, "order_seed": 7},
        {"stage": "S3", "arm_id": "Hybrid_S20", "init_seed": 7, "order_seed": 7},
    ]
    default_pf = validate_paired_arm_records_preflight(scoped_rows)
    assert default_pf["passed"] is True
    assert default_pf["status"] == "SCOPED_ARM_SEED_KEYS_UNIQUE"

    strict_pf = validate_paired_arm_records_preflight(scoped_rows, require_unique_without_scope=True)
    assert strict_pf["passed"] is False
    assert strict_pf["status"] == "COLLIDING_ARM_SEED_KEYS"


def test_adaptive_multi_gpu_wave_orchestrator_repricing_and_diagnostics(tmp_path: Path) -> None:
    """Test run_adaptive_waves: measured sec/upd repricing, dual reserves, sliced updates, events & grouped failures."""

    seen_slices: list[tuple[str, str, int, int]] = []

    def _runner(job, env, cmd):
        adm = int(cmd[2])
        rem = int(cmd[3])
        seen_slices.append((job.worker_id, job.device, adm, rem))
        if job.worker_id == "arm_fail":
            return {"exit_code": 1, "stderr": "OOM_ERROR: out of cuda memory"}
        return {"exit_code": 0}

    orch = CampaignOrchestrator(
        campaign_id="v91_adapt",
        source_commit="d" * 40,
        work_dir=tmp_path / "adapt",
        in_process_runner=_runner,
    )
    jobs = [
        SessionJob("arm_a", "Value", 223, 223, 100),
        SessionJob("arm_b", "Numeric", 251, 251, 100),
        SessionJob("arm_fail", "Sham", 277, 277, 100),
    ]
    out = orch.run_adaptive_waves(
        jobs,
        command_builder=lambda j, _w: (
            "worker",
            j.job_id,
            str(j.extra["admitted_updates"]),
            str(j.extra["remaining_after_wave"]),
        ),
        devices=("cuda:0", "cuda:1"),
        initial_sec_per_update=0.01,
        remaining_wall_seconds=100.0,
        free_disk_bytes=10_000,
        working_reserve_bytes=2000,
        export_reserve_bytes=2000,
        per_job_disk_bytes=1000,
    )
    assert sorted(out["completed_jobs"]) == ["arm_a", "arm_b"]
    assert out["failed_jobs"] == ["arm_fail"]
    assert (tmp_path / "adapt" / "CAMPAIGN_EVENTS.jsonl").is_file()
    diag = json.loads((tmp_path / "adapt" / "FAILURE_DIAGNOSTICS.json").read_text(encoding="utf-8"))
    assert diag["grouped_failure_count"] == 1
    assert diag["groups"][0]["affected_job_ids"] == ["arm_fail"]


def test_declarative_compiler_execution_and_incremental_invalidation(tmp_path: Path) -> None:
    """Compile a V9.1-shaped campaign deterministically, execute end to end, and verify single-factor invalidation."""

    spec = CampaignDesignSpec(
        campaign_id="v91_mini",
        question="Does utility supervision beat numeric baseline at unfamiliar offers?",
        rival="Numeric branch alone matches value supervision",
        falsifier="Primary joint <= numeric or abstain loss > 0.02",
        focus=("decisions", "measurement", "confirmation"),
        source_commit="e" * 40,
        arms=(
            {"arm_id": "value", "architecture": "ValueNet", "optimizer": "AdamW"},
            {"arm_id": "numeric", "architecture": "NumericNet", "optimizer": "AdamW"},
        ),
        seeds=(223, 251),
        blocks=(
            {"block_id": "core", "arms": ["value", "numeric"], "updates": 64, "is_optional": False, "confirm_nominees": ["value", "numeric"]},
            {"block_id": "rep1", "arms": ["value"], "updates": 128, "is_optional": True},
        ),
        contrasts=({"contrast_id": "PRIMARY", "control_arm": "numeric", "treatment_arm": "value", "block_id": "core"},),
        decision_gates=({"gate_id": "value_acc", "metric": "exact_rate", "op": ">=", "threshold": 0.5, "target_arm": "value"},),
    )

    c1 = compile_campaign_plan(spec)
    c2 = compile_campaign_plan(spec.to_dict())
    assert c1["compiled_sha256"] == c2["compiled_sha256"]
    assert len(c1["required_jobs"]) == 4
    assert len(c1["optional_jobs"]) == 2
    assert len(c1["confirm_nominees"]) == 4

    def _run_job(job: dict, _jdir: Path) -> dict:
        if job["block_id"] == "rep1":
            raise RuntimeError("Budget limit on optional block")
        return {
            "exact_rate": 0.62 if job["arm_id"] == "value" else 0.51,
            "final_state_digest": sha256(job["job_id"].encode()).hexdigest()[:16],
        }

    def _drows(_completed):
        return [
            {"arm_id": "value", "family": "unfamiliar", "oracle_query_value": 1.0, "best_nonquery_value": 3.0, "selected_action_value": 1.0, "oracle_action": "ABSTAIN", "chosen_action": "ACT_Z", "seed": s}
            for s in (223, 251, 277)
        ] + [
            {"arm_id": "value", "family": "familiar", "oracle_query_value": 4.0, "best_nonquery_value": 2.0, "selected_action_value": 4.0, "oracle_action": "QUERY", "chosen_action": "QUERY", "seed": s}
            for s in (223, 251, 277)
        ]

    res = execute_compiled_campaign(
        c1,
        work_dir=tmp_path / "work",
        runner_fn=_run_job,
        decision_rows_fn=_drows,
        export_dir=tmp_path / "exports",
        prefix="V91_MINI",
    )
    assert res["completion"]["required_coverage"] == {"completed": 1, "total": 2}
    assert res["completion"]["optional_coverage"] == {"completed": 0, "total": 1}
    assert res["completion"]["unresolved_obligation_ids"] == ["OB_HELD_OUT_CONFIRMATION"]
    assert res["completion"]["optional_unresolved_obligation_ids"] == ["OB_BLOCK_REP1"]
    assert res["gates"]["value_acc"] is True
    assert res["replication_accounting"]["independent_replication_groups"] == 4
    assert (tmp_path / "work" / "OWNER_FIRST_PAGE.md").is_file()
    assert res["delivery"] is not None

    # Core-only spec (no pending confirmation obligation): core_complete is True despite optional block failure!
    core_only_spec = CampaignDesignSpec(
        campaign_id="v91_core_only",
        question=spec.question,
        rival=spec.rival,
        falsifier=spec.falsifier,
        focus=spec.focus,
        source_commit=spec.source_commit,
        arms=spec.arms,
        seeds=spec.seeds,
        blocks=(
            {"block_id": "core", "arms": ["value", "numeric"], "updates": 64, "is_optional": False},
            {"block_id": "rep1", "arms": ["value"], "updates": 128, "is_optional": True},
        ),
        decision_gates=spec.decision_gates,
    )
    res_core = execute_compiled_campaign(
        compile_campaign_plan(core_only_spec),
        work_dir=tmp_path / "work_core",
        runner_fn=_run_job,
    )
    assert res_core["completion"]["core_complete"] is True
    assert res_core["completion"]["optional_unresolved_obligation_ids"] == ["OB_BLOCK_REP1"]

    # CLI compile-plan
    spec_f = tmp_path / "spec.json"
    spec_f.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", "compile-plan", "--spec", str(spec_f)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["compiled_sha256"] == c1["compiled_sha256"]

    # Incremental invalidation from compiler manifest
    inv = compute_incremental_invalidation(c1["factor_manifest"], {**c1["factor_manifest"], "scorer_version": "v2.2"})
    assert "scores" in inv["invalidated_stages"]
    assert "raw_predictions" in inv["reusable_artifacts"]


def test_universal_readonly_replay_two_tasks_integrity_and_owner_page(tmp_path: Path) -> None:
    """Prove the same archive_replay interface works read-only on BOTH a V9.1 ZIP and a generic JSONL ZIP."""

    # 1. V9.1-schema ZIP with intact weight custody, gates, regret rows & concentrated anomaly
    w_bytes = b"fake_weights_binary"
    w_sha = sha256(w_bytes).hexdigest()
    primary_doc = {
        "baseline_arm": "numeric",
        "primary_arm": "value",
        "gates": {"primary": True, "controls": True, "regret": False, "retention": True, "abstain": False, "component": False},
        "eligible_for_review": False,
        "cause": "CAUSE_UNRESOLVED",
        "confirmation_count": 25,
    }
    comp_doc = {"jobs": {"core-value-223": {"train_seconds": 12.0}}}
    rec_doc = {"job_id": "core-value-223", "weights": w_sha, "nominee": False}
    drows_lines = "\n".join(
        [json.dumps({"arm": "numeric", "family": "fam_a", "oracle_query_value": 1.0, "best_nonquery_value": 3.0, "selected_action_value": 3.0, "oracle_action": "ABSTAIN", "chosen_action": "ABSTAIN", "seed": s}) for s in (1, 2, 3, 4)]
        + [json.dumps({"arm": "value", "family": "fam_a", "oracle_query_value": 1.0, "best_nonquery_value": 3.0, "selected_action_value": 1.0, "oracle_action": "ABSTAIN", "chosen_action": "ANS_WRONG", "seed": s}) for s in (1, 2, 3, 4)]
    ).encode("utf-8")

    v91_zip = tmp_path / "V91_ARCHIVE.zip"
    _write_manifest_zip(
        v91_zip,
        {
            "PRIMARY.json": json.dumps(primary_doc).encode("utf-8"),
            "COMPARISONS.json": json.dumps(comp_doc).encode("utf-8"),
            "receipts/core-value-223.json": json.dumps(rec_doc).encode("utf-8"),
            "weights/core-value-223.pt": w_bytes,
            "decision_rows.jsonl": drows_lines,
        },
        manifest_extra={"optional_pending": ["rep1-value-1223"]},
    )
    rep_v91 = replay_archive(v91_zip, expected_source_commit="a" * 40)
    assert rep_v91["adapter_id"] == "v91"
    assert rep_v91["weights_deserialized"] is False
    assert rep_v91["gates_passed"] == 3 and rep_v91["gates_total"] == 6
    assert rep_v91["optional_pending"] == ["rep1-value-1223"]
    assert math.isclose(rep_v91["regret_decomposition"]["fallback_share_of_excess_regret"], 1.0, rel_tol=1e-6)
    assert rep_v91["anomalous_slices"]["slices"][0]["dominant_wrong_action"] == "ANS_WRONG"

    page = render_owner_first_page(rep_v91)
    assert "UNMEASURED" in page["sections"]["what_palantiri_saved"]
    assert "CAUSE_UNRESOLVED" in page["markdown"]

    # Tampered archive must fail closed
    tampered_zip = tmp_path / "TAMPERED.zip"
    _write_manifest_zip(
        tampered_zip,
        {"PRIMARY.json": json.dumps(primary_doc).encode("utf-8"), "COMPARISONS.json": json.dumps(comp_doc).encode("utf-8")},
    )
    # Replace PRIMARY.json with different bytes inside ZIP without updating manifest
    bad_zip = tmp_path / "BAD_SHA.zip"
    with zipfile.ZipFile(tampered_zip, "r") as zin, zipfile.ZipFile(bad_zip, "w") as zout:
        for item in zin.infolist():
            if item.filename == "PRIMARY.json":
                zout.writestr(item.filename, b'{"tampered": true}')
            else:
                zout.writestr(item.filename, zin.read(item.filename))
    with pytest.raises(ValueError, match="MEMBER_SHA256_MISMATCH|MEMBER_SIZE_MISMATCH"):
        verify_archive_bundle_integrity(bad_zip)

    # 2. Completely different task: generic JSONL archive via exact same interface + CLI
    jsonl_zip = tmp_path / "GENERIC_TASK.zip"
    cases = [{"case_id": f"c_{i}"} for i in range(6)]
    preds = [
        {"case_id": f"c_{i}", "family": "graph_iso", "oracle_action": "VALID", "chosen_action": "VALID" if i < 2 else "ERR_SYM"}
        for i in range(6)
    ]
    _write_manifest_zip(
        jsonl_zip,
        {
            "cases.json": json.dumps(cases).encode("utf-8"),
            "predictions.jsonl": "\n".join(json.dumps(p) for p in preds).encode("utf-8"),
        },
    )
    rep_gen = replay_archive(jsonl_zip)
    assert rep_gen["adapter_id"] == "jsonl"
    assert rep_gen["exact_hits"] == 2 and rep_gen["total_cases"] == 6

    proc_cli = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", "replay-archive", "--archive", str(jsonl_zip), "--markdown"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Owner Summary" in proc_cli.stdout

    # Shuffled case IDs must fail closed
    shuffled_zip = tmp_path / "SHUFFLED.zip"
    _write_manifest_zip(
        shuffled_zip,
        {
            "cases.json": json.dumps(list(reversed(cases))).encode("utf-8"),
            "predictions.jsonl": "\n".join(json.dumps(p) for p in preds).encode("utf-8"),
        },
    )
    with pytest.raises(ValueError, match="SHUFFLED_OR_MISMATCHED_CASE_IDS"):
        replay_archive(shuffled_zip)


def test_named_state_providers_next_step_parity_and_feedback_loop_release_test(tmp_path: Path) -> None:
    """Release test: named checkpoint state providers pass next-step parity, reject tampering, and surface feedback."""

    class _EpisodicMemory:
        def __init__(self) -> None:
            self.slots = [1.0, 2.0]

        def state_dict(self) -> dict:
            return {"slots": list(self.slots)}

        def load_state_dict(self, state: dict) -> None:
            self.slots = list(state["slots"])

    def _build():
        return {"w": 2.0, "cursor": 4, "opt": 8, "mem": _EpisodicMemory()}

    def _step(st):
        st["cursor"] += 1
        st["opt"] += 1
        # Episodic memory directly influences next weight update!
        st["mem"].slots[0] += 0.5
        st["w"] += st["mem"].slots[0]
        return {
            "weight_sha256": f"w_{st['w']:.6f}",
            "loss": 1.0 / st["w"],
            "stream_cursor": st["cursor"],
            "scaler_state_digest": "ok",
            "rng_state_digest": "rng",
            "optimizer_state_digest": f"opt_{st['opt']}",
        }

    # With named provider registered -> passes exact next-step parity
    parity_ok = verify_recovery_next_step_parity(
        _build,
        _step,
        lambda st, d: save_exact_checkpoint_with_providers(
            d,
            model_state={"w": st["w"]},
            optimizer_state={"opt": st["opt"]},
            rng_state={"s": 7},
            stream_cursor=st["cursor"],
            state_providers={"episodic_memory": st["mem"]},
        ),
        lambda d: (
            lambda mem: (
                lambda rest: {
                    "w": rest["core_state"]["model_state"]["w"],
                    "cursor": rest["core_state"]["stream_cursor"],
                    "opt": rest["core_state"]["optimizer_state"]["opt"],
                    "mem": mem,
                }
            )(restore_exact_checkpoint_with_providers(d, state_providers={"episodic_memory": mem}))
        )(_EpisodicMemory()),
        tmp_path / "prov_ok",
    )
    assert parity_ok["passed"] is True

    # Missing provider on restore fails closed!
    with pytest.raises(ValueError, match="MISSING_STATE_PROVIDER"):
        restore_exact_checkpoint_with_providers(tmp_path / "prov_ok" / "recovery_probe_ckpt", state_providers={})

    # Tampered provider file on disk fails SHA-256 verification!
    p_file = tmp_path / "prov_ok" / "recovery_probe_ckpt" / "providers" / "episodic_memory.pt"
    p_file.write_bytes(b"corrupted_provider_bytes")
    with pytest.raises(ValueError, match="STATE_PROVIDER_SHA256_MISMATCH"):
        restore_exact_checkpoint_with_providers(
            tmp_path / "prov_ok" / "recovery_probe_ckpt",
            state_providers={"episodic_memory": _EpisodicMemory()},
        )

    # Maintainer release test: PALANTIRI_FEEDBACK on a custom repo is automatically surfaced to the next agent's brief!
    fb_repo = tmp_path / "repo_with_fb"
    (fb_repo / "research" / "x_custom").mkdir(parents=True, exist_ok=True)
    (fb_repo / "research" / "x_custom" / "PALANTIRI_FEEDBACK.md").write_text(
        (
            "PALANTIRI_FEEDBACK\n"
            "gap_or_bug: Custom episodic memory state was omitted by default writer.\n"
            "rule_overridden: Default checkpoint writer\n"
            "local_workaround: Use save_exact_checkpoint_with_providers for episodic_memory.\n"
            "suggested_upstream_fix: Add named state_providers.\n"
        ),
        encoding="utf-8",
    )
    brief = generate_agent_brief(fb_repo, focus=("training",), query="episodic memory checkpoint")
    assert "episodic_memory" in brief["brief_markdown"]
    assert brief["feedback_index"]["entry_count"] >= 1
