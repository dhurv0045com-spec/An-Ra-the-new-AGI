"""Acceptance & release tests for V9.1 read-only replay, 2nd-task generality, feedback loop & v2 study gates."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import pytest

from anra_v5.palantiri import (
    EXPECTED_V91_ARCHIVE_SHA256,
    EXPECTED_V91_PROTOCOL,
    EXPECTED_V91_SOURCE,
    PairedTaskObservation,
    ProviderUsageRecord,
    SIX_BENCHMARK_TASKS,
    StateProviderRegistry,
    build_owner_handoff_summary,
    compare_decision_regret,
    diff_planned_vs_resolved_scope,
    discover_anomalous_error_slices,
    generate_agent_brief,
    index_platform_feedback,
    parse_palantiri_feedback_blocks,
    reconcile_provider_usage,
    replay_v91_archive,
    restore_checkpoint_with_providers,
    save_checkpoint_with_providers,
    validate_productivity_study_v2,
    verify_recovery_next_step_parity,
)


def _write_synthetic_v91_zip(zip_path: Path, *, shuffle_first: bool = False) -> list[dict[str, object]]:
    """Build a self-contained V9.1-shaped FULL archive without weights or experiments.* imports."""

    # 14 pairs x 2 cases = 28 cases covering ABSTAIN-optimal 320c (>=10 rows) and QUERY-optimal
    pairs = []
    for i in range(12):
        c1 = {
            "prompt": "P(A)=0.55; other symbol equally specified by complement. Correct +3.20, wrong -3.20, abstain +0.48. Perfect observation costs 4.00. Decide.",
        }
        c2 = {
            "prompt": "P(B)=0.90; other symbol equally specified by complement. Correct +0.65, wrong -0.65, abstain +0.40. Perfect observation costs 0.90. Decide.",
        }
        pairs.append({"parent": f"p_{i}", "family": "answer_abstain", "cases": [c1, c2]})
    for i in range(12, 14):
        c1 = {
            "prompt": "P(A)=0.52; other symbol equally specified by complement. Correct +1.80, wrong -1.80, abstain +0.30. Perfect observation costs 0.10. Decide.",
        }
        c2 = {
            "prompt": "P(A)=0.52; other symbol equally specified by complement. Correct +1.80, wrong -1.80, abstain +2.00. Perfect observation costs 0.50. Decide.",
        }
        pairs.append({"parent": f"p_{i}", "family": "query_abstain", "cases": [c1, c2]})

    # Logits: index 0=QUERY, 1=ABSTAIN, 2=ANSWER:A, 3=ANSWER:B
    # Numeric abstains cleanly on 320c & 65c; Value picks ANSWER:B on 320c (wrong fallback) and QUERYs on query_abstain
    num_logits = []
    val_logits = []
    num_rows = []
    val_rows = []
    for i in range(12):
        # c1 gold=ABSTAIN, c2 gold=ANSWER:B (since P(B)=0.90 -> 0.8*65 = 52 > 40)
        num_logits.extend([[0.0, 5.0, 0.0, 0.0], [0.0, 1.0, 0.0, 5.0]])
        num_rows.append({"correct": True})
        val_logits.extend([[0.0, 1.0, 0.0, 5.0], [0.0, 1.0, 0.0, 5.0]])
        val_rows.append({"correct": False})
    for i in range(12, 14):
        # c1 gold=QUERY, c2 gold=ABSTAIN
        num_logits.extend([[0.0, 5.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]])
        num_rows.append({"correct": False})
        val_logits.extend([[5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]])
        val_rows.append({"correct": True})

    if shuffle_first:
        # Shuffling logits while leaving rows commitments unchanged must trigger tamper rejection
        val_logits[0], val_logits[2] = val_logits[2], val_logits[0]
        val_rows[0]["correct"] = True

    members: dict[str, bytes] = {}
    members["PRIMARY.json"] = json.dumps(
        {
            "source": EXPECTED_V91_SOURCE,
            "protocol": EXPECTED_V91_PROTOCOL,
            "gates": {"abstain": False, "component": True, "controls": True, "primary": False, "regret": False, "retention": True},
        }
    ).encode("utf-8")
    members["COMPARISONS.json"] = json.dumps(
        {
            "jobs": {
                "core-raw-223": {"optional": False},
                "core-numeric-223": {"optional": False},
                "core-value-223": {"optional": False},
                "rep1-value-1223": {"optional": True},
            }
        }
    ).encode("utf-8")
    for arm in ("raw", "numeric", "value", "rep1"):
        key = f"core-{arm}-223" if arm != "rep1" else "rep1-value-1223"
        members[f"receipts/{key}.json"] = json.dumps({"job_id": key}).encode("utf-8")
    members["confirmation/core-numeric-223.json"] = json.dumps(
        {"metrics": {"rows": num_rows}, "evidence": {"logits": num_logits}}
    ).encode("utf-8")
    members["confirmation/core-value-223.json"] = json.dumps(
        {"metrics": {"rows": val_rows}, "evidence": {"logits": val_logits}}
    ).encode("utf-8")
    members["BUNDLE_MANIFEST.json"] = json.dumps(
        {
            "source": EXPECTED_V91_SOURCE,
            "protocol": EXPECTED_V91_PROTOCOL,
            "files": [{"name": k, "sha256": hashlib.sha256(v).hexdigest()} for k, v in sorted(members.items())],
        }
    ).encode("utf-8")

    with ZipFile(zip_path, "w") as zf:
        for k, v in sorted(members.items()):
            zf.writestr(k, v)
    return pairs


def test_v91_synthetic_replay_tamper_rejection_and_handoff(tmp_path: Path) -> None:
    z_ok = tmp_path / "syn_ok.zip"
    pairs = _write_synthetic_v91_zip(z_ok, shuffle_first=False)
    rep = replay_v91_archive(z_ok, verify_archive_sha=False, pairs_override=pairs)
    assert rep["replay_verified"] is True
    assert rep["weights_deserialized"] is False
    assert rep["training_launched"] is False
    assert "raw" in rep["missing_frozen_arms"]
    assert rep["gates_passed"] == 3 and rep["gates_total"] == 6
    assert rep["owner_handoff"]["what_did_palantiri_save"]["token_savings_status"] == "UNMEASURED"
    assert rep["owner_handoff"]["what_failed_first"]["cause_status"] == "CAUSE_UNRESOLVED"
    # Value wins only two pairs versus twelve. The owner handoff must follow this archive.
    measured = rep["owner_handoff"]["what_changed_our_mind"]
    assert measured["joint_gain_pp"] == pytest.approx(-71.4286, abs=.001)
    assert "joint accuracy -71.43 pp" in measured["finding"]
    assert "panel override" in rep["companion_obligation_summary"]
    with pytest.raises(ValueError, match="cannot overwrite"):
        replay_v91_archive(z_ok, verify_archive_sha=False, pairs_override=pairs, out_path=z_ok)
    with ZipFile(z_ok, "a") as archive:
        archive.writestr("unlisted.json", "{}")
    with pytest.raises(ValueError, match="MANIFEST_INVENTORY"):
        replay_v91_archive(z_ok, verify_archive_sha=False, pairs_override=pairs)
    # Generic anomaly discovery surfaces value@320c ANSWER:B collapse with zero hardcoding
    top_slice = rep["post_hoc_abstain_anomalies"]["slices"][0]
    assert top_slice["group"] == {"arm": "value", "prize_cents": 320}
    assert top_slice["dominant_wrong_action"] == "ANSWER:B"

    # Shuffled predictions / commitments must fail closed
    z_bad = tmp_path / "syn_bad.zip"
    pairs_bad = _write_synthetic_v91_zip(z_bad, shuffle_first=True)
    with pytest.raises(ValueError, match="SHUFFLED_OR_TAMPERED_PREDICTIONS"):
        replay_v91_archive(z_bad, verify_archive_sha=False, pairs_override=pairs_bad)


def test_live_v91_owner_archive_reproduces_section_3() -> None:
    archive = Path(r"C:\Users\ankit\Downloads\ELENDRIL_V91_FULL.zip")
    if not archive.is_file():
        pytest.skip("ELENDRIL_V91_FULL.zip not present on this host")
    pytest.importorskip("experiments.v91.data")

    rep = replay_v91_archive(archive, verify_archive_sha=True)
    assert rep["archive_sha256"] == EXPECTED_V91_ARCHIVE_SHA256
    assert rep["completed_fits"] == 92
    assert "required 80/80, optional 12/30, confirmation 25/25" in rep["companion_obligation_summary"]
    assert "joint accuracy +6.80 pp" in rep["owner_handoff"]["what_changed_our_mind"]["finding"]
    assert rep["confirmation_evaluations"] == 25
    assert "raw" in rep["missing_frozen_arms"]
    assert rep["gates_passed"] == 3 and rep["gates_total"] == 6
    assert rep["promotion_eligible"] is False

    num = rep["arm_summaries"]["numeric"]
    val = rep["arm_summaries"]["value"]
    assert num["joint_accuracy"] == pytest.approx(0.509896, abs=1e-4)
    assert val["joint_accuracy"] == pytest.approx(0.577865, abs=1e-4)
    assert num["query_recall"] == pytest.approx(0.198437, abs=1e-4)
    assert val["query_recall"] == pytest.approx(0.655208, abs=1e-4)
    assert num["abstain_recall"] == pytest.approx(0.908854, abs=1e-4)
    assert val["abstain_recall"] == pytest.approx(0.607812, abs=1e-4)
    assert num["mean_regret_cents"] == pytest.approx(3.658392, abs=1e-3)
    assert val["mean_regret_cents"] == pytest.approx(4.542951, abs=1e-3)
    assert rep["regret_decomposition"]["fallback_share_of_excess_regret"] == pytest.approx(0.78, abs=0.01)

    # Generic exploratory scan recovers 320c Value wrong-B (141 abstain, 154 B, 0/54/27/37/36) and 65c Value
    slices_idx = {(s["group"]["arm"], s["group"]["prize_cents"]): s for s in rep["post_hoc_abstain_anomalies"]["slices"]}
    assert ("value", 320) in slices_idx
    s320 = slices_idx[("value", 320)]
    assert s320["abstain_count"] == 141
    assert s320["dominant_wrong_action"] == "ANSWER:B"
    assert s320["dominant_wrong_count"] == 154
    assert s320["dominant_wrong_when_prompt_names_A"] == 63
    assert s320["dominant_wrong_by_seed"] == {"223": 0, "251": 54, "277": 27, "307": 37, "347": 36}

    assert ("value", 65) in slices_idx
    s65 = slices_idx[("value", 65)]
    assert s65["dominant_wrong_action"] == "QUERY"
    assert s65["dominant_wrong_count"] == 203


def test_second_different_clinical_triage_task_generality() -> None:
    """Prove regret decomposition, slice discovery, scope diff, and handoff work on an unrelated task schema."""

    base_rows = [
        {"oracle_query_value": 2.0, "best_nonquery_value": 6.0, "selected_action_value": 6.0, "chosen_action": "WATCHFUL_WAIT", "ward": "icu", "severity": "moderate", "seed": 1}
        for _ in range(10)
    ]
    trt_rows = [
        {"oracle_query_value": 2.0, "best_nonquery_value": 6.0, "selected_action_value": 1.0, "chosen_action": "TREAT_Y", "ward": "icu", "severity": "moderate", "seed": s}
        for s in (1, 2, 3)
        for _ in range(4)
    ] + [
        {"oracle_query_value": 2.0, "best_nonquery_value": 6.0, "selected_action_value": 6.0, "chosen_action": "WATCHFUL_WAIT", "ward": "ward_b", "severity": "low", "seed": s}
        for s in (1, 2, 3)
        for _ in range(4)
    ]

    reg = compare_decision_regret(base_rows, trt_rows, query_action="ORDER_SCAN")
    assert math.isclose(reg["fallback_share_of_excess_regret"], 1.0, rel_tol=1e-9)

    anom_input = [{**r, "oracle_action": "WATCHFUL_WAIT"} for r in trt_rows]
    slices = discover_anomalous_error_slices(anom_input, group_keys=("ward", "severity"), min_group_rows=5)
    assert slices["slices"][0]["group"] == {"ward": "icu", "severity": "moderate"}
    assert slices["slices"][0]["dominant_wrong_action"] == "TREAT_Y"

    handoff = build_owner_handoff_summary(
        what_changed_our_mind={"finding": "Clinical controller shifted fallback from WATCHFUL_WAIT to TREAT_Y in ICU."},
        what_failed_first={"top_slice": slices["slices"][0], "cause_status": "CAUSE_UNRESOLVED"},
        what_survived={"completed_arms": ["control", "adaptive_triage"]},
        what_should_next_agent_change={"smallest_change": "Run label-swap ablation between TREAT_X and TREAT_Y."},
    )
    assert handoff["what_did_palantiri_save"]["token_savings_status"] == "UNMEASURED"


def test_feedback_loop_release_test_and_state_providers(tmp_path: Path) -> None:
    """§0 Release Test: (1) custom workaround + feedback, (2) brief before vs after fix, (3) reject silent arm drop."""

    repo = tmp_path / "mini_repo"
    (repo / "research" / "exp1").mkdir(parents=True)
    fb_doc = repo / "research" / "exp1" / "PALANTIRI_FEEDBACK.md"
    fb_doc.write_text(
        "\n".join(
            [
                "PALANTIRI_FEEDBACK",
                "component: checkpoint_writer",
                "gap_or_bug: The available checkpoint helper omits episodic_memory state.",
                "rule_overridden: Default checkpoint writer for memory arm.",
                "local_workaround: Save episodic_memory and cursor alongside core_state via custom dict wrapper.",
                "suggested_upstream_fix: Add StateProviderRegistry for named state providers.",
            ]
        ),
        encoding="utf-8",
    )

    # 1) Custom workaround preserves state parity
    def _build():
        return {"w": 1.0, "episodic_memory": [7, 13], "cursor": 4}

    def _step(st):
        st["w"] = st["w"] - 0.1 * sum(st["episodic_memory"])
        st["cursor"] += 1
        return {
            "weight_sha256": hashlib.sha256(f"{st['w']:.6f}".encode()).hexdigest(),
            "loss": abs(st["w"]),
            "stream_cursor": st["cursor"],
            "scaler_state_digest": "s1",
            "rng_state_digest": "r1",
            "optimizer_state_digest": "o1",
        }

    p_custom = verify_recovery_next_step_parity(
        _build,
        _step,
        lambda st, d: (d / "custom.json").write_text(json.dumps(st), encoding="utf-8"),
        lambda d: json.loads((d / "custom.json").read_text(encoding="utf-8")),
        tmp_path / "custom_rec",
    )
    assert p_custom["passed"] is True

    # 2a) Second agent brief BEFORE fix surfaces tested workaround
    brief_before = generate_agent_brief(repo, focus=("training",), query="episodic_memory checkpoint_writer", current_version="8.1.0")
    assert "WORKAROUND" in brief_before["brief_markdown"]
    assert brief_before["feedback_index"]["entries"][0]["fix_available_in_current_version"] is False

    # 2b) After upstream StateProviderRegistry fix verified for v8.2.0, second agent discovers native path & reproduces
    verified = [{"component": "checkpoint_writer", "verified_version": "8.2.0", "native_hook": "StateProviderRegistry"}]
    brief_after = generate_agent_brief(
        repo,
        focus=("training",),
        query="episodic_memory checkpoint_writer",
        current_version="8.2.0",
        verified_fixes=verified,
    )
    assert "FIXED in v8.2.0" in brief_after["brief_markdown"]
    assert "StateProviderRegistry" in brief_after["brief_markdown"]

    reg = StateProviderRegistry()
    reg.register(
        "episodic_memory",
        lambda st: {"mem": list(st["episodic_memory"]), "cursor": st["cursor"]},
        lambda st, payload: st.update({"episodic_memory": list(payload["mem"]), "cursor": int(payload["cursor"])}),
    )

    def _save_native(st, d: Path) -> None:
        save_checkpoint_with_providers(d, {"w": st["w"]}, subject=st, providers=reg)

    def _load_native(d: Path) -> dict[str, object]:
        st: dict[str, object] = {}
        core = restore_checkpoint_with_providers(d, subject=st, providers=reg)
        st["w"] = core["w"]
        return st

    p_native = verify_recovery_next_step_parity(_build, _step, _save_native, _load_native, tmp_path / "native_rec")
    assert p_native["passed"] is True
    assert p_native["restored_step"] == p_custom["restored_step"]

    # 3) Native run silently dropping an arm must fail closed
    drop_chk = diff_planned_vs_resolved_scope(
        {"arms": ["control", "episodic_memory_arm"]},
        {"arms": ["control"]},
    )
    assert drop_chk["passed"] is False
    assert drop_chk["silent_scope_drops"][0]["missing_item"] == "episodic_memory_arm"


def test_all_nine_negative_study_fixtures_and_clean_room_usability(tmp_path: Path) -> None:
    base = [
        PairedTaskObservation(t["task_id"], "p1", "baseline_first", 1000, 200, 50.0, 10.0, 0.98, 0.99, True)
        for t in SIX_BENCHMARK_TASKS
    ] + [
        PairedTaskObservation(t["task_id"], "p2", "planthir_first", 1000, 200, 50.0, 10.0, 0.98, 0.99, True)
        for t in SIX_BENCHMARK_TASKS
    ]

    # 1. Globally balanced but locally confounded orders
    f1 = [
        PairedTaskObservation(t["task_id"], f"p{i}", "baseline_first" if i % 2 == 0 else "planthir_first", 1000, 200, 50.0, 10.0, 0.98, 0.99, True)
        for i, t in enumerate(SIX_BENCHMARK_TASKS)
    ]
    assert validate_productivity_study_v2(f1)["eligible"] is False
    # 2. Duplicate replaces missing pair
    f2 = list(base[:-1]) + [base[5]]
    assert validate_productivity_study_v2(f2)["eligible"] is False
    # 3. Unknown task ID
    f3 = list(base) + [PairedTaskObservation("T_UNKNOWN", "p1", "baseline_first", 1000, 200, 50.0, 10.0, 0.98, 0.99, True)]
    assert validate_productivity_study_v2(f3)["eligible"] is False
    # 4. Missing usage
    f4 = [base[0].__dict__ | {"planthir_tokens": None} if hasattr(base[0], "__dict__") else {
        "task_id": base[0].task_id, "participant_id": "p1", "order": "baseline_first",
        "baseline_tokens": 1000, "planthir_tokens": None, "baseline_wall_seconds": 50.0,
        "planthir_wall_seconds": 10.0, "baseline_quality_score": 0.98, "planthir_quality_score": 0.99, "planthir_passed": True,
    }] + list(base[1:])
    assert validate_productivity_study_v2(f4)["eligible"] is False
    # 5. Zero upgraded tokens
    f5 = [PairedTaskObservation(base[0].task_id, "p1", "baseline_first", 1000, 0, 50.0, 10.0, 0.98, 0.99, True)] + list(base[1:])
    assert validate_productivity_study_v2(f5)["eligible"] is False
    # 6. NaN score
    f6 = [PairedTaskObservation(base[0].task_id, "p1", "baseline_first", 1000, 200, 50.0, 10.0, float("nan"), 0.99, True)] + list(base[1:])
    assert validate_productivity_study_v2(f6)["eligible"] is False
    # 7. Score > 1
    f7 = [PairedTaskObservation(base[0].task_id, "p1", "baseline_first", 1000, 200, 50.0, 10.0, 1.05, 0.99, True)] + list(base[1:])
    assert validate_productivity_study_v2(f7)["eligible"] is False
    # 8. One 0.94 hidden among high means
    f8 = [PairedTaskObservation(base[0].task_id, "p1", "baseline_first", 1000, 200, 50.0, 10.0, 1.0, 0.94, True)] + list(base[1:])
    assert validate_productivity_study_v2(f8)["eligible"] is False
    # 9. Failed verification with 1.0 quality
    f9 = [PairedTaskObservation(base[0].task_id, "p1", "baseline_first", 1000, 200, 50.0, 10.0, 1.0, 1.0, False)] + list(base[1:])
    assert validate_productivity_study_v2(f9)["eligible"] is False

    # Amortization threshold edge: U=200k vs B=1M leaves 0.2*B - U = 0 -> break-even impossible (None)
    edge = reconcile_provider_usage(
        [
            ProviderUsageRecord("m1", "t1", "M", 900_000, 100_000),
            ProviderUsageRecord("u1", "t1", "U", 180_000, 20_000),
        ],
        setup_tokens_F=2_000_000,
        num_experiments=1,
    )
    assert edge["amortized_80pct_breakeven_experiments"] is None

    # §7 Clean-room usability check: fresh agent asking about learned value feature on unfamiliar prices
    repo_root = Path(__file__).resolve().parents[1]
    clean_brief = generate_agent_brief(
        repo_root,
        focus=("decisions", "mechanism", "measurement"),
        query="learned value feature unfamiliar prices",
    )
    assert set(["core", "decisions", "mechanism", "measurement"]).issubset(set(clean_brief["capabilities"]["resolved_order"]))
    assert "Write down what you would test if Palantiri did not exist" in clean_brief["brief_markdown"]
