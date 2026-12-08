"""Independent cold rescore and verification receipt generator (I06 / gauntlet verify)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import VerificationReceipt, canonical_sha256, serialize_json
from gauntlet.protocols.custody import PROFILE_CONFIGS
from gauntlet.protocols.panels import PanelManifest, X_FAMILIES, build_panel


def verify_run(
    run_dir: Path | str,
    *,
    external_panel: PanelManifest | None = None,
    write_receipt: bool = False,
) -> VerificationReceipt:
    """Independently re-verify manifest digests, non-mutation, denominators, and cold rescore of EVIDENCE.jsonl."""
    root = Path(run_dir)
    required = ("RUN_MANIFEST.json", "SCORES.json", "DIAGNOSTICS.json", "RESOURCE_USAGE.json", "REPORT.md")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        receipt = VerificationReceipt(
            schema="gauntlet-verification-receipt-v2",
            run_id=root.name,
            verified=False,
            rescore_matches=False,
            manifest_digest_valid=False,
            checkpoint_non_mutated=None,
            denominator_mismatches=(),
            score_mismatches=(),
            missing_artifacts=tuple(missing),
            warnings=("Missing required run artifacts",),
            verified_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        return receipt

    manifest = json.loads((root / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    scores = json.loads((root / "SCORES.json").read_text(encoding="utf-8"))
    plan = manifest.get("plan", {})
    budget = plan.get("budget", {})
    run_id = str(manifest.get("run_id", root.name))

    # 1. Verify plan_digest integrity
    plan_body = {
        "gauntlet_version": plan.get("gauntlet_version"),
        "subject_digest": canonical_sha256(manifest.get("subject", {})),
        "budget": budget,
        "panel_id": plan.get("panel_id"),
        "panel_digest": plan.get("panel_digest"),
        "selected_tests": plan.get("selected_tests", []),
        "excluded_tests": plan.get("excluded_tests", []),
    }
    manifest_digest_valid = canonical_sha256(plan_body) == plan.get("panel_digest") or canonical_sha256(plan_body) == plan.get("plan_digest")
    manifest_digest_valid = canonical_sha256(plan_body) == plan.get("plan_digest")

    # 2. Verify weights_mutated invariant
    pre_sha = manifest.get("pre_checkpoint_sha256")
    post_sha = manifest.get("post_checkpoint_sha256")
    ckpt_non_mutated = None if (pre_sha is None and post_sha is None) else (pre_sha == post_sha and not manifest.get("weights_mutated", False))

    # 3. Cold rescore EVIDENCE.jsonl against panel & SCORES.json
    denom_mismatches: list[str] = []
    score_mismatches: list[str] = []
    warnings: list[str] = []

    ev_path = root / "EVIDENCE.jsonl"
    evidence: list[dict[str, Any]] = []
    if ev_path.is_file():
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                evidence.append(json.loads(line))

    panel_id = str(plan.get("panel_id", "public_anchor_v1"))
    prof_cfg = PROFILE_CONFIGS.get(str(budget.get("profile", "standard")), PROFILE_CONFIGS["standard"])
    panel = (
        external_panel
        if external_panel is not None
        else build_panel(panel_id, parents_per_family=int(prof_cfg["parents_per_family"]))
    )
    if plan.get("panel_digest") and panel.panel_digest != plan.get("panel_digest"):
        score_mismatches.append(f"panel_digest_mismatch:rebuilt={panel.panel_digest},recorded={plan.get('panel_digest')}")
    case_map = {c.case_id: c for c in panel.cases}
    if any(str(r.get("case_id", "")).startswith("challenge_probe_v1::") for r in evidence):
        ch_panel = build_panel("challenge_probe_v1", parents_per_family=1)
        for c in ch_panel.cases:
            case_map.setdefault(c.case_id, c)

    if evidence:
        rescored_by_fam: dict[str, list[bool]] = defaultdict(list)
        rescored_primary_by_fam: dict[str, list[bool]] = defaultdict(list)
        rescored_by_parent_primary: dict[str, list[bool]] = defaultdict(list)
        for rec in evidence:
            cid = str(rec.get("case_id", ""))
            c = case_map.get(cid)
            if c is None:
                score_mismatches.append(f"unknown_case_in_evidence:{cid}")
                continue
            meta = rec.get("metadata", {}) or {}
            recomputed = score_case_prediction(
                c,
                PredictionOutput(
                    raw_text=str(rec.get("raw_prediction", "")),
                    terminated_by_eos=bool(rec.get("terminated_by_eos", True)),
                    valid_utf8=bool(meta.get("valid_utf8", True)),
                    generated_bytes=int(meta.get("generated_bytes", 0)),
                ),
                max_new_bytes=meta.get("max_new_bytes_used"),
            )
            if recomputed.exact_correct != bool(rec.get("exact_correct")):
                score_mismatches.append(f"case_exact_mismatch:{cid}")
            rescored_by_fam[c.family].append(recomputed.exact_correct)
            if not cid.startswith("challenge_probe_v1::"):
                rescored_primary_by_fam[c.family].append(recomputed.exact_correct)
                rescored_by_parent_primary[c.parent_id].append(recomputed.exact_correct)

        # Compare family_vector in SCORES.json against cold-rescored family counts
        sc_doc = scores.get("scorecard", {})
        recorded_fams = sc_doc.get("family_vector", {})
        for fam, info in recorded_fams.items():
            re_list = rescored_by_fam.get(fam, [])
            if len(re_list) != int(info.get("n", -1)):
                denom_mismatches.append(f"{fam}:expected_n={len(re_list)},recorded={info.get('n')}")
            elif sum(re_list) != int(info.get("exact_correct", -1)):
                score_mismatches.append(f"{fam}:expected_ok={sum(re_list)},recorded={info.get('exact_correct')}")

        # Compare C01..C12 test numerators/denominators when present
        fam_map = {
            "C01": ("C01_NOVEL_OP_INDUCTION",),
            "C02": ("C02_FST_RULE_COMPOSITION",),
            "C03": ("C03_GRID_TRANSFORM_ARC",),
            "C04": ("C04_COMPOSITIONAL_SCAN",),
            "C05": ("C05_RELATIONAL_GRAPH_CF",),
            "C06": ("C06_OPEN_WORLD_DEDUCTION",),
            "C07": ("C07_HIERARCHICAL_LISTOPS",),
            "C08": ("C08_ADAPTIVE_MEMORY_REVISION",),
            "C09": ("C09_METACOGNITION_SELF_CHECK",),
            "C10": ("C10_LANGUAGE_MATH_TRANSFER",),
            "C11": X_FAMILIES,
        }
        for r in scores.get("results", ()):
            tid = str(r.get("test_id"))
            if r.get("status") != "OBSERVED":
                continue
            if tid in fam_map:
                re_list = [ok for f in fam_map[tid] for ok in rescored_primary_by_fam.get(f, [])]
                if len(re_list) != int(r.get("denominator") or 0):
                    denom_mismatches.append(f"{tid}:expected_denom={len(re_list)},recorded={r.get('denominator')}")
                elif sum(re_list) != int(r.get("numerator") or 0):
                    score_mismatches.append(f"{tid}:expected_num={sum(re_list)},recorded={r.get('numerator')}")
            elif tid == "C12":
                joint_ok = sum(1 for grp in rescored_by_parent_primary.values() if all(grp))
                n_par = len(rescored_by_parent_primary)
                if n_par != int(r.get("denominator") or 0):
                    denom_mismatches.append(f"C12:expected_denom={n_par},recorded={r.get('denominator')}")
                elif joint_ok != int(r.get("numerator") or 0):
                    score_mismatches.append(f"C12:expected_num={joint_ok},recorded={r.get('numerator')}")

        # Verify integrity_gate_passed and published_overall_score consistency
        hard_fail = any(
            str(r.get("test_id")) in {"I01", "I02", "I03", "I04"}
            and str(r.get("status")) in {"FAIL", "ERROR", "INVALID_INSTRUMENT"}
            for r in scores.get("results", ())
        )
        if bool(sc_doc.get("integrity_gate_passed", True)) == hard_fail:
            score_mismatches.append("integrity_gate_passed_inconsistent_with_results")
        if sc_doc.get("published_overall_score") is not None and rescored_by_fam:
            rates = [sum(v) / len(v) for v in rescored_by_fam.values() if v]
            expected_overall = 100.0 * sum(rates) / len(rates) if rates else None
            if expected_overall is not None and abs(float(sc_doc["published_overall_score"]) - expected_overall) > 1e-4:
                score_mismatches.append(
                    f"published_overall_score:expected={expected_overall:.6f},recorded={sc_doc['published_overall_score']}"
                )
    else:
        warnings.append("No EVIDENCE.jsonl rows (expected for T0/T1-only or blocked runs).")

    verified = (
        manifest_digest_valid
        and (ckpt_non_mutated is not False)
        and (len(denom_mismatches) == 0)
        and (len(score_mismatches) == 0)
        and (len(missing) == 0)
    )
    receipt = VerificationReceipt(
        schema="gauntlet-verification-receipt-v2",
        run_id=run_id,
        verified=verified,
        rescore_matches=(len(denom_mismatches) == 0 and len(score_mismatches) == 0),
        manifest_digest_valid=manifest_digest_valid,
        checkpoint_non_mutated=ckpt_non_mutated,
        denominator_mismatches=tuple(denom_mismatches),
        score_mismatches=tuple(score_mismatches),
        missing_artifacts=tuple(missing),
        warnings=tuple(warnings),
        verified_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    if write_receipt:
        (root / "VERIFICATION_RECEIPT.json").write_text(serialize_json(receipt), encoding="utf-8")
    return receipt
