"""Read-only, fail-closed evidence validation. Never executes a submitted model."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import (
    GAUNTLET_VERSION,
    SCORER_VERSION,
    AdapterCapabilities,
    BudgetSpec,
    ExecutionPlan,
    SubjectManifest,
    TestTier,
    VerificationReceipt,
    canonical_sha256,
    serialize_json,
)
from gauntlet.protocols.custody import PROFILE_CONFIGS
from gauntlet.protocols.panels import build_panel, task_digest

FILES = (
    "RUN_MANIFEST.json",
    "SCORES.json",
    "EVIDENCE.jsonl",
    "DIAGNOSTICS.json",
    "RESOURCE_USAGE.json",
    "REPORT.md",
    "REVIEW.json",
)


def inventory(root):
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in FILES}


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate JSON key {k}")
        result[k] = v
    return result


def _invalid(token):
    raise ValueError(f"Invalid JSON number {token}")


def parse(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid)


def _prediction(row):
    meta = row["metadata"]
    confidence = row["confidence"]
    if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1):
        raise ValueError("Invalid confidence")
    if (
        not isinstance(row["raw_prediction"], str)
        or type(row["terminated_by_eos"]) is not bool
        or type(meta["valid_utf8"]) is not bool
        or type(meta["generated_bytes"]) is not int
        or meta["generated_bytes"] < 0
        or type(meta["max_new_bytes_used"]) is not int
        or meta["max_new_bytes_used"] < 1
    ):
        raise ValueError("Invalid generation metadata")
    return PredictionOutput(
        raw_text=row["raw_prediction"],
        terminated_by_eos=row["terminated_by_eos"],
        valid_utf8=meta["valid_utf8"],
        generated_bytes=meta["generated_bytes"],
        confidence=confidence,
    )


def _compare_result(raw, expected):
    fields = (
        "primary_value",
        "score_0_100",
        "panel_denominator",
        "numerator",
        "denominator",
        "evidence_count",
        "submetrics",
        "uncertainty",
        "status",
    )
    doc = expected.to_dict()
    if canonical_sha256([raw[k] for k in fields]) != canonical_sha256([doc[k] for k in fields]):
        raise ValueError(f"{raw['test_id']} cold result mismatch")


def _check(root, external_panel, failures, denominators, warnings):
    from gauntlet.diagnostics import diagnose_run
    from gauntlet.registry import build_default_registry
    from gauntlet.runner import _deserialize_result

    from .decision import summarize
    from .scorecard import build_scorecard

    def read(name):
        return parse((root / name).read_text(encoding="utf8"))

    manifest = read("RUN_MANIFEST.json")
    scores = read("SCORES.json")
    resources = read("RESOURCE_USAGE.json")
    plan = manifest["plan"]
    budget = plan["budget"]
    if manifest["scorer_version"] != SCORER_VERSION or manifest["gauntlet_version"] != GAUNTLET_VERSION:
        raise ValueError("Scorer mismatch. Verify historical archives at their original Git pin")
    body = {
        k: plan[k]
        for k in (
            "gauntlet_version",
            "budget",
            "panel_id",
            "panel_digest",
            "selected_tests",
            "excluded_tests",
        )
    }
    body["subject_digest"] = canonical_sha256(manifest["subject"])
    if (
        canonical_sha256(body) != plan["plan_digest"]
        or plan["subject"] != manifest["subject"]
        or plan["gauntlet_version"] != GAUNTLET_VERSION
        or plan["plan_id"] != "plan-" + plan["plan_digest"][:12]
        or resources["run_id"] != manifest["run_id"]
        or scores["run_id"] != manifest["run_id"]
        or resources["budget"] != budget
    ):
        raise ValueError("Manifest, budget or plan identity mismatch")
    pre, post = manifest["pre_checkpoint_sha256"], manifest["post_checkpoint_sha256"]
    if manifest["weights_mutated"] is not False or pre != post:
        failures.append("Checkpoint changed")
    subject = SubjectManifest(
        **{
            **manifest["subject"],
            "capabilities": AdapterCapabilities(**manifest["subject"]["capabilities"]),
        }
    )
    spec = BudgetSpec(**{**budget, "max_tier": TestTier(budget["max_tier"])})
    frozen = ExecutionPlan(**{**plan, "budget": spec, "subject": subject})
    if spec.rankable != PROFILE_CONFIGS[spec.profile]["rankable"]:
        raise ValueError("Invalid profile rankability")
    panel = (
        external_panel
        if external_panel is not None
        else build_panel(
            plan["panel_id"], parents_per_family=PROFILE_CONFIGS[spec.profile]["parents_per_family"]
        )
    )
    if (
        panel.panel_id != plan["panel_id"]
        or panel.panel_digest != plan["panel_digest"]
        or task_digest(panel) != manifest["environment"]["task_sha256"]
    ):
        raise ValueError("Panel identity or task contents changed")
    cases = {c.case_id: c for c in panel.cases}
    ids = set(cases)
    extra = set()
    if manifest["environment"].get("challenge_sha256"):
        challenge = build_panel("challenge_probe_v1", parents_per_family=1)
        if task_digest(challenge) != manifest["environment"]["challenge_sha256"]:
            raise ValueError("Challenge identity mismatch")
        extra = {c.case_id for c in challenge.cases}
        if extra & ids:
            raise ValueError("Challenge case collision")
        cases.update({c.case_id: c for c in challenge.cases})
    rows = [
        parse(line)
        for line in (root / "EVIDENCE.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    evidence = {}
    for row in rows:
        cid = row["case_id"]
        if cid not in cases or cid in evidence:
            raise ValueError("Duplicate or unregistered case " + cid)
        record = score_case_prediction(
            cases[cid], _prediction(row), max_new_bytes=row["metadata"]["max_new_bytes_used"]
        )
        if canonical_sha256(record.to_dict()) != canonical_sha256(row):
            raise ValueError("Cold evidence mismatch " + cid)
        evidence[cid] = record
    raw = scores["results"]
    if [r["test_id"] for r in raw] != plan["selected_tests"] or len(set(plan["selected_tests"])) != len(
        raw
    ):
        raise ValueError("Test inventory mismatch")
    primary = [evidence[c.case_id] for c in panel.cases if c.case_id in evidence]
    if primary and [r.case_id for r in primary] != [c.case_id for c in panel.cases[: spec.max_examples]]:
        denominators.append("Primary prediction inventory mismatch")
    if extra.intersection(evidence) and not extra.issubset(evidence):
        denominators.append("Incomplete challenge evidence")
    if not primary:
        warnings.append("No primary predictions. No behavioral measurement verified.")
    registry = build_default_registry()
    fake = SimpleNamespace(manifest=subject, capabilities=subject.capabilities)
    ctx = SimpleNamespace(
        adapter=fake,
        get_panel=lambda: panel,
        evaluate_panel_cached=lambda _, families=None: [
            r for r in primary if not families or r.family in families
        ],
    )
    for item in raw:
        tid = item["test_id"]
        contract = registry.get(tid)
        if (
            item["version"] != contract.version
            or item["category"] != contract.category
            or item["tier"] != contract.tier.value
            or contract.tier.rank > spec.max_tier.rank
        ):
            raise ValueError("Contract mismatch " + tid)
        missing = sorted(set(contract.dependencies) - set(plan["selected_tests"]))
        if item["metadata"].get("missing_prerequisites", []) != missing and item["status"] not in (
            "SEALED_REPEATED_ACCESS",
            "PENDING_CONFIRMATION",
        ):
            raise ValueError("Unreported prerequisite gap " + tid)
        if item["status"] != "OBSERVED":
            continue
        if tid in {f"C{i:02}" for i in range(1, 13)}:
            if not primary:
                raise ValueError("Missing panel predictions " + tid)
            if tid == "C01":
                trace = iter(item["submetrics"]["shot_probe_evidence"])
                fake.generate_batch = lambda *a, **kw: [_prediction(next(trace))]
            _compare_result(item, contract.runner_fn(ctx, contract, spec))
        if tid == "C14":
            from gauntlet.cognition.tests import memory_probes, memory_score

            probes = [
                score_case_prediction(c, _prediction(r), max_new_bytes=32)
                for c, r in zip(memory_probes(), item["submetrics"]["probe_evidence"], strict=True)
            ]
            _compare_result(item, memory_score(contract, probes, subject.is_fixture))
        if tid == "C15":
            from gauntlet.cognition.tests import c15_probes, c15_score

            probes = [
                score_case_prediction(c, _prediction(r), max_new_bytes=32)
                for c, r in zip(c15_probes(), item["submetrics"]["probe_evidence"], strict=True)
            ]
            _compare_result(item, c15_score(contract, probes, subject.is_fixture))
        if tid == "C16":
            from gauntlet.cognition.tests import c16_probes, c16_score

            probes = [
                score_case_prediction(c, _prediction(r), max_new_bytes=32)
                for c, r in zip(c16_probes(), item["submetrics"]["probe_evidence"], strict=True)
            ]
            _compare_result(item, c16_score(contract, probes, subject.is_fixture))
    results = [_deserialize_result(r) for r in raw]
    card = build_scorecard(frozen, results, list(evidence.values()))
    if canonical_sha256(card.to_dict()) != canonical_sha256(scores["scorecard"]):
        failures.append("Scorecard mismatch")
    if summarize(frozen, results, card, panel, list(evidence.values())) != read("REVIEW.json"):
        failures.append("Review mismatch")
    diag = diagnose_run(
        run_id=manifest["run_id"], results=results, scorecard=card, evidence=list(evidence.values())
    )
    if canonical_sha256(diag) != canonical_sha256(read("DIAGNOSTICS.json")):
        failures.append("Diagnostics mismatch")
    return manifest["run_id"], None if pre is None and post is None else pre == post


def verify_run(run_dir, *, external_panel=None, write_receipt=False, expected_digest=None):
    root = Path(run_dir)
    failures, denominators, warnings = [], [], []
    missing = tuple(n for n in (*FILES, "BUNDLE.json") if not (root / n).is_file())
    valid = False
    run_id = root.name
    unchanged = None
    try:
        if not missing:
            doc = parse((root / "BUNDLE.json").read_text(encoding="utf8"))
            current = inventory(root)
            if doc["files"] != current or doc["digest"] != canonical_sha256(current):
                failures.append("Bundle content digest mismatch")
            if expected_digest is not None and expected_digest != canonical_sha256(current):
                failures.append("External digest mismatch")
            run_id, unchanged = _check(root, external_panel, failures, denominators, warnings)
            valid = not failures
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OSError,
        ArithmeticError,
        StopIteration,
        AssertionError,
        RecursionError,
        RuntimeError,
    ) as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
    ok = valid and not denominators and not missing
    receipt = VerificationReceipt(
        schema="gauntlet-verification-receipt-v2.1",
        run_id=run_id,
        verified=ok,
        rescore_matches=ok,
        manifest_digest_valid=valid,
        checkpoint_non_mutated=unchanged,
        denominator_mismatches=tuple(denominators),
        score_mismatches=tuple(failures),
        missing_artifacts=missing,
        warnings=tuple(warnings),
        verified_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    if write_receipt and root.is_dir():
        (root / "VERIFICATION_RECEIPT.json").write_text(serialize_json(receipt), encoding="utf8")
    return receipt
