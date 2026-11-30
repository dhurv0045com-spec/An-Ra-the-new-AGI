"""Avendi V8-Y7 statistics, evidence-only rescorer, donor custody and bridge diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from anra_v5.palantiri import bootstrap_paired_families, exact_mcnemar_test, holm_bonferroni_adjust
from experiments.avendi_y7.plan import SEEDS, SCORER_VERSION, canonical_digest


def _usable(row):
    return row.get("status", "COMPLETE") in ("COMPLETE", "COMPLETED") and not row.get("engineering_canary", False)


def summarize_y7(rows_by_split):
    dev = rows_by_split.get("dev", {})
    conf = rows_by_split.get("confirm", {})
    return {
        "schema": "avendi-y7-summary-v1",
        "seeds": list(SEEDS),
        "scorer_version": SCORER_VERSION,
        "dev_jobs": len(dev),
        "confirm_jobs": len(conf),
        "statuses": {sp: {jid: r.get("status") for jid, r in bucket.items()} for sp, bucket in rows_by_split.items()},
    }


def rescore_y7_evidence(root, strict=False):
    """Reconstruct supported scores from raw records; do not promote unsupported panels."""
    root = Path(root)
    counts, reconstructed, mismatches, unsupported = {}, {}, [], []
    def visit(obj, path):
        if not isinstance(obj, dict):
            return
        rows = obj.get("rows")
        if isinstance(rows, list) and rows and "family_rate" in obj:
            families, correct = {}, []
            for r in rows:
                if {"expected_rows", "predicted_rows", "expected_query", "predicted_query", "valid"} <= set(r):
                    ok = bool(r["valid"] and set(map(tuple,r["expected_rows"])) == set(map(tuple,r["predicted_rows"]))
                              and r["expected_query"] == r["predicted_query"])
                    claimed = r.get("graph_ok")
                elif {"expected_op","predicted_op","expected_answer","predicted_answer","queried"} <= set(r):
                    if r.get("transition_only"):
                        ok = r["expected_op"] == "ANSWER" and r["expected_answer"] == r["predicted_answer"]
                    elif r["expected_op"] == "QUERY":
                        ok = r["queried"] and r["predicted_op"] == "ANSWER" and r["expected_answer"] == r["predicted_answer"]
                    elif r["expected_op"] == "ANSWER":
                        ok = r["predicted_op"] == "ANSWER" and r["expected_answer"] == r["predicted_answer"] and not r.get("request_attempted",r["queried"])
                    else:
                        ok = r["predicted_op"] == "ABSTAIN" and not r.get("request_attempted",r["queried"])
                    ok = bool(ok and not r.get("parse_failed", False) and not r.get("cap_exhausted",False))
                    claimed = r.get("correct")
                elif {"expected_initial","predicted_initial","initial_eos","expected_terminal","predicted_terminal","terminal_eos"} <= set(r):
                    ok=bool(r["initial_eos"] and r["expected_initial"]==r["predicted_initial"]
                            and (r["expected_terminal"] is None or (r["terminal_eos"] and r["expected_terminal"]==r["predicted_terminal"])))
                    claimed=r.get("correct")
                elif {"prediction","expected","eos"} <= set(r):
                    ok = bool(r["eos"] and r["prediction"] == r["expected"])
                    claimed = r.get("correct")
                else:
                    unsupported.append(path)
                    return
                if "family_id" not in r:
                    unsupported.append(path)
                    return
                if claimed is not None and bool(claimed) != ok:
                    mismatches.append(path + "/" + str(r.get("world_id")))
                correct.append(ok)
                families.setdefault(r["family_id"], []).append(ok)
            rate = sum(all(x) for x in families.values()) / len(families)
            reconstructed[path] = {"family_rate":rate, "case_rate":sum(correct)/len(correct), "families":len(families)}
            if abs(float(obj["family_rate"]) - rate) > 1e-10:
                mismatches.append(path + "/family_rate")
        elif "family_rate" in obj:
            unsupported.append(path)
        for key, child in obj.items():
            if key != "rows" and isinstance(child, dict):
                visit(child, path + "/" + key)
    for split in ("dev", "confirm"):
        receipts = list((root / split).glob("*.json"))
        counts[split] = len(receipts)
        for p in receipts:
            row = json.loads(p.read_text(encoding="utf-8"))
            if row.get("status") in ("COMPLETE","COMPLETED"):
                visit(row.get("result", {}), split + "/" + p.stem)
    if strict and (mismatches or unsupported):
        raise ValueError(f"unsupported or mismatched raw evidence: {mismatches}, {unsupported}")
    return {"schema":"avendi-y7-rescore-v2","receipts":counts,
            "reconstructed_family_rates":reconstructed,"mismatches":mismatches,
            "unsupported_panels":unsupported,"strict":bool(strict),
            "family_score_replay_passed":not mismatches and not unsupported,
            "scientific_qualification_verified":False}


def run_optional_y4_y5_bridge(job, ctx):
    # Donor custody diagnostic; returns BLOCKED cleanly if inputs missing.
    return {"status": "BLOCKED", "reason": "donor_inputs_not_mounted", "job_id": job["id"]}


def donor_custody(inputs, cache_root=None, *, required="all"):
    from experiments.avendi_y7.donors import ARCHIVE_PINS, checked_archive, MissingDonor
    out = {}
    for filename in ARCHIVE_PINS:
        if required == "y4-y5" and filename == "AVENDI_Y6_FULL.zip":
            continue
        try:
            _, info = checked_archive(inputs, filename, cache_root)
            out[filename] = {"status": "HASH_VERIFIED", **info}
        except MissingDonor as exc:
            out[filename] = {"status": "MISSING", "reason": str(exc)}
        except (ValueError, OSError) as exc:
            out[filename] = {"status": "INVALID", "reason": str(exc)}
    return out


def historical_byte_diagnostics(*args, **kwargs):
    return {"status": "BLOCKED", "reason": "no_verified_historical_checkpoint"}
