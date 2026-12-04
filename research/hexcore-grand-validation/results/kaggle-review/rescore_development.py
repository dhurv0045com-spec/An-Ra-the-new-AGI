"""Independently rescore development predictions and promotion gates in a ZIP.

Example (PowerShell):
  python rescore_development.py --archive C:\\path\\hexcore_results.zip \\
      --output-dir C:\\path\\kaggle-review

The archive is read in place; members are streamed and not extracted. Outputs
are promotion_audit.json, scaling_rescored.csv, receipts_rescored.csv, and
retention_rescored.csv in the selected output directory.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from zipfile import ZipFile

SCALES = ("S3", "S9", "S20")
SEEDS = (7, 19, 41)
FAMILIES = ("register", "pointer", "prose")


def read_json(archive: ZipFile, name: str) -> dict[str, Any]:
    value = json.loads(archive.read(name))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {name}")
    return value


def locate_root(archive: ZipFile, requested: str | None) -> str:
    names = set(archive.namelist())
    if requested:
        root = requested.strip("/") + "/"
        if root + "promotion.json" not in names or root + "development/cohort.json" not in names:
            raise FileNotFoundError(f"follow-up root not found in archive: {requested}")
        return root
    candidates = [n[:-len("promotion.json")] for n in names if n.endswith("/promotion.json")
                  and n.rsplit("/", 1)[0].endswith("hexcore_followup")]
    valid = [root for root in candidates if root + "development/cohort.json" in names]
    if len(valid) != 1:
        raise ValueError(f"expected one follow-up root, found {len(valid)}; pass --member-root")
    return valid[0]


def rescore_jsonl(archive: ZipFile, member: str) -> tuple[dict[str, dict[str, Any]], str, int]:
    cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    checksum = hashlib.sha256()
    lines = 0
    with archive.open(member) as stream:
        for raw in stream:
            checksum.update(raw)
            lines += 1
            row = json.loads(raw)
            if not isinstance(row, list) or len(row) != 10:
                raise ValueError(f"{member}:{lines}: expected 10-field prediction row")
            family, task, depth, world, case, renderer, _policy, _tokens, target, prediction = row
            key = (str(family), str(task), int(depth))
            cell = cells.setdefault(key, {"n": 0, "correct": 0, "pairs": collections.defaultdict(dict),
                                          "duplicate_renderer_rows": 0})
            cell["n"] += 1
            ok = int(target) == int(prediction)
            cell["correct"] += int(ok)
            pair = cell["pairs"][(int(world), int(case))]
            renderer = int(renderer)
            if renderer in pair:
                cell["duplicate_renderer_rows"] += 1
            pair[renderer] = ok
    result = {}
    for (family, task, depth), cell in cells.items():
        pairs = [p for p in cell["pairs"].values() if 0 in p and 1 in p]
        result[f"{family}/{task}/{depth}"] = {
            "accuracy": cell["correct"] / cell["n"],
            "both": sum(bool(p[0] and p[1]) for p in pairs) / len(pairs) if pairs else None,
            "n": cell["n"], "paired_cases": len(pairs),
            "duplicate_renderer_rows": cell["duplicate_renderer_rows"],
        }
    return result, checksum.hexdigest(), lines


def metric_mismatches(saved: dict[str, Any], rescored: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    endpoints = saved.get("endpoints", {})
    differences = []
    for key, actual in rescored.items():
        recorded = endpoints.get(key)
        if not isinstance(recorded, dict):
            differences.append({"endpoint": key, "issue": "missing_saved_endpoint"})
            continue
        for field in ("accuracy", "both"):
            expected = recorded.get(field)
            observed = actual[field]
            if expected is None or observed is None or abs(float(expected) - float(observed)) > 1e-12:
                differences.append({"endpoint": key, "field": field,
                                    "saved": expected, "rescored": observed})
    return differences


def endpoint_mean(metrics: dict[str, Any], keys: list[str], field: str) -> float:
    endpoints = metrics.get("endpoints", {})
    missing = [key for key in keys if key not in endpoints or endpoints[key].get(field) is None]
    if missing:
        raise ValueError("missing promotion endpoints: " + ", ".join(missing))
    values = [float(endpoints[key][field]) for key in keys]
    if any(not math.isfinite(v) for v in values):
        raise ValueError("nonfinite promotion endpoint")
    return sum(values) / len(values)


def primary(metrics: dict[str, Any]) -> float:
    return endpoint_mean(metrics, [f"{family}/composition/32" for family in FAMILIES], "both")


def retrieval(metrics: dict[str, Any]) -> float:
    return endpoint_mean(metrics, [f"{family}/retrieval/{depth}" for family in FAMILIES
                                   for depth in (2, 16, 32)], "accuracy")


def first_hit(metrics: dict[str, Any], target: float) -> int | None:
    curve = metrics.get("learning_curve")
    if not isinstance(curve, list) or not curve:
        raise ValueError("missing learning_curve")
    points = sorted(curve, key=lambda point: int(point["examples_seen"]))
    for point in points:
        examples = int(point["examples_seen"])
        score = float(point["composition_l32_both"])
        if examples < 0 or not 0 <= score <= 1:
            raise ValueError("invalid learning_curve point")
        if score + 1e-12 >= target:
            return examples
    return None


def score_saved_job(archive: ZipFile, names: set[str], root: str, job: str) -> tuple[dict, dict]:
    folder = root + "development/" + job + "/"
    receipt = read_json(archive, folder + "receipt.json")
    metric_member = folder + "dev_metrics.json"
    metrics = read_json(archive, metric_member) if metric_member in names else receipt.get("development_metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    return receipt, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Kaggle results ZIP")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--member-root", help="ZIP path to hexcore_followup/; auto-detected by default")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"archive not found: {args.archive}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        root = locate_root(archive, args.member_root)
        dev = root + "development/"
        promotion_saved = read_json(archive, root + "promotion.json")
        cohort_lock = read_json(archive, dev + "cohort.json")
        receipt_members = sorted(n for n in names if n.startswith(dev) and n.endswith("/receipt.json"))
        jobs = sorted({n[len(dev):].split("/", 1)[0] for n in receipt_members})
        receipts, metrics_by_job = {}, {}
        receipt_rows, prediction_rescores = [], []
        identical_hashes: dict[str, list[str]] = collections.defaultdict(list)
        for job in jobs:
            receipt, metrics = score_saved_job(archive, names, root, job)
            receipts[job], metrics_by_job[job] = receipt, metrics
            curve = metrics.get("learning_curve", [])
            retention = metrics.get("retention", {})
            receipt_rows.append({
                "job": job, "status": receipt.get("status"),
                "complete_registered_job": receipt.get("complete_registered_job"),
                "step": receipt.get("step"), "endpoint_count": len(metrics.get("endpoints", {})),
                "perplexity": metrics.get("perplexity"), "curve_points": len(curve),
                "curve_examples": ";".join(str(x.get("examples_seen")) for x in curve),
                "old_before": retention.get("old_before"), "old_after": retention.get("old_after"),
                "new_a": retention.get("new_a"), "new_b": retention.get("new_b"),
                "missing_endpoints": ";".join(receipt.get("missing_endpoints", [])),
            })
            pred_member = dev + job + "/public_predictions.jsonl"
            if pred_member not in names:
                continue
            rescored, digest, line_count = rescore_jsonl(archive, pred_member)
            mismatches = metric_mismatches(metrics, rescored)
            duplicates = sum(v["duplicate_renderer_rows"] for v in rescored.values())
            detail = {"job": job, "lines": line_count, "endpoint_count": len(rescored),
                      "sha256": digest, "saved_prediction_sha256": metrics.get("predictions_sha256"),
                      "sha_matches_saved": digest == metrics.get("predictions_sha256"),
                      "metric_mismatches": mismatches, "duplicate_renderer_rows": duplicates,
                      "unpaired_endpoints": [k for k, v in rescored.items() if not v["paired_cases"]]}
            prediction_rescores.append(detail)
            identical_hashes[digest].append(job)

        scaling_rows, scale_gates = [], {}
        for scale in SCALES:
            paired = []
            for seed in SEEDS:
                qid, rid = f"S-qios-{scale}-{seed}-{1000+seed}", f"S-rope-{scale}-{seed}-{1000+seed}"
                if qid not in metrics_by_job or rid not in metrics_by_job:
                    raise ValueError(f"missing paired scaling job: {qid} or {rid}")
                q, r = metrics_by_job[qid], metrics_by_job[rid]
                qscore, rscore = primary(q), primary(r)
                qhit, rhit = first_hit(q, rscore), first_hit(r, rscore)
                efficiency = (1 - qhit / rhit) if qhit is not None and rhit not in (None, 0) else None
                row = {"scale": scale, "seed": seed, "qios_primary": qscore, "rope_primary": rscore,
                       "primary_gain": qscore-rscore, "qios_examples_to_rope_final": qhit,
                       "rope_examples_to_own_final": rhit, "sample_efficiency_gain": efficiency,
                       "qios_retrieval": retrieval(q), "rope_retrieval": retrieval(r),
                       "retrieval_delta": retrieval(q)-retrieval(r), "qios_perplexity": q.get("perplexity"),
                       "rope_perplexity": r.get("perplexity"),
                       "perplexity_ratio": float(q["perplexity"])/float(r["perplexity"])}
                paired.append(row)
                scaling_rows.append(row)
            gains = [x["primary_gain"] for x in paired]
            efficiencies = [x["sample_efficiency_gain"] for x in paired]
            primary_gate = sum(gains)/3 >= .03-1e-12 and sum(x > 0 for x in gains) >= 2
            efficiency_gate = (all(x is not None for x in efficiencies) and
                               sum(efficiencies)/3 >= .20-1e-12 and sum(x > 0 for x in efficiencies) >= 2)
            safeguards = all(x["retrieval_delta"] >= -.02-1e-12 and
                             x["perplexity_ratio"] <= 1.02+1e-12 for x in paired)
            scale_gates[scale] = {"mean_primary_gain": sum(gains)/3,
                                  "mean_efficiency_gain": (sum(efficiencies)/3 if all(x is not None for x in efficiencies) else None),
                                  "positive_primary_seeds": sum(x > 0 for x in gains),
                                  "positive_efficiency_seeds": sum(x is not None and x > 0 for x in efficiencies),
                                  "primary": primary_gate, "sample_efficiency": efficiency_gate,
                                  "noninferior_retrieval_and_lm": safeguards,
                                  "eligible": safeguards and (primary_gate or efficiency_gate)}

        retention_rows, old_before_mismatches = [], []
        for arm in ("finetune", "fixed-null", "dsr"):
            for seed in SEEDS:
                job = f"R-{arm}-S3-{seed}-{1000+seed}"
                receipt = receipts.get(job, {})
                folder = dev + job + "/"
                acquired_member, pred_member = folder + "acquired_metrics.json", folder + "old_before_predictions.jsonl"
                acquired = read_json(archive, acquired_member) if acquired_member in names else {}
                rescored_old = None
                old_detail = None
                if pred_member in names:
                    endpoint_scores, digest, lines = rescore_jsonl(archive, pred_member)
                    keys = [f"automata/{task}/{depth}" for task in ("composition", "retrieval") for depth in (16, 32)]
                    rescored_old = endpoint_mean({"endpoints": endpoint_scores}, keys, "accuracy")
                    old_detail = {"lines": lines, "sha256": digest, "endpoint_scores": {k: endpoint_scores[k]["accuracy"] for k in keys}}
                    if acquired.get("old_competence") is None or abs(float(acquired["old_competence"])-rescored_old)>1e-12:
                        old_before_mismatches.append(job)
                retention_rows.append({"job": job, "status": receipt.get("status"),
                                       "complete_registered_job": receipt.get("complete_registered_job"),
                                       "old_competence_gate": acquired.get("old_competence"),
                                       "old_competence_rescored": rescored_old,
                                       "gate_required": .85,
                                       "adaptation_metrics_present": folder+"dev_metrics.json" in names,
                                       "parent_checkpoint_sha256": receipt.get("parent_checkpoint_sha256"),
                                       "old_before_rescore": old_detail})

        mismatched_metrics = sum(len(x["metric_mismatches"]) for x in prediction_rescores)
        hash_mismatches = sum(not x["sha_matches_saved"] for x in prediction_rescores)
        duplicate_rows = sum(x["duplicate_renderer_rows"] for x in prediction_rescores)
        failures = sorted(n for n in names if n.startswith(dev) and "/failure_" in n)
        source_prefix = root.replace("hexcore_followup/", "hexcore_source/")
        source_manifest_member = source_prefix + "SOURCE_MANIFEST.json"
        source_result = {"status": "NOT_FOUND"}
        if source_manifest_member in names:
            manifest = read_json(archive, source_manifest_member)
            checked = 0
            source_mismatches = []
            for rel, record in manifest.get("files", {}).items():
                member = source_prefix + rel
                if member not in names:
                    source_mismatches.append({"path": rel, "issue": "missing"})
                    continue
                content = archive.read(member)
                sha = hashlib.sha256(content).hexdigest()
                blob = hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()
                if sha != record.get("sha256") or blob != record.get("git_blob"):
                    source_mismatches.append({"path": rel, "issue": "hash_mismatch"})
                else:
                    checked += 1
            source_result = {"implementation": manifest.get("implementation"),
                             "files_declared": len(manifest.get("files", {})),
                             "files_verified": checked, "mismatches": source_mismatches}

        saved_gates = promotion_saved.get("scaling", {}).get("gates", {})
        gates_match_saved = all(
            scale_gates[s]["primary"] == saved_gates.get(s, {}).get("primary") and
            scale_gates[s]["sample_efficiency"] == saved_gates.get(s, {}).get("sample_efficiency") and
            scale_gates[s]["noninferior_retrieval_and_lm"] == saved_gates.get(s, {}).get("noninferior")
            for s in SCALES)
        audit = {
            "archive": args.archive.name, "member_root": root,
            "source_integrity": source_result,
            "receipt_status_counts": dict(collections.Counter(r["status"] for r in receipt_rows)),
            "receipt_count": len(receipt_rows), "failure_artifacts": failures,
            "cohort_lock": cohort_lock,
            "scaling_gates_recomputed": scale_gates,
            "scaling_gates_match_saved_promotion": gates_match_saved,
            "saved_promotion_status": promotion_saved.get("scaling", {}).get("status"),
            "saved_retention_statuses": {k: v.get("status") for k, v in promotion_saved.get("retention_vs", {}).items()},
            "prediction_rescore": {"files": len(prediction_rescores),
                                   "metric_endpoint_mismatches": mismatched_metrics,
                                   "prediction_sha_mismatches": hash_mismatches,
                                   "duplicate_renderer_rows": duplicate_rows,
                                   "details": prediction_rescores},
            "identical_prediction_hash_groups": [
                {"sha256": digest, "jobs": group} for digest, group in identical_hashes.items() if len(group)>1],
            "retention_old_before_rescore": {"panels": retention_rows,
                                               "mismatches": old_before_mismatches},
        }
        (args.output_dir/"promotion_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        for filename, rows in (("scaling_rescored.csv", scaling_rows),
                               ("receipts_rescored.csv", receipt_rows),
                               ("retention_rescored.csv", retention_rows)):
            if rows:
                fields = list(rows[0])
                with (args.output_dir/filename).open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()),
                      "promotion_audit": str((args.output_dir/"promotion_audit.json").resolve()),
                      "scaling_rescore_files": len(prediction_rescores),
                      "scaling_metric_mismatches": mismatched_metrics,
                      "prediction_hash_mismatches": hash_mismatches,
                      "retention_old_before_mismatches": len(old_before_mismatches),
                      "scaling_gates_match_saved": gates_match_saved}, indent=2))


if __name__ == "__main__":
    main()
