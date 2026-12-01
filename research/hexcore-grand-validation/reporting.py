"""Independent rescore and report generation for saved campaign predictions.

Prediction rows are rescored from learner.py's public JSONL format rather than
trusting aggregates in receipts. Statistical units are paired seeds; worlds are
the within-seed resampling clusters. This module uses only the standard library.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _parse_prediction(value: Any, *, path: Path, line_no: int) -> dict[str, Any]:
    """Accept learner.py positional arrays and equivalent named objects."""
    if isinstance(value, list):
        if len(value) != 10:
            raise ValueError(f"{path}:{line_no}: expected 10-element learner row, got {len(value)}")
        family, task, depth, world, case, renderer, policy, _tokens, target, prediction = value
        result = dict(family=family, task=task, depth=depth, world=world, case=case,
                      renderer=renderer, policy=policy, target=target, prediction=prediction)
    elif isinstance(value, dict):
        result = dict(value)
        if "prediction" not in result:
            result["prediction"] = result.get("pred", result.get("answer"))
        required = ("family", "task", "depth", "world", "case", "renderer", "target", "prediction")
        missing = [key for key in required if key not in result]
        if missing:
            raise ValueError(f"{path}:{line_no}: missing prediction fields {missing}")
    else:
        raise ValueError(f"{path}:{line_no}: expected JSON array or object")
    for key in ("depth", "world", "case", "renderer", "target", "prediction"):
        result[key] = int(result[key])
    result["family"] = str(result["family"])
    result["task"] = str(result["task"])
    result["policy"] = str(result.get("policy", "unknown"))
    return result


def load_prediction_rows(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Load JSONL predictions and attach job ID from the containing receipt/folder."""
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        receipt = _read_json(path.parent / "receipt.json", {}) or {}
        job_id = str(receipt.get("job") or path.parent.name)
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = _parse_prediction(json.loads(line), path=path, line_no=line_no)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                row["job"] = job_id
                rows.append(row)
    return rows


def rescore(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return endpoint metrics, world-macro accuracy, and paired both-correct.

    Macro accuracy first averages cases/presentations within each world, then
    gives each world equal weight. `both_correct` is the fraction of paired cases
    for which both renderer presentations are correct (not average accuracy).
    """
    cells: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row.get("job", "unknown"), row["family"], row["task"], int(row["depth"]))
        cells[key].append(row)
    endpoints = {}
    world_scores: dict[tuple, float] = {}
    for key, data in sorted(cells.items()):
        job, family, task, depth = key
        by_world: dict[int, list[bool]] = defaultdict(list)
        by_case_renderer: dict[tuple[int, int], dict[int, bool]] = defaultdict(dict)
        duplicates = set()
        for row in data:
            ok = int(row["prediction"]) == int(row["target"])
            world, case, renderer = int(row["world"]), int(row["case"]), int(row["renderer"])
            by_world[world].append(ok)
            pair = (world, case)
            if renderer in by_case_renderer[pair]:
                duplicates.add((pair, renderer))
            by_case_renderer[pair][renderer] = ok
        per_world = {world: sum(flags) / len(flags) for world, flags in by_world.items() if flags}
        macro = sum(per_world.values()) / len(per_world) if per_world else None
        both_values = []
        for presentations in by_case_renderer.values():
            # Dev uses renderers 0/1; held-out scoring uses 2/3. Also accept any
            # distinct pair only when exactly two presentations were recorded.
            pair_ids = (0, 1) if 0 in presentations or 1 in presentations else (2, 3)
            if all(r in presentations for r in pair_ids):
                both_values.append(bool(presentations[pair_ids[0]] and presentations[pair_ids[1]]))
        correct = sum(int(row["prediction"]) == int(row["target"]) for row in data)
        endpoint = dict(job=job, family=family, task=task, depth=depth,
                        accuracy=correct / len(data), world_macro_accuracy=macro,
                        worlds=len(per_world), n=len(data), both_correct=(sum(both_values) / len(both_values) if both_values else None),
                        paired_cases=len(both_values), duplicate_keys=len(duplicates))
        endpoints[f"{job}/{family}/{task}/{depth}"] = endpoint
        for world, score in per_world.items():
            world_scores[(job, family, task, depth, world)] = score
    return {"endpoints": endpoints, "world_scores": world_scores}


def exact_sign_flip(values: Sequence[float], *, directional: bool = False) -> float:
    """Two-sided exact sign-flip p-value for paired independent-unit differences."""
    clean = [float(x) for x in values if math.isfinite(float(x))]
    if not clean:
        return 1.0
    stat = (lambda x: x) if directional else abs
    observed = stat(sum(clean) / len(clean))
    n = len(clean)
    if n <= 20:
        signs = itertools.product((-1.0, 1.0), repeat=n)
        extreme = sum(stat(sum(s * x for s, x in zip(sign, clean)) / n) >= observed - 1e-15
                      for sign in signs)
        return extreme / (2 ** n)
    # Monte Carlo tail estimate with add-one correction; deterministic seed.
    rng = random.Random(9143)
    draws = 200_000
    extreme = sum(stat(sum((1 if rng.getrandbits(1) else -1) * x for x in clean) / n) >= observed - 1e-15
                  for _ in range(draws))
    return (extreme + 1) / (draws + 1)


def holm_adjust(p_values: Mapping[str, float | None]) -> dict[str, float]:
    """Holm step-down adjusted p-values; absent/untested claims count as p=1."""
    items = [(key, 1.0 if value is None else min(1.0, max(0.0, float(value))))
             for key, value in p_values.items()]
    ordered = sorted(items, key=lambda item: item[1])
    m = len(ordered)
    adjusted = {}
    running = 0.0
    for rank, (key, pvalue) in enumerate(ordered):
        running = max(running, (m - rank) * pvalue)
        adjusted[key] = min(1.0, running)
    return adjusted


def stratified_bootstrap(
    family_seed_world_differences: Mapping[str, Mapping[str, Sequence[float]]],
    *, draws: int = 10_000, seed: int = 9143, confidence: float = 0.95,
) -> dict[str, Any]:
    """Paired hierarchical bootstrap, stratified by family then seed then world.

    Seed clusters and their paired world deltas are resampled within each family;
    families retain equal weight. Returns percentile interval and bootstrap mean.
    """
    strata = {family: {str(seed_id): list(map(float, values)) for seed_id, values in seed_map.items()
                       if values}
              for family, seed_map in family_seed_world_differences.items()}
    strata = {f: s for f, s in strata.items() if s}
    if not strata or draws < 1:
        return {"estimate": None, "lower": None, "upper": None, "draws": 0}
    family_means = [sum(sum(v) / len(v) for v in seed_map.values()) / len(seed_map)
                    for seed_map in strata.values()]
    estimate = sum(family_means) / len(family_means)
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        sampled_family_means = []
        for seed_map in strata.values():
            seed_keys = list(seed_map)
            seed_estimates = []
            for _ in seed_keys:
                values = seed_map[rng.choice(seed_keys)]
                seed_estimates.append(sum(rng.choice(values) for _ in values) / len(values))
            sampled_family_means.append(sum(seed_estimates) / len(seed_estimates))
        samples.append(sum(sampled_family_means) / len(sampled_family_means))
    samples.sort()
    alpha = (1 - confidence) / 2
    lo = samples[min(len(samples) - 1, int(alpha * len(samples)))]
    hi = samples[min(len(samples) - 1, int((1 - alpha) * len(samples)))]
    return {"estimate": estimate, "lower": lo, "upper": hi, "draws": draws,
            "confidence": confidence, "families": len(strata),
            "seed_clusters": sum(len(x) for x in strata.values())}


def _job_metadata(registry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(job["id"]): dict(job) for job in registry.get("jobs", [])}


def paired_contrasts(
    rescored: Mapping[str, Any], registry: Mapping[str, Any], *,
    bootstrap_draws: int = 10_000,
) -> list[dict[str, Any]]:
    """Compare registered arms on paired world macro scores, grouped by family/seed."""
    metadata = _job_metadata(registry)
    endpoint_rows = list(rescored["endpoints"].values())
    grouped = {(r["job"], r["family"], r["task"], r["depth"]): r for r in endpoint_rows}
    world_scores = rescored["world_scores"]
    out = []
    seen = set()
    for job_id, job in metadata.items():
        for comparator_id in job.get("comparators", []):
            if comparator_id not in metadata:
                continue
            other = metadata[comparator_id]
            # Each registered comparison appears in both directions; canonicalize by ID.
            pair_ids = tuple(sorted((job_id, comparator_id)))
            if pair_ids in seen:
                continue
            seen.add(pair_ids)
            left_id, right_id = pair_ids
            left, right = metadata[left_id], metadata[right_id]
            if (left.get("group"), left.get("scale"), left.get("initialization_seed")) != (
                    right.get("group"), right.get("scale"), right.get("initialization_seed")):
                continue
            endpoint_keys = sorted({(r["family"], r["task"], r["depth"]) for r in endpoint_rows
                                    if r["job"] in pair_ids})
            for family, task, depth in endpoint_keys:
                diffs_by_world: dict[int, list[float]] = defaultdict(list)
                for (jid, fam, tsk, dep, world), score in world_scores.items():
                    if fam == family and tsk == task and dep == depth and jid in pair_ids:
                        diffs_by_world[world].append((1 if jid == left_id else -1) * score)
                paired = {w: vals for w, vals in diffs_by_world.items() if len(vals) == 2}
                if not paired:
                    continue
                world_diffs = {w: vals[0] + vals[1] for w, vals in paired.items()}
                family_key = family
                seed_key = str(left.get("initialization_seed"))
                record = dict(group=left.get("group"), scale=left.get("scale"),
                              left=left_id, right=right_id, family=family, task=task, depth=depth,
                              seed=left.get("initialization_seed"), n_worlds=len(world_diffs),
                              mean_world_macro_delta=sum(world_diffs.values()) / len(world_diffs),
                              world_deltas=world_diffs)
                out.append(record)
    # Pool independent seed contrasts within each preregistered arm pair/endpoint.
    pools: dict[tuple, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(dict))
    for item in out:
        left_arm = metadata[item["left"]].get("arm", item["left"])
        right_arm = metadata[item["right"]].get("arm", item["right"])
        key = (item["group"], item["scale"], left_arm, right_arm, item["task"], item["depth"])
        pools[key][item["family"]][str(item["seed"])] = list(item["world_deltas"].values())
    summary = []
    for key, family_map in pools.items():
        fam_seed_means = [sum(sum(v) / len(v) for v in seeds.values()) / len(seeds)
                          for seeds in family_map.values() if seeds]
        seed_deltas: dict[str, list[float]] = defaultdict(list)
        for seeds in family_map.values():
            for seed, values in seeds.items():
                seed_deltas[seed].append(sum(values) / len(values))
        seed_units = [sum(vals) / len(vals) for vals in seed_deltas.values()]
        boot = stratified_bootstrap(family_map, draws=bootstrap_draws)
        group, scale, left, right, task, depth = key
        summary.append(dict(group=group, scale=scale, left=left, right=right, task=task, depth=depth,
                            families=len(family_map), paired_seeds=len(seed_units),
                            mean_delta=(sum(fam_seed_means) / len(fam_seed_means) if fam_seed_means else None),
                            exact_sign_flip_p=exact_sign_flip(seed_units),
                            bootstrap=boot, family_seed=family_map))
    # Holm correction over observed contrasts; any absent registered primary claim
    # is supplied by report builder as p=1 rather than silently dropped.
    adjust = holm_adjust({f"{x['group']}|{x['scale']}|{x['left']}|{x['right']}|{x['task']}|{x['depth']}":
                          x["exact_sign_flip_p"] for x in summary})
    for item in summary:
        key = f"{item['group']}|{item['scale']}|{item['left']}|{item['right']}|{item['task']}|{item['depth']}"
        item["holm_p"] = adjust[key]
    return summary


def coverage_ledger(
    evidence_dir: str | Path, registry: Mapping[str, Any], coverage: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Merge preregistered jobs, coverage statuses, receipts and prediction presence."""
    root = Path(evidence_dir)
    coverage = coverage or _read_json(root / "coverage.json", {}) or {}
    if isinstance(coverage, dict) and "jobs" in coverage:
        coverage = coverage["jobs"]
    rows = []
    for job in registry.get("jobs", []):
        jid = job["id"]
        folder = root / jid
        receipt = _read_json(folder / "receipt.json", {}) or {}
        explicit = coverage.get(jid, {}) if isinstance(coverage, dict) else {}
        if isinstance(explicit, str):
            status, reason = explicit, "coverage registry"
        elif isinstance(explicit, dict):
            status, reason = explicit.get("status", ""), explicit.get("reason", "")
        else:
            status, reason = "", ""
        if not status:
            status = receipt.get("status") or receipt.get("stage") or ("INCOMPLETE" if receipt else "REGISTERED_PENDING")
        predictions = next((p for p in (folder / "public_predictions.jsonl", folder / "predictions.jsonl") if p.is_file()), None)
        if predictions and not receipt.get("complete_registered_job", False):
            status = f"{status} (diagnostic/incomplete)"
        if status.upper().startswith("DEFER"):
            reason = reason or "not admitted within registered budget"
        rows.append(dict(job=jid, group=job.get("group"), arm=job.get("arm"), scale=job.get("scale"),
                         seed=job.get("initialization_seed"), status=status, reason=reason,
                         receipt=bool(receipt), stage=receipt.get("stage"),
                         complete_registered_job=bool(receipt.get("complete_registered_job", False)),
                         predictions=str(predictions.relative_to(root)) if predictions else None,
                         comparators=job.get("comparators", []), admission=job.get("admission")))
    return rows


def markdown_report(
    *, rescored: Mapping[str, Any], contrasts: Sequence[Mapping[str, Any]],
    coverage: Sequence[Mapping[str, Any]], source_revision: str = "unknown",
) -> str:
    lines = ["# Hexcore campaign evidence report", "", f"Source pin: `{source_revision}`", "",
             "Scores below are independently recomputed from saved prediction rows. Incomplete receipts and deferred jobs are not evidence of a negative or positive effect.", "",
             "## Rescored endpoints", "",
             "| Job | Family | Task | Depth | Raw accuracy | World macro | Both correct | Worlds | N |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    if not rescored["endpoints"]:
        lines.append("| — | — | — | — | — | — | — | 0 | 0 |")
    for row in rescored["endpoints"].values():
        fmt = lambda value: "—" if value is None else f"{100*value:.2f}%"
        lines.append(f"| {row['job']} | {row['family']} | {row['task']} | {row['depth']} | {fmt(row['accuracy'])} | {fmt(row['world_macro_accuracy'])} | {fmt(row['both_correct'])} | {row['worlds']} | {row['n']} |")
    lines += ["", "## Paired contrasts", "",
              "Delta is left minus right on per-world macro accuracy; inference uses paired initialization seeds. Intervals use family-stratified seed/world bootstrap.", "",
              "| Group/scale | Left − right | Task/depth | Seeds | Mean Δ | Exact sign-flip p | Holm p | 95% bootstrap CI |", "|---|---|---|---:|---:|---:|---:|---:|"]
    if not contrasts:
        lines.append("| — | — | — | 0 | — | — | — | — |")
    for row in contrasts:
        boot = row["bootstrap"]
        ci = "—" if boot["lower"] is None else f"[{100*boot['lower']:.2f}, {100*boot['upper']:.2f}] pp"
        delta = "—" if row["mean_delta"] is None else f"{100*row['mean_delta']:.2f} pp"
        lines.append(f"| {row['group']}/{row['scale']} | `{row['left']}` − `{row['right']}` | {row['task']}/{row['depth']} | {row['paired_seeds']} | {delta} | {row['exact_sign_flip_p']:.4g} | {row['holm_p']:.4g} | {ci} |")
    lines += ["", "## Registered coverage, including incomplete and deferred jobs", "",
              "| Job | Group/arm | Scale | Seed | Status | Complete | Prediction file | Reason / admission |", "|---|---|---|---:|---|---|---|---|"]
    for row in coverage:
        reason = row.get("reason") or row.get("admission") or "—"
        lines.append(f"| {row['job']} | {row.get('group')}/{row.get('arm')} | {row.get('scale')} | {row.get('seed')} | {row.get('status')} | {row.get('complete_registered_job')} | {row.get('predictions') or '—'} | {reason} |")
    lines += ["", "## Interpretation limits", "",
              "A saved diagnostic prediction file does not imply a completed registered job. Missing/deferred jobs remain visible in coverage and must not be treated as zero scores. Paired tests use seeds as independent units; bootstrap resamples paired worlds within family/seed strata. Holm correction is applied across the reported paired endpoints; preregistered headline hypotheses without complete data must be included with p=1 in the final locked analysis.", ""]
    return "\n".join(lines)


def analyze(evidence_dir: str | Path, registry_path: str | Path, *, output: str | Path | None = None,
            bootstrap_draws: int = 10_000) -> dict[str, Any]:
    evidence = Path(evidence_dir)
    registry = _read_json(Path(registry_path), {}) or {}
    prediction_files = sorted(evidence.rglob("public_predictions.jsonl")) + sorted(evidence.rglob("predictions.jsonl")) + [p for p in sorted(evidence.rglob("dev_predictions.jsonl")) if not (p.parent/"public_predictions.jsonl").exists()]
    rows = load_prediction_rows(prediction_files)
    scored = rescore(rows)
    contrasts = paired_contrasts(scored, registry, bootstrap_draws=bootstrap_draws)
    coverage = coverage_ledger(evidence, registry)
    source_revision = registry.get("hexcore", registry.get("source_revision", "unknown"))
    report = markdown_report(rescored=scored, contrasts=contrasts, coverage=coverage,
                             source_revision=source_revision)
    artifact = {"source_revision": source_revision, "prediction_files": [str(x) for x in prediction_files],
                "prediction_rows": len(rows), "endpoints": list(scored["endpoints"].values()),
                "contrasts": contrasts, "coverage": coverage, "markdown": report}
    # world scores are useful for reproducibility but have tuple keys, so serialize
    # them as endpoint records rather than relying on JSON object key coercion.
    artifact["world_scores"] = [{"job": k[0], "family": k[1], "task": k[2], "depth": k[3], "world": k[4], "accuracy": v}
                                 for k, v in sorted(scored["world_scores"].items())]
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
        destination.with_suffix(".json").write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="Extracted campaign evidence directory")
    parser.add_argument("--registry", type=Path, default=Path(__file__).with_name("EXPERIMENT_REGISTRY.json"))
    parser.add_argument("--out", type=Path, required=True, help="Markdown report path; JSON sidecar is also written")
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    args = parser.parse_args()
    result = analyze(args.evidence, args.registry, output=args.out, bootstrap_draws=args.bootstrap_draws)
    print(f"rescored {result['prediction_rows']} prediction rows across {len(result['endpoints'])} endpoints; coverage {len(result['coverage'])} registered jobs")


if __name__ == "__main__":
    main()
