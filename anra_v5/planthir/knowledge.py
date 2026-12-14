"""Local decision-regret decomposition, anomalous error-slice discovery, and curated evidence indexing."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .archives import win_long_path

REGRET_DECOMPOSITION_SCHEMA = "anra-planthir-regret-decomposition-v1"
ANOMALY_SLICE_SCHEMA = "anra-planthir-anomaly-slices-v1"
EVIDENCE_INDEX_SCHEMA = "anra-planthir-evidence-index-v1"


def decompose_decision_regret(
    rows: Sequence[Mapping[str, Any]],
    *,
    query_value_key: str = "oracle_query_value",
    fallback_value_key: str = "best_nonquery_value",
    selected_value_key: str = "selected_action_value",
    chosen_action_key: str = "chosen_action",
    query_action: str = "QUERY",
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Decompose decision regret into nonnegative purchase-choice error and fallback error per row."""

    row_results: list[dict[str, Any]] = []
    total_regret_sum = 0.0
    purchase_err_sum = 0.0
    fallback_err_sum = 0.0

    for idx, row in enumerate(rows):
        q = float(row[query_value_key])
        f = float(row[fallback_value_key])
        a = float(row[selected_value_key])
        chosen = str(row.get(chosen_action_key, ""))

        oracle_best = max(q, f)
        total_regret = oracle_best - a
        is_query = chosen == str(query_action)

        if is_query:
            purchase_error = max(0.0, f - q) if f > q else 0.0
            fallback_error = max(0.0, q - a)
        else:
            purchase_error = max(0.0, q - f) if q > f else 0.0
            fallback_error = max(0.0, f - a)

        if total_regret < -float(atol):
            raise ValueError(
                f"REGRET_DECOMPOSITION_IDENTITY_FAILED:row={idx}:negative_total_regret={total_regret}"
            )
        reconstructed = purchase_error + fallback_error
        if abs(reconstructed - total_regret) > float(atol):
            raise ValueError(
                f"REGRET_DECOMPOSITION_IDENTITY_FAILED:row={idx}:purchase+fallback={reconstructed}!=total={total_regret}"
            )

        total_regret_sum += total_regret
        purchase_err_sum += purchase_error
        fallback_err_sum += fallback_error
        row_results.append(
            {
                "row_index": idx,
                "chosen_action": chosen,
                "oracle_best": round(oracle_best, 9),
                "total_regret": round(total_regret, 9),
                "purchase_error": round(purchase_error, 9),
                "fallback_error": round(fallback_error, 9),
            }
        )

    n = max(1, len(rows))
    return {
        "schema": REGRET_DECOMPOSITION_SCHEMA,
        "row_count": len(rows),
        "mean_total_regret": round(total_regret_sum / n, 9) if rows else 0.0,
        "mean_purchase_error": round(purchase_err_sum / n, 9) if rows else 0.0,
        "mean_fallback_error": round(fallback_err_sum / n, 9) if rows else 0.0,
        "total_regret_sum": round(total_regret_sum, 9),
        "purchase_error_sum": round(purchase_err_sum, 9),
        "fallback_error_sum": round(fallback_err_sum, 9),
        "cause_status": "COST_DECOMPOSITION_ONLY_CAUSE_UNRESOLVED",
        "rows": row_results,
    }


def compare_decision_regret(
    baseline_rows: Sequence[Mapping[str, Any]],
    treatment_rows: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare regret decompositions between two arms and compute fallback share of excess regret."""

    base = decompose_decision_regret(baseline_rows, **kwargs)
    trt = decompose_decision_regret(treatment_rows, **kwargs)
    excess_regret = float(trt["mean_total_regret"]) - float(base["mean_total_regret"])
    excess_purchase = float(trt["mean_purchase_error"]) - float(base["mean_purchase_error"])
    excess_fallback = float(trt["mean_fallback_error"]) - float(base["mean_fallback_error"])
    fallback_share = (excess_fallback / excess_regret) if abs(excess_regret) > 1e-12 else None
    return {
        "schema": REGRET_DECOMPOSITION_SCHEMA,
        "baseline": {k: v for k, v in base.items() if k != "rows"},
        "treatment": {k: v for k, v in trt.items() if k != "rows"},
        "excess_mean_regret": round(excess_regret, 9),
        "excess_purchase_error": round(excess_purchase, 9),
        "excess_fallback_error": round(excess_fallback, 9),
        "fallback_share_of_excess_regret": (
            round(fallback_share, 6) if fallback_share is not None else None
        ),
        "cause_status": "COST_DECOMPOSITION_ONLY_CAUSE_UNRESOLVED",
    }


def discover_anomalous_error_slices(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_keys: Sequence[str],
    oracle_key: str = "oracle_action",
    pred_key: str = "chosen_action",
    seed_key: str = "seed",
    min_group_rows: int = 5,
    top_k: int = 10,
    concentration_threshold: float = 1.5,
) -> dict[str, Any]:
    """Find concentrated error slices across arbitrary metadata columns without hardcoded task rules."""

    keys = [str(k) for k in group_keys]
    if not keys:
        raise ValueError("group_keys must contain at least one grouping field")

    total_rows = len(rows)
    total_errors = 0
    buckets: dict[tuple[Any, ...], dict[str, Any]] = {}

    for idx, r in enumerate(rows):
        gkey = tuple(r.get(k) for k in keys)
        oracle = str(r.get(oracle_key, ""))
        pred = str(r.get(pred_key, ""))
        seed_val = r.get(seed_key)
        is_err = pred != oracle
        if is_err:
            total_errors += 1

        entry = buckets.get(gkey)
        if entry is None:
            entry = {
                "group": {k: gkey[i] for i, k in enumerate(keys)},
                "row_count": 0,
                "error_count": 0,
                "wrong_action_counts": {},
                "errors_by_seed": {},
                "sample_error_row_indices": [],
            }
            buckets[gkey] = entry
        entry["row_count"] += 1
        if is_err:
            entry["error_count"] += 1
            wc = entry["wrong_action_counts"]
            wc[pred] = int(wc.get(pred, 0)) + 1
            if seed_val is not None:
                sk = str(seed_val)
                entry["errors_by_seed"][sk] = int(entry["errors_by_seed"].get(sk, 0)) + 1
            if len(entry["sample_error_row_indices"]) < 10:
                entry["sample_error_row_indices"].append(idx)

    global_err_rate = float(total_errors) / float(max(1, total_rows))
    candidates: list[dict[str, Any]] = []
    for entry in buckets.values():
        n = int(entry["row_count"])
        err = int(entry["error_count"])
        if n < int(min_group_rows) or err <= 0:
            continue
        err_rate = float(err) / float(n)
        ratio = (err_rate / global_err_rate) if global_err_rate > 0.0 else float("inf")
        if ratio < float(concentration_threshold) and err_rate < 0.25:
            continue
        wrong_counts: dict[str, int] = entry["wrong_action_counts"]
        dom_action, dom_count = max(wrong_counts.items(), key=lambda kv: (kv[1], kv[0]))
        dom_share = float(dom_count) / float(err)
        candidates.append(
            {
                "group": entry["group"],
                "row_count": n,
                "error_count": err,
                "error_rate": round(err_rate, 6),
                "global_error_rate": round(global_err_rate, 6),
                "concentration_ratio": round(ratio, 4) if ratio != float("inf") else None,
                "dominant_wrong_action": dom_action,
                "dominant_wrong_count": dom_count,
                "dominant_wrong_share": round(dom_share, 6),
                "wrong_action_counts": dict(sorted(wrong_counts.items())),
                "unique_seeds_with_errors": len(entry["errors_by_seed"]),
                "errors_by_seed": dict(sorted(entry["errors_by_seed"].items())),
                "sample_error_row_indices": list(entry["sample_error_row_indices"]),
                "cause_status": "CAUSE_UNRESOLVED",
            }
        )

    candidates.sort(
        key=lambda c: (
            -(float(c["error_count"]) * float(c["dominant_wrong_share"]) * float(c["error_rate"])),
            -int(c["error_count"]),
        )
    )
    ranked = candidates[: max(1, int(top_k))]
    return {
        "schema": ANOMALY_SLICE_SCHEMA,
        "group_keys": keys,
        "total_rows": total_rows,
        "total_errors": total_errors,
        "global_error_rate": round(global_err_rate, 6),
        "anomalous_slice_count": len(ranked),
        "cause_status": "CAUSE_UNRESOLVED" if ranked else "NO_CONCENTRATED_ANOMALY_DETECTED",
        "slices": ranked,
        "recommended_interventions": (
            [
                "label_swap_with_output_remapping",
                "matched_scale_normalization_control",
                "restricted_action_diagnostic_copy",
            ]
            if ranked
            else []
        ),
    }


_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text).lower()))


def parse_palantiri_feedback_blocks(
    text: str,
    *,
    source_path: str = "",
) -> list[dict[str, Any]]:
    """Parse structured PALANTIRI_FEEDBACK blocks (4-field format & bulleted notes) for brief indexing."""

    records: list[dict[str, Any]] = []
    lines = text.splitlines()

    # 1. Key-value PALANTIRI_FEEDBACK blocks (gap_or_bug / rule_overridden / local_workaround / suggested_upstream_fix)
    cur: dict[str, str] | None = None
    for raw_ln in lines:
        ln = raw_ln.strip()
        if ln == "PALANTIRI_FEEDBACK" or ln.startswith("## PALANTIRI_FEEDBACK") or ln.startswith("- **gap_or_bug"):
            if cur and cur.get("gap_or_bug"):
                records.append(
                    {
                        "source_path": source_path,
                        "gap_or_bug": cur.get("gap_or_bug", ""),
                        "rule_overridden": cur.get("rule_overridden", ""),
                        "local_workaround": cur.get("local_workaround", ""),
                        "suggested_upstream_fix": cur.get("suggested_upstream_fix", ""),
                    }
                )
            cur = {} if ln in ("PALANTIRI_FEEDBACK", "## PALANTIRI_FEEDBACK") else {"gap_or_bug": ln.split(":", 1)[-1].strip()}
            continue
        if ln in ("END_PALANTIRI_FEEDBACK", "---"):
            if cur and cur.get("gap_or_bug"):
                records.append(
                    {
                        "source_path": source_path,
                        "gap_or_bug": cur.get("gap_or_bug", ""),
                        "rule_overridden": cur.get("rule_overridden", ""),
                        "local_workaround": cur.get("local_workaround", ""),
                        "suggested_upstream_fix": cur.get("suggested_upstream_fix", ""),
                    }
                )
            cur = None
            continue
        if cur is not None:
            for key in ("gap_or_bug", "rule_overridden", "local_workaround", "suggested_upstream_fix"):
                m = re.match(rf"^(?:[-*]\s*)?(?:\*\*)?{key}(?:\*\*)?\s*:\s*(.+)$", ln)
                if m:
                    cur[key] = m.group(1).strip()
                    break
    if cur and cur.get("gap_or_bug"):
        records.append(
            {
                "source_path": source_path,
                "gap_or_bug": cur.get("gap_or_bug", ""),
                "rule_overridden": cur.get("rule_overridden", ""),
                "local_workaround": cur.get("local_workaround", ""),
                "suggested_upstream_fix": cur.get("suggested_upstream_fix", ""),
            }
        )

    # 2. Bulleted PALANTIRI_FEEDBACK (N): ... Workaround: ... Suggested fix: ...
    for raw_ln in lines:
        ln = raw_ln.strip()
        if "PALANTIRI_FEEDBACK" in ln and "Workaround:" in ln:
            parts = ln.split("Workaround:", 1)
            gap_part = parts[0].split(":", 1)[-1].strip()
            rest = parts[1]
            fix_split = rest.split("Suggested fix:", 1)
            wa = fix_split[0].strip().rstrip(".")
            fix = fix_split[1].strip() if len(fix_split) > 1 else ""
            records.append(
                {
                    "source_path": source_path,
                    "gap_or_bug": gap_part,
                    "rule_overridden": "",
                    "local_workaround": wa,
                    "suggested_upstream_fix": fix,
                }
            )

    return records


def build_evidence_index(
    repo_root: Path | str,
    *,
    max_file_bytes: int = 256 * 1024,
) -> dict[str, Any]:
    """Deterministically build a local searchable index of curated results and platform feedback."""

    root = Path(repo_root).resolve()
    search_roots = [
        root / "Experiment Result",
        root / "research",
        root / "gauntlet" / "docs",
    ]
    entries: list[dict[str, Any]] = []
    structured_gaps: list[dict[str, Any]] = []
    target_names = {
        "RESULTS.md",
        "REPORT.md",
        "OWNER_SUMMARY.md",
        "SCIENTIFIC_REPORT.md",
        "METRICS.json",
        "metrics.json",
        "SCIENTIFIC_FINDINGS.json",
        "PALANTIRI_FEEDBACK.md",
        "PALANTIRI_GAPS_AND_OVERRIDES.md",
        "REPLICATION_ACCOUNTING.md",
    }

    extra_top = [root / "PALANTIRI_FEEDBACK.md"]
    candidate_paths: list[Path] = []
    for ep in extra_top:
        if win_long_path(ep).is_file():
            candidate_paths.append(ep)
    for sr in search_roots:
        lp_sr = win_long_path(sr)
        if not lp_sr.is_dir():
            continue
        for p in sorted(lp_sr.rglob("*")):
            if win_long_path(p).is_file():
                candidate_paths.append(p)

    for p in candidate_paths:
        lp_p = win_long_path(p)
        if p.suffix.lower() not in (".md", ".json"):
            continue
        if p.name not in target_names and not p.name.endswith("_RESULTS.md") and "FEEDBACK" not in p.name:
            continue
        try:
            size = int(lp_p.stat().st_size)
            if size <= 0 or size > int(max_file_bytes):
                continue
            raw = lp_p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        rel = str(p.relative_to(root)).replace("\\", "/")
        kind = "platform_feedback" if ("FEEDBACK" in p.name or "GAPS" in p.name or "REPLICATION" in p.name) else "experiment_evidence"
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        title = lines[0].lstrip("# ").strip() if lines else p.name
        if p.suffix.lower() == ".json":
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, Mapping):
                    title = str(parsed.get("title") or parsed.get("summary") or parsed.get("schema") or p.name)
            except Exception:
                pass
        if p.suffix.lower() == ".md":
            for gap in parse_palantiri_feedback_blocks(raw, source_path=rel):
                gap["terms"] = sorted(
                    _tokenize(f"{gap['gap_or_bug']} {gap['local_workaround']} {gap['suggested_upstream_fix']}")
                )
                structured_gaps.append(gap)
        snippet = " ".join(lines[:6])[:420]
        entries.append(
            {
                "path": rel,
                "kind": kind,
                "title": title[:160],
                "snippet": snippet,
                "byte_size": size,
                "sha256": sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16],
                "terms": sorted(_tokenize(f"{rel} {title} {raw[:6000]}")),
            }
        )

    return {
        "schema": EVIDENCE_INDEX_SCHEMA,
        "repo_root": str(root),
        "entry_count": len(entries),
        "entries": entries,
        "structured_gaps": structured_gaps,
    }


def query_evidence_index(
    index: Mapping[str, Any],
    query: str,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Rank indexed findings and known platform gaps without collapsing separate observations."""

    q_terms = _tokenize(query)
    scored: list[tuple[float, dict[str, Any]]] = []
    for raw_ent in index.get("entries", ()):
        if not isinstance(raw_ent, Mapping):
            continue
        ent_terms = set(raw_ent.get("terms", ()))
        if q_terms:
            overlap = len(q_terms & ent_terms)
            if overlap <= 0:
                continue
            score = float(overlap) / float(len(q_terms))
        else:
            score = 1.0 if raw_ent.get("kind") == "platform_feedback" else 0.5
        clean = {k: v for k, v in raw_ent.items() if k != "terms"}
        clean["relevance_score"] = round(score, 4)
        scored.append((score, clean))

    scored.sort(key=lambda item: (-item[0], item[1]["path"]))
    selected = [item[1] for item in scored[: max(1, int(top_k))]]
    findings = [x for x in selected if x.get("kind") == "experiment_evidence"]
    known_gaps = [x for x in selected if x.get("kind") == "platform_feedback"]

    gap_scored: list[tuple[float, dict[str, Any]]] = []
    for g in index.get("structured_gaps", ()):
        if not isinstance(g, Mapping):
            continue
        g_terms = set(g.get("terms", ()))
        ov = len(q_terms & g_terms) if q_terms else 1
        if ov > 0:
            clean_g = {k: v for k, v in g.items() if k != "terms"}
            clean_g["relevance_score"] = round(float(ov) / float(max(1, len(q_terms))), 4)
            gap_scored.append((clean_g["relevance_score"], clean_g))
    gap_scored.sort(key=lambda item: (-item[0], item[1].get("source_path", "")))
    matched_workarounds = [item[1] for item in gap_scored[: max(1, int(top_k))]]

    return {
        "schema": EVIDENCE_INDEX_SCHEMA,
        "query": str(query),
        "match_count": len(selected),
        "findings": findings,
        "known_platform_gaps": known_gaps,
        "matched_workarounds": matched_workarounds,
        "matches": selected,
    }


__all__ = [
    "ANOMALY_SLICE_SCHEMA",
    "EVIDENCE_INDEX_SCHEMA",
    "REGRET_DECOMPOSITION_SCHEMA",
    "build_evidence_index",
    "compare_decision_regret",
    "decompose_decision_regret",
    "discover_anomalous_error_slices",
    "parse_palantiri_feedback_blocks",
    "query_evidence_index",
]
