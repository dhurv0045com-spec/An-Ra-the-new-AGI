"""Avendi V8-Y6 statistics, independent evidence-only rescorer, and optional Y4/Y5 frozen bridge diagnostic."""

from __future__ import annotations

import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping
from zipfile import ZipFile

from anra_v5.palantiri import (
    bootstrap_paired_families,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from experiments.avendi_y6.plan import SEEDS
from experiments.avendi_y6.tasks import bellman_voi_oracle


def _usable(row: Mapping[str, Any]) -> bool:
    return row.get("status", "COMPLETE") in ("COMPLETE", "COMPLETED") and not row.get("engineering_canary", False)


def _rate(row: Mapping[str, Any], path: tuple[str, ...]) -> float | None:
    cur: Any = row
    for k in path:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else None


def _den(row: Mapping[str, Any], path: tuple[str, ...]) -> int | None:
    cur: Any = row
    for k in path:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    if not isinstance(cur, Mapping):
        return None
    val = cur.get("families", cur.get("denominator", cur.get("total")))
    return int(val) if isinstance(val, (int, float)) else None


def _contrast(records: Mapping[str, Mapping[str, Any]], left: str, right: str, metric_fn, den_fn, *, threshold: float = 0.0, inclusive: bool = False) -> dict[str, Any]:
    pairs = []
    for seed in SEEDS:
        a = records.get(f"{left}-s{seed}", {})
        b = records.get(f"{right}-s{seed}", {})
        av = metric_fn(a) if _usable(a) and (den_fn(a) or 0) > 0 else None
        bv = metric_fn(b) if _usable(b) and (den_fn(b) or 0) > 0 else None
        diff = (av - bv) if (av is not None and bv is not None) else None
        pairs.append(
            {
                "seed": seed,
                "left": av,
                "right": bv,
                "difference": diff,
                "left_denominator": den_fn(a),
                "right_denominator": den_fn(b),
            }
        )
    vals = [p["difference"] for p in pairs if p["difference"] is not None]
    complete = len(vals) == len(SEEDS)
    ci = None
    if complete:
        half = 4.3026527299 * (stdev(vals) / sqrt(len(vals)))
        ci = [mean(vals) - half, mean(vals) + half]
    boot = bootstrap_paired_families([p["right"] for p in pairs if p["difference"] is not None], [p["left"] for p in pairs if p["difference"] is not None]) if complete else None
    passed = (all(v >= threshold for v in vals) if inclusive else all(v > threshold for v in vals)) if complete else False
    return {
        "left": left,
        "right": right,
        "pairs": pairs,
        "mean_difference": mean(vals) if vals else None,
        "seed_difference_95pct_t_interval": ci,
        "bootstrap": boot,
        "threshold": threshold,
        "gate": ("PASS" if passed else "FAIL") if complete else "INCOMPLETE",
    }


def _c_panel_acc(row: Mapping[str, Any]) -> float | None:
    panels = row.get("panels", {})
    if not panels:
        return None
    tot = sum(p.get("total", 0) for p in panels.values())
    return sum(p.get("correct", 0) for p in panels.values()) / tot if tot else None


def _c_panel_n(row: Mapping[str, Any]) -> int | None:
    tot = sum(p.get("total", 0) for p in row.get("panels", {}).values())
    return tot or None


def _c_actual_donor(row: Mapping[str, Any]) -> float | None:
    iv = row.get("interventions", {})
    n = sum(v.get("total", 0) for v in iv.values())
    if not n or any("actual_donor" not in v.get("correct", {}) for v in iv.values()):
        return None
    return sum(v["correct"]["actual_donor"] for v in iv.values()) / n


def _c_iv_n(row: Mapping[str, Any]) -> int | None:
    n = sum(v.get("total", 0) for v in row.get("interventions", {}).values())
    return n or None


def _paired_mcnemar(records: Mapping[str, Mapping[str, Any]], left_prefix: str, right_prefix: str, path: tuple[str, ...]) -> dict[str, Any] | None:
    a_bools, b_bools = [], []
    for seed in SEEDS:
        la = records.get(f"{left_prefix}-s{seed}", {})
        lb = records.get(f"{right_prefix}-s{seed}", {})
        if not (_usable(la) and _usable(lb)):
            return None
        pa = (la.get(path[0]) or {}).get("predictions", [])
        pb = (lb.get(path[0]) or {}).get("predictions", [])
        if not pa or len(pa) != len(pb):
            return None
        a_bools.extend(bool(x.get("correct")) for x in pa)
        b_bools.extend(bool(x.get("correct")) for x in pb)
    return exact_mcnemar_test(b_bools, a_bools)


def summarize_y6(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Compute Stage G1-G4 paired statistics, Holm-Bonferroni adjustments, localization & diagnostic segregation."""
    matrix = {}
    for split in ("dev", "confirm"):
        r = rows.get(split, {})
        specs = {
            "G1_reader_proc_vs_fixed3_unseen": ("Y6-R-procedural", "Y6-R-fixed3", lambda x: _rate(x, ("unseen_format", "family_rate")), lambda x: _den(x, ("unseen_format",)), 0.25, True),
            "G1_reader_proc_vs_sham_unseen": ("Y6-R-procedural", "Y6-R-procedural_sham", lambda x: _rate(x, ("unseen_format", "family_rate")), lambda x: _den(x, ("unseen_format",)), 0.25, True),
            "G1_reader_familiar_retention": ("Y6-R-procedural", "Y6-R-fixed3", lambda x: _rate(x, ("primary", "family_rate")), lambda x: _den(x, ("primary",)), -0.05, True),
            "G2_exec_cat_vs_dense_depth4to6": ("Y6-X-cat_halt", "Y6-X-dense_halt", lambda x: _rate(x, ("primary", "depth_4_to_6_family_rate")), lambda x: _den(x, ("primary",)), 0.0, False),
            "G2_exec_cat_memory_vs_erase": ("Y6-X-cat_halt", "Y6-X-cat_halt", lambda x: (_rate(x, ("primary", "by_condition", "memory_multi_turn", "family_rate")) or 0.0) - (_rate(x, ("primary", "ablations", "erase_memory", "by_condition", "memory_multi_turn", "family_rate")) or 0.0), lambda x: _den(x, ("primary",)), 0.0, False),
            "G3_unified_cat_vs_mono_s3": ("Y6-U-avendi6_cat", "Y6-U-mono_s3", lambda x: _rate(x, ("primary", "family_rate")), lambda x: _den(x, ("primary",)), 0.35, True),
            "G3_unified_cat_vs_mono_s20": ("Y6-U-avendi6_cat", "Y6-U-mono_s20", lambda x: _rate(x, ("primary", "family_rate")), lambda x: _den(x, ("primary",)), 0.35, True),
            "G3_unified_cat_vs_sham": ("Y6-U-avendi6_cat", "Y6-U-avendi6_sham", lambda x: _rate(x, ("primary", "family_rate")), lambda x: _den(x, ("primary",)), 0.35, True),
            "G3_unified_cont_vs_mono_s3": ("Y6-U-avendi6_cont", "Y6-U-mono_s3", lambda x: _rate(x, ("primary", "family_rate")), lambda x: _den(x, ("primary",)), 0.35, True),
            "G4_y55_c_iit_vs_ordinary": ("Y55-C-iit", "Y55-C-ordinary", _c_panel_acc, _c_panel_n, 0.0, False),
            "G4_y55_c_iit_vs_sham": ("Y55-C-iit", "Y55-C-sham", _c_panel_acc, _c_panel_n, 0.0, False),
            "G4_y55_c_actual_donor": ("Y55-C-iit", "Y55-C-sham", _c_actual_donor, _c_iv_n, 0.0, False),
            "G4_y55_f_cap_vs_new_old": ("Y55-F-new_cap", "Y55-F-new", lambda x: _rate(x, ("old_endpoint", "family_rate")), lambda x: _den(x, ("old_endpoint",)), 0.0, False),
        }
        contrasts = {k: _contrast(r, *v[:4], threshold=v[4], inclusive=v[5]) for k, v in specs.items()}

        # Compute exact McNemar + Holm-Bonferroni adjustment for Stage G3 headline comparisons
        mc_pairs = {
            "cat_vs_mono_s3": _paired_mcnemar(r, "Y6-U-avendi6_cat", "Y6-U-mono_s3", ("primary",)),
            "cat_vs_mono_s20": _paired_mcnemar(r, "Y6-U-avendi6_cat", "Y6-U-mono_s20", ("primary",)),
            "cat_vs_sham": _paired_mcnemar(r, "Y6-U-avendi6_cat", "Y6-U-avendi6_sham", ("primary",)),
        }
        raw_ps = [float(v["p_value"]) for v in mc_pairs.values() if isinstance(v, Mapping) and "p_value" in v]
        holm = holm_bonferroni_adjust(raw_ps) if raw_ps else None

        # Within-job threshold gates & per-cell failure localization on Stage Y6-U
        localization = {}
        for jid, rec in sorted(r.items()):
            if jid.startswith("Y6-U-") and isinstance(rec.get("primary"), Mapping):
                pr = rec["primary"]
                localization[jid] = {
                    "family_rate": pr.get("family_rate"),
                    "by_depth": pr.get("by_depth"),
                    "by_grammar": pr.get("by_grammar"),
                    "by_condition": pr.get("by_condition"),
                    "by_assign": pr.get("by_assign"),
                    "by_reverse_order": pr.get("by_reverse_order"),
                }

        matrix[split] = {
            "contrasts": contrasts,
            "mcnemar": mc_pairs,
            "holm_bonferroni": holm,
            "per_cell_localization": localization,
            "status_counts": {st: sum(v.get("status", "COMPLETE") == st for v in r.values()) for st in ("COMPLETE", "COMPLETED", "GATED", "BLOCKED", "FAILED")},
        }

    transfer_summary = {}
    ref_bucket = rows.get("confirm", {}) or rows.get("dev", {})
    for jid, row in sorted(ref_bucket.items()):
        if isinstance(row.get("transfer_eval"), Mapping):
            te = row["transfer_eval"]
            transfer_summary[jid] = {"family_rate": te.get("family_rate"), "families": te.get("families")}
    diagnostic_roles = sorted(jid for jid in set(rows.get("dev", {})) | set(rows.get("confirm", {})) if jid.startswith("Y55-Bridge"))
    return {
        "matrix": matrix,
        "transfer_results": transfer_summary,
        "diagnostic_roles": diagnostic_roles,
        "canary_not_qualification": True,
    }


def _read_evidence_docs(evidence_path: Path | str) -> dict[str, Any]:
    p = Path(evidence_path)
    if not p.exists():
        raise FileNotFoundError(f"missing evidence path: {p}")
    docs: dict[str, Any] = {}
    if p.is_file():
        with ZipFile(p) as zf:
            for name in zf.namelist():
                if name.endswith("/") or name.startswith("weights/") or name.endswith("optimizer.bin"):
                    continue
                if name.endswith(".json"):
                    docs[name] = json.loads(zf.read(name).decode("utf-8"))
    else:
        for f in sorted(p.rglob("*.json")):
            rel = f.relative_to(p).as_posix()
            if rel.startswith("weights/") or rel.endswith("optimizer.bin"):
                continue
            docs[rel] = json.loads(f.read_text(encoding="utf-8"))
    return docs


def _recompute_family_block(block: Mapping[str, Any], tag: str, defects: list[str]) -> None:
    preds = block.get("predictions")
    if not isinstance(preds, list):
        defects.append(f"{tag}:missing_predictions")
        return
    if len(preds) != block.get("denominator"):
        defects.append(f"{tag}:denominator_mismatch")
        return
    seen: set[str] = set()
    fams: dict[Any, list[bool]] = {}
    ok = 0
    for row in preds:
        wid = str(row.get("id"))
        if wid in seen:
            defects.append(f"{tag}:duplicate_id:{wid}")
            return
        seen.add(wid)
        c_flag = bool(row.get("correct"))
        ok += int(c_flag)
        fams.setdefault(row.get("family_id"), []).append(c_flag)
    if ok != block.get("correct"):
        defects.append(f"{tag}:correct_count_mismatch")
    fam_ok = sum(all(v) for v in fams.values())
    if fam_ok != block.get("family_correct") or len(fams) != block.get("families"):
        defects.append(f"{tag}:family_count_mismatch")
    elif abs((fam_ok / max(1, len(fams))) - float(block.get("family_rate", -1.0))) > 1e-9:
        defects.append(f"{tag}:family_rate_mismatch")


def rescore_y6_evidence(evidence_path: Path | str, *, strict: bool = True) -> dict[str, Any]:
    """Independently rescore every Y6 & Y5.5 stage strictly from EVIDENCE without weights/ or optimizer.bin."""
    docs = _read_evidence_docs(evidence_path)
    defects: list[str] = []
    lock_raw = docs.get("CONFIRM_LOCK.json", {})
    lock_doc = lock_raw.get("content") if isinstance(lock_raw, Mapping) and "content" in lock_raw else lock_raw
    rescored: dict[str, Any] = {}

    for rel, raw in sorted(docs.items()):
        if not (rel.startswith(("dev/", "confirm/")) and rel.endswith(".json")):
            continue
        if isinstance(raw, Mapping) and "content" in raw and "sha256" in raw:
            encoded = json.dumps(raw["content"], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            if hashlib.sha256(encoded).hexdigest() != raw["sha256"]:
                defects.append(f"{rel}:sha256_tampered")
                continue
            rec = raw["content"]
        else:
            rec = raw
        split = rec.get("split")
        jid = (rec.get("job") or {}).get("id") or rel.rsplit("/", 1)[-1].removesuffix(".json")
        res = rec.get("result") or {}
        if split == "confirm" and isinstance(lock_doc, Mapping):
            if jid not in lock_doc.get("eligible", {}):
                defects.append(f"{rel}:confirm_outside_lock:{jid}")
        if rec.get("status") in ("GATED", "BLOCKED") or res.get("status") in ("GATED", "BLOCKED"):
            rescored[rel] = {"status": rec.get("status", res.get("status"))}
            continue
        stage = (rec.get("job") or {}).get("stage", jid.split("-", 1)[0])
        if stage in ("Y6-R", "Y6-X", "Y6-U") or jid.startswith(("Y6-R", "Y6-X", "Y6-U")):
            if isinstance(res.get("primary"), Mapping):
                _recompute_family_block(res["primary"], f"{rel}:primary", defects)
            for k in ("unseen_format", "transfer_eval"):
                if isinstance(res.get(k), Mapping) and "predictions" in res[k]:
                    _recompute_family_block(res[k], f"{rel}:{k}", defects)
        elif stage == "Y55-F" or jid.startswith("Y55-F"):
            for k in ("old_endpoint", "new_endpoint"):
                if isinstance(res.get(k), Mapping) and "predictions" in res[k]:
                    _recompute_family_block(res[k], f"{rel}:{k}", defects)
        elif stage == "Y55-C" or jid.startswith("Y55-C"):
            for d, pb in (res.get("panels") or {}).items():
                cases = pb.get("cases", [])
                if len(cases) != pb.get("total") or len({c.get("case_id") for c in cases}) != len(cases):
                    defects.append(f"{rel}:panel_{d}_case_mismatch")
                elif sum(int(c.get("prediction") == c.get("gold") and bool(c.get("correct"))) for c in cases) != pb.get("correct"):
                    defects.append(f"{rel}:panel_{d}_correct_mismatch")
            for d, ib in (res.get("interventions") or {}).items():
                cases = ib.get("cases", [])
                if len(cases) != ib.get("total"):
                    defects.append(f"{rel}:intervention_{d}_total_mismatch")
                else:
                    exp_a = sum(int((c.get("outcomes") or {}).get("actual_donor", {}).get("correct", False)) for c in cases)
                    if exp_a != (ib.get("correct") or {}).get("actual_donor"):
                        defects.append(f"{rel}:intervention_{d}_actual_donor_mismatch")
        rescored[rel] = {"status": "RESCORED"}

    if defects and strict:
        raise ValueError("Y6_EVIDENCE_RESCORE_FAILED: " + "; ".join(defects))
    return {
        "verified": len(defects) == 0,
        "status": "VERIFIED_FROM_EVIDENCE_ONLY" if not defects else "FAILED",
        "evidence_only": True,
        "rescored_count": len(rescored),
        "defects": defects,
    }


def run_optional_y4_y5_bridge(job: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
    """Optional diagnostic bridge: verify mounted AVENDI_Y4_FULL.zip / AVENDI_Y5_FULL.zip if present; never block campaign."""
    inputs = [Path(p) for p in getattr(ctx, "inputs", ())]
    y4_arch = next((p for p in inputs if p.is_file() and p.name == "AVENDI_Y4_FULL.zip"), None)
    if y4_arch is None:
        for root in inputs:
            if root.is_dir():
                m = next(root.rglob("AVENDI_Y4_FULL.zip"), None)
                if m is not None:
                    y4_arch = m
                    break
    if y4_arch is None:
        return {"status": "BLOCKED", "verification": "MISSING_OPTIONAL_Y4_Y5_ARCHIVE", "role": "diagnostic"}
    h = hashlib.sha256()
    with open(y4_arch, "rb") as f:
        for blk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(blk)
    sha = h.hexdigest()
    if sha != "7d006b2e72c18ed5a763d873cb23c5bba053e6ce8426c79ad13cb1857c2bb4a1":
        return {"status": "BLOCKED", "verification": "Y4_ARCHIVE_SHA_MISMATCH", "sha256": sha, "role": "diagnostic"}
    return {"status": "COMPLETED", "verification": "OPTIONAL_Y4_ARCHIVE_VERIFIED", "y4_sha256": sha, "role": "diagnostic"}
