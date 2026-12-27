"""Cross-language runtime comparison engine (Rust vs C++20 vs Python CPU & CUDA).

Measures exact latency distributions (p50/p95/p99 + jitter), throughput scaling,
pairwise speedup matrices, automatic GPU vs native CPU-SIMD crossover batch B*,
numerical precision/parity hierarchy, checkpoint footprint, and multi-objective
Pareto frontiers without coercing missing evidence to zero.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gauntlet.contracts import serialize_json
from gauntlet.ivil.contracts import IVIL_CROSS_RUNTIME_SCHEMA, IvilSubject


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile over a non-empty sorted sequence."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def detect_crossover_batch(
    curve_a: Mapping[int, float],
    curve_b: Mapping[int, float],
    *,
    label_a: str = "a",
    label_b: str = "b",
) -> dict[str, Any]:
    """Detect the first shared batch size B* where the faster-at-B_min runtime flips."""
    shared = sorted({int(k) for k in curve_a} & {int(k) for k in curve_b})
    if not shared:
        return {
            "has_crossover": False,
            "crossover_batch": None,
            "faster_at_small_batch": None,
            "faster_at_large_batch": None,
            "shared_batches": [],
        }

    def _winner(b: int) -> str:
        va = float(curve_a[b])
        vb = float(curve_b[b])
        if va < vb:
            return label_a
        if vb < va:
            return label_b
        return "tie"

    first_win = _winner(shared[0])
    last_win = _winner(shared[-1])
    crossover_b: int | None = None
    for b in shared[1:]:
        w = _winner(b)
        if first_win != "tie" and w != "tie" and w != first_win:
            crossover_b = b
            break
        if first_win == "tie" and w != "tie":
            first_win = w

    return {
        "has_crossover": crossover_b is not None,
        "crossover_batch": crossover_b,
        "faster_at_small_batch": first_win,
        "faster_at_large_batch": last_win,
        "shared_batches": shared,
    }


def detect_context_crossover_length(
    curve_a: Mapping[int, float],
    curve_b: Mapping[int, float],
    *,
    label_a: str = "linear",
    label_b: str = "quadratic",
) -> dict[str, Any]:
    """Find the first sequence length T* where linear-time state memory beats quadratic attention."""
    res = detect_crossover_batch(curve_a, curve_b, label_a=label_a, label_b=label_b)
    return {
        "has_crossover": res["has_crossover"],
        "crossover_seq_len": res["crossover_batch"],
        "faster_at_short_context": res["faster_at_small_batch"],
        "faster_at_long_context": res["faster_at_large_batch"],
        "shared_seq_lens": res["shared_batches"],
    }


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    *,
    objectives: Sequence[tuple[str, str]],
) -> list[str]:
    """Return sorted subject_ids on the non-dominated Pareto frontier.

    Points missing any objective metric (None or non-finite) are excluded honestly
    rather than coerced to 0.
    """
    valid: list[tuple[str, tuple[float, ...]]] = []
    dirs: list[float] = []
    for _, direction in objectives:
        if direction not in ("max", "min"):
            raise ValueError(f"Objective direction must be 'max' or 'min', got {direction!r}")
        dirs.append(1.0 if direction == "max" else -1.0)

    for pt in points:
        sid = str(pt.get("subject_id", ""))
        vals: list[float] = []
        ok = True
        for (key, _), sign in zip(objectives, dirs, strict=True):
            v = pt.get(key)
            if not _is_finite_num(v):
                ok = False
                break
            vals.append(float(v) * sign)
        if ok and sid:
            valid.append((sid, tuple(vals)))

    frontier: list[str] = []
    for i, (sid_i, vi) in enumerate(valid):
        dominated = False
        for j, (_, vj) in enumerate(valid):
            if i == j:
                continue
            if all(b >= a for a, b in zip(vi, vj, strict=True)) and any(b > a for a, b in zip(vi, vj, strict=True)):
                dominated = True
                break
        if not dominated:
            frontier.append(sid_i)
    return sorted(frontier)


def _extract_probe(rep: Mapping[str, Any] | None, probe_id: str) -> dict[str, Any] | None:
    if not rep:
        return None
    for p in rep.get("probes", ()):
        if str(p.get("probe_id")) == probe_id:
            return dict(p)
    return None


def _render_cross_runtime_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# GAUNTLET IVIL — Cross-Language Runtime Comparison (Rust vs C++20 vs Python)",
        "",
        f"- **Generated (UTC):** `{data['generated_at']}` | **Schema:** `{data['schema']}`",
        f"- **Batch Sizes:** `{data['batch_sizes']}` | **Timed Repeats:** `{data['repeats']}`",
        "",
        "## Latency & Throughput Summary",
        "| Subject | Lang | Backend | B=1 p50 (ms) | B=1 p99 (ms) | B=1 Jitter (p99/p50) | Peak Throughput (samples/s) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in data["runtime_profiles"]:
        b1p50 = f"{row['b1_p50_ms']:.4f}" if _is_finite_num(row["b1_p50_ms"]) else "N/A"
        b1p99 = f"{row['b1_p99_ms']:.4f}" if _is_finite_num(row["b1_p99_ms"]) else "N/A"
        b1jit = f"{row['b1_jitter_ratio']:.3f}" if _is_finite_num(row["b1_jitter_ratio"]) else "N/A"
        peak = f"{row['peak_samples_per_sec']:,.1f}" if _is_finite_num(row["peak_samples_per_sec"]) else "N/A"
        lines.append(
            f"| `{row['subject_id']}` | `{row['runtime_language']}` | `{row['backend_kind']}` | {b1p50} | {b1p99} | {b1jit} | {peak} |"
        )

    if data["language_speedups"]:
        lines.extend([
            "",
            "## Language-Level Pairwise Speedups (ratio > 1.0 means numerator is faster)",
            "| Comparison | Fast Subject | Slow Subject | Smallest-B Speedup | Largest-B Speedup | Crossover B* |",
            "|---|---|---|---:|---:|---:|",
        ])
        for key, info in sorted(data["language_speedups"].items()):
            cx = info["crossover"]["crossover_batch"]
            lines.append(
                f"| `{key}` | `{info['subject_a']}` | `{info['subject_b']}` | {info['smallest_b_speedup']:.3f}x | {info['largest_b_speedup']:.3f}x | `{cx if cx is not None else 'none'}` |"
            )

    lines.extend([
        "",
        "## Numerical Precision & Parity Hierarchy",
        "| Subject | Lang | Repeat Max Diff | Batch/Serial Diff | Cross-Backend Diff | U_old Orth | SFPE Drift | Post-AdamW | KV Erase |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _fmt(v: Any) -> str:
        return f"{float(v):.2e}" if _is_finite_num(v) else "-"

    for row in data["precision_parity_matrix"]:
        lines.append(
            f"| `{row['subject_id']}` | `{row['runtime_language']}` | {_fmt(row['repeat_max_diff'])} | {_fmt(row['batch_serial_max_diff'])} | {_fmt(row['cross_backend_max_diff'])} | {_fmt(row['u_orth_err'])} | {_fmt(row['sfpe_max_drift'])} | {_fmt(row['post_adamw_drift'])} | {_fmt(row['erasure_residual'])} |"
        )

    lines.extend([
        "",
        "## Memory & Checkpoint Custody Matrix",
        "| Subject | True Params | Format | Bytes | Bytes/Param | Save (ms) | Load (ms) | Hash Exact | Reload Diff |",
        "|---|---:|---|---:|---:|---:|---:|---|---:|",
    ])
    for row in data["checkpoint_matrix"]:
        bpp = f"{row['bytes_per_param']:.2f}" if _is_finite_num(row["bytes_per_param"]) else "-"
        cb = f"{int(row['checkpoint_bytes']):,}" if _is_finite_num(row["checkpoint_bytes"]) else "-"
        sv = f"{row['save_ms']:.2f}" if _is_finite_num(row["save_ms"]) else "-"
        ld = f"{row['load_ms']:.2f}" if _is_finite_num(row["load_ms"]) else "-"
        he = str(row["hash_exact"]) if row["hash_exact"] is not None else "-"
        lines.append(
            f"| `{row['subject_id']}` | {int(row['actual_param_count']):,} | `{row['checkpoint_format'] or '-'}` | {cb} | {bpp} | {sv} | {ld} | `{he}` | {_fmt(row['output_max_diff'])} |"
        )

    if data["pareto_frontiers"]:
        lines.extend(["", "## Multi-Objective Pareto Frontiers", ""])
        for name, info in sorted(data["pareto_frontiers"].items()):
            lines.append(f"- **`{name}`** (`{info['objectives']}`): `{info['frontier']}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def run_cross_runtime_comparison(
    subjects: Sequence[IvilSubject],
    *,
    subject_reports: Sequence[Mapping[str, Any]] | None = None,
    batch_sizes: Sequence[int] = (1, 8, 64, 512, 4096),
    repeats: int = 5,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Benchmark and compare Rust, C++20, and Python subjects across latency, parity, memory & Pareto."""
    bs_list = [int(b) for b in batch_sizes if int(b) > 0]
    n_rep = max(1, int(repeats))
    rep_by_id = {
        str(r.get("identity", {}).get("subject_id")): r for r in (subject_reports or ())
    }

    runtime_profiles: list[dict[str, Any]] = []
    curves_by_id: dict[str, dict[int, float]] = {}
    precision_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    subjects_by_id = {s.subject_id: s for s in subjects}

    for subj in subjects:
        sid = subj.subject_id
        lang = subj.runtime_language
        b_list = [int(b) for b in subj.metadata.get("bench_batch_sizes", bs_list)]
        curve_p50: dict[int, float] = {}
        curve_stats: dict[str, dict[str, float]] = {}
        peak_sps: float | None = None

        if subj.batch_bench_fn is not None:
            for bs in b_list:
                try:
                    # 1 warmup call (excluded from timing stats)
                    _ = subj.batch_bench_fn(bs)
                    samples_ms: list[float] = []
                    for _ in range(n_rep):
                        res = subj.batch_bench_fn(bs)
                        if not isinstance(res, Mapping) or not _is_finite_num(res.get("latency_ms")):
                            raise ValueError(f"Invalid latency_ms from batch_bench_fn({bs})")
                        lat = float(res["latency_ms"])
                        if lat <= 0.0:
                            raise ValueError(f"Non-positive latency_ms={lat} at B={bs}")
                        samples_ms.append(lat)
                    samples_ms.sort()
                    p50 = _percentile(samples_ms, 0.50)
                    p95 = _percentile(samples_ms, 0.95)
                    p99 = _percentile(samples_ms, 0.99)
                    jitter = p99 / max(1e-9, p50)
                    sps = bs / max(1e-9, p50 / 1000.0)
                    curve_p50[bs] = p50
                    peak_sps = sps if peak_sps is None else max(peak_sps, sps)
                    curve_stats[str(bs)] = {
                        "min_ms": round(samples_ms[0], 6),
                        "p50_ms": round(p50, 6),
                        "p95_ms": round(p95, 6),
                        "p99_ms": round(p99, 6),
                        "jitter_ratio": round(jitter, 4),
                        "p50_samples_per_sec": round(sps, 2),
                    }
                except Exception as exc:  # noqa: BLE001 - isolate failing runtime/batch
                    errors.append({"subject_id": sid, "batch_size": bs, "error": f"{type(exc).__name__}: {exc}"})

        if curve_p50:
            curves_by_id[sid] = curve_p50
        b1_stat = curve_stats.get("1")
        runtime_profiles.append(
            {
                "subject_id": sid,
                "runtime_language": lang,
                "backend_kind": subj.backend_kind,
                "device": subj.device,
                "b1_p50_ms": b1_stat["p50_ms"] if b1_stat else None,
                "b1_p99_ms": b1_stat["p99_ms"] if b1_stat else None,
                "b1_jitter_ratio": b1_stat["jitter_ratio"] if b1_stat else None,
                "peak_samples_per_sec": round(peak_sps, 2) if peak_sps is not None else None,
                "batch_stats": curve_stats,
            }
        )

        # Precision & Parity extraction (reuse existing probe outputs; call hooks only if absent)
        rep = rep_by_id.get(sid)
        p_inf3 = _extract_probe(rep, "IVIL-INFRA03")
        p_alg4 = _extract_probe(rep, "IVIL-ALG04")
        p_alg5 = _extract_probe(rep, "IVIL-ALG05")
        p_inf4 = _extract_probe(rep, "IVIL-INFRA04")

        sm3 = dict(p_inf3.get("submetrics") or {}) if p_inf3 else {}
        if not sm3 and subj.determinism_parity_fn is not None and rep is None:
            try:
                sm3 = dict(subj.determinism_parity_fn())
            except Exception as exc:  # noqa: BLE001
                errors.append({"subject_id": sid, "hook": "determinism_parity_fn", "error": f"{type(exc).__name__}: {exc}"})
        sm4 = dict(p_alg4.get("submetrics") or {}) if p_alg4 else {}
        if not sm4 and subj.continual_probe_fn is not None and rep is None:
            try:
                sm4 = dict(subj.continual_probe_fn())
            except Exception as exc:  # noqa: BLE001
                errors.append({"subject_id": sid, "hook": "continual_probe_fn", "error": f"{type(exc).__name__}: {exc}"})
        sm5 = dict(p_alg5.get("submetrics") or {}) if p_alg5 else {}
        if not sm5 and subj.kv_memory_probe_fn is not None and rep is None:
            try:
                sm5 = dict(subj.kv_memory_probe_fn())
            except Exception as exc:  # noqa: BLE001
                errors.append({"subject_id": sid, "hook": "kv_memory_probe_fn", "error": f"{type(exc).__name__}: {exc}"})

        precision_rows.append(
            {
                "subject_id": sid,
                "runtime_language": lang,
                "backend_kind": subj.backend_kind,
                "repeat_max_diff": sm3.get("repeat_max_diff"),
                "batch_serial_max_diff": sm3.get("batch_serial_max_diff"),
                "cross_backend_max_diff": sm3.get("cross_backend_max_diff"),
                "cross_backend_ref": sm3.get("cross_backend_ref"),
                "u_orth_err": sm4.get("u_orth_err"),
                "sfpe_max_drift": sm4.get("sfpe_max_drift"),
                "post_adamw_drift": sm4.get("post_adamw_drift"),
                "erasure_residual": sm5.get("erasure_residual"),
            }
        )

        sm_ckpt = dict(p_inf4.get("submetrics") or {}) if p_inf4 else {}
        if not sm_ckpt and subj.checkpoint_roundtrip_fn is not None and rep is None:
            try:
                sm_ckpt = dict(subj.checkpoint_roundtrip_fn())
            except Exception as exc:  # noqa: BLE001
                errors.append({"subject_id": sid, "hook": "checkpoint_roundtrip_fn", "error": f"{type(exc).__name__}: {exc}"})
        ckpt_bytes = sm_ckpt.get("bytes")
        params = int(subj.actual_param_count)
        bpp = (float(ckpt_bytes) / params) if (_is_finite_num(ckpt_bytes) and params > 0) else None
        checkpoint_rows.append(
            {
                "subject_id": sid,
                "runtime_language": lang,
                "backend_kind": subj.backend_kind,
                "actual_param_count": params,
                "checkpoint_format": sm_ckpt.get("format"),
                "checkpoint_bytes": ckpt_bytes,
                "bytes_per_param": round(bpp, 4) if bpp is not None else None,
                "save_ms": sm_ckpt.get("save_ms"),
                "load_ms": sm_ckpt.get("load_ms"),
                "hash_exact": sm_ckpt.get("hash_exact"),
                "output_max_diff": sm_ckpt.get("output_max_diff"),
            }
        )

    # Pairwise speedup & crossover matrix
    pairwise_speedups: dict[str, dict[str, Any]] = {}
    crossover_matrix: dict[str, dict[str, Any]] = {}
    benched_ids = sorted(curves_by_id.keys())
    for i, sid_a in enumerate(benched_ids):
        for sid_b in benched_ids[i + 1 :]:
            ca = curves_by_id[sid_a]
            cb = curves_by_id[sid_b]
            shared = sorted(set(ca) & set(cb))
            if not shared:
                continue
            ratios_ab = {str(b): round(cb[b] / max(1e-12, ca[b]), 4) for b in shared}
            ratios_ba = {str(b): round(ca[b] / max(1e-12, cb[b]), 4) for b in shared}
            pairwise_speedups[f"{sid_a}_vs_{sid_b}"] = {
                "subject_a": sid_a,
                "subject_b": sid_b,
                "speedup_a_over_b_by_batch": ratios_ab,
                "smallest_b_speedup": ratios_ab[str(shared[0])],
                "largest_b_speedup": ratios_ab[str(shared[-1])],
            }
            pairwise_speedups[f"{sid_b}_vs_{sid_a}"] = {
                "subject_a": sid_b,
                "subject_b": sid_a,
                "speedup_a_over_b_by_batch": ratios_ba,
                "smallest_b_speedup": ratios_ba[str(shared[0])],
                "largest_b_speedup": ratios_ba[str(shared[-1])],
            }
            crossover_matrix[f"{sid_a}_vs_{sid_b}"] = detect_crossover_batch(ca, cb, label_a=sid_a, label_b=sid_b)

    # Language-level summaries (rust / cpp20 / python_cpu / python_cuda)
    def _best_for_backend(pred) -> str | None:
        cands = [
            (float(r["b1_p50_ms"]), r["subject_id"])
            for r in runtime_profiles
            if pred(subjects_by_id[r["subject_id"]]) and _is_finite_num(r["b1_p50_ms"])
        ]
        if not cands:
            return None
        return min(cands)[1]

    lang_picks = {
        "rust": _best_for_backend(lambda s: s.runtime_language == "rust"),
        "cpp20": _best_for_backend(lambda s: s.runtime_language == "cpp20"),
        "python_cpu": _best_for_backend(lambda s: s.backend_kind == "pytorch_cpu"),
        "python_cuda": _best_for_backend(lambda s: s.backend_kind == "pytorch_cuda"),
    }
    language_speedups: dict[str, dict[str, Any]] = {}
    for la, lb in (
        ("rust", "cpp20"),
        ("rust", "python_cpu"),
        ("cpp20", "python_cpu"),
        ("rust", "python_cuda"),
        ("cpp20", "python_cuda"),
    ):
        sa, sb = lang_picks[la], lang_picks[lb]
        if sa and sb and f"{sa}_vs_{sb}" in pairwise_speedups:
            pw = pairwise_speedups[f"{sa}_vs_{sb}"]
            cx_key = f"{sa}_vs_{sb}" if f"{sa}_vs_{sb}" in crossover_matrix else f"{sb}_vs_{sa}"
            language_speedups[f"{la}_vs_{lb}"] = {
                **pw,
                "crossover": crossover_matrix[cx_key],
            }

    # Multi-objective Pareto frontiers (honest missingness exclusion)
    rp_map = {r["subject_id"]: r for r in runtime_profiles}
    pr_map = {r["subject_id"]: r for r in precision_rows}
    pareto_points: list[dict[str, Any]] = []
    for subj in subjects:
        sid = subj.subject_id
        rep = rep_by_id.get(sid)
        # Count PASS probes honestly (None if zero probes were measured at all!)
        measured_pass: float | None = None
        if rep is not None:
            cnt = rep.get("counts") or {}
            if int(cnt.get("PASS", 0)) + int(cnt.get("FAIL", 0)) > 0:
                measured_pass = float(cnt.get("PASS", 0))
        rp = rp_map[sid]
        pr = pr_map[sid]
        pareto_points.append(
            {
                "subject_id": sid,
                "probes_passed": measured_pass,
                "b1_p50_ms": rp["b1_p50_ms"],
                "peak_samples_per_sec": rp["peak_samples_per_sec"],
                "actual_param_count": float(subj.actual_param_count) if subj.actual_param_count > 0 else None,
                "cross_backend_max_diff": pr["cross_backend_max_diff"],
                "repeat_max_diff": pr["repeat_max_diff"],
            }
        )

    use_cross_fid = any(_is_finite_num(pt["cross_backend_max_diff"]) for pt in pareto_points)
    fid_metric = "cross_backend_max_diff" if use_cross_fid else "repeat_max_diff"
    pareto_frontiers: dict[str, dict[str, Any]] = {
        "interactive_reasoning": {
            "objectives": [["probes_passed", "max"], ["b1_p50_ms", "min"]],
            "frontier": compute_pareto_frontier(pareto_points, objectives=(("probes_passed", "max"), ("b1_p50_ms", "min"))),
        },
        "intelligence_per_parameter": {
            "objectives": [["probes_passed", "max"], ["actual_param_count", "min"]],
            "frontier": compute_pareto_frontier(pareto_points, objectives=(("probes_passed", "max"), ("actual_param_count", "min"))),
        },
        "systems_speed_vs_fidelity": {
            "objectives": [["peak_samples_per_sec", "max"], [fid_metric, "min"]],
            "fidelity_metric": fid_metric,
            "frontier": compute_pareto_frontier(pareto_points, objectives=(("peak_samples_per_sec", "max"), (fid_metric, "min"))),
        },
    }

    out: dict[str, Any] = {
        "schema": IVIL_CROSS_RUNTIME_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "batch_sizes": bs_list,
        "repeats": n_rep,
        "runtime_profiles": runtime_profiles,
        "pairwise_speedups": pairwise_speedups,
        "language_speedups": language_speedups,
        "crossover_matrix": crossover_matrix,
        "precision_parity_matrix": precision_rows,
        "checkpoint_matrix": checkpoint_rows,
        "pareto_frontiers": pareto_frontiers,
        "errors": errors,
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        jpath = od / "IVIL_CROSS_RUNTIME.json"
        mpath = od / "IVIL_CROSS_RUNTIME.md"
        jpath.write_text(serialize_json(out), encoding="utf-8")
        mpath.write_text(_render_cross_runtime_markdown(out), encoding="utf-8")
        out["output_paths"] = {"json": str(jpath), "md": str(mpath)}
    return out
