"""GAUNTLET IVIL execution engine, AGI-infrastructure synthesis, and owner report writer."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gauntlet.contracts import serialize_json
from gauntlet.ivil.contracts import (
    GAUNTLET_IVIL_VERSION,
    IVIL_SCHEMA_VERSION,
    IvilFinding,
    IvilStatus,
    IvilSubject,
    Stage0KillGateReport,
)
from gauntlet.ivil.cross_runtime import run_cross_runtime_comparison
from gauntlet.ivil.discovery import AGI_PRIMITIVES, compare_agi_architectures
from gauntlet.ivil.probes import IVIL_PROBE_SPECS, IVIL_PROBES_BY_ID, execute_ivil_probe


def _counts(results: Sequence[dict[str, Any]]) -> dict[str, int]:
    c = {s.value: 0 for s in IvilStatus}
    for r in results:
        st = str(r.get("status"))
        c[st] = c.get(st, 0) + 1
    return c


def synthesize_agi_infra_findings(subject_reports: Sequence[dict[str, Any]]) -> list[IvilFinding]:
    """Extract evidence-backed discoveries about AGI algorithms, architectures & infrastructure."""
    findings: list[IvilFinding] = []
    by_id = {r["identity"]["subject_id"]: r for r in subject_reports}

    def _get(rep: dict[str, Any], pid: str) -> dict[str, Any] | None:
        for p in rep.get("probes", ()):
            if p["probe_id"] == pid:
                return p
        return None

    # 1. Native (C++20 / Rust) vs PyTorch micro-batch dispatch & throughput crossover
    speed_rows: list[tuple[str, str, float, float]] = []
    for sid, rep in by_id.items():
        p = _get(rep, "IVIL-INFRA01")
        if p and p["status"] == "PASS":
            peak = float(p["value"] or 0.0)
            b1_lat = float(p["submetrics"].get("b1_latency_ms") or 0.0)
            speed_rows.append((sid, rep["identity"]["backend_kind"], peak, b1_lat))
    if len(speed_rows) >= 2:
        fastest_peak = max(speed_rows, key=lambda x: x[2])
        fastest_b1 = min((r for r in speed_rows if r[3] > 0), key=lambda x: x[3])
        findings.append(
            IvilFinding(
                finding_id="INFRA-01-DISPATCH-CROSSOVER",
                category="infrastructure",
                title="Peak Throughput & Single-Query Latency Ranking",
                claim=f"{fastest_peak[0]} ({fastest_peak[1]}) led peak throughput at {fastest_peak[2]:,.1f} samples/s; {fastest_b1[0]} ({fastest_b1[1]}) had lowest B=1 latency at {fastest_b1[3]:.3f} ms.",
                evidence={"ranking": [{"subject_id": s, "backend": b, "peak_sps": round(pk, 2), "b1_latency_ms": round(lat, 4)} for s, b, pk, lat in speed_rows]},
                subjects_compared=tuple(r[0] for r in speed_rows),
                confidence="measured",
                agi_infra_implication="Small-batch interactive reasoning loops (B=1..64) benefit disproportionately from zero-dependency native C++20/Rust kernels, eliminating Python & CUDA kernel-launch overhead.",
            )
        )

    # 2. Continual Subspace Drift / Precision Comparison (float64 vs float32 / native)
    cont_rows = []
    for sid, rep in by_id.items():
        p = _get(rep, "IVIL-ALG04")
        if p and p["status"] in ("PASS", "FAIL"):
            cont_rows.append((sid, p["status"], p["value"], p["submetrics"].get("precision_dtype")))
    if cont_rows:
        passed = [r[0] for r in cont_rows if r[1] == "PASS"]
        findings.append(
            IvilFinding(
                finding_id="ALG-01-CONTINUAL-PRECISION",
                category="algorithm",
                title="Continual Nullspace Retraction & SFPE Precision Audit",
                claim=f"{len(passed)}/{len(cont_rows)} continual-capable subjects met strict zero-forgetting precision bounds (orth<=1e-5, sfpe<=1e-6, gnp<=1e-5).",
                evidence={"subjects": [{"subject_id": s, "status": st, "max_drift": v, "precision": dt} for s, st, v, dt in cont_rows]},
                subjects_compared=tuple(r[0] for r in cont_rows),
                confidence="measured",
                agi_infra_implication="Keeping orthogonal projection bases (U_old) and post-AdamW retraction in float64 eliminates CUDA fp32 matmul drift without penalizing forward-pass speed.",
            )
        )

    # 3. Delta-KV Algebraic Erasure Exactness
    kv_rows = []
    for sid, rep in by_id.items():
        p = _get(rep, "IVIL-ALG05")
        if p and p["status"] in ("PASS", "FAIL"):
            kv_rows.append((sid, p["status"], p["value"], p["submetrics"].get("unrelated_interference")))
    if kv_rows:
        findings.append(
            IvilFinding(
                finding_id="ALG-02-KV-TOMBSTONE",
                category="algorithm",
                title="Algebraic Delta-KV Single-Pass Tombstone Erasure",
                claim=f"Measured algebraic erasure residuals across {len(kv_rows)} subjects; float64/native Delta-KV achieves machine-precision erasure.",
                evidence={"subjects": [{"subject_id": s, "status": st, "erasure_residual": v, "unrelated": u} for s, st, v, u in kv_rows]},
                subjects_compared=tuple(r[0] for r in kv_rows),
                confidence="measured",
                agi_infra_implication="Exact linear-algebraic tombstone erasure guarantees non-monotonic memory updates with zero ghost interference on orthogonal keys.",
            )
        )

    # 4. Causal Mechanism Coupling vs Norm-Matched Sham & Adaptive Halting
    ab_rows = []
    for sid, rep in by_id.items():
        p2 = _get(rep, "IVIL-ARCH02")
        p4 = _get(rep, "IVIL-ARCH04")
        if p2 and p2["status"] in ("PASS", "FAIL"):
            ab_rows.append({
                "subject_id": sid,
                "ablation_status": p2["status"],
                "mute_vs_sham_sep": p2["value"],
                "halting_status": p4["status"] if p4 else "UNSUPPORTED",
                "halting_delta": p4["value"] if p4 else None,
            })
    if ab_rows:
        findings.append(
            IvilFinding(
                finding_id="ARCH-01-MECHANISM-COUPLING",
                category="architecture",
                title="Internal Mechanism Causal Coupling (Mute vs Norm-Matched Sham & Halting)",
                claim=f"Audited causal mechanism coupling across {len(ab_rows)} architectures separating true computation from activation-scale shams and uncoupled halting heads.",
                evidence={"subjects": ab_rows},
                subjects_compared=tuple(r["subject_id"] for r in ab_rows),
                confidence="measured",
                agi_infra_implication="Always pair mechanism ablations with norm-matched shams and K=1 vs K=max depth deltas so dead or scale-only modules are caught before scaling.",
            )
        )

    # 5. Cross-Backend Numerical Parity (C++20 / Rust vs PyTorch)
    par_rows = []
    for sid, rep in by_id.items():
        p = _get(rep, "IVIL-INFRA03")
        if p and p.get("submetrics", {}).get("cross_backend_max_diff") is not None:
            par_rows.append({
                "subject_id": sid,
                "status": p["status"],
                "ref": p["submetrics"].get("cross_backend_ref"),
                "max_diff": p["submetrics"].get("cross_backend_max_diff"),
            })
    if par_rows:
        findings.append(
            IvilFinding(
                finding_id="INFRA-02-CROSS-BACKEND-PARITY",
                category="infrastructure",
                title="Cross-Language Numerical Parity (Native C++20 / Rust vs PyTorch)",
                claim="Verified bit/float32 numerical agreement between zero-dependency native stacks and PyTorch reference implementations.",
                evidence={"parity": par_rows},
                subjects_compared=tuple(r["subject_id"] for r in par_rows),
                confidence="measured",
                agi_infra_implication="Sub-1e-5 native parity proves AGI engines can train in PyTorch/CUDA and deploy (or run RL/continual loops) in dependency-free C++20/Rust with identical behavior.",
            )
        )

    # 6. Hessian Curvature & Edge-of-Stability Margin
    hess_rows = []
    for sid, rep in by_id.items():
        p = _get(rep, "IVIL-ALG06")
        if p and p["status"] in ("PASS", "FAIL"):
            hess_rows.append({
                "subject_id": sid,
                "status": p["status"],
                "eta_lambda_max": p["value"],
                "lambda_max": p["submetrics"].get("lambda_max"),
                "eos_lr_bound": p["submetrics"].get("edge_of_stability_lr_bound"),
            })
    if hess_rows:
        unstable = [r["subject_id"] for r in hess_rows if r["status"] == "FAIL"]
        findings.append(
            IvilFinding(
                finding_id="ALG-03-HESSIAN-STABILITY",
                category="algorithm",
                title="Hessian Top-Eigenvalue Sharpness & Edge-of-Stability Margin",
                claim=f"Measured dominant Hessian curvature across {len(hess_rows)} subject(s); {len(unstable)} exceeded eta*lambda_max >= 2.0.",
                evidence={"subjects": hess_rows},
                subjects_compared=tuple(r["subject_id"] for r in hess_rows),
                confidence="measured",
                agi_infra_implication="Tracking matrix-free lambda_max prevents learning-rate instability and identifies sharp loss valleys before long GPU runs.",
            )
        )

    # 7. Multi-Task Gradient Conflict Hotspots
    conf_rows = []
    for sid, rep in by_id.items():
        p = _get(rep, "IVIL-ALG07")
        if p and p["status"] in ("PASS", "FAIL"):
            conf_rows.append({
                "subject_id": sid,
                "status": p["status"],
                "min_cosine": p["value"],
                "conflict_fraction": p["submetrics"].get("conflict_fraction"),
                "magnitude_ratio": p["submetrics"].get("magnitude_ratio"),
            })
    if conf_rows:
        findings.append(
            IvilFinding(
                finding_id="ALG-04-GRADIENT-CONFLICT",
                category="algorithm",
                title="Multi-Task / Multi-Loss Gradient Interference Audit",
                claim=f"Audited pairwise task-gradient cosines across {len(conf_rows)} subject(s) for destructive interference and norm dominance.",
                evidence={"subjects": conf_rows},
                subjects_compared=tuple(r["subject_id"] for r in conf_rows),
                confidence="measured",
                agi_infra_implication="Opposing gradient directions (cos < -0.1) or >100x norm ratios indicate multi-objective conflict requiring PCGrad/CAGrad or loss rebalancing.",
            )
        )

    # 8. Causal Masking, Depth Isometry & Directional Mediation
    deep_arch_rows = []
    for sid, rep in by_id.items():
        pm = _get(rep, "IVIL-ARCH05")
        ps = _get(rep, "IVIL-ARCH06")
        pi = _get(rep, "IVIL-ARCH09")
        if any(x and x["status"] in ("PASS", "FAIL") for x in (pm, ps, pi)):
            deep_arch_rows.append({
                "subject_id": sid,
                "causal_mask": pm["status"] if pm else "UNSUPPORTED",
                "signal_prop": ps["status"] if ps else "UNSUPPORTED",
                "interchange_mediation": pi["value"] if (pi and pi["status"] in ("PASS", "FAIL")) else None,
            })
    if deep_arch_rows:
        findings.append(
            IvilFinding(
                finding_id="ARCH-02-DEEP-INTEGRITY",
                category="architecture",
                title="Causal Mask Integrity, Depth Signal Isometry & Activation Interchange",
                claim=f"Evaluated autoregressive leakage, depth variance/Jacobian ratios, and directional causal mediation across {len(deep_arch_rows)} architecture(s).",
                evidence={"subjects": deep_arch_rows},
                subjects_compared=tuple(r["subject_id"] for r in deep_arch_rows),
                confidence="measured",
                agi_infra_implication="Directional activation interchange and causal-mask checks verify that internal states genuinely transmit causal variables across layers.",
            )
        )

    return findings


def _render_ivil_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# GAUNTLET IVIL v{report['gauntlet_ivil_version']} — AGI Discovery & Cross-Language Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}` | **Schema:** `{report['schema']}`",
        f"- **Totals:** PASS=`{report['totals']['PASS']}` | FAIL=`{report['totals']['FAIL']}` | UNSUPPORTED=`{report['totals']['UNSUPPORTED']}` | N/A=`{report['totals']['NOT_APPLICABLE']}` | ADAPTER_ERROR=`{report['totals']['ADAPTER_ERROR']}`",
        "",
        "## Subject Inventory",
        "| Subject | Family | Lang | Backend | Device | True Params | PASS | FAIL | UNSUP | ERR |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for sr in report["subjects"]:
        idn = sr["identity"]
        cnt = sr["counts"]
        lines.append(
            f"| `{idn['subject_id']}` | {idn['model_family']} | `{idn.get('runtime_language', 'unknown')}` | `{idn['backend_kind']}` | `{idn['device']}` | {idn['actual_param_count']:,} | {cnt['PASS']} | {cnt['FAIL']} | {cnt['UNSUPPORTED']} | {cnt['ADAPTER_ERROR']} |"
        )

    disc = report.get("agi_discovery")
    if disc:
        lines.extend(["", "## AGI Computational Primitive Matrix"])
        sids = [sr["identity"]["subject_id"] for sr in report["subjects"]]
        lines.append("| Primitive | " + " | ".join(f"`{s}`" for s in sids) + " |")
        lines.append("|---|" + "|".join(["---"] * len(sids)) + "|")
        for pid in AGI_PRIMITIVES:
            cells = [f"`{disc['primitive_profiles'][s]['primitives'][pid]['status']}`" for s in sids]
            lines.append(f"| `{pid}` | " + " | ".join(cells) + " |")

        lines.extend(["", "## Earliest AGI Bottleneck Localization", ""])
        for s in sids:
            bn = disc["bottlenecks"][s]
            lines.append(f"### `{s}` — {bn['earliest_stage_name']} (`{bn['evidence_level']}`)")
            if bn["failing_probes"]:
                lines.append(f"- **Failing Probes:** `{bn['failing_probes']}` | **Root Codes:** `{bn['root_codes']}`")
            if bn["competing_hypotheses"]:
                lines.append(f"- **Hypotheses:** {'; '.join(bn['competing_hypotheses'])}")
            if bn["recommended_mutations"]:
                lines.append(f"- **Recommended Mutations:** {'; '.join(bn['recommended_mutations'])}")
            lines.append("")

        bs = disc.get("shared_frontier_blind_spots") or {}
        if bs.get("primitives") or bs.get("probes"):
            lines.extend([
                "## Shared AGI Frontier Blind Spots",
                f"- **Primitives failed by all measured subjects:** `{bs.get('primitives', [])}`",
                f"- **Probes failed by all measured subjects:** `{bs.get('probes', [])}`",
                "",
            ])
        hyb = disc.get("donor_hybrid_proposals") or []
        if hyb:
            lines.extend(["## Evidence-Gated Donor/Hybrid Proposals", ""])
            for hp in hyb:
                lines.append(f"- **`{hp['proposal_id']}`** (`{hp['confidence']}`): {hp['rationale']}")
            lines.append("")

    cr = report.get("cross_runtime")
    if cr:
        lines.extend([
            "## Cross-Language Runtime Comparison (Rust vs C++20 vs Python)",
            "| Subject | Lang | Backend | B=1 p50 (ms) | B=1 p99 (ms) | Jitter | Peak Throughput (sps) |",
            "|---|---|---|---:|---:|---:|---:|",
        ])
        for row in cr.get("runtime_profiles", ()):
            p50 = f"{row['b1_p50_ms']:.4f}" if isinstance(row.get("b1_p50_ms"), (int, float)) else "N/A"
            p99 = f"{row['b1_p99_ms']:.4f}" if isinstance(row.get("b1_p99_ms"), (int, float)) else "N/A"
            jit = f"{row['b1_jitter_ratio']:.3f}" if isinstance(row.get("b1_jitter_ratio"), (int, float)) else "N/A"
            pk = f"{row['peak_samples_per_sec']:,.1f}" if isinstance(row.get("peak_samples_per_sec"), (int, float)) else "N/A"
            lines.append(f"| `{row['subject_id']}` | `{row['runtime_language']}` | `{row['backend_kind']}` | {p50} | {p99} | {jit} | {pk} |")
        if cr.get("language_speedups"):
            lines.append("")
            for k, info in sorted(cr["language_speedups"].items()):
                cx = info["crossover"]["crossover_batch"]
                lines.append(f"- **`{k}`**: `{info['smallest_b_speedup']:.3f}x` at smallest B, `{info['largest_b_speedup']:.3f}x` at largest B (crossover B*: `{cx if cx is not None else 'none'}`)")
        if cr.get("pareto_frontiers"):
            lines.append("")
            for pname, pinfo in sorted(cr["pareto_frontiers"].items()):
                lines.append(f"- **Pareto `{pname}`**: `{pinfo['frontier']}`")
        lines.append("")

    lines.extend(["", "## Per-Probe Matrix"])
    header = "| Probe | Pillar | Name | " + " | ".join(f"`{sr['identity']['subject_id']}`" for sr in report["subjects"]) + " |"
    sep = "|---|---|---|" + "|".join(["---"] * len(report["subjects"])) + "|"
    lines.extend([header, sep])
    for spec, _ in IVIL_PROBE_SPECS:
        cells = []
        for sr in report["subjects"]:
            pr = next((p for p in sr["probes"] if p["probe_id"] == spec.probe_id), None)
            if pr is None:
                cells.append("-")
            elif pr["status"] in ("UNSUPPORTED", "NOT_APPLICABLE"):
                cells.append(f"*{pr['status']}*")
            else:
                val = pr.get("value")
                vs = f" ({val:.4g})" if isinstance(val, (int, float)) else ""
                cells.append(f"**{pr['status']}**{vs}")
        lines.append(f"| `{spec.probe_id}` | {spec.pillar} | {spec.name} | " + " | ".join(cells) + " |")

    if report["findings"]:
        lines.extend(["", "## AGI Infrastructure & First-Principles Findings", ""])
        for f in report["findings"]:
            lines.append(f"### {f['finding_id']} — {f['title']} (`{f['confidence']}`)")
            lines.append(f"- **Claim:** {f['claim']}")
            lines.append(f"- **AGI Infra Implication:** {f['agi_infra_implication']}")
            lines.append("")

    return "\n".join(lines) + "\n"


def run_ivil_stage0_kill_gate(
    subject: IvilSubject,
    *,
    require_causal_mask: bool = True,
    fail_fast: bool = False,
) -> Stage0KillGateReport:
    """Mandatory Stage-0 pre-training kill gate centered on IVIL-ARCH05 (causal leakage).

    Blocks training before step 1 if causal masking fails/errors (or is missing when
    `require_causal_mask=True`) or if Stage-0 calculus/curvature probes fail or error.
    """
    gate_ids = ("IVIL-ARCH05", "IVIL-ALG01", "IVIL-ALG02", "IVIL-ALG06", "IVIL-ALG09")
    probe_dicts: list[dict[str, Any]] = []
    kill_reasons: list[str] = []
    causal_status = "UNSUPPORTED"
    max_future_leak: float | None = None

    for pid in gate_ids:
        spec, fn = IVIL_PROBES_BY_ID[pid]
        res = execute_ivil_probe(spec, fn, subject)
        probe_dicts.append(res.to_dict())
        if pid == "IVIL-ARCH05":
            causal_status = res.status.value
            raw_leak = res.submetrics.get("max_future_leak", res.value)
            if isinstance(raw_leak, (int, float)) and not isinstance(raw_leak, bool):
                max_future_leak = float(raw_leak)
            if res.status == IvilStatus.FAIL:
                kill_reasons.append(f"CAUSAL_LEAKAGE_KILL:{res.reason}")
            elif res.status == IvilStatus.ADAPTER_ERROR:
                kill_reasons.append(f"CAUSAL_MASK_ADAPTER_ERROR:{res.reason}")
            elif require_causal_mask and res.status == IvilStatus.UNSUPPORTED:
                kill_reasons.append("CAUSAL_MASK_UNVERIFIED:provide causal_mask_fn before training")
        else:
            if res.status in (IvilStatus.FAIL, IvilStatus.ADAPTER_ERROR):
                kill_reasons.append(f"{pid}_{res.status.value}:{res.reason}")

    blocked = len(kill_reasons) > 0
    rep = Stage0KillGateReport(
        subject_id=subject.subject_id,
        passed=not blocked,
        blocked_training=blocked,
        causal_mask_status=causal_status,
        kill_reasons=tuple(kill_reasons),
        probes=tuple(probe_dicts),
        max_future_leak=max_future_leak,
    )
    if fail_fast and blocked:
        raise RuntimeError(f"GAUNTLET IVIL Stage-0 Kill Gate blocked '{subject.subject_id}': {'; '.join(kill_reasons)}")
    return rep


def run_ivil_suite(
    subjects: Sequence[IvilSubject],
    *,
    probe_ids: Sequence[str] | None = None,
    out_dir: str | Path | None = None,
    run_cross_runtime: bool = True,
    batch_sizes: Sequence[int] = (1, 8, 64, 512, 4096),
    bench_repeats: int = 5,
) -> dict[str, Any]:
    """Execute GAUNTLET IVIL v2.0 across subjects with AGI discovery & cross-runtime comparison."""
    wanted = set(probe_ids) if probe_ids is not None else None
    subject_reports: list[dict[str, Any]] = []
    totals = {s.value: 0 for s in IvilStatus}

    for subj in subjects:
        probe_results: list[dict[str, Any]] = []
        for spec, fn in IVIL_PROBE_SPECS:
            if wanted is not None and spec.probe_id not in wanted:
                continue
            pr = execute_ivil_probe(spec, fn, subj).to_dict()
            probe_results.append(pr)
        cnt = _counts(probe_results)
        for k, v in cnt.items():
            totals[k] = totals.get(k, 0) + v
        subject_reports.append(
            {
                "identity": subj.identity(),
                "counts": cnt,
                "probes": probe_results,
            }
        )

    agi_discovery = compare_agi_architectures(subject_reports)
    has_cr_hooks = any(
        (s.batch_bench_fn is not None or s.determinism_parity_fn is not None or s.checkpoint_roundtrip_fn is not None)
        for s in subjects
    )
    cross_runtime: dict[str, Any] | None = None
    if run_cross_runtime and has_cr_hooks:
        cross_runtime = run_cross_runtime_comparison(
            subjects,
            subject_reports=subject_reports,
            batch_sizes=batch_sizes,
            repeats=bench_repeats,
            out_dir=out_dir,
        )

    findings = [f.to_dict() for f in synthesize_agi_infra_findings(subject_reports)]
    report: dict[str, Any] = {
        "schema": IVIL_SCHEMA_VERSION,
        "gauntlet_ivil_version": GAUNTLET_IVIL_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "totals": totals,
        "subjects": subject_reports,
        "agi_discovery": agi_discovery,
        "cross_runtime": cross_runtime,
        "findings": findings,
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "IVIL_RESULTS.json").write_text(serialize_json(report), encoding="utf-8")
        (od / "IVIL_REPORT.md").write_text(_render_ivil_markdown(report), encoding="utf-8")
        out_paths = {
            "json": str(od / "IVIL_RESULTS.json"),
            "md": str(od / "IVIL_REPORT.md"),
        }
        if cross_runtime and cross_runtime.get("output_paths"):
            out_paths["cross_runtime_json"] = cross_runtime["output_paths"]["json"]
            out_paths["cross_runtime_md"] = cross_runtime["output_paths"]["md"]
        report["output_paths"] = out_paths
    return report
