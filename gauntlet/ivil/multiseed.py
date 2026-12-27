"""Multi-seed statistical power & training-horizon adequacy aggregation for GAUNTLET IVIL v3.0."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gauntlet.contracts import serialize_json
from gauntlet.ivil.contracts import IVIL_MULTISEED_SCHEMA

# Two-sided 95% Student-t critical values for df = 1..10 (fallback 1.96 for df > 10)
_T95_CRIT: dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


def _t95_crit(df: int) -> float:
    if df <= 0:
        return 0.0
    return _T95_CRIT.get(df, 1.96)


def _mean_std_ci95(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mu = sum(values) / n
    if n == 1:
        return {"n": 1, "mean": round(mu, 6), "std": None, "ci95_low": None, "ci95_high": None}
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    sd = math.sqrt(max(0.0, var))
    half = _t95_crit(n - 1) * (sd / math.sqrt(n))
    return {
        "n": n,
        "mean": round(mu, 6),
        "std": round(sd, 6),
        "ci95_low": round(mu - half, 6),
        "ci95_high": round(mu + half, 6),
    }


def assess_training_horizon_adequacy(
    param_count: int,
    training_steps: int | None,
    *,
    examples_seen: int | None = None,
) -> dict[str, Any]:
    """Flag undertrained regimes so low-step signals are never mistaken for confirmed laws."""
    pc = int(param_count)
    if training_steps is None:
        return {
            "status": "UNREPORTED_HORIZON",
            "adequate": False,
            "param_count": pc,
            "training_steps": None,
            "recommended_min_steps": 10_000 if pc >= 10_000_000 else 1_000,
            "examples_seen": examples_seen,
        }
    steps = int(training_steps)
    min_req = 10_000 if pc >= 10_000_000 else 1_000
    adequate = steps >= min_req
    return {
        "status": "ADEQUATE_HORIZON" if adequate else "UNDERTRAINED_HORIZON",
        "adequate": adequate,
        "param_count": pc,
        "training_steps": steps,
        "recommended_min_steps": min_req,
        "examples_seen": examples_seen,
    }


def _extract_subject_entry(rep: Mapping[str, Any]) -> Mapping[str, Any]:
    if "probes" in rep and "identity" in rep:
        return rep
    subjects = rep.get("subjects") or ()
    if subjects:
        return subjects[0]
    return {"identity": {}, "probes": ()}


def _render_multiseed_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# GAUNTLET IVIL v3.0 — Multi-Seed Statistical Power Report",
        "",
        f"- **Generated (UTC):** `{summary['generated_at']}` | **Schema:** `{summary['schema']}` | **Min Seeds:** `{summary['min_seeds']}`",
        "",
        "## Arm Power & Horizon Summary",
        "| Arm | Seeds | Params | Training Steps | Horizon Status | Power Status |",
        "|---|---:|---:|---:|---|---|",
    ]
    for arm_id, info in sorted(summary["arms"].items()):
        hz = info["horizon"]
        st_s = str(hz["training_steps"]) if hz["training_steps"] is not None else "N/A"
        lines.append(
            f"| `{arm_id}` | {info['n_seeds']} | {hz['param_count']:,} | {st_s} | `{hz['status']}` | `{info['statistical_power_status']}` |"
        )
    if summary["pairwise_comparisons"]:
        lines.extend([
            "",
            "## Pairwise Arm Comparisons (Shared Measured Probes)",
            "| Comparison | Probes | Mean Diff (A - B) | A Wins | B Wins |",
            "|---|---:|---:|---:|---:|",
        ])
        for key, cmp in sorted(summary["pairwise_comparisons"].items()):
            lines.append(
                f"| `{key}` | {cmp['n_shared_probes']} | {cmp['mean_delta_a_minus_b']:+.4f} | {cmp['a_wins']} | {cmp['b_wins']} |"
            )
    return "\n".join(lines) + "\n"


def aggregate_multiseed_ivil_reports(
    arm_seed_reports: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    min_seeds: int = 3,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate multi-seed IVIL reports with 95% t-CIs, horizon checks, and power status."""
    arms_out: dict[str, dict[str, Any]] = {}
    probe_means_by_arm: dict[str, dict[str, float]] = {}

    for arm_id, reports in arm_seed_reports.items():
        n_seeds = len(reports)
        per_probe_vals: dict[str, list[float]] = {}
        per_probe_pass: dict[str, list[bool]] = {}
        param_counts: list[int] = []
        steps_list: list[int] = []
        examples_list: list[int] = []

        for rep in reports:
            entry = _extract_subject_entry(rep)
            idn = entry.get("identity") or {}
            if isinstance(idn.get("actual_param_count"), (int, float)):
                param_counts.append(int(idn["actual_param_count"]))
            md = idn.get("metadata") or {}
            if isinstance(md.get("training_steps"), (int, float)) and not isinstance(md.get("training_steps"), bool):
                steps_list.append(int(md["training_steps"]))
            if isinstance(md.get("examples_seen"), (int, float)) and not isinstance(md.get("examples_seen"), bool):
                examples_list.append(int(md["examples_seen"]))

            for p in entry.get("probes") or ():
                pid = str(p.get("probe_id"))
                st = str(p.get("status"))
                if st in ("PASS", "FAIL"):
                    per_probe_pass.setdefault(pid, []).append(st == "PASS")
                    v = p.get("value")
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                        per_probe_vals.setdefault(pid, []).append(float(v))

        pc = max(param_counts) if param_counts else 0
        min_steps = min(steps_list) if steps_list else None
        min_ex = min(examples_list) if examples_list else None
        horizon = assess_training_horizon_adequacy(pc, min_steps, examples_seen=min_ex)

        if n_seeds < int(min_seeds):
            power_status = "PRELIMINARY_LOW_SEED"
        elif horizon["status"] == "UNDERTRAINED_HORIZON":
            power_status = "UNDERTRAINED_HORIZON"
        elif horizon["status"] == "UNREPORTED_HORIZON":
            power_status = "PRELIMINARY_UNREPORTED_HORIZON"
        else:
            power_status = "CONFIRMED_LAW"

        probe_stats: dict[str, dict[str, Any]] = {}
        arm_means: dict[str, float] = {}
        for pid in sorted(per_probe_pass.keys()):
            p_flags = per_probe_pass[pid]
            val_stats = _mean_std_ci95(per_probe_vals.get(pid, ()))
            if val_stats["mean"] is not None:
                arm_means[pid] = float(val_stats["mean"])
            probe_stats[pid] = {
                "pass_rate": round(sum(1 for f in p_flags if f) / len(p_flags), 4),
                "n_measured": len(p_flags),
                **val_stats,
            }

        probe_means_by_arm[arm_id] = arm_means
        arms_out[arm_id] = {
            "n_seeds": n_seeds,
            "horizon": horizon,
            "statistical_power_status": power_status,
            "probes": probe_stats,
        }

    # Pairwise arm comparisons on shared measured probe means
    pairwise: dict[str, dict[str, Any]] = {}
    arm_ids = sorted(arms_out.keys())
    for i, a in enumerate(arm_ids):
        for b in arm_ids[i + 1 :]:
            ma = probe_means_by_arm[a]
            mb = probe_means_by_arm[b]
            shared = sorted(set(ma) & set(mb))
            if not shared:
                continue
            diffs = [ma[pid] - mb[pid] for pid in shared]
            pairwise[f"{a}_vs_{b}"] = {
                "arm_a": a,
                "arm_b": b,
                "n_shared_probes": len(shared),
                "mean_delta_a_minus_b": round(sum(diffs) / len(diffs), 6),
                "a_wins": sum(1 for d in diffs if d > 0),
                "b_wins": sum(1 for d in diffs if d < 0),
                "per_probe_delta": {pid: round(ma[pid] - mb[pid], 6) for pid in shared},
            }

    out: dict[str, Any] = {
        "schema": IVIL_MULTISEED_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "min_seeds": int(min_seeds),
        "arms": arms_out,
        "pairwise_comparisons": pairwise,
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        jpath = od / "IVIL_MULTISEED.json"
        mpath = od / "IVIL_MULTISEED.md"
        jpath.write_text(serialize_json(out), encoding="utf-8")
        mpath.write_text(_render_multiseed_markdown(out), encoding="utf-8")
        out["output_paths"] = {"json": str(jpath), "md": str(mpath)}
    return out
