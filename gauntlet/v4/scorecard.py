"""High-signal owner scorecard (MD + JSON) and persistent GAUNTLET_LEADERBOARD.jsonl writer."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gauntlet.contracts import serialize_json
from gauntlet.v4.io_contract import (
    GAUNTLET_V4_VERSION,
    SCORECARD_V4_SCHEMA,
    VerdictStatus,
)


def _normalize_reports(report_or_reports: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(report_or_reports, Mapping):
        return [report_or_reports]
    return list(report_or_reports)


def _rank_failures(reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    seen_order = 0
    for rep in reports:
        mid = str(rep.get("model_id", "unknown"))
        for v in rep.get("verdicts", ()):
            status = str(v.get("status"))
            if status not in (VerdictStatus.FAIL.value, VerdictStatus.ADAPTER_ERROR.value):
                continue
            seen_order += 1
            rc = dict(v.get("root_cause") or {})
            ranked.append(
                {
                    "rank": seen_order,
                    "severity": 0 if status == VerdictStatus.ADAPTER_ERROR.value else 1,
                    "model_id": mid,
                    "test_id": v.get("test_id"),
                    "stage": v.get("stage"),
                    "status": status,
                    "code": rc.get("code", "UNKNOWN_FAILURE"),
                    "subsystem": rc.get("subsystem", "unknown"),
                    "detail": rc.get("detail") or v.get("reason") or "",
                    "next_action": rc.get("next_action") or "",
                    "g_corr_hint": v.get("g_corr_hint"),
                    "value": v.get("value"),
                }
            )
    ranked.sort(key=lambda r: (r["severity"], int(r.get("stage") or 0), str(r.get("test_id"))))
    for i, item in enumerate(ranked, start=1):
        item["rank"] = i
        item.pop("severity", None)
    return ranked


def _render_scorecard_markdown(payload: Mapping[str, Any]) -> str:
    counts = payload["counts"]
    lines = [
        f"# GAUNTLET v{GAUNTLET_V4_VERSION} Live Evaluation Scorecard",
        "",
        f"- **Generated:** `{payload['generated_at']}` | **Schema:** `{payload['schema']}`",
        f"- **Verdict Totals:** PASS=`{counts['PASS']}` | FAIL=`{counts['FAIL']}` | NOT_APPLICABLE=`{counts['NOT_APPLICABLE']}` | ADAPTER_ERROR=`{counts['ADAPTER_ERROR']}`",
        "",
    ]

    for arm in payload["arms"]:
        ac = arm.get("counts", {})
        lines.extend(
            [
                f"## Subject `{arm.get('model_id')}` (`{arm.get('architecture_id')}` | stage={arm.get('stage')} | device=`{arm.get('device')}` | contract=`{arm.get('contract_kind')}` | `{arm.get('elapsed_ms')}ms`)",
                f"PASS={ac.get('PASS', 0)}, FAIL={ac.get('FAIL', 0)}, N/A={ac.get('NOT_APPLICABLE', 0)}, ADAPTER_ERROR={ac.get('ADAPTER_ERROR', 0)}",
                "",
                "| ID | Stg | Category | Status | Metric | Value | 95% CI | n | Note |",
                "|---|---|---|---|---|---:|---|---:|---|",
            ]
        )
        for v in arm.get("verdicts", ()):
            val_s = f"{v['value']:.4f}" if isinstance(v.get("value"), (int, float)) else "-"
            ci = v.get("ci95")
            ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if isinstance(ci, list) and len(ci) == 2 else "-"
            note = (v.get("reason") or "").replace("|", "/").replace("\n", " ")[:90]
            lines.append(
                f"| `{v.get('test_id', '-')}` | {v.get('stage', '-')} | {v.get('category', '-')} | **{v.get('status', '-')}** | `{v.get('metric_name', '-')}` | {val_s} | {ci_s} | {v.get('n', 0)} | {note} |"
            )
        lines.append("")

    if payload["ranked_failures"]:
        lines.extend(["## Ranked Failure Root Causes & G-CORR Routing", ""])
        for f in payload["ranked_failures"]:
            lines.append(
                f"{f['rank']}. **[{f['status']}] `{f['test_id']}` (`{f['model_id']}`) — `{f['code']}`** ({f['subsystem']}): {f['detail']}"
            )
            lines.append(f"   - *Next Action:* {f['next_action']} | *G-CORR:* `{f.get('g_corr_hint')}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def write_gpu_scorecard(
    report_or_reports: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    *,
    leaderboard_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write GAUNTLET_GPU_SCORECARD.json + .md and optionally append to GAUNTLET_LEADERBOARD.jsonl."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    reports = _normalize_reports(report_or_reports)

    agg_counts = {s.value: 0 for s in VerdictStatus}
    for rep in reports:
        rc = rep.get("counts") or {}
        for k in agg_counts:
            agg_counts[k] += int(rc.get(k, 0))

    ranked = _rank_failures(reports)
    stage2_cross = [r for r in reports if int(r.get("stage", -1)) == 2]
    payload: dict[str, Any] = {
        "schema": SCORECARD_V4_SCHEMA,
        "gauntlet_v4_version": GAUNTLET_V4_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": agg_counts,
        "arms": list(reports),
        "ranked_failures": ranked,
        "cross_arm_comparison": stage2_cross[-1] if stage2_cross else None,
    }

    json_path = out_p / "GAUNTLET_GPU_SCORECARD.json"
    md_path = out_p / "GAUNTLET_GPU_SCORECARD.md"
    json_path.write_text(serialize_json(payload), encoding="utf-8")
    md_path.write_text(_render_scorecard_markdown(payload), encoding="utf-8")

    paths: dict[str, Path] = {"json": json_path, "md": md_path}
    if leaderboard_path is not None:
        lb_p = Path(leaderboard_path)
        lb_p.parent.mkdir(parents=True, exist_ok=True)
        with lb_p.open("a", encoding="utf-8") as fh:
            for rep in reports:
                if int(rep.get("stage", -1)) != 1:
                    continue
                metrics = {
                    v["test_id"]: v["value"]
                    for v in rep.get("verdicts", ())
                    if v.get("value") is not None
                }
                row = {
                    "schema": "gauntlet-leaderboard-v4",
                    "timestamp": rep.get("generated_at", payload["generated_at"]),
                    "model_id": rep.get("model_id"),
                    "architecture_id": rep.get("architecture_id"),
                    "device": rep.get("device"),
                    "contract_kind": rep.get("contract_kind"),
                    "counts": rep.get("counts"),
                    "metrics": metrics,
                    "elapsed_ms": rep.get("elapsed_ms"),
                }
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        paths["leaderboard"] = lb_p
    return paths
