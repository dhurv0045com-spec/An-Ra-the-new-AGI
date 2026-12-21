"""VX9.5 results importer: verifies exported bundles, computes interactions, and runs open selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from anra_v5.palantiri import reconstruct_campaign_from_exports


def compute_factorial_interaction(
    *,
    score_ab: float,
    score_a: float,
    score_b: float,
    score_neither: float,
) -> float:
    """Exact paired interaction term: score(AB) - score(A) - score(B) + score(neither)."""
    return round(float(score_ab) - float(score_a) - float(score_b) + float(score_neither), 6)


def import_vx95_bundle(
    resume_zip: str | Path,
    *,
    analysis_zip: str | Path | None = None,
    extract_dir: str | Path | None = None,
    expected_resume_sha256: str | None = None,
    expected_analysis_sha256: str | None = None,
) -> dict[str, Any]:
    """Independently verify Palantiri V9.5 export bundle integrity and summarize job coverage."""
    recon = reconstruct_campaign_from_exports(
        resume_zip,
        analysis_zip=analysis_zip,
        extract_dir=extract_dir,
        expected_resume_sha256=expected_resume_sha256,
        expected_analysis_sha256=expected_analysis_sha256,
    )
    if not recon.get("verified", False):
        raise ValueError(f"VX9.5 bundle integrity check FAILED: {recon}")
    return {
        "schema": "elendil-vx95-import-report-v1",
        "verified": True,
        "analysis_verified": bool(recon.get("analysis_verified", False)),
        "source_commit": recon.get("source_commit"),
        "protocol_sha256": recon.get("protocol_sha256"),
        "total_manifest_jobs": int(recon.get("job_count", 0)),
        "recorded_states_count": int(recon.get("recorded_states_count", 0)),
        "completion": recon.get("completion"),
        "next_command": recon.get("next_command"),
        "reconstruction": recon,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Verify & import ELENDIL VX9.5 exported archives")
    p.add_argument("resume_zip", type=Path)
    p.add_argument("--analysis-zip", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    rep = import_vx95_bundle(args.resume_zip, analysis_zip=args.analysis_zip)
    txt = json.dumps(rep, indent=2, default=str)
    if args.out:
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
