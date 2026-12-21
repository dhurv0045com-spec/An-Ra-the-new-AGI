"""VX9.5 bundle export, chunked manifest, and clean reconstruction via Palantiri V9.5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from anra_v5.palantiri import (
    V95_DEFAULT_CHUNK_BYTES,
    evaluate_campaign_completion,
    export_v95_bundles,
    reconstruct_campaign_from_exports,
)


def export_wave_bundles(
    *,
    out_dir: str | Path,
    wave: str,
    manifest: Mapping[str, Any],
    job_states: Mapping[str, Mapping[str, Any]],
    checkpoint_files: Mapping[str, Path | str] = (),
    confirmation_status: Mapping[str, Any] | None = None,
    next_command: str = "",
    chunk_bytes: int = V95_DEFAULT_CHUNK_BYTES,
) -> dict[str, Any]:
    """Export verified `_RESUME.zip` and compact `<5 MiB` `_ANALYSIS.zip` using Palantiri V9.5."""
    prefix = f"ELENDRIL_VX95_{wave.upper()}"
    completion = evaluate_campaign_completion(
        manifest,
        job_states,
        confirmation_status=confirmation_status,
    )
    bundle = export_v95_bundles(
        out_dir,
        prefix=prefix,
        manifest=manifest,
        job_states=job_states,
        confirmation_status=confirmation_status,
        next_command=next_command or f"python -m experiments.vx95.campaign --wave {wave}",
        checkpoint_files=checkpoint_files,
        chunk_bytes=chunk_bytes,
    )
    out_path = Path(out_dir) / "FINAL_STATUS.json"
    final_status = {
        "schema": "elendil-vx95-final-status-v1",
        "wave": wave,
        "prefix": prefix,
        "completion": completion,
        "bundle": bundle,
    }
    out_path.write_text(json.dumps(final_status, indent=2, default=str), encoding="utf-8")
    return final_status


def verify_and_reconstruct(
    resume_zip: str | Path,
    *,
    analysis_zip: str | Path | None = None,
    extract_dir: str | Path | None = None,
) -> dict[str, Any]:
    return reconstruct_campaign_from_exports(
        resume_zip,
        analysis_zip=analysis_zip,
        extract_dir=extract_dir,
    )


__all__ = ["export_wave_bundles", "verify_and_reconstruct"]
