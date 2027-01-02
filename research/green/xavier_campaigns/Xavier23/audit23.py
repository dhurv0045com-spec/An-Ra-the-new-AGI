"""Independent cold archive auditor for Xavier 23 (`XAVIER23_RESULTS.zip` / `XAVIER23_MODELS.zip`)."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

from exposure import audit as audit_exposure_contract
from exposure import plan as make_exposure_plan


def audit_archive(archive_path: str | Path) -> dict[str, Any]:
    zp = Path(archive_path)
    if not zp.is_file():
        raise FileNotFoundError(zp)
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        if "SUMMARY.json" in names:
            sum_data = json.loads(zf.read("SUMMARY.json").decode("utf-8"))
            ledger_data = json.loads(zf.read("MEASURED_EXPOSURE_LEDGER.json").decode("utf-8"))
            inner_names = names
        elif "XAVIER23_RESULTS.zip" in names:
            import io
            with zipfile.ZipFile(io.BytesIO(zf.read("XAVIER23_RESULTS.zip")), "r") as iz:
                inner_names = set(iz.namelist())
                sum_data = json.loads(iz.read("SUMMARY.json").decode("utf-8"))
                ledger_data = json.loads(iz.read("MEASURED_EXPOSURE_LEDGER.json").decode("utf-8"))
        else:
            raise ValueError(f"Unrecognized Xavier 23 archive layout: {sorted(names)[:10]}")

    required = {"SUMMARY.json", "MEASURED_EXPOSURE_LEDGER.json", "PENDING_QUEUE.json", "DATA_MANIFEST.json", "tokenizer_artifact.json"}
    missing = sorted(required - inner_names)
    if missing:
        raise ValueError(f"Archive missing required files: {missing}")

    exposure_ok = None
    if sum_data.get("mode") in ("pilot", "full") and not sum_data.get("pending_queue") and int(sum_data.get("cycles", 0)) % 20 == 0:
        exposure_ok = audit_exposure_contract(ledger_data, make_exposure_plan(cycles=int(sum_data["cycles"])))

    backend = sum_data.get("accelerator_backend", "tpu_v5e_8")
    xla_ok = bool(sum_data.get("xla_hygiene_passed", False))
    cuda_ok = bool(backend == "cuda_t4x2" and sum_data.get("cuda_backend_verified", False))
    backend_ok = cuda_ok if backend == "cuda_t4x2" else xla_ok

    return {
        "schema": "xavier23-archive-audit-v1",
        "archive": str(zp),
        "bytes": zp.stat().st_size,
        "mode": sum_data.get("mode"),
        "accelerator_backend": backend,
        "honesty_tag": sum_data.get("honesty_tag"),
        "jobs": len(sum_data.get("jobs", [])),
        "pending_queue": sum_data.get("pending_queue", []),
        "missing_required": missing,
        "xla_hygiene_passed": xla_ok,
        "cuda_backend_verified": bool(sum_data.get("cuda_backend_verified", False)),
        "exposure_audit": exposure_ok,
        "passed": len(missing) == 0 and backend_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    res = audit_archive(args.archive)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
