"""Standalone Cold Archive Verifier & Prediction-Replay Importer for `astra-cornerstone-v3`."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import torch

from .model_v3 import load_astra_v3_checkpoint
from .utf8_packing import BOS, SEP, encode_utf8_bytes


def verify_and_import_astra_v3(analysis_zip: str | Path, state_zip: str | Path | None = None) -> dict[str, Any]:
    az = Path(analysis_zip)
    if not az.is_file():
        return {"passed": False, "error": f"Missing analysis archive: {az}"}
    with zipfile.ZipFile(az, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            return {"passed": False, "error": f"CRC error in analysis zip: {bad}"}
        names = set(zf.namelist())
        if "SHA256SUMS.txt" not in names or "RUN_MANIFEST.json" not in names:
            return {"passed": False, "error": "Missing SHA256SUMS.txt or RUN_MANIFEST.json"}
        sha_lines = zf.read("SHA256SUMS.txt").decode("utf-8").strip().splitlines()
        mismatches = []
        for ln in sha_lines:
            expected, fname = ln.split(None, 1)
            actual = hashlib.sha256(zf.read(fname)).hexdigest()
            if actual != expected:
                mismatches.append(fname)
        manifest = json.loads(zf.read("RUN_MANIFEST.json").decode("utf-8"))

    replay_ok = None
    if state_zip is not None and Path(state_zip).is_file():
        sz = Path(state_zip)
        with zipfile.ZipFile(sz, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return {"passed": False, "error": f"CRC error in state zip: {bad}"}
            ckpts = [n for n in zf.namelist() if n.endswith(".pt")]
            if ckpts:
                with tempfile.TemporaryDirectory() as td:
                    zf.extract(ckpts[0], td)
                    m, _ = load_astra_v3_checkpoint(Path(td) / ckpts[0], device="cpu")
                    x = torch.tensor([[BOS] + encode_utf8_bytes("set a0=2; get a0 (mod 7)") + [SEP]], dtype=torch.long)
                    with torch.inference_mode():
                        out = m(x)
                    replay_ok = bool(torch.isfinite(out).all().item())

    passed = (len(mismatches) == 0) and (replay_ok is not False)
    return {
        "passed": passed,
        "evaluation_id": manifest.get("evaluation_id"),
        "mode": manifest.get("mode"),
        "sha256_mismatches": mismatches,
        "ivil_adapter_errors": manifest.get("ivil_adapter_errors"),
        "cold_checkpoint_replay_ok": replay_ok,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-zip", required=True)
    ap.add_argument("--state-zip", default="")
    args = ap.parse_args()
    res = verify_and_import_astra_v3(args.analysis_zip, args.state_zip or None)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
