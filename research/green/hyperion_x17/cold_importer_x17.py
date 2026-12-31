"""Standalone Cold Archive Verifier & Prediction-Replay Importer for `hyperion-x17-v1`."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import torch

from .model_x17 import EVALUATION_ID, load_hyperion_x17_checkpoint
from ..xavier16_cornerstone.astra_v3.utf8_packing import BOS, SEP, encode_utf8_bytes


def verify_and_import_hyperion_x17(
    analysis_zip: str | Path,
    state_zip: str | Path | None = None,
) -> dict[str, Any]:
    """Verify CRC, SHA-256 sums, manifest invariants, and cold checkpoint replay.

    Checks:
      - `analysis_zip` exists, passes `ZipFile.testzip()`, contains `SHA256SUMS.txt` and `RUN_MANIFEST.json`.
      - Every entry in `SHA256SUMS.txt` matches the SHA-256 of the archived member bytes.
      - `evaluation_id == "hyperion-x17-v1"`, `ivil_adapter_errors == 0`, `dedup_all_passed == True`.
      - If `state_zip` is provided, passes `ZipFile.testzip()`, verifies any embedded `SHA256SUMS.txt`
        or manifest checkpoint SHA-256s, extracts a real `H01_HyperionX17_Full` checkpoint into a
        clean temp directory, and runs cold forward inference (`cold_checkpoint_replay_ok == True`).
    """
    az = Path(analysis_zip)
    if not az.is_file():
        return {"passed": False, "error": f"Missing analysis archive: {az}"}

    with zipfile.ZipFile(az, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            return {"passed": False, "error": f"CRC error in analysis zip: {bad}"}
        names = set(zf.namelist())
        if "SHA256SUMS.txt" not in names or "RUN_MANIFEST.json" not in names:
            return {"passed": False, "error": "Missing SHA256SUMS.txt or RUN_MANIFEST.json in analysis zip"}
        sha_lines = [ln.strip() for ln in zf.read("SHA256SUMS.txt").decode("utf-8").splitlines() if ln.strip()]
        mismatches: list[str] = []
        missing_members: list[str] = []
        verified_count = 0
        for ln in sha_lines:
            expected, fname = ln.split(None, 1)
            fname = fname.strip().lstrip("*")
            if fname not in names:
                missing_members.append(fname)
                continue
            actual = hashlib.sha256(zf.read(fname)).hexdigest()
            if actual != expected:
                mismatches.append(fname)
            else:
                verified_count += 1
        manifest = json.loads(zf.read("RUN_MANIFEST.json").decode("utf-8"))

    eval_id = manifest.get("evaluation_id")
    ivil_ae = manifest.get("ivil_adapter_errors")
    dedup_audit = manifest.get("dedup_audit") or {}
    dedup_all_passed = bool(manifest.get("dedup_all_passed")) if "dedup_all_passed" in manifest else (
        bool(dedup_audit) and all(bool(v.get("passed")) for v in dedup_audit.values())
    )

    state_sha_mismatches: list[str] = []
    replay_ok: bool | None = None
    replayed_ckpt: str | None = None
    if state_zip is not None and str(state_zip):
        sz = Path(state_zip)
        if not sz.is_file():
            return {"passed": False, "error": f"Missing state archive: {sz}"}
        with zipfile.ZipFile(sz, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return {"passed": False, "error": f"CRC error in state zip: {bad}"}
            s_names = set(zf.namelist())
            # Verify state checkpoint SHA-256 values against RUN_MANIFEST.json entries when present.
            expected_ckpts: dict[str, str] = {}
            for cell in manifest.get("cells") or []:
                ck = cell.get("checkpoint") or {}
                if ck.get("file") and ck.get("sha256"):
                    expected_ckpts[f"state/{ck['file']}"] = str(ck["sha256"])
            for member, exp_sha in expected_ckpts.items():
                if member in s_names:
                    actual = hashlib.sha256(zf.read(member)).hexdigest()
                    if actual != exp_sha:
                        state_sha_mismatches.append(member)
            # Also verify SHA256SUMS.txt if included inside state zip.
            if "SHA256SUMS.txt" in s_names:
                for ln in zf.read("SHA256SUMS.txt").decode("utf-8").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    exp, fn = ln.split(None, 1)
                    fn = fn.strip().lstrip("*")
                    if fn in s_names and hashlib.sha256(zf.read(fn)).hexdigest() != exp:
                        state_sha_mismatches.append(fn)

            # Prefer an H01_HyperionX17_Full final checkpoint for cold replay.
            ckpts = sorted(n for n in s_names if n.endswith(".pt"))
            h01_final = [n for n in ckpts if "H01_HyperionX17_Full" in n and n.endswith("_final.pt")]
            h01_any = [n for n in ckpts if "H01_HyperionX17_Full" in n]
            chosen = h01_final[0] if h01_final else (h01_any[0] if h01_any else "")
            if chosen:
                replayed_ckpt = chosen
                with tempfile.TemporaryDirectory() as td:
                    zf.extract(chosen, td)
                    ckpt_path = Path(td) / chosen
                    model, payload = load_hyperion_x17_checkpoint(ckpt_path, device="cpu")
                    if payload.get("evaluation_id") != EVALUATION_ID:
                        replay_ok = False
                    else:
                        x = torch.tensor(
                            [[BOS] + encode_utf8_bytes("set r0=2; get r0 (mod 7)") + [SEP]],
                            dtype=torch.long,
                        )
                        with torch.inference_mode():
                            out = model(x)
                        replay_ok = bool(torch.isfinite(out).all().item() and out.ndim == 3 and out.size(0) == 1)
            else:
                replay_ok = False

    passed = (
        eval_id == EVALUATION_ID
        and ivil_ae == 0
        and dedup_all_passed is True
        and len(mismatches) == 0
        and len(missing_members) == 0
        and len(state_sha_mismatches) == 0
        and (replay_ok is not False)
    )
    return {
        "passed": passed,
        "evaluation_id": eval_id,
        "expected_evaluation_id": EVALUATION_ID,
        "mode": manifest.get("mode"),
        "verified_analysis_files": verified_count,
        "sha256_mismatches": mismatches,
        "missing_analysis_members": missing_members,
        "state_sha256_mismatches": state_sha_mismatches,
        "ivil_adapter_errors": ivil_ae,
        "dedup_all_passed": dedup_all_passed,
        "replayed_checkpoint": replayed_ckpt,
        "cold_checkpoint_replay_ok": replay_ok,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Hyperion X17 analysis and state ZIP archives.")
    ap.add_argument("--analysis-zip", required=True)
    ap.add_argument("--state-zip", default="")
    args = ap.parse_args(argv)
    res = verify_and_import_hyperion_x17(args.analysis_zip, args.state_zip or None)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
