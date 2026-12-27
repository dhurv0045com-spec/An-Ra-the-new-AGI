"""Replay a verified DIA-12 FULL ZIP with no access to the live study directory."""

import argparse
import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from anra_v5.planthir.archives import (
    safe_extract_planthir_archive,
    verify_session_archive,
)
from experiments.dia03.active_campaign import campaign, read, stage2
from experiments.dia03.active_study import require

COMMON = (
    "DIA12.json",
    "DIA12_PLAN.md",
    "GAUNTLET_GPU_SCORECARD.json",
    "GAUNTLET_GPU_SCORECARD.md",
    "stage0.json",
    "stage2.json",
    "parity.json",
)


def check_bundle(path, *, smoke=False):
    """Check the source, protocol and exact consistency of every delivered tier."""
    prefix = "BALAH_DIA12_SMOKE" if smoke else "BALAH_DIA12"
    status, hashes = read(path / "FINAL_STATUS.json"), read(path / "VERIFIED.json")
    require(status["status"] == "COMPLETE" and status["prefix"] == prefix, "bad status")
    require(not status["full_zip_split_for_enospc"], "incomplete full ZIP")
    require(set(hashes) == {"analysis", "full", "summary"}, "missing verified tier")
    delivery = read(path / "DELIVERY_RECEIPT.json")
    require(
        delivery.get("schema") == "anra-planthir-delivery-receipt-v1"
        and delivery.get("verified") is True
        and delivery.get("final_status") == status
        and delivery.get("archive_sha256") == hashes
        and set(delivery.get("archives", {})) == set(hashes)
        and delivery.get("full_zip_split_for_enospc") is False,
        "inconsistent delivery receipt",
    )
    previous = {}
    for tier in ("summary", "analysis", "full"):
        name = f"{prefix}_{tier.upper()}.zip"
        require(status[tier + "_zip"] == name, "unexpected ZIP name")
        # Exports are portable. Never open an absolute path from the receipt.
        require(
            PureWindowsPath(delivery["archives"][tier]).name == name,
            "unexpected delivery filename",
        )
        file = path / name
        receipt = verify_session_archive(
            file,
            expected_source_commit=status["source_commit"],
            required_members=COMMON,
        )
        require(
            receipt["archive_sha256"] == hashes[tier] == status[tier + "_zip_sha256"],
            "archive hash mismatch",
        )
        with ZipFile(file) as bundle:
            manifest = json.loads(bundle.read("BUNDLE_MANIFEST.json"))
            report = json.loads(bundle.read("DIA12.json"))
            require(
                manifest["protocol_sha256"]
                == report["protocol_sha256"]
                == status["protocol_sha256"]
                and report["source"] == status["source_commit"],
                "foreign protocol or source",
            )
            contents = {
                m["name"]: m["sha256"]
                for m in manifest["files"]
                if m["name"] not in ("README_RESULTS.md", "SHA256SUMS")
            }
            require(
                sorted(contents) == sorted(delivery[tier + "_entries"]),
                "delivery inventory mismatch",
            )
            require(previous.items() <= contents.items(), "inconsistent ZIP tiers")
            previous = contents
    return file


def from_zip(file, *, smoke=False):
    required = [*COMMON, "ledger.json", "histories.json", "plan.json"]
    verify_session_archive(file, required_members=required)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "receipts"
        safe_extract_planthir_archive(file, root)
        plan = read(root / "plan.json")
        require(plan["confirm_nominees"] == [], "unexpected confirmation jobs")
        require(
            (root / "DIA12_PLAN.md").read_text(encoding="utf8")
            == (
                Path(__file__).resolve().parents[1] / "docs/BALAH/DIA12_PLAN.md"
            ).read_text(encoding="utf8"),
            "registered design text changed",
        )
        report = campaign(Path(tmp), smoke=smoke, replay_only=True)
        with ZipFile(file) as bundle:
            manifest = json.loads(bundle.read("BUNDLE_MANIFEST.json"))
            require(
                manifest["source"] == report["source"]
                and manifest["protocol_sha256"] == report["protocol_sha256"]
                and manifest["campaign_status"] == "COMPLETE",
                "foreign manifest",
            )
        card = read(root / "GAUNTLET_GPU_SCORECARD.json")
        s0, s2 = read(root / "stage0.json"), read(root / "stage2.json")
        require(card["arms"] == [s0, s2], "scorecard mismatch")
        require(
            s0["preflight_passed"]
            and not s0["has_adapter_error"]
            and read(root / "parity.json")["passed"],
            "invalid preflight receipts",
        )
        for s in (s0, s2):
            for key in ("counts", "coverage_summary", "warnings"):
                require(
                    s[key] == report["gauntlet"][f"stage{s['stage']}"][key],
                    "coverage mismatch",
                )
        check = stage2(read(root / "histories.json"), plan, Path(tmp))

        def metrics(stage):
            return {
                v["test_id"]: (v["status"], v["submetrics"]) for v in stage["verdicts"]
            }

        require(metrics(check) == metrics(s2), "stage 2 rescore mismatch")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="exports directory or FULL.zip with .sha256 sidecar"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    path = (
        check_bundle(args.source, smoke=args.smoke)
        if args.source.is_dir()
        else args.source
    )
    result = from_zip(path, smoke=args.smoke)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "study",
                    "jobs_replayed",
                    "source",
                    "protocol_sha256",
                    "decision",
                )
            },
            indent=2,
        )
    )
