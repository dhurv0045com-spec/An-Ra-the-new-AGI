"""Independent cold replay of either archive from saved public-action scores."""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from anra_v5.palantiri import verify_session_archive
from gauntlet.contracts import canonical_sha256

from .analysis import primary, validation
from .delivery import validate
from .evaluation import replay
from .plan import BY_ID, JOBS, NOMINEES, PROTOCOL, REQUIRED


def verify(path, source, tiny=False):
    verified = verify_session_archive(
        path,
        expected_source_commit=source,
        require_sidecar_sha256=False,
        required_members=["INDEX.json", "CONFIRM_LOCK.json"],
    )
    with ZipFile(path) as z:

        def read(name):
            return json.loads(z.read(name))

        index = read("INDEX.json")
        ids = set(index["completed"])
        nominees = {j.id for j in NOMINEES}
        checked = {Path(n).stem: read(n) for n in z.namelist() if n.startswith("confirmation/")}
        if (
            index["tiny"] != tiny
            or index["source"] != source
            or index["protocol"] != PROTOCOL
            or index["registry"] != {j.id: asdict(j) for j in JOBS}
            or read("BUNDLE_MANIFEST.json")["protocol_sha256"] != PROTOCOL
            or index["status"] != verified["campaign_status"]
            or index["status"] not in ("COMPLETE", "PARTIAL")
            or not ids.issubset(BY_ID)
            or sorted(ids) != index["completed"]
            or sorted(REQUIRED - ids) != index["pending"]
            or sorted(set(BY_ID) - REQUIRED - ids) != index["optional_pending"]
            or not set(checked).issubset(nominees)
            or set(index["pending_confirmation"]) != nominees - set(checked)
            or {n for n in z.namelist() if n.startswith("receipts/")}
            != {f"receipts/{k}.json" for k in ids}
        ):
            raise ValueError("Inconsistent release inventory")
        records = {j: read(f"receipts/{j}.json") for j in ids}
        validate(records, source, tiny)
        if validation(records, tiny) != read("COMPARISONS.json"):
            raise ValueError("Validation analysis differs")
        if checked:
            if not REQUIRED.issubset(ids) or read("CONFIRM_READY.json") != {
                j: records[j]["digest"] for j in REQUIRED
            }:
                raise ValueError("Invalid release order")
            for k, v in checked.items():
                if (
                    v["weights"] != records[k]["weights"]
                    or replay(BY_ID[k], v["evidence"], tiny, "confirm") != v["metrics"]
                ):
                    raise ValueError("Invalid confirmation evidence")
        if set(checked) == nominees:
            lock = read("CONFIRM_LOCK.json")["confirmation_receipt"]
            digests = {j: hashlib.sha256(z.read(f"confirmation/{j}.json")).hexdigest() for j in nominees}
            if (
                primary(records, checked, tiny) != read("PRIMARY.json")
                or lock["confirmation_evidence_sha256"] != canonical_sha256(digests)
                or lock["evaluated_checkpoints"] != {j: records[j]["weights"] for j in nominees}
            ):
                raise ValueError("Primary endpoint mismatch")
        complete = (
            not index["failures"]
            and REQUIRED.issubset(ids)
            and nominees == set(checked)
            and index["obligations"]["scientifically_complete"]
        )
        if (index["status"] == "COMPLETE") != complete:
            raise ValueError("Incorrect completion claim")
    return index


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]), sys.argv[2])
    print("V9.1 replay verified", result["status"], len(result["completed"]))
