"""Cold replay from a saved analysis archive, without model construction."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from anra_v5.palantiri import verify_session_archive

from .analysis import effects
from .evaluation import replay
from .plan import BY_ID, PROTOCOL, scope
from .delivery import NOMINEES, previous
from .scoring import contrast
from .worker import check_record


def verify(path, source, tiny=False):
    verification = verify_session_archive(path, expected_source_commit=source,
        require_sidecar_sha256=False, required_members=["INDEX.json", "CONFIRM_LOCK.json"])
    with ZipFile(path) as archive:
        def read(name):
            return json.loads(archive.read(name))
        index = read("INDEX.json")
        part = index["part"]
        if (index["tiny"] != tiny or index["source"] != source or index["protocol"] != PROTOCOL
                or read("BUNDLE_MANIFEST.json")["protocol_sha256"] != PROTOCOL
                or verification["campaign_status"] != index["status"]):
            raise ValueError("Incompatible evidence")
        ids = set(index["completed"])
        expected = previous(part) | {j.id for j in scope(part)}
        if index.get("combined"):
            if (set(index["pending"]) != set(BY_ID)-ids or
                    (index["stage_complete"] and ids != expected) or
                    (index["status"] == "COMPLETE" and
                     (part != "B2" or not index["stage_complete"] or index["pending_confirmation"]
                      or not index["obligations"]["scientifically_complete"] or index["failures"]))):
                raise ValueError("Inconsistent combined delivery")
        if (not previous(part).issubset(ids) or not ids.issubset(expected)
                or (index["status"] == "COMPLETE" and ids != expected)
                or {p for p in archive.namelist() if p.startswith("receipts/")} !=
                {f"receipts/{jid}.json" for jid in ids}):
            raise ValueError("Inconsistent cohort")
        records = {}
        for jid in sorted(ids):
            records[jid] = read(f"receipts/{jid}.json")
            check_record(BY_ID[jid], records[jid], source, tiny)
        if read("COMPARISONS.json")["effects"] != effects(records):
            raise ValueError("Paired effects differ from recorded actions")
        if part == "B2" and index["status"] == "COMPLETE":
            rows = {}
            for j in NOMINEES:
                saved = read(f"confirmation/{j.id}.json")
                if saved["weights"] != records[j.id]["nominee"]:
                    raise ValueError("Model identity mismatch")
                result = replay(j, saved["evidence"], tiny, "confirm")
                if result != saved["metrics"]:
                    raise ValueError("Confirmation replay failed")
                rows.setdefault(j.mode, {})[j.seed] = result["rows"]
            report = read("PRIMARY.json")
            comparison = contrast(rows["full"], rows["free"])
            retention = sum((1 if j.mode == "full" else -1)*records[j.id]["metrics"]["composition"]
                            for j in NOMINEES)/5
            comparison.update(composition_delta_vs_free=retention,
                              eligible_for_review=bool(comparison["passed"] and retention >= -.02 and not tiny))
            if any(report[k] != v for k,v in comparison.items()):
                raise ValueError("Contrast mismatch")
    return dict(status="PASS", responses_rescored=len(ids), archive=verification["archive_sha256"],
                stage=part, complete=index["status"]=="COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("source")
    args = parser.parse_args()
    print(json.dumps(verify(args.path, args.source)))
