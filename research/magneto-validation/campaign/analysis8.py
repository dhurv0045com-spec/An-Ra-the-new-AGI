"""Evidence-backed ledger and decision diagnostics for the development sweep."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from anra_v5.planthir.obligations import ScientificObligation, ScientificObligationLedger
from anra_v5.planthir.knowledge import decompose_decision_regret, discover_anomalous_error_slices


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def enrich(root, plan, rows, smoke):
    root = Path(root)
    receipts = {r["job"]["job_id"]: r for r, _ in rows.values()}
    contrasts = read(root / "contrasts.json")
    by_block = {}
    for c in contrasts:
        by_block.setdefault(c["block_id"], []).append(c)
    job_by_id = {j["job_id"]: j for j in plan["jobs"]}
    audit = {}
    with TemporaryDirectory() as temp:
        ledger = ScientificObligationLedger(Path(temp) / "ledger.json", program="magneto-development")
        ledger.register_many([ScientificObligation.from_dict(o) for o in plan["obligations"]])
        for ob in list(ledger.obligations.values()):
            ids = list(ob.required_job_ids)
            present = [i for i in ids if i in receipts]
            blocks = {job_by_id[i]["block_id"] for i in ids if i in job_by_id}
            evidence = {}
            payload = []
            if present:
                cases = [read(root / i / "cases.json") for i in present]
                evidence["case_predictions"] = all(bool(c) for c in cases)
                evidence["world_ids"] = all(
                    bool(c) and all("world_id" in x for x in c) for c in cases
                )
                evidence["cost"] = all("seconds" in receipts[i] for i in present)
                evidence["checkpoint_hash"] = all(
                    bool(receipts[i].get("hashes", {}).get("weights.pt")) for i in present
                )
                payload = [(i, receipts[i]["hashes"], receipts[i]["seconds"]) for i in present]
            evidence["intervention_effects"] = bool(blocks) and all(by_block.get(b) for b in blocks)
            missing = [k for k in ob.required_evidence_keys if not evidence.get(k)]
            audit[ob.obligation_id] = dict(required=len(ids), present=len(present),
                missing_jobs=sorted(set(ids)-set(present)), missing_evidence=missing)
            if ids and len(present) == len(ids) and not missing and not smoke and ob.status == "PENDING":
                digest = hashlib.sha256(json.dumps(
                    [payload, [c for b in sorted(blocks) for c in by_block[b]]],
                    sort_keys=True, allow_nan=False).encode()).hexdigest()
                ledger.transition(ob.obligation_id, "COMPLETED", evidence_sha256=digest,
                    note="Required development execution and evidence verified; effect claims remain open.")
        done = [] if smoke else list(receipts)
        result = ledger.evaluate_completion(completed_job_ids=done,
            total_registered_jobs=plan["job_count"], confirmation_executed=False,
            delivery_verified=False, promotion_eligible=False)
        result["evidence_audit"] = audit
        result["mode"] = "SMOKE" if smoke else "FULL"
        write(root / "obligation_ledger.json", result)
    diagnostics = {}
    for (arm, seed), (receipt, _) in rows.items():
        if not receipt["job"]["block_id"].startswith("E06"):
            continue
        cases = read(root / receipt["job"]["job_id"] / "cases.json")
        trace = []
        for c in cases:
            for view in ("low", "high", "original", "swapped"):
                if view not in c:
                    continue
                for step, item in enumerate(c[view].get("trajectory", [])):
                    trace.append(dict(item, seed=seed, panel=c["id"].split("-")[0],
                        view=view, step=step, case_id=c["id"]))
        if not trace:
            diagnostics[f"{arm}:{seed}"] = {"status": "NO_TRAJECTORIES"}
            continue
        regret = decompose_decision_regret(trace, chosen_action_key="chosen_kind")
        slices = discover_anomalous_error_slices(trace, group_keys=("panel", "view", "step"))
        diagnostics[f"{arm}:{seed}"] = dict(
            regret={k:v for k,v in regret.items() if k != "rows"}, error_slices=slices)
    write(root / "decision_diagnostics.json", diagnostics)
