"""Frozen scope, block assignment and decision ledger."""
import hashlib
import json
from anra_v5 import palantiri as p
from . import COMMON, PROGRAM, RECOVERY, SEEDS, TRANSFER


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def registry(smoke=False):
    jobs = {}
    for seed in SEEDS:
        for world in ("register", "graph"):
            arms = COMMON + ("gru", "bypass", *RECOVERY, *TRANSFER) if world == "register" else COMMON
            for arm in arms:
                jid = f"Y10-{world}-{arm}-s{seed}"
                child = arm in RECOVERY
                tr_child = arm == "transfer-adapt"
                updates = 2 if smoke else (256 if child else (128 if arm in TRANSFER else 1024))
                parent = f"Y10-register-dense-s{seed}" if (child or tr_child) else None
                jobs[jid] = dict(
                    id=jid,
                    world=world,
                    arm=arm,
                    seed=seed,
                    updates=updates,
                    parent=parent,
                    group=f"{world}-{arm}",
                    smoke=smoke,
                )
    return jobs


def scope(rows):
    expected = {
        f"Y10-{w}-{a}-s{s}"
        for s in SEEDS
        for w in ("register", "graph")
        for a in (
            ("dense", "endpoint", "final-vector", "sham", "dense-shuffled", "final-vector-shuffled")
            + (("gru", "bypass", *RECOVERY, *TRANSFER) if w == "register" else ())
        )
    }
    diff = p.diff_planned_vs_resolved_scope({"job_ids": sorted(expected)}, {"job_ids": sorted(rows)})
    if set(rows) != expected or len(expected) != 152:
        raise ValueError(f"campaign scope mismatch: {diff}")
    return dict(
        jobs=len(rows),
        updates=sum(r["updates"] for r in rows.values()),
        protocol=digest(rows),
        comparison=diff,
    )


def ledger(path, rows, source):
    ledger = p.ScientificObligationLedger(path, program=PROGRAM, source_commit=source)
    kind = p.ObligationKind
    for key, typ, ids in [
        (
            "A",
            kind.PRIMARY_HYPOTHESIS,
            [k for k, r in rows.items() if r["world"] == "register" and r["arm"] not in (*RECOVERY, *TRANSFER)],
        ),
        ("A_SWAP", kind.CAUSAL_INTERVENTION, [k for k in rows if rows[k]["arm"] == "dense" and rows[k]["world"] == "register"]),
        ("B", kind.MECHANISM_AUDIT, [k for k in rows if "graph" in k]),
        ("ORDER", kind.EXPOSURE_MATCHED_COMPARISON, [k for k in rows if "dense" in k or "final-vector" in k]),
        ("C", kind.CORRECTIVE_EXPERIMENT, [k for k, r in rows.items() if r["arm"] in RECOVERY]),
        ("D", kind.PRIMARY_HYPOTHESIS, [k for k, r in rows.items() if r["arm"] in TRANSFER]),
        ("SEALED", kind.CONFIRMATION_EVALUATION, list(rows)),
    ]:
        ledger.register(
            p.ScientificObligation(
                obligation_id=key,
                program=PROGRAM,
                title=key + " Y10 decision",
                kind=typ.value,
                status=p.ObligationStatus.PENDING.value,
                required_job_ids=tuple(sorted(ids)),
                required_evidence_keys=("scores.json", "REPLAY.json"),
            )
        )
    return ledger
