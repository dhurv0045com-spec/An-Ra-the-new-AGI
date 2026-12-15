"""Fail-closed checkpoint admission and independently replayable evidence."""
from pathlib import Path
import shutil
import zipfile
import torch
from anra_v5 import palantiri as p
from . import COMMON, PREFIX, SEEDS, TRANSFER, models
from .training import read, write, sha
from .plan import digest, registry
from .evaluation import evaluate, replay
from .stats import summarize


def completed(root, rows, ident, orch):
    receipts = {}
    for jid, row in rows.items():
        home = root / "jobs" / jid
        if (home / "DONE.json").is_file():
            rec = read(home / "DONE.json")
            if (
                rec["job_id"] != jid
                or rec["completed_updates"] != row["updates"]
                or sha(home / "model.pt") != rec["model_sha"]
                or sha(home / "dev.json") != rec["dev_sha"]
            ):
                raise ValueError("invalid job receipt " + jid)
            ev = read(home / "dev.json")["evidence"]
            if sha(home / ev["file"]) != ev["sha256"]:
                raise ValueError("corrupt development predictions")
            receipts[jid] = rec
    orch.reconcile_verified_resume(
        list(receipts.values()),
        [dict(job_id=k, updates=r["updates"], spec_sha256=digest(r), source_commit=ident["source"]) for k, r in rows.items()],
        fail_on_rejection=True,
    )
    return receipts


def check_cohort(rows, done):
    if set(rows) != set(done) or set(rows) != set(registry()):
        raise RuntimeError("incomplete cohort")
    for s in SEEDS:
        for w in ("register", "graph"):
            refs = [done[f"Y10-{w}-{a}-s{s}"] for a in COMMON]
            for key in ("stream_sorted", "tokens", "initial", "completed_updates"):
                if len({r[key] for r in refs}) != 1:
                    raise ValueError("unmatched " + key)
        children = [done[f"Y10-register-{a}-s{s}"] for a in ("corrective", "clean")]
        if any(children[0][k] != children[1][k] for k in ("initial", "stream_sorted")):
            raise ValueError("unmatched recovery donors")
        t_arms = [done[f"Y10-register-{a}-s{s}"] for a in TRANSFER]
        for key in ("stream_sorted", "tokens", "completed_updates"):
            if len({r[key] for r in t_arms}) != 1:
                raise ValueError("unmatched transfer exposure: " + key)


def score(row, root, device):
    home = root / "jobs" / row["id"]
    m = models.build(row["world"], row["arm"], row["seed"])
    path = home / "model.pt"
    if sha(path) != read(home / "DONE.json")["model_sha"]:
        raise ValueError("checkpoint changed")
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.to(device).eval()
    for split in ("confirm", "transfer"):
        dest = home / (split + ".json")
        if not dest.exists():
            rec = evaluate(m, row, split, home, smoke=row["smoke"])
            rec["checkpoint"] = sha(path)
            write(dest, rec)


def rescore(root, rows, done):
    audit, results = {}, []
    for k, row in rows.items():
        home = root / "jobs" / k
        files = {a["file"]: a for a in replay(home)["files"]}
        for split in ("dev", "confirm", "transfer"):
            rec = read(home / (split + ".json"))
            evidence = rec["evidence"]
            actual = files[evidence["file"]]
            if (
                rec["job"] != row
                or rec["split"] != split
                or actual["sha256"] != evidence["sha256"]
                or (split != "dev" and rec["checkpoint"] != done[k]["model_sha"])
            ):
                raise ValueError("evidence identity mismatch")
            depths = {"dev": {4, 8, 12}, "confirm": {8, 12, 16}, "transfer": {24, 32}}[split]
            if set(map(int, rec["depths"])) != depths:
                raise ValueError("missing panel")
            for depth, entry in rec["depths"].items():
                cold = actual["scores"]["d" + depth]
                quota = 2 if row["smoke"] else (128 if split == "dev" else 512)
                if (
                    cold["count"] != 6 * quota
                    or cold["correct"] != entry["correct"]
                    or len(entry["family_outcomes"]) != quota
                    or cold["family_correct"] != sum(entry["family_outcomes"])
                ):
                    raise ValueError("replay mismatch " + k)
            audit[k + "-" + split] = actual
            if split != "dev":
                results.append(rec)
    write(root / "REPLAY.json", audit)
    return summarize(results)


def finish(root, rows, done, lock, ledger, ident):
    check_cohort(rows, done)
    scores = rescore(root, rows, done)
    scores["identity"] = ident
    write(root / "scores.json", scores)
    if ident["smoke"]:
        return
    evidence = digest([sha(root / "scores.json"), sha(root / "REPLAY.json")])
    ckpts = {k: v["model_sha"] for k, v in done.items()}
    kw = dict(confirmation_evidence_sha256=evidence, evaluated_checkpoints=ckpts, cold_rescore_verified=True)
    lock.unlock_if_ready(sorted(done), reason="Y10_ALL_FITS_AND_PREDICTIONS_VERIFIED", require_confirmation_evidence=True, **kw)
    lock.record_confirmation_execution(completed_job_ids=sorted(done), panel_id="y10-v1", **kw)
    for key, passed in dict(scores["decisions"], SEALED=True).items():
        if passed is not None:
            ledger.transition(
                key,
                "COMPLETED" if passed else "FALSIFIED",
                evidence_sha256=evidence,
                note="See scores.json for primary vs exploratory decisions",
            )


def export(root, out, session):
    out.mkdir(parents=True, exist_ok=True)
    write(root / "SESSION.json", session)
    write(root / "PENDING_QUEUE.json", dict(pending_job_ids=session["pending"], pending_scoring=session["unscored"]))
    files = {
        f.relative_to(root).as_posix(): f
        for f in root.rglob("*")
        if f.is_file()
        and f.suffix not in (".writing", ".tmp", ".lock")
        and not any(x.startswith(("corrupt-", "runtime", "gauntlet-")) for x in f.parts)
        and f.name != "Y10_INDEX.json"
    }
    ident = session["identity"]
    write(root / "Y10_INDEX.json", dict(identity=ident, files={k: sha(v) for k, v in files.items()}))
    evidence = {
        k: v
        for k, v in files.items()
        if v.suffix in (".json", ".log", ".npz") and "/current/" not in k and "/previous/" not in k
    }
    analysis = {
        k: v
        for k, v in evidence.items()
        if "/" not in k or k.endswith(("/DONE.json", "/dev.json", "/confirm.json", "/transfer.json"))
    }
    files["Y10_INDEX.json"] = root / "Y10_INDEX.json"
    prefix = PREFIX + ("_SMOKE" if ident["smoke"] else "")
    p.export_session_archives(
        root,
        out,
        prefix=prefix,
        source_commit=ident["source"],
        protocol_sha256=ident["protocol"],
        status=session["status"],
        full_files=files,
        evidence_files=evidence,
        analysis_files=analysis,
        summary_files={"SESSION.json": root / "SESSION.json"},
        strict_summary_cap=False,
    )
    for kind in ("ANALYSIS", "EVIDENCE", "FULL", "SUMMARY"):
        p.verify_session_archive(
            out / f"{prefix}_{kind}.zip",
            expected_source_commit=ident["source"],
            required_members=("SESSION.json",),
        )
    write(out / "FINAL_STATUS.json", session)


def restore(archive, root, ident):
    p.verify_session_archive(
        archive,
        expected_source_commit=ident["source"],
        require_sidecar_sha256=False,
        required_members=("SESSION.json", "Y10_INDEX.json"),
    )
    import json as _json

    with zipfile.ZipFile(archive) as z:
        index = _json.loads(z.read("Y10_INDEX.json"))
        if index["identity"] != ident:
            raise ValueError("foreign resume identity")
        for k, h in index["files"].items():
            if k in ("profile0.json", "profile1.json") and (root / k).exists():
                continue
            dest = (root / k).resolve()
            if not dest.is_relative_to(root.resolve()) or chr(92) in k or ":" in k:
                raise ValueError("unsafe archive path")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with z.open(k) as src, dest.open("wb") as f:
                    shutil.copyfileobj(src, f)
            if sha(dest) != h:
                raise ValueError("resume hash mismatch " + k)
