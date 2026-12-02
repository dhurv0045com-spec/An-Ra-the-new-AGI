"""Owner-run two-lane campaign. A session writes an incremental custody volume."""

import argparse
import concurrent.futures
import json
import multiprocessing
import shutil
import subprocess
import time
from pathlib import Path

import torch

from anra_v5.planthir.custody import ConfirmLock
from .custody import digest, file_sha, locate, write_json
from .design import bind, gate, registry, select_objective
from .worker import make_model, run_job


def source_identity():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def discover_inputs(base):
    return sorted({p.parent for p in Path(base).rglob("X7_VOLUME.json")})


def recover_receipts(roots, jobs, source):
    records = {}
    job_map = {j.id: j for j in jobs}
    for root in roots:
        for path in Path(root).glob("*/receipt.json"):
            r = json.loads(path.read_text())
            jid = path.parent.name
            spec = r["spec"]
            if (
                jid not in job_map
                or r["id"] != jid
                or spec["source"] != source
                or digest(spec) != r["spec_sha256"]
            ):
                raise ValueError(f"Receipt identity mismatch: {path}")
            rebuilt, key = bind(
                job_map[jid], spec["objective"], source, spec["parent_sha256"]
            )
            if (
                spec != rebuilt
                or key != r["spec_sha256"]
                or r["state"]["step"] != spec["updates"]
            ):
                raise ValueError(f"Protocol mismatch: {jid}")
            # Latest local pointer may be stored on a previous read-only volume.
            ck = locate(roots, jid, key)
            if ck is None or ck.stem != r["checkpoint"]:
                raise ValueError(f"Missing verified training state: {jid}")
            if jid in records and records[jid] != r:
                raise ValueError(f"Conflicting receipts: {jid}")
            records[jid] = r
    return records


def sealed_score(roots, root, jid, r, device):
    from .evaluation import evaluate_panel, evaluate_x7_five_learning_modes

    ck = locate(roots, jid, r["spec_sha256"])
    model = make_model(r["spec"], torch.device(device))
    payload = torch.load(ck, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    del payload
    for split in ("confirm", "ood_transfer"):
        ev = evaluate_panel(model, split, 712093, 64, device=device, batch_size=8)
        from .analysis import rescore

        rescore(ev)
        write_json(root / jid / (split + ".json"), ev)
        from .trajectories import trajectory_panel

        write_json(
            root / jid / (split + "-trajectories.json"),
            trajectory_panel(model, split, 712093, 64, device),
        )
    write_json(
        root / jid / "learning_modes.json",
        evaluate_x7_five_learning_modes(
            model, device=device, seed=712093, panel_size=64
        ),
    )
    from .evaluation import evaluate_x7_l0_l5_profile
    from .tasks import training_batch

    exposed = training_batch(r["spec"]["seed"], 0, r["spec"]["recipe"], 16)
    actual = r["state"]["l0"]
    if [
        (c["case_id"], c["prompt"], c["private_gold"]["typed_target"]) for c in exposed
    ] != [(c["case_id"], c["prompt"], c["target"]) for c in actual]:
        raise ValueError("L0 proof differs from recorded exposure")
    write_json(
        root / jid / "ladder.json",
        evaluate_x7_l0_l5_profile(
            model,
            exposed_cases=exposed,
            exposure_receipts=[{"case_ids": [c["case_id"] for c in actual]}],
            device=device,
            per_level=64,
            seed=712093,
        ),
    )
    names = (
        "confirm.json",
        "ood_transfer.json",
        "learning_modes.json",
        "confirm-trajectories.json",
        "ood_transfer-trajectories.json",
        "ladder.json",
    )
    write_json(
        root / jid / "sealed.json",
        dict(
            checkpoint=r["checkpoint"],
            files={n: file_sha(root / jid / n) for n in names},
        ),
    )


def campaign(root, prior, donor, minutes, source):
    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        raise RuntimeError(
            "FULL requires at least one CUDA GPU. In Kaggle Settings -> Accelerator, select 'GPU T4 x2'."
        )
    max_workers = min(2, n_gpus)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    profile = json.loads((root / "T4_PROFILE.json").read_text())
    if profile.get("status") != "PASS" or profile.get("source") != source:
        raise ValueError(
            "Run X7 production-device admission at the exact campaign source"
        )
    jobs = registry()
    protocol = digest([j.__dict__ for j in jobs])
    from .release import verify_volume

    for volume in prior:
        verify_volume(volume)
    roots = [root, *prior]
    for path in roots:
        header = path / "X7_VOLUME.json"
        if header.exists() and json.loads(header.read_text()) != dict(
            source=source, protocol=protocol
        ):
            raise ValueError(f"Incompatible volume: {path}")
    write_json(root / "X7_VOLUME.json", dict(source=source, protocol=protocol))
    done = recover_receipts(roots, jobs, source)
    parents = json.loads(Path("research/x7/X6_BASELINE.json").read_text())[
        "parent_leaves"
    ]
    deadline = time.time() + 60 * minutes
    failed = {}
    status = {}
    selected = None
    with concurrent.futures.ProcessPoolExecutor(
        max_workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        loop = 0
        while time.time() < deadline:
            selected = select_objective(jobs, done)
            ready = []
            status = {}
            for j in jobs:
                reason = gate(j, jobs, done, selected)
                if reason == "WAIT_GRAFT_DISCOVERY" and any(
                    gate(k, jobs, done, selected).startswith("GATED_")
                    for k in jobs
                    if k.stage == "S6"
                ):
                    reason = "GATED_GRAFT_DISCOVERY_INELIGIBLE"
                if j.id in done:
                    status[j.id] = "COMPLETE"
                    continue
                if j.id in failed:
                    status[j.id] = "FAILED"
                    continue
                if j.stage == "S1" and not donor:
                    reason = "BLOCKED_MISSING_X6_LEAF"
                if (
                    not reason.startswith("GATED_")
                    and j.parent
                    and j.stage != "S1"
                    and j.parent not in done
                ):
                    reason = "WAIT_PARENT"
                status[j.id] = reason or "ELIGIBLE"
                if not reason:
                    ready.append(j)
            write_json(
                root / "queue.json",
                dict(status=status, failed=failed, selected=selected),
            )
            if not ready or shutil.disk_usage(root).free < 3 * 1024**3:
                break
            wave = {}
            for idx, j in enumerate(ready[:max_workers]):
                parent = None
                ph = ""
                if j.stage == "S1":
                    ph = parents[j.parent]
                elif j.parent:
                    p = done[j.parent]
                    parent = locate(roots, j.parent, p["spec_sha256"])
                    ph = p["checkpoint"]
                spec, key = bind(j, selected, source, ph)
                future = pool.submit(
                    run_job,
                    spec,
                    j.id,
                    root,
                    prior,
                    f"cuda:{(idx + loop) % n_gpus}",
                    deadline,
                    parent,
                    donor,
                )
                wave[future] = j
            for f in concurrent.futures.as_completed(wave):
                j = wave[f]
                try:
                    status[j.id] = f.result()
                    if status[j.id] == "COMPLETE":
                        done[j.id] = json.loads(
                            (root / j.id / "receipt.json").read_text()
                        )
                except Exception as exc:
                    failed[j.id] = f"{type(exc).__name__}: {exc}"
                    status[j.id] = "FAILED"
            write_json(
                root / "queue.json",
                dict(status=status, failed=failed, selected=selected),
            )
            loop += 1
    # Missing or failed independent work keeps confirmation sealed across sessions.
    unresolved = [
        j.id
        for j in jobs
        if j.id not in done and not status.get(j.id, "").startswith("GATED_")
    ]
    required = [j.id for j in jobs if j.stage in ("S5", "S7") and j.id in done]
    sealed = []
    if not unresolved and required:
        previous_locks = [
            v / "CONFIRM_LOCK.json" for v in prior if (v / "CONFIRM_LOCK.json").exists()
        ]
        if previous_locks:
            if len({file_sha(p) for p in previous_locks}) != 1:
                raise ValueError("Conflicting confirmation locks across sessions")
            if not (root / "CONFIRM_LOCK.json").exists():
                shutil.copyfile(previous_locks[0], root / "CONFIRM_LOCK.json")
        lock = ConfirmLock(root / "CONFIRM_LOCK.json")
        lock.seal(required, protocol_sha256=protocol, source_commit=source)
        if not lock.unlock_if_ready(list(done))["unlocked"]:
            raise ValueError("Incomplete confirmation cohort")
        for jid in required:
            previous = next(
                (
                    p / jid / "sealed.json"
                    for p in roots
                    if (p / jid / "sealed.json").exists()
                ),
                None,
            )
            if previous:
                receipt = json.loads(previous.read_text())
                if receipt["checkpoint"] != done[jid]["checkpoint"] or any(
                    file_sha(previous.parent / n) != h
                    for n, h in receipt["files"].items()
                ):
                    raise ValueError("Invalid sealed evidence")
            else:
                if time.time() >= deadline:
                    break
                sealed_score(roots, root, jid, done[jid], "cuda:0")
            sealed.append(jid)
    final = dict(
        status="QUALIFIED_SCOPE_EXECUTED"
        if not unresolved and required and set(sealed) == set(required)
        else "PARTIAL",
        completed=len(done),
        registered=len(jobs),
        pending=unresolved,
        gated={k: v for k, v in status.items() if v.startswith("GATED_")},
        independent_confirmation=sealed,
        errors=failed,
        selected=selected,
    )
    from .report import build_report

    build_report(root, roots, done, final)
    write_json(root / "FINAL_STATUS.json", final)
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--minutes", type=float, default=285)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not args.full:
        print(json.dumps([j.__dict__ for j in registry()], indent=2))
        return
    zips = list(args.input.rglob("ELENDRIL_V8_X6_FULL.zip"))
    from .release import publish

    args.output.mkdir(parents=True, exist_ok=True)
    try:
        result = campaign(
            args.output,
            discover_inputs(args.input),
            zips[0] if zips else None,
            args.minutes,
            source_identity(),
        )
    except BaseException as exc:
        write_json(
            args.output / "CRASH_RECEIPT.json",
            dict(error=type(exc).__name__, message=str(exc)),
        )
        raise
    finally:
        publish(args.output)
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
