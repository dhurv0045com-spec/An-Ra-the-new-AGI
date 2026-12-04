"""Resumable X7B session scheduling and explicit X7 migration policy.

The campaign layer owns admission, durable queue state, dynamic GPU lanes and
legacy receipt classification. Scientific workers stay injectable; exact X7
worker invocations can be reused without changing their objective or checkpoint
identity.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from experiments.x7.custody import file_sha, write_json
from experiments.x7.release import verify_volume

LEGACY_STATES = {
    "VERIFIED_REUSABLE",
    "EXACT_RESUME_COMPATIBLE",
    "REQUIRES_NEW_MATCHED_COMPARISON",
    "HISTORICAL_DIAGNOSTIC_ONLY",
    "BLOCKED_MISSING_ARTIFACT",
    "INVALID_IMPLEMENTATION_REQUIRES_RERUN",
}


def _mapping(job) -> dict:
    if isinstance(job, Mapping):
        return dict(job)
    if hasattr(job, "to_dict"):
        return dict(job.to_dict())
    if is_dataclass(job):
        return asdict(job)
    raise TypeError(f"Unsupported job record: {type(job).__name__}")


def verify_legacy_archive(path: str | Path, expected_sha256: str) -> dict:
    """Validate an attached legacy archive without extracting it."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    sha = file_sha(path)
    if sha != expected_sha256:
        raise ValueError(f"Legacy archive SHA256 mismatch: {path}")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Legacy archive CRC failure: {bad}")
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Legacy archive contains duplicate member names")
        for name in names:
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name:
                raise ValueError(f"Unsafe legacy archive member: {name}")
        return {
            "path": str(path),
            "sha256": sha,
            "members": len(names),
            "bytes": path.stat().st_size,
            "status": "VERIFIED_ARCHIVE_INTEGRITY",
        }


def discover_and_extract_volumes(
    inputs: Iterable[str | Path],
    destination: str | Path,
    *,
    expected_archive_sha256: Mapping[str, str] | None = None,
    expected_sources: Iterable[str] | None = None,
    max_archive_bytes: int = 30 * 1024**3,
    max_uncompressed_bytes: int = 50 * 1024**3,
    max_member_bytes: int = 20 * 1024**3,
    max_members: int = 100_000,
) -> list[Path]:
    """Verify and safely stage X7/X7B output volumes from folders or plain ZIPs.

    ZIPs must contain complete X7 volume trees, their volume manifests and a
    source/protocol header. The archive SHA is checked when supplied, and every
    manifest member is rehashed after extraction. No ZIP path is trusted.
    """
    dst = Path(destination).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    allowed_sources = set(expected_sources or ())
    expected_hashes = {str(Path(k).resolve()): v for k, v in (expected_archive_sha256 or {}).items()}
    found: list[Path] = []
    for input_path in inputs:
        source = Path(input_path).resolve()
        if source.is_dir():
            candidates = [source] if (source / "X7_VOLUME.json").is_file() else sorted(
                p.parent for p in source.rglob("X7_VOLUME.json")
            )
            for candidate in candidates:
                verify_volume(candidate)
                header = json.loads((candidate / "X7_VOLUME.json").read_text(encoding="utf8"))
                _verify_source_header(candidate, header, allowed_sources)
                found.append(candidate)
            continue
        if not source.is_file() or source.suffix.lower() != ".zip":
            continue
        if source.stat().st_size > max_archive_bytes:
            raise ValueError(f"Input archive exceeds compressed-size limit: {source}")
        expected = expected_hashes.get(str(source))
        if expected:
            verify_legacy_archive(source, expected)
        else:
            # A supplied ZIP needs a caller-pinned full-file digest.
            raise ValueError(f"Input ZIP requires an explicit SHA256 pin: {source}")
        stage = dst / ("input-" + file_sha(source)[:16])
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        try:
            with zipfile.ZipFile(source) as archive:
                infos = archive.infolist()
                if len(infos) > max_members:
                    raise ValueError("Input archive has too many members")
                total = 0
                for info in infos:
                    name = info.filename
                    if name.endswith("/"):
                        continue
                    p = Path(name)
                    unix_mode = (info.external_attr >> 16) & 0xFFFF
                    if (p.is_absolute() or p.drive or ".." in p.parts or "\\" in name
                            or stat.S_ISLNK(unix_mode)):
                        raise ValueError(f"Unsafe ZIP member path or link: {name}")
                    if info.file_size > max_member_bytes:
                        raise ValueError(f"ZIP member exceeds size bound: {name}")
                    total += info.file_size
                    if total > max_uncompressed_bytes:
                        raise ValueError("Input archive exceeds uncompressed-size limit")
                    if info.file_size > 1024**2 and info.compress_size == 0:
                        raise ValueError(f"Invalid compressed-size metadata: {name}")
                    if info.compress_size and info.file_size / info.compress_size > 1000:
                        raise ValueError(f"Suspicious compression ratio: {name}")
                archive.extractall(stage)
            candidates = sorted(p.parent for p in stage.rglob("X7_VOLUME.json"))
            if not candidates:
                raise ValueError("Input ZIP contains no X7_VOLUME.json")
            for candidate in candidates:
                verify_volume(candidate)
                header = json.loads((candidate / "X7_VOLUME.json").read_text(encoding="utf8"))
                _verify_source_header(candidate, header, allowed_sources)
                found.append(candidate)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
    # A path is unique even when multiple inputs mount the same volume.
    return list(dict.fromkeys(p.resolve() for p in found))


def _verify_source_header(volume: Path, header: Mapping, allowed_sources: set[str]) -> None:
    source, protocol = header.get("source"), header.get("protocol")
    if not isinstance(source, str) or not source or not isinstance(protocol, str) or not protocol:
        raise ValueError(f"Volume lacks source/protocol identity: {volume}")
    if allowed_sources and source not in allowed_sources:
        raise ValueError(f"Volume source is not on the authorized legacy list: {source}")
    for receipt_path in volume.glob("*/receipt.json"):
        receipt = json.loads(receipt_path.read_text(encoding="utf8"))
        if receipt.get("id") != receipt_path.parent.name:
            raise ValueError(f"Receipt/job identity mismatch: {receipt_path}")
        if receipt.get("spec", {}).get("source") != source:
            raise ValueError(f"Receipt source disagrees with volume source: {receipt_path}")
        spec = receipt.get("spec")
        if not isinstance(spec, dict) or receipt.get("spec_sha256") != __import__(
            "experiments.x7.custody", fromlist=["digest"]
        ).digest(spec):
            raise ValueError(f"Receipt protocol digest mismatch: {receipt_path}")


def classify_legacy_evidence(
    *,
    receipt: Mapping | None,
    current_source: str,
    current_protocol: str,
    checkpoint_verified: bool,
    old_protocol: str | None = None,
    behavior_unchanged: bool = False,
    legacy_closure_match: bool = False,
    legacy_source: str | None = None,
    implementation_valid: bool = True,
    required_artifacts_present: bool = True,
) -> dict:
    """Classify an X7 receipt; never upgrades a changed run into exact resume.

    The full historical receipt remains authoritative. To resume, its source,
    protocol, spec digest and checkpoint must all be verified. Behavioral
    changes always require a separately identified comparison.
    """
    if not required_artifacts_present or receipt is None:
        state = "BLOCKED_MISSING_ARTIFACT"
    elif not implementation_valid:
        state = "INVALID_IMPLEMENTATION_REQUIRES_RERUN"
    elif not checkpoint_verified:
        state = "HISTORICAL_DIAGNOSTIC_ONLY"
    elif not behavior_unchanged:
        state = "REQUIRES_NEW_MATCHED_COMPARISON"
    elif (
        receipt.get("spec", {}).get("source") == (legacy_source or current_source)
        and old_protocol == current_protocol
        and (receipt.get("spec", {}).get("source") == current_source or legacy_closure_match)
        and receipt.get("spec_sha256")
        and receipt.get("checkpoint")
    ):
        step = int(receipt.get("state", {}).get("step", -1))
        total = int(receipt.get("spec", {}).get("updates", -1))
        state = "VERIFIED_REUSABLE" if step == total else "EXACT_RESUME_COMPATIBLE"
    else:
        state = "HISTORICAL_DIAGNOSTIC_ONLY"
    return {
        "state": state,
        "receipt_id": receipt.get("id") if receipt else None,
        "source": receipt.get("spec", {}).get("source") if receipt else None,
        "current_source": current_source,
        "old_protocol": old_protocol,
        "current_protocol": current_protocol,
        "checkpoint_verified": bool(checkpoint_verified),
        "behavior_unchanged": bool(behavior_unchanged),
        "legacy_closure_match": bool(legacy_closure_match),
        "reason": _classification_reason(state),
    }


def _classification_reason(state: str) -> str:
    return {
        "VERIFIED_REUSABLE": "Exact source, protocol, spec and completed checkpoint verified.",
        "EXACT_RESUME_COMPATIBLE": "Exact legacy protocol and checkpoint verified; unchanged source closure permits continuation under its original identity.",
        "REQUIRES_NEW_MATCHED_COMPARISON": "The relevant behavior changed; historical evidence is retained separately.",
        "HISTORICAL_DIAGNOSTIC_ONLY": "Evidence is valid as history but does not satisfy current run identity.",
        "BLOCKED_MISSING_ARTIFACT": "Required receipt, archive or checkpoint is unavailable.",
        "INVALID_IMPLEMENTATION_REQUIRES_RERUN": "The historical implementation failed an applicable validity check.",
    }[state]


def compare_legacy_source_closure(
    source_commit: str,
    *,
    repo: str | Path = ".",
    packages: Sequence[str] = ("experiments/x7/", "experiments/x6/", "experiments/x4/"),
) -> dict:
    """Prove legacy training dependency files are byte-identical to old source."""
    repo = Path(repo)
    tree = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", source_commit],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    paths = [p for p in tree if any(p.startswith(prefix) for prefix in packages) and p.endswith(".py")]
    if not paths:
        return {"match": False, "source": source_commit, "files": [], "reason": "No legacy Python closure found."}
    rows = []
    mismatch = []
    for name in paths:
        old = subprocess.run(["git", "show", f"{source_commit}:{name}"], cwd=repo,
                             check=True, capture_output=True).stdout
        current_path = repo / Path(name)
        if not current_path.is_file():
            current = None
        else:
            current = current_path.read_bytes()
        old_sha = hashlib.sha256(old).hexdigest()
        current_sha = hashlib.sha256(current).hexdigest() if current is not None else None
        same = old_sha == current_sha
        rows.append({"path": name, "source_sha256": old_sha, "current_sha256": current_sha, "match": same})
        if not same:
            mismatch.append(name)
    return {
        "match": not mismatch,
        "source": source_commit,
        "files_checked": len(rows),
        "mismatches": mismatch,
        "files": rows,
    }


def inspect_legacy_receipt(
    *,
    volume: str | Path,
    job_id: str,
    current_source: str,
    legacy_closure: Mapping,
    load_checkpoint: bool = True,
) -> dict:
    """Verify old X7 job binding and classify full/917 checkpoints for exact reuse."""
    from experiments.x7.custody import digest, locate
    from experiments.x7.design import bind, registry as x7_registry

    volume = Path(volume)
    verify_volume(volume)
    header = json.loads((volume / "X7_VOLUME.json").read_text(encoding="utf8"))
    _verify_source_header(volume, header, set())
    receipt_path = volume / job_id / "receipt.json"
    if not receipt_path.is_file():
        return classify_legacy_evidence(
            receipt=None, current_source=current_source,
            current_protocol=header["protocol"], checkpoint_verified=False,
            old_protocol=header["protocol"], legacy_closure_match=bool(legacy_closure.get("match")),
            legacy_source=header["source"], required_artifacts_present=False,
        )
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    old_job = next((job for job in x7_registry() if job.id == job_id), None)
    if old_job is None or receipt.get("id") != job_id:
        raise ValueError(f"Unknown or mismatched X7 job receipt: {job_id}")
    spec = receipt.get("spec")
    if not isinstance(spec, dict) or spec.get("source") != header["source"]:
        raise ValueError(f"Legacy source identity mismatch: {job_id}")
    if digest(spec) != receipt.get("spec_sha256"):
        raise ValueError(f"Legacy spec digest mismatch: {job_id}")
    rebuilt, key = bind(old_job, spec["objective"], header["source"], spec.get("parent_sha256", ""))
    if rebuilt != spec or key != receipt["spec_sha256"]:
        raise ValueError(f"Legacy protocol binding mismatch: {job_id}")
    checkpoint = locate([volume], job_id, key)
    verified = checkpoint is not None and checkpoint.stem == receipt.get("checkpoint")
    if verified and load_checkpoint:
        import torch
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("state", {})
        verified = (
            state.get("spec") == key
            and int(state.get("step", -1)) == int(receipt.get("state", {}).get("step", -2))
            and int(state.get("step", -1)) > 0
            and "model" in payload and "optimizer" in payload and "scaler" in payload
        )
        del payload
    if verified:
    # The completed and 917-update checkpoints are snapshots; their previous
        # generation is not required for continuation because the latest file is
        # content-addressed and optimizer/RNG state is inside it.
        verified = int(receipt.get("state", {}).get("step", -1)) <= int(spec["updates"])
    current_protocol = digest([job.__dict__ for job in x7_registry()])
    result = classify_legacy_evidence(
        receipt=receipt,
        current_source=current_source,
        current_protocol=current_protocol,
        old_protocol=header["protocol"],
        legacy_source=header["source"],
        checkpoint_verified=verified,
        behavior_unchanged=bool(legacy_closure.get("match")),
        legacy_closure_match=bool(legacy_closure.get("match")),
        required_artifacts_present=checkpoint is not None,
    )
    result.update({"job_id": job_id, "checkpoint_path": str(checkpoint) if checkpoint else None,
                   "step": int(receipt.get("state", {}).get("step", -1)),
                   "updates": int(spec["updates"]), "source_protocol": header["protocol"]})
    return result


def require_legacy_classification(item: Mapping) -> str:
    state = item.get("state")
    if state not in LEGACY_STATES:
        raise ValueError(f"Unknown legacy classification: {state}")
    return state


def qualify_gpu_lanes(
    *,
    devices: Sequence[Mapping],
    required_devices: int = 2,
    min_free_bytes: int = 10 * 1024**3,
    expected_name_tokens: Sequence[str] = ("T4",),
) -> dict:
    """Fail-closed production GPU qualification over measured device inventory."""
    rows = [dict(d) for d in devices]
    problems = []
    if len(rows) < required_devices:
        problems.append(f"requires {required_devices} CUDA devices, found {len(rows)}")
    uuids = [r.get("uuid") for r in rows[:required_devices]]
    if any(not u for u in uuids) or len(set(uuids)) != len(uuids):
        problems.append("CUDA devices must have distinct, nonempty physical UUIDs")
    for index, row in enumerate(rows[:required_devices]):
        name = str(row.get("name", ""))
        if expected_name_tokens and not any(t.lower() in name.lower() for t in expected_name_tokens):
            problems.append(f"cuda:{index} is not a qualified device: {name}")
        if int(row.get("free_bytes", 0)) < min_free_bytes:
            problems.append(f"cuda:{index} has insufficient free memory")
    return {
        "status": "PASS" if not problems else "BLOCKED_GPU_QUALIFICATION",
        "devices": rows,
        "problems": problems,
        "dispatch_lanes": [f"cuda:{i}" for i in range(min(required_devices, len(rows)))],
    }


def gpu_inventory(torch_module=None) -> list[dict]:
    """Read physical accelerator properties and free memory for notebook gates."""
    if torch_module is None:
        import torch as torch_module
    if not torch_module.cuda.is_available():
        return []
    rows = []
    for index in range(torch_module.cuda.device_count()):
        props = torch_module.cuda.get_device_properties(index)
        free, _total = torch_module.cuda.mem_get_info(index)
        uuid = getattr(props, "uuid", None)
        if uuid is not None:
            uuid = str(uuid)
        rows.append({"index": index, "uuid": uuid, "name": props.name, "free_bytes": int(free)})
    return rows


def _write_session_state(root: Path, status: Mapping, finished: Mapping, errors: Mapping, deadline: float):
    now = time.time()
    pending = sorted(j for j, s in status.items() if s not in {"COMPLETE", "GATED", "FAILED"})
    write_json(root / "PENDING_QUEUE.json", {
        "schema": "x7b-pending-queue-v1",
        "status": dict(status),
        "pending": pending,
        "finished": dict(finished),
        "errors": dict(errors),
        "updated_unix": now,
        "deadline_unix": deadline,
    })


def _estimate(job: dict, lane: str, lane_seconds_per_update: Mapping[str, float]) -> float:
    base = float(job.get("estimated_seconds", 0) or 0)
    updates = int(job.get("updates", 0) or 0)
    rate = lane_seconds_per_update.get(f"{lane}:{job.get('lane', 'default')}",
                                      lane_seconds_per_update.get(lane, 0.0))
    train = updates * float(rate)
    evaluation = float(job.get("estimated_evaluation_seconds", 0) or 0)
    serialization = float(job.get("estimated_export_seconds", 0) or 0)
    return max(base, train + evaluation + serialization)


def run_dynamic_session(
    *,
    jobs: Iterable,
    output: str | Path,
    worker: Callable,
    lanes: Sequence[str],
    session_minutes: float,
    reserve_minutes: float = 20.0,
    completed: Iterable[str] = (),
    receipts: Mapping[str, Mapping] | None = None,
    dependencies: Callable[[dict, set[str]], tuple[bool, str | None]] | None = None,
    estimate_seconds_per_update: Mapping[str, float] | None = None,
    executor_factory=concurrent.futures.ProcessPoolExecutor,
    clock: Callable[[], float] = time.time,
) -> dict:
    """Run one durable session with one dynamically refilled queue per GPU.

    A completed lane receives the next eligible job immediately. Failure on one
    lane is recorded and does not cancel peer work. `worker(job_dict, lane,
    output_path, deadline)` must atomically checkpoint and return a mapping or
    a terminal status string.
    """
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    lane_ids = tuple(dict.fromkeys(str(x) for x in lanes))
    if not lane_ids:
        raise ValueError("At least one qualified GPU lane is required")
    if session_minutes <= reserve_minutes or reserve_minutes < 0:
        raise ValueError("Session budget must exceed its export/recovery reserve")
    start = clock()
    deadline = start + session_minutes * 60
    work_deadline = deadline - reserve_minutes * 60
    all_jobs = [_mapping(j) for j in jobs]
    ids = [str(j.get("job_id", j.get("id", ""))) for j in all_jobs]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Every registered job must have a unique stable job_id")
    by_id = dict(zip(ids, all_jobs, strict=True))
    done = set(str(x) for x in completed)
    if not done.issubset(by_id):
        raise ValueError("Completed receipt references an unknown registered job")
    rec = dict(receipts or {})
    status = {jid: ("COMPLETE" if jid in done else "PENDING") for jid in ids}
    errors: dict[str, str] = {}
    finish: dict[str, dict] = {jid: dict(rec[jid]) for jid in done if jid in rec}
    rates = dict(estimate_seconds_per_update or {})
    _write_session_state(root, status, finish, errors, deadline)
    if clock() >= work_deadline:
        return {"status": "PARTIAL", "completed": sorted(done), "pending": [i for i in ids if i not in done], "errors": {}, "reason": "NO_WORK_FITS_SESSION_BUDGET"}

    dependency_check = dependencies or (lambda job, completed_ids: (
        set(job.get("dependencies", ())).issubset(completed_ids),
        None if set(job.get("dependencies", ())).issubset(completed_ids) else "WAIT_PARENT",
    ))
    future_lane: dict[concurrent.futures.Future, tuple[str, str]] = {}
    lane_free_at = {lane: clock() for lane in lane_ids}
    import uuid
    import json
    event_path=Path(root)/("lane-events-"+uuid.uuid4().hex+".jsonl")
    def event(lane, jid, state):
        with event_path.open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(clock_seconds=clock(),lane=lane,job_id=jid,state=state))+"\n")
    deferred = set()
    assigned: set[str] = set()

    def next_job(lane: str):
        now = clock()
        ready = []
        for jid, job in by_id.items():
            if jid in done or jid in errors or jid in deferred or jid in assigned:
                continue
            ok, reason = dependency_check(job, done)
            if not ok:
                status[jid] = reason or "WAIT_PARENT"
                continue
            duration = _estimate(job, lane, rates)
            if now + duration > work_deadline:
                continue
            ready.append((job.get("priority",5), lane_free_at[lane] + duration, jid, job))
        if not ready:
            return None
        ready.sort(key=lambda x: (x[0], x[1], x[2]))
        return ready[0][2], ready[0][3]

    try:
        with executor_factory(max_workers=len(lane_ids), **({"mp_context": __import__("multiprocessing").get_context("spawn")} if executor_factory is concurrent.futures.ProcessPoolExecutor else {})) as pool:
            while True:
                for lane in lane_ids:
                    if any(active_lane == lane for active_lane, _ in future_lane.values()):
                        continue
                    chosen = next_job(lane)
                    if chosen is None:
                        continue
                    jid, job = chosen
                    future = pool.submit(worker, job, lane, str(root), work_deadline)
                    future_lane[future] = (lane, jid)
                    assigned.add(jid)
                    event(lane,jid,"START")
                    status[jid] = "RUNNING"
                    lane_free_at[lane] = clock() + _estimate(job, lane, rates)
                    _write_session_state(root, status, finish, errors, deadline)
                if not future_lane:
                    break
                completed_futures, _ = concurrent.futures.wait(
                    tuple(future_lane), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in completed_futures:
                    lane, jid = future_lane.pop(future)
                    assigned.discard(jid)
                    result = None
                    try:
                        result = future.result()
                        if isinstance(result, str):
                            state = result
                            payload = {"status": state}
                        else:
                            payload = dict(result or {})
                            state = str(payload["status"])
                        status[jid] = "COMPLETE" if state in {"COMPLETE", "VERIFIED_REUSABLE"} else state
                        if status[jid] == "COMPLETE":
                            done.add(jid)
                            finish[jid] = payload
                        elif status[jid].startswith("DEFERRED"):
                            deferred.add(jid)
                        elif status[jid] in {"FAILED", "INVALID"}:
                            errors[jid] = payload.get("error", state)
                    except BaseException as exc:
                        errors[jid] = f"{type(exc).__name__}: {exc}"
                        status[jid] = "FAILED"
                    _write_session_state(root, status, finish, errors, deadline)
                    event(lane,jid,status[jid])
                    if isinstance(result, Mapping):
                        lane_stats = result.get("timing", {})
                        updates = int(by_id[jid].get("updates", 0) or 0)
                        seconds = float(lane_stats.get("worker_seconds", 0) or 0)
                        if updates > 0 and seconds > 0:
                            rates[f"{lane}:{by_id[jid].get('lane', 'default')}"] = seconds / updates
            # Dependencies that can never be met are explicit, not dropped.
            for jid, job in by_id.items():
                if jid in done or jid in errors or status[jid].startswith("GATED"):
                    continue
                if jid not in deferred and status[jid] not in {"WAIT_PARENT", "BLOCKED_MISSING_PARENT"}:
                    estimates = [_estimate(job, lane, rates) for lane in lane_ids]
                    if min(estimates, default=0.0) + clock() > work_deadline:
                        status[jid] = "DEFERRED_BUDGET"
                        deferred.add(jid)
                ok, reason = dependency_check(job, done)
                if status[jid].startswith("DEFERRED"):continue
                if not ok and all(dep not in by_id or dep in done or dep in errors for dep in job.get("dependencies", ())):
                    status[jid] = reason or "BLOCKED_MISSING_PARENT"
                elif status[jid] not in {"DEFERRED_BUDGET", "WAIT_PARENT"}:
                    status[jid] = "PENDING"
    except BaseException as exc:
        write_json(root / "CRASH_RECEIPT.json", {
            "schema": "x7b-crash-receipt-v1",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "completed": sorted(done),
        })
        _write_session_state(root, status, finish, errors, deadline)
        raise

    pending = [jid for jid in ids if jid not in done and jid not in errors and not status[jid].startswith("GATED_")]
    result = {
        "status": "COMPLETE" if not pending and not errors else "PARTIAL",
        "registered": len(ids),
        "completed": sorted(done),
        "pending": pending,
        "deferred": sorted(j for j in pending if status[j] == "DEFERRED_BUDGET"),
        "blocked": {j: status[j] for j in pending if status[j].startswith(("WAIT_", "BLOCKED_", "GATED"))},
        "errors": errors,
        "remaining_seconds_to_deadline": max(0.0, deadline - clock()),
        "reserved_seconds": reserve_minutes * 60,
    }
    write_json(root / "SESSION_STATUS.json", result)
    _write_session_state(root, status, finish, errors, deadline)
    return result


def verify_completed_cohort_before_confirmation(
    required_ids: Iterable[str], completed_ids: Iterable[str],
) -> None:
    """Fail closed before any sealed confirmation is opened."""
    missing = sorted(set(required_ids) - set(completed_ids))
    if missing:
        raise RuntimeError(f"Confirmation remains sealed; incomplete cohort: {missing}")

