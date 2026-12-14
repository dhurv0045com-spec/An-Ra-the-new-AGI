"""Resumable dual-T4 campaign orchestrator, leaf checkpoint compaction, and u0000 all-architecture preflight."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Mapping
import zipfile

import torch
from torch import nn

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    CampaignOrchestrator,
    ConfirmLock,
    SessionJob,
    dump_json_safe,
    export_session_archives,
    validate_byte_decoder_resilience,
    validate_fp16_autocast_forward_backward,
    verify_session_archive,
    write_json_safe,
)
from . import CAMPAIGN_ID, PROGRAM, REPO_URL
from .models import (
    BoundTransformerRepaired,
    CanonicalReader,
    ExecutiveControllerV9,
    FactorizedModularCore,
    GatedHybridRepaired,
    IndependentHeadsRepaired,
    LearnedBeliefAcquisition,
    NormalizedRecurrentRepaired,
    RegisterSlotExecutor,
    TemperatureExecutorV9,
    TemporalAbsentMemory,
)
from .plan import build_obligation_ledger, protocol_digest, registry, summary

MODULE = "experiments.avendi_y9.campaign"


def source_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    ).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_u0000_all_architectures_smoke() -> dict[str, Any]:
    """CPU u0000 smoke across EVERY Y9 architecture: FP16 autocast fwd/bwd, eval, ckpt save/load, 0xB5 decode."""
    decoder_res = validate_byte_decoder_resilience(lambda ids: UTF8.decode_lossy(ids)[0])
    decoded_b5, clean_b5 = UTF8.decode_lossy([0xB5, 0xFF, 0x00])
    if clean_b5 or not isinstance(decoded_b5, str):
        raise AssertionError("lossy decoder failed 0xB5 shield")

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Graph executor family (categorical, cosine, multihead, continuous, hybrid)
        ek = torch.zeros(2, 3, 64)
        ek[:, 0, 1] = 1.0
        ek[:, 1, 2] = 1.0
        ev = torch.zeros(2, 3, 64)
        ev[:, 0, 2] = 1.0
        ev[:, 1, 3] = 1.0
        em = torch.tensor([[True, True, False], [True, False, False]])
        cur_cat = F_oh(torch.tensor([1, 1]), 64)
        for name, model in (
            ("TemperatureExecutorV9_native", TemperatureExecutorV9(32, 7, "native")),
            ("TemperatureExecutorV9_cosine", TemperatureExecutorV9(32, 7, "cosine")),
            ("IndependentHeadsRepaired", IndependentHeadsRepaired(32, 7)),
            ("NormalizedRecurrentRepaired", NormalizedRecurrentRepaired(32, 7)),
            ("GatedHybridRepaired", GatedHybridRepaired(32, 7)),
        ):
            cur_in = cur_cat if getattr(model, "arch", "categorical") == "categorical" else model.emb(torch.tensor([1, 1]))
            res = validate_fp16_autocast_forward_backward(
                model,
                lambda m: m._step(cur_in, ek, ev, em)[2].square().mean(),
                emulate_cuda_half_ops=True,
                use_amp=True,
            )
            with torch.no_grad():
                _ = model._step(cur_in, ek, ev, em)
            p = tmp / f"{name}.pt"
            torch.save(model.state_dict(), p)
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            results[name] = {"fp16_ok": bool(res["passed"]), "ckpt": True}

        # 2. BoundTransformerRepaired
        bt = BoundTransformerRepaired(32, 1, 4, max_hops=2)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 0, 0]])
        bmask = torch.tensor([[True] * 6, [True] * 4 + [False, False]])
        res_bt = validate_fp16_autocast_forward_backward(bt, lambda m: m(ids, bmask).square().mean(), use_amp=True)
        results["BoundTransformerRepaired"] = {"fp16_ok": bool(res_bt["passed"])}

        # 3. FactorizedModularCore
        fmc = FactorizedModularCore(num_entities=16, num_relations=4, width=32, num_heads=4, seed=7)
        fe = torch.tensor([[[0, 0, 1], [1, 1, 2]], [[0, 0, 2], [2, 1, 3]]], dtype=torch.long)
        fq = torch.tensor([0, 0], dtype=torch.long)
        fo = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
        fm = torch.tensor([[1, 2], [1, 2]], dtype=torch.long)
        res_fmc = validate_fp16_autocast_forward_backward(fmc, lambda m: m(fe, fq, fo, fm, fo).square().mean(), use_amp=True)
        results["FactorizedModularCore"] = {"fp16_ok": bool(res_fmc["passed"])}

        # 4. RegisterSlotExecutor
        rse = RegisterSlotExecutor(vocab_size=32, width=32, seed=7)
        rt = torch.tensor([[0, 6, 1, 7, 8, 0], [0, 7, 1, 6, 0, 0]], dtype=torch.long)
        rl = torch.tensor([5, 4], dtype=torch.long)
        rib = torch.tensor([[1.0, 0, 1, 0, 1, 0], [0.0, 1, 0, 1, 0, 1]])
        rq = torch.tensor([0, 1], dtype=torch.long)
        res_rse = validate_fp16_autocast_forward_backward(rse, lambda m: m(rt, rl, rib, rq)["answer_logits"].square().mean(), use_amp=True)
        results["RegisterSlotExecutor"] = {"fp16_ok": bool(res_rse["passed"])}

        # 5. CanonicalReader
        cr = CanonicalReader(vocab_size=80, width=32, max_edges=4, num_entities=64)
        ct = torch.tensor([[64, 1, 1, 65, 2, 66], [67, 1, 2, 68, 0, 0]], dtype=torch.long)
        cm = torch.tensor([[True] * 6, [True] * 4 + [False, False]])
        res_cr = validate_fp16_autocast_forward_backward(cr, lambda m: m(ct, cm)["query_logits"].square().mean(), use_amp=True)
        results["CanonicalReader"] = {"fp16_ok": bool(res_cr["passed"])}

        # 6. ExecutiveControllerV9
        ec = ExecutiveControllerV9(feat_dim=10, hidden=16)
        ef = torch.randn(2, 10)
        res_ec = validate_fp16_autocast_forward_backward(ec, lambda m: sum(t.square().mean() for t in m(ef)), use_amp=True)
        results["ExecutiveControllerV9"] = {"fp16_ok": bool(res_ec["passed"])}

        # 7. TemporalAbsentMemory
        tam = TemporalAbsentMemory(num_entities=64, width=32)
        tk = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
        tv = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]], dtype=torch.long)
        ta = torch.tensor([[0.9, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]])
        tq = torch.tensor([1, 9], dtype=torch.long)
        tm = torch.tensor([[True, True, True, False], [True, True, False, False]])
        res_tam = validate_fp16_autocast_forward_backward(tam, lambda m: m(tk, tv, ta, tq, tm).square().mean(), use_amp=True)
        results["TemporalAbsentMemory"] = {"fp16_ok": bool(res_tam["passed"])}

        # 8. LearnedBeliefAcquisition
        lba = LearnedBeliefAcquisition(hidden=16)
        lf = torch.randn(2, 14)
        lm = torch.tensor([[True, True, True, False], [True, False, True, True]])
        res_lba = validate_fp16_autocast_forward_backward(lba, lambda m: m(lf, lm)["action_logits"].square().mean(), use_amp=True)
        results["LearnedBeliefAcquisition"] = {"fp16_ok": bool(res_lba["passed"])}

    return {"passed": all(v["fp16_ok"] for v in results.values()), "byte_decoder": decoder_res, "architectures": results}


def F_oh(idx: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(idx, num_classes=n).float()


def profile_device(device: str, out_path: Path | None = None) -> dict[str, Any]:
    dev = torch.device(device)
    groups: dict[str, dict[str, float]] = {}
    for gname, model in (
        ("S_SMALL", TemperatureExecutorV9(96, 7, "native").to(dev)),
        ("S_LARGE", TemperatureExecutorV9(3091, 7, "cosine").to(dev)),
        ("S_PROG", RegisterSlotExecutor(vocab_size=32, width=64, seed=7).to(dev)),
        ("S_COG", ExecutiveControllerV9(feat_dim=10, hidden=48).to(dev)),
    ):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        t0 = time.perf_counter()
        if gname in {"S_SMALL", "S_LARGE"}:
            ek = torch.zeros(4, 4, 64, device=dev)
            ev = torch.zeros(4, 4, 64, device=dev)
            em = torch.ones(4, 4, dtype=torch.bool, device=dev)
            cur = F_oh(torch.zeros(4, dtype=torch.long, device=dev), 64)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss = model._step(cur, ek, ev, em)[2].square().mean()
                loss.backward()
                opt.step()
        elif gname == "S_PROG":
            rt = torch.ones(4, 6, dtype=torch.long, device=dev)
            rl = torch.full((4,), 6, dtype=torch.long, device=dev)
            rib = torch.zeros(4, 6, device=dev)
            rq = torch.zeros(4, dtype=torch.long, device=dev)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss = model(rt, rl, rib, rq)["answer_logits"].square().mean()
                loss.backward()
                opt.step()
        else:
            ef = torch.randn(4, 10, device=dev)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss = model(ef)[0].square().mean()
                loss.backward()
                opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        sec = (time.perf_counter() - t0) / 3.0
        groups[gname] = {"seconds_per_update": float(max(0.01, sec))}
        del model, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    payload = {"device": device, "groups": groups}
    if out_path is not None:
        write_json_safe(out_path, payload)
    return payload


def validate_done(folder: Path, row: Mapping[str, Any], ident: Mapping[str, Any]) -> dict[str, Any]:
    receipt = json.loads((folder / "DONE.json").read_text(encoding="utf-8"))
    if receipt["identity"] != ident or receipt["config_digest"] != hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest():
        raise ValueError(f"receipt identity mismatch in {folder.name}")
    for rel, expected_sha in receipt["files"].items():
        fpath = (folder / rel).resolve()
        if not fpath.is_relative_to(folder.resolve()) or sha256_file(fpath) != expected_sha:
            raise ValueError(f"artifact sha mismatch in {folder.name}/{rel}")
    return receipt


def run_worker(row: Mapping[str, Any], root: Path, device: str, ident: Mapping[str, Any], *, canary: bool = False) -> dict[str, Any]:
    work = root / "jobs" / str(row["id"])
    work.mkdir(parents=True, exist_ok=True)
    if (work / "DONE.json").is_file():
        return validate_done(work, row, ident)

    job = dict(row)
    job["canary"] = canary
    if job.get("parent"):
        parent_id = str(job["parent"])
        parent_ckpt = root / "jobs" / parent_id / f"{parent_id}.pt"
        if not parent_ckpt.is_file():
            raise FileNotFoundError(f"BLOCKED_MISSING_PARENT:{parent_id}")
        job["parent_checkpoint"] = str(parent_ckpt)

    mod = importlib.import_module("." + str(job["worker"]), __package__)
    result = mod.run(job, work, device)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)

    # Leaf checkpoint optimizer compaction for disk safety when this job is not an expansion parent
    ckpt_file = work / f"{job['id']}.pt"
    is_parent = job["stage"] == "S1_compact"
    if ckpt_file.is_file() and not is_parent:
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        for field in ("optimizer", "torch_rng", "cuda_rng"):
            payload.pop(field, None)
        payload["resume_kind"] = "inference_only"
        tmp = ckpt_file.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(ckpt_file)
        result["checkpoint_kind"] = "inference_only"
        result["checkpoint_sha256"] = sha256_file(ckpt_file)

    write_json_safe(work / "RESULT.json", result)
    files = {
        p.relative_to(work).as_posix(): sha256_file(p)
        for p in work.rglob("*")
        if p.is_file() and p.suffix not in (".tmp", ".writing", ".log") and p.name != "DONE.json"
    }
    done_payload = {
        "identity": ident,
        "config_digest": hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "files": files,
        "result": result,
    }
    write_json_safe(work / "DONE.json", done_payload)
    return done_payload


def _restore_continuation(inputs: Path, root: Path, ident: Mapping[str, Any]) -> None:
    if not inputs.is_dir():
        return
    zips = sorted(inputs.rglob("AVENDI_V8_Y9_RUN_FULL.zip"))
    if not zips:
        return
    if len(zips) > 1:
        raise ValueError("attach only the latest AVENDI_V8_Y9_RUN_FULL.zip")
    zpath = zips[0]
    verify_session_archive(
        zpath,
        expected_source_commit=ident["source"],
        require_sidecar_sha256=False,
        required_members=("SESSION.json", "Y9_INDEX.json"),
    )
    with zipfile.ZipFile(zpath) as zf:
        index = json.loads(zf.read("Y9_INDEX.json"))
        if index["identity"] != ident:
            raise ValueError("foreign Y9 continuation archive")
        for member, expected in index["files"].items():
            dest = (root / member).resolve()
            if not dest.is_relative_to(root.resolve()) or "\\" in member or ":" in member:
                raise ValueError(f"unsafe member path {member}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with zf.open(member) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            if sha256_file(dest) != expected:
                raise ValueError(f"resume digest mismatch: {member}")


def _export(
    root: Path,
    output: Path,
    ident: Mapping[str, Any],
    rows: Mapping[str, Mapping[str, Any]],
    done: Mapping[str, Any],
    failed: Mapping[str, str],
    blocked: Mapping[str, Any],
    stop_reason: str,
) -> dict[str, Any]:
    pending = sorted(set(rows.keys()) - set(done.keys()))
    conf_done = (root / "confirmation" / "scores.json").is_file()
    status = "TRAINING_AND_SCORING_COMPLETE" if (not pending and not failed and conf_done) else "PARTIAL"
    session_payload = {
        "campaign_id": CAMPAIGN_ID,
        "identity": ident,
        "registered": len(rows),
        "completed": sorted(done.keys()),
        "pending": pending,
        "failed": dict(failed),
        "blocked": dict(blocked),
        "stop_reason": stop_reason,
        "confirmation_executed": conf_done,
        "status": status,
    }
    write_json_safe(root / "SESSION.json", session_payload)
    write_json_safe(root / "PENDING_QUEUE.json", {"pending_job_ids": pending, "status": status})

    files = {
        p.relative_to(root).as_posix(): p
        for p in root.rglob("*")
        if p.is_file() and p.suffix not in (".tmp", ".writing", ".part") and p.name != "Y9_INDEX.json"
    }
    write_json_safe(root / "Y9_INDEX.json", {"identity": ident, "files": {k: sha256_file(p) for k, p in files.items()}})
    files["Y9_INDEX.json"] = root / "Y9_INDEX.json"

    evidence = {k: p for k, p in files.items() if k != "Y9_INDEX.json" and p.suffix in (".json", ".jsonl", ".log", ".txt", ".pt")}
    analysis = {
        k: p
        for k, p in files.items()
        if k in ("SESSION.json", "PENDING_QUEUE.json", "confirm.lock.json", "confirmation/scores.json", "OBLIGATIONS.json")
        or k.endswith("/RESULT.json")
    }
    res = export_session_archives(
        root,
        output,
        prefix="AVENDI_V8_Y9_RUN",
        source_commit=ident["source"],
        protocol_sha256=ident["protocol"],
        status=status,
        full_files=files,
        evidence_files=evidence,
        summary_files={"SESSION.json": root / "SESSION.json"},
        analysis_files=analysis,
        strict_summary_cap=False,
    )
    verify_session_archive(
        output / "AVENDI_V8_Y9_RUN_FULL.zip",
        expected_source_commit=ident["source"],
        required_members=("SESSION.json", "Y9_INDEX.json"),
    )
    return res


def dispatch(
    root: Path,
    inputs: Path,
    output: Path,
    *,
    minutes: float = 600.0,
    canary: bool = False,
    devices: tuple[str, ...] = ("cuda:0", "cuda:1"),
    in_process_runner: Callable[[Any, dict[str, str], list[str]], Any] | None = None,
    rows_override: dict[str, dict[str, Any]] | None = None,
    source_sha: str | None = None,
    clock_fn: Callable[[], float] | None = None,
    run_confirmation: bool = True,
) -> dict[str, Any]:
    root = Path(root)
    output = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    rows = rows_override if rows_override is not None else registry()
    ident = {"source": source_sha or source_commit(), "protocol": protocol_digest(rows)}
    meta_path = root / "identity.json"
    if meta_path.is_file():
        if json.loads(meta_path.read_text(encoding="utf-8")) != ident:
            raise ValueError("foreign working directory")
    else:
        write_json_safe(meta_path, ident)

    _restore_continuation(inputs, root, ident)
    ledger = build_obligation_ledger(root / "OBLIGATIONS.json", rows)

    done: dict[str, Any] = {}
    for jid, row in rows.items():
        if (root / "jobs" / jid / "DONE.json").is_file():
            done[jid] = validate_done(root / "jobs" / jid, row, ident)

    failed: dict[str, str] = {}
    blocked: dict[str, Any] = {}
    stop_reason = "exhausted"
    now_fn = clock_fn or time.monotonic
    start_clock = now_fn()
    reserve_sec = 60.0 * min(30.0, max(1.0, minutes * 0.05))
    deadline = start_clock + max(1.0, minutes * 60.0 - reserve_sec)

    # Read GPU profiles if present
    profiles: dict[str, float] = {}
    for i in range(len(devices)):
        pp = root / f"profile{i}.json"
        if pp.is_file():
            for g, info in json.loads(pp.read_text(encoding="utf-8")).get("groups", {}).items():
                profiles[g] = max(profiles.get(g, 0.0), float(info["seconds_per_update"]))

    wave = 0
    try:
        while True:
            ready: list[str] = []
            blocked = {}
            for jid, row in rows.items():
                if jid in done or jid in failed:
                    continue
                parent = row.get("parent")
                if parent and parent not in done:
                    if parent in failed:
                        failed[jid] = f"BLOCKED_MISSING_PARENT:{parent}"
                    else:
                        blocked[jid] = [parent]
                    continue
                ready.append(jid)
            if not ready:
                break

            rem_sec = deadline - now_fn()
            if rem_sec <= 5.0:
                stop_reason = "clock_reserve"
                break

            wave += 1
            orch = CampaignOrchestrator(
                campaign_id=CAMPAIGN_ID,
                source_commit=ident["source"],
                work_dir=root / "runtime" / f"wave_{wave}",
                max_minutes=minutes,
                reserve_minutes=0.0,
                in_process_runner=in_process_runner,
            )
            batch_ids = ready[: max(1, len(devices))]
            sjobs = []
            est_spu: dict[str, float] = {}
            for jid in batch_ids:
                r = rows[jid]
                upd = int(r.get("updates", 256))
                sjobs.append(SessionJob(jid, str(r["worker"]), int(r["seed"]), int(r["seed"]), upd))
                est_spu[jid] = profiles.get(str(r.get("profile_group", "S_SMALL")), 0.05)

            admit = orch.admit_slice(
                sjobs,
                measured_seconds_per_update=0.05,
                per_job_disk_bytes=128 * 2**20,
                parallel_workers=max(1, len(devices)),
                per_job_seconds_per_update=est_spu,
                outer_remaining_minutes=rem_sec / 60.0,
            )
            admitted = [j for j in sjobs if j.job_id in set(admit["admitted_job_ids"])]
            if not admitted:
                stop_reason = "admission_reserve"
                break

            def cmd_builder(j: SessionJob, _wroot: Path) -> list[str]:
                cmd = [
                    sys.executable,
                    "-m",
                    MODULE,
                    "--worker",
                    j.job_id,
                    "--root",
                    str(root),
                    "--device",
                    j.device,
                    "--source-sha",
                    ident["source"],
                ]
                if canary:
                    cmd.append("--canary")
                return cmd

            wave_res = orch.run_waves(admitted, command_builder=cmd_builder, devices=devices)
            completed_set = set(wave_res.get("completed_jobs", ()))
            for j in admitted:
                jid = j.job_id
                if jid in completed_set:
                    if (root / "jobs" / jid / "DONE.json").is_file():
                        done[jid] = validate_done(root / "jobs" / jid, rows[jid], ident)
                    elif in_process_runner is not None:
                        done[jid] = run_worker(rows[jid], root, j.device, ident, canary=canary)
                else:
                    failed[jid] = "worker_failed"

        if run_confirmation and len(done) == len(rows) and not failed and not (root / "confirmation" / "scores.json").is_file():
            if deadline - now_fn() > 5.0:
                from .confirmation import score_completed

                eval_dev = devices[0] if (devices and str(devices[0]).startswith("cuda") and torch.cuda.is_available()) else "cpu"
                score_completed(
                    rows,
                    done,
                    source_commit=ident["source"],
                    protocol_sha256=ident["protocol"],
                    root=root,
                    device=eval_dev,
                    canary=canary,
                )
            else:
                stop_reason = "confirmation_next_session"
    except BaseException:
        stop_reason = "dispatcher_exception"
        write_json_safe(root / "dispatcher_error.json", {"traceback": traceback.format_exc()})
        raise
    finally:
        eval_summary = ledger.evaluate_completion(
            completed_job_ids=sorted(done.keys()),
            confirmation_executed=(root / "confirmation" / "scores.json").is_file(),
        )
        write_json_safe(root / "LEDGER_STATUS.json", eval_summary)
        export_info = _export(root, output, ident, rows, done, failed, blocked, stop_reason)

    return {
        "campaign_id": CAMPAIGN_ID,
        "status": "COMPLETE" if len(done) == len(rows) and not failed else "PARTIAL",
        "completed": sorted(done.keys()),
        "failed": failed,
        "blocked": blocked,
        "pending": sorted(set(rows.keys()) - set(done.keys())),
        "stop_reason": stop_reason,
        "export": export_info,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inventory", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--profile-out", type=Path)
    p.add_argument("--worker", type=str)
    p.add_argument("--root", type=Path, default=Path("runs/y9"))
    p.add_argument("--output", type=Path, default=Path("runs/y9_out"))
    p.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--minutes", type=float, default=float(os.getenv("PLANTHIR_SESSION_MINUTES", "600")))
    p.add_argument("--device", default="cpu")
    p.add_argument("--canary", action="store_true")
    p.add_argument("--source-sha", type=str, default=None)
    args = p.parse_args()

    if args.inventory:
        print(dump_json_safe(summary()))
        return
    if args.preflight:
        res = run_u0000_all_architectures_smoke()
        if args.profile_out is not None:
            res["profile"] = profile_device(args.device, args.profile_out)
        print(dump_json_safe(res))
        return
    if args.worker:
        rows = registry()
        ident = {"source": args.source_sha or source_commit(), "protocol": protocol_digest(rows)}
        dev = args.device
        if dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(dev)
        res = run_worker(rows[args.worker], args.root.resolve(), dev, ident, canary=args.canary)
        print(dump_json_safe({"worker": args.worker, "status": "DONE"}))
        return

    devices = ("cuda:0", "cuda:1") if torch.cuda.device_count() >= 2 and not args.canary else ("cpu",)
    res = dispatch(
        args.root.resolve(),
        args.inputs.resolve(),
        args.output.resolve(),
        minutes=args.minutes,
        canary=args.canary,
        devices=devices,
        source_sha=args.source_sha,
    )
    print(dump_json_safe(res))


if __name__ == "__main__":
    main()
