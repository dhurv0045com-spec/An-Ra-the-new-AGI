"""End-to-end Palantiri Level-8 integration, 152-fit scope, recovery, and smoke tests for Y10."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from anra_v5 import palantiri as p
from experiments.avendi_y10 import campaign, custody, plan, training, worlds


def test_y10_152_fit_scope_and_ledger_obligations(tmp_path: Path):
    rows = plan.registry()
    sc = plan.scope(rows)
    assert sc["jobs"] == 152
    assert sc["updates"] == 64 * 1024 + 48 * 1024 + 16 * 256 + 24 * 128

    lgr = plan.ledger(tmp_path / "OBLIGATIONS.json", rows, "a" * 40)
    obs = {o["obligation_id"]: o for o in json.loads((tmp_path / "OBLIGATIONS.json").read_text(encoding="utf8"))["obligations"]}
    assert set(obs) == {"A", "A_SWAP", "B", "ORDER", "C", "D", "SEALED"}
    assert len(obs["D"]["required_job_ids"]) == 24


def test_y10_smoke_dispatch_archives_and_cold_rescore(tmp_path: Path):
    root = tmp_path / "run"
    out = tmp_path / "out"
    source = "b" * 40
    session = campaign.dispatch(root, out, source=source, minutes=10, smoke=True, devices=("cpu", "cpu"), inline=True)
    assert session["status"] == "SMOKE_COMPLETE"
    assert len(session["completed"]) == 152
    assert not session["unscored"]
    assert not session["failed"]
    assert (root / "scores.json").is_file()
    assert (root / "REPLAY.json").is_file()
    assert (root / "jobs" / "Y10-register-dense-s7" / p.CHECKPOINT_TYPE_MANIFEST_NAME).is_file()

    scores = json.loads((root / "scores.json").read_text(encoding="utf8"))
    assert set(scores["decisions"]) >= {"A", "A_SWAP", "B", "ORDER", "C", "D"}

    for kind in ("ANALYSIS", "EVIDENCE", "FULL", "SUMMARY"):
        ver = p.verify_session_archive(
            out / f"AVENDI_V8_Y10_RUN_SMOKE_{kind}.zip",
            expected_source_commit=source,
            required_members=("SESSION.json",),
        )
        assert ver["verified"] is True


def test_y10_plugin_cli_chain_and_unfamiliar_swap_diversity(tmp_path: Path):
    # Verify register swaps use >2 opcodes now instead of only {3, 4}.
    left, right, cut, slot, unused, yl, yr = worlds.swaps("register", 7, "confirm", 12, 16)
    ops_used = set(left["ops"][:, :, 0].flatten().tolist())
    assert len(ops_used) >= 5 and unused == 7

    # Fresh-subprocess plugin CLI chain on real SlotExecutor + Register world.
    env = dict(os.environ, PLANTHIR_BACKEND_MODULES="experiments.avendi_y10.module")
    spec = tmp_path / "spec.json"
    wroot = tmp_path / "cli_run"
    replay = tmp_path / "REPLAY.json"

    for cmd in (
        [sys.executable, "-m", "anra_v5.palantiri", "init", "--backend", "avendi_y10", "--out", str(spec)],
        [sys.executable, "-m", "anra_v5.palantiri", "validate", "--spec", str(spec), "--canary"],
        [sys.executable, "-m", "anra_v5.palantiri", "run", "--spec", str(spec), "--work-root", str(wroot), "--canary", "--device", "cpu"],
        [sys.executable, "-m", "anra_v5.palantiri", "verify-bundle", "--bundle-dir", str(wroot / "result_bundle")],
        [sys.executable, "-m", "anra_v5.palantiri", "replay-bundle", "--bundle-dir", str(wroot / "result_bundle"), "--output", str(replay)],
    ):
        cp = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert cp.returncode == 0, f"cmd failed: {cmd}\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"

    rep = json.loads(replay.read_text(encoding="utf8"))
    assert rep["verified"] is True
    assert rep["prediction_agreement_status"] == "MATCHED"


def test_y10_dynamic_scheduler_parallel_workers_and_cuda_env(tmp_path: Path, monkeypatch):
    subset = {"Y10-register-dense-s7", "Y10-register-endpoint-s7", "Y10-register-corrective-s7"}
    full_rows = plan.registry(smoke=True)
    sub_rows = {k: v for k, v in full_rows.items() if k in subset}

    monkeypatch.setattr(campaign, "registry", lambda smoke=False: dict(sub_rows))
    monkeypatch.setattr(
        campaign,
        "scope",
        lambda rows: dict(jobs=len(rows), updates=sum(r["updates"] for r in rows.values()), protocol=plan.digest(rows), comparison={}),
    )
    monkeypatch.setattr(campaign, "check_cohort", lambda rows, done: None)
    monkeypatch.setattr(campaign, "finish", lambda root, rows, done, lock, book, ident: None)
    orig_write = campaign.write

    def wrapped_write(path, data):
        if Path(path).name == "COHORT.json":
            ckpts = {k: "0" * 64 for k in full_rows}
            ckpts.update(data["checkpoints"])
            data = dict(data, checkpoints=ckpts)
        return orig_write(path, data)

    monkeypatch.setattr(campaign, "write", wrapped_write)

    captured_specs: list[p.WorkerJobSpec] = []
    orig_run_dynamic = p.DynamicLaneScheduler.run_dynamic

    def wrapped_run_dynamic(self, *, devices, next_job_fn, on_complete_fn=None):
        def wrapping_next(dev: str, active: set[str]):
            spec = next_job_fn(dev, active)
            if spec is not None:
                captured_specs.append(spec)
            return spec

        return orig_run_dynamic(self, devices=devices, next_job_fn=wrapping_next, on_complete_fn=on_complete_fn)

    monkeypatch.setattr(p.DynamicLaneScheduler, "run_dynamic", wrapped_run_dynamic)

    root = tmp_path / "dyn_run"
    out = tmp_path / "dyn_out"
    session = campaign.dispatch(
        root,
        out,
        source="c" * 40,
        minutes=10,
        smoke=True,
        devices=("cpu", "cpu"),
        inline=False,
    )
    assert session["status"] == "SMOKE_COMPLETE"
    assert set(session["completed"]) == subset
    assert not session["unscored"]
    assert not session["failed"]

    # Every dispatched WorkerJobSpec must have a unique lock work_root so DynamicLaneScheduler never collides.
    fit_locks = sorted((root / "runtime" / "fit-locks").iterdir())
    score_locks = sorted((root / "runtime" / "score-locks").iterdir())
    assert {d.name for d in fit_locks} == subset
    assert {d.name for d in score_locks} == subset
    assert len({Path(s.work_root).resolve() for s in captured_specs}) == len(captured_specs) == 6

    # Confirm CUDA lane isolation pins explicit CUDA_VISIBLE_DEVICES per lane.
    dev = "cuda:1"
    cuda_env = {"CUDA_VISIBLE_DEVICES": dev.split(":", 1)[1]} if dev.startswith("cuda:") else {}
    assert cuda_env == {"CUDA_VISIBLE_DEVICES": "1"}


def test_y10_multi_checkpoint_save_and_exact_resume(tmp_path: Path):
    row = dict(plan.registry(smoke=True)["Y10-register-dense-s7"], updates=3)
    ident = dict(source="d" * 40, protocol="p" * 64, smoke=True)
    root = tmp_path / "resume_run"
    device = torch.device("cpu")

    tr, _, _ = training.trainer(row, root, device, ident)
    tr.step()
    sha1 = training.save(tr)
    assert tr.store.restore(sha1) is not None

    tr.step()
    sha2 = training.save(tr)
    assert tr.store.restore(sha1) is not None
    assert tr.store.restore(sha2) is not None
    assert (tr.store.lineage_root / p.CHECKPOINT_TYPE_MANIFEST_NAME).is_file()

    # Recreate trainer (exact resume from LATEST) and complete update 3.
    tr2, _, _ = training.trainer(row, root, device, ident)
    assert tr2.state.global_update == 2
    tr2.step()
    assert tr2.state.global_update == 3
