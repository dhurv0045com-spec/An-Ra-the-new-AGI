from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from anra_v5.palantiri import CampaignOrchestrator, GenericExperimentTrainer, GenericTrainRecipe
from experiments.avendi_y6 import module as y6_mod
from experiments.avendi_y6 import plan as y6_plan
from experiments.avendi_y6 import verify as y6_verify
from experiments.avendi_y6.models import AvendiY6HaltingExecutor, executor_loss
from experiments.avendi_y6.tasks import build_executor_episodes


def _save_dummy_ckpt(weights_root: Path, job_id: str, source: str, updates: int = 1) -> str:
    mod = torch.nn.Linear(4, 2)
    rec = GenericTrainRecipe(seed=7, total_updates=updates, batch_size=1, micro_batch_size=1, lr=1e-2, objective="ce", precision="fp32")
    tr = GenericExperimentTrainer(
        backend_id="avendi_y6",
        model=mod,
        model_spec=SimpleNamespace(architecture="Dummy"),
        recipe=rec,
        loss_fn=lambda m, b, _: m(torch.ones((len(b), 4))).sum(),
        items=list(range(max(1, updates))),
        order_seed=7,
        data_provenance={"dummy": job_id},
        source_commit=source,
        root=weights_root,
        lineage=job_id,
        device="cpu",
        cpu_canary=True,
        max_cpu_updates=8,
    )
    for _ in range(updates):
        tr.step()
    return tr.save(prune_old=False)


def test_registry_60_job_dag_and_peer_seeds() -> None:
    jobs = y6_plan.registry()
    assert len(jobs) == 60
    assert y6_plan.SEEDS == (7, 19, 41)
    by_stage: dict[str, int] = {}
    for j in jobs.values():
        by_stage[j["stage"]] = by_stage.get(j["stage"], 0) + 1
        for dep in j["depends"]:
            assert dep in jobs, f"missing dependency {dep}"
    assert by_stage == {
        "Y55-C": 12,
        "Y55-Bridge": 3,
        "Y6-R": 9,
        "Y55-F": 9,
        "Y6-X": 12,
        "Y6-U": 15,
    }


def test_global_confirm_lock_embargo_and_tamper_rejection(tmp_path: Path) -> None:
    jobs = {k: v for k, v in list(y6_plan.registry().items())[:2]}
    source = "d" * 40
    protocol = "proto123"
    split_hashes = y6_plan.split_design_hashes(jobs)

    # Incomplete dev must refuse to seal confirmation lock
    assert y6_mod.seal_global_confirmation(tmp_path, jobs, {}, source, protocol, split_hashes, canary=True) is None

    # Save valid checkpoints for both jobs and seal
    dev_rows = {}
    for jid, j in jobs.items():
        sha = _save_dummy_ckpt(tmp_path / "weights", jid, source, updates=1)
        dev_rows[jid] = {
            "job": j,
            "source": source,
            "protocol": protocol,
            "split": "dev",
            "result": {"status": "COMPLETE"},
            "status": "COMPLETE",
            "weights": {"updates": 1, "checkpoint_sha256": sha},
            "seconds": 0.1,
            "canary": True,
        }
    lock = y6_mod.seal_global_confirmation(tmp_path, jobs, dev_rows, source, protocol, split_hashes, canary=True)
    assert lock is not None
    assert lock["authorized"] is True
    assert set(lock["eligible"]) == set(jobs)

    # Tampering checkpoint SHA in CONFIRM_LOCK.json (even if envelope re-hashed) must fail closed
    lp = tmp_path / "CONFIRM_LOCK.json"
    tampered = json.loads(lp.read_text(encoding="utf-8"))
    first_jid = next(iter(jobs))
    tampered["content"]["checkpoint_shas"][first_jid] = "0" * 64
    tampered["sha256"] = y6_plan.canonical_digest(tampered["content"])
    lp.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="CONFIRM_LOCK_SELECTION_OR_WEIGHTS_MISMATCH"):
        y6_mod.seal_global_confirmation(tmp_path, jobs, dev_rows, source, protocol, split_hashes, canary=True)


def test_mocked_dual_gpu_60_job_dispatch_and_evidence_rescore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = y6_plan.registry()
    source = "c" * 40
    protocol = y6_mod.digest(y6_plan.registry_manifest(jobs))
    devices_seen: list[str] = []
    ran_calls: list[tuple[str, str]] = []

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(y6_mod.subprocess, "check_output", lambda *a, **kw: "")
    monkeypatch.setattr(y6_mod, "checks", lambda: {"ok": True})

    def fake_run_waves(self, session_jobs, command_builder, *, devices=None, max_workers=1, env_overrides=None):
        outs = []
        for sj in session_jobs:
            cmd = command_builder(sj, Path(self.work_dir))
            dev_arg = cmd[cmd.index("--device") + 1]
            split_arg = cmd[cmd.index("--split") + 1]
            devices_seen.append(dev_arg)
            ran_calls.append((split_arg, sj.job_id))

            job = jobs[sj.job_id]
            w_meta = None
            status = "BLOCKED" if job["stage"] == "Y55-Bridge" else "COMPLETE"
            if split_arg == "dev" and status == "COMPLETE":
                sha = _save_dummy_ckpt(tmp_path / "w" / "weights", sj.job_id, source, updates=1)
                w_meta = {"updates": 1, "checkpoint_sha256": sha}
            elif split_arg == "confirm" and status == "COMPLETE":
                dev_rc = y6_mod.read(y6_mod.receipt(tmp_path / "w", "dev", sj.job_id))
                w_meta = dev_rc["weights"]

            res = {
                "status": status,
                "primary": {
                    "correct": 2,
                    "denominator": 2,
                    "accuracy": 1.0,
                    "family_correct": 2,
                    "families": 2,
                    "family_rate": 1.0,
                    "predictions": [
                        {"id": f"{sj.job_id}-0", "family_id": "f0", "correct": True},
                        {"id": f"{sj.job_id}-1", "family_id": "f1", "correct": True},
                    ],
                },
            }
            y6_mod.publish(
                y6_mod.receipt(tmp_path / "w", split_arg, sj.job_id),
                {
                    "job": job,
                    "source": source,
                    "protocol": protocol,
                    "split": split_arg,
                    "result": res,
                    "status": status,
                    "weights": w_meta,
                    "seconds": 0.05,
                    "canary": False,
                },
            )
            outs.append(SimpleNamespace(job_id=sj.job_id, ok=True, returncode=0))
        return outs

    monkeypatch.setattr(CampaignOrchestrator, "run_waves", fake_run_waves)

    args = argparse.Namespace(
        work_root=str(tmp_path / "w"),
        output=str(tmp_path / "o"),
        resume=None,
        minutes=660,
        canary=False,
        inputs=str(tmp_path / "no_inputs"),
    )
    rc = y6_mod.execute(args, jobs, source, protocol)
    assert rc == 0
    assert "cuda:0" in devices_seen and "cuda:1" in devices_seen
    # 60 dev jobs + 57 confirm jobs (3 diagnostic Y55-Bridge jobs do not enter confirm)
    assert sum(1 for sp, _ in ran_calls if sp == "dev") == 60
    assert sum(1 for sp, _ in ran_calls if sp == "confirm") == 57
    assert (tmp_path / "w" / "CONFIRM_LOCK.json").exists()

    ev_zip = tmp_path / "o" / "AVENDI_Y6_EVIDENCE.zip"
    assert ev_zip.exists()
    with ZipFile(ev_zip) as zf:
        names = zf.namelist()
        assert not any(n.startswith("weights/") or n.endswith("optimizer.bin") for n in names)
    resc = y6_verify.rescore_y6_evidence(ev_zip)
    assert resc["verified"] is True
    assert resc["rescored_count"] >= 57

    # Tampered confirm receipt must fail closed
    bad_zip = tmp_path / "o" / "TAMPERED_RECEIPT.zip"
    with ZipFile(ev_zip, "r") as zin, ZipFile(bad_zip, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "confirm/Y6-R-procedural-s7.json":
                obj = json.loads(data.decode("utf-8"))
                obj["content"]["result"]["primary"]["family_rate"] = 0.0
                obj["content"]["result"]["primary"]["family_correct"] = 0
                data = json.dumps(obj).encode("utf-8")
            zout.writestr(item, data)
    resc_bad = y6_verify.rescore_y6_evidence(bad_zip, strict=False)
    assert resc_bad["verified"] is False
    with pytest.raises(ValueError, match="Y6_EVIDENCE_RESCORE_FAILED"):
        y6_verify.rescore_y6_evidence(bad_zip, strict=True)


def test_crash_point_mid_update_resume_weight_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = build_executor_episodes(7, 2, "train")[:4]
    batches = [[0, 1], [2, 3]]
    job = {"id": "crash_job", "stage": "Y6-X", "arm": "cat_halt", "seed": 7, "updates": 2, "depends": ()}

    source = "a" * 40
    root_ref = tmp_path / "ref"
    ctx_ref = y6_mod.Context(root_ref, job, "dev", "cpu", True, [tmp_path], source)
    m_ref = AvendiY6HaltingExecutor("categorical", width=32, seed=7)
    ctx_ref.train(m_ref, items, batches, lambda m, b: executor_loss(m, b), 1e-3)
    ref_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}

    root_res = tmp_path / "res"
    monkeypatch.setenv("AVENDI_Y6_CRASH_POINT", "crash_job:1")
    ctx_c1 = y6_mod.Context(root_res, job, "dev", "cpu", True, [tmp_path], source)
    m_c1 = AvendiY6HaltingExecutor("categorical", width=32, seed=7)
    with pytest.raises(RuntimeError, match="injected crash at crash_job:1"):
        ctx_c1.train(m_c1, items, batches, lambda m, b: executor_loss(m, b), 1e-3)

    monkeypatch.delenv("AVENDI_Y6_CRASH_POINT", raising=False)
    ctx_c2 = y6_mod.Context(root_res, job, "dev", "cpu", True, [tmp_path], source)
    m_c2 = AvendiY6HaltingExecutor("categorical", width=32, seed=7)
    ctx_c2.train(m_c2, items, batches, lambda m, b: executor_loss(m, b), 1e-3)
    for k, v in ref_sd.items():
        assert torch.allclose(m_c2.state_dict()[k], v, atol=1e-6), f"weight mismatch on {k}"


def test_post_lock_crash_resumes_only_missing_confirm_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    all_jobs = y6_plan.registry()
    jobs = {k: all_jobs[k] for k in ("Y6-R-procedural-s7", "Y6-R-fixed3-s7")}
    source = "b" * 40
    protocol = y6_mod.digest(y6_plan.registry_manifest(jobs))
    calls: list[tuple[str, str]] = []
    crash_once = {"armed": True}

    def fake_run_waves(self, session_jobs, command_builder, *, devices=None, max_workers=1, env_overrides=None):
        outs = []
        for sj in session_jobs:
            cmd = command_builder(sj, Path(self.work_dir))
            split_arg = cmd[cmd.index("--split") + 1]
            calls.append((split_arg, sj.job_id))
            if split_arg == "confirm" and crash_once["armed"] and sj.job_id == "Y6-R-fixed3-s7":
                crash_once["armed"] = False
                outs.append(SimpleNamespace(job_id=sj.job_id, ok=False, returncode=1))
                continue
            job = jobs[sj.job_id]
            if split_arg == "dev":
                sha = _save_dummy_ckpt(tmp_path / "w" / "weights", sj.job_id, source, updates=1)
                w_meta = {"updates": 1, "checkpoint_sha256": sha}
            else:
                w_meta = y6_mod.read(y6_mod.receipt(tmp_path / "w", "dev", sj.job_id))["weights"]
            y6_mod.publish(
                y6_mod.receipt(tmp_path / "w", split_arg, sj.job_id),
                {
                    "job": job,
                    "source": source,
                    "protocol": protocol,
                    "split": split_arg,
                    "result": {
                        "status": "COMPLETE",
                        "primary": {
                            "correct": 2,
                            "denominator": 2,
                            "accuracy": 1.0,
                            "family_correct": 1,
                            "families": 1,
                            "family_rate": 1.0,
                            "predictions": [{"id": "0", "family_id": "f0", "correct": True}],
                        },
                    },
                    "status": "COMPLETE",
                    "weights": w_meta,
                    "seconds": 0.02,
                    "canary": True,
                },
            )
            outs.append(SimpleNamespace(job_id=sj.job_id, ok=True, returncode=0))
        return outs

    monkeypatch.setattr(CampaignOrchestrator, "run_waves", fake_run_waves)
    args = argparse.Namespace(work_root=str(tmp_path / "w"), output=str(tmp_path / "o"), resume=None, minutes=15, canary=True, inputs=str(tmp_path))

    rc1 = y6_mod.execute(args, jobs, source, protocol)
    assert rc1 == 1
    assert (tmp_path / "w" / "CONFIRM_LOCK.json").exists()

    calls_before_resume = list(calls)
    rc2 = y6_mod.execute(args, jobs, source, protocol)
    assert rc2 == 0
    new_calls = calls[len(calls_before_resume) :]
    assert new_calls == [("confirm", "Y6-R-fixed3-s7")]
