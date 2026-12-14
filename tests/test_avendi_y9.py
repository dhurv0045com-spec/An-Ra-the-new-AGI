"""Comprehensive CPU scientific, custody, recovery, and dual-GPU dispatch suite for Avendi V8-Y9."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from anra_v5.palantiri import (
    ConfirmLock,
    canonical_graph_isomorphism_hash,
    validate_paired_arm_records_preflight,
    verify_session_archive,
    verify_split_disjointness,
)
from experiments.avendi_y9 import capacity, cognition, continual, growth, module as y9_module, plan, programs, scaling
from experiments.avendi_y9.campaign import (
    _restore_continuation,
    dispatch,
    protocol_digest,
    run_u0000_all_architectures_smoke,
    run_worker,
    sha256_file,
    validate_done,
)
from experiments.avendi_y9.confirmation import score_completed
from experiments.avendi_y9.models import FactorizedModularCore, TemperatureExecutorV9, TemporalAbsentMemory, expand_modular_fmc
from experiments.avendi_y9.verify import build_y9_notebook, verify_y9_evidence


def test_y9_registry_and_obligations():
    rows = plan.registry()
    assert len(rows) == 207
    assert len(set(rows.keys())) == 207
    with tempfile.TemporaryDirectory() as td:
        ledger = plan.build_obligation_ledger(Path(td) / "OBLIGATIONS.json", rows)
        ev = ledger.evaluate_completion(completed_job_ids=[], confirmation_executed=False)
        assert ev["scientifically_complete"] is False
        assert ev["training_complete"] is False
        # Paired arm preflight across all 207 jobs with distinct size/stage arm identifiers
        records = [
            {
                "arm_id": f"{r['stage']}:{r['arm']}:w{r.get('width', '')}",
                "stage": r["stage"],
                "init_seed": r["seed"],
                "order_seed": r["seed"],
            }
            for r in rows.values()
        ]
        preflight = validate_paired_arm_records_preflight(records, fail_on_collision=True)
        assert preflight["passed"] is True


def test_s4_programs_interpreters_and_shortcut_bounds():
    for panel in ("dev", "test"):
        rows = programs.generate_program_families(17, 48, min_ops=4, max_ops=7, panel=panel)
        assert len(rows) == 48 * 4
        for row in rows:
            fwd, _ = programs.interpret(row["registers"], row["operations"], row["query"])
            bwd = programs.backward_solve(row["registers"], row["operations"], row["query"])
            assert fwd == bwd == row["expected"]
        sc = programs.evaluate_shortcuts(rows)
        for name, score in sc.items():
            assert score <= 0.35, f"Shortcut {name} exceeded 0.35 bound on {panel}: {score}"


def test_s3_exact_function_preserving_growth_and_new_gradients():
    torch.manual_seed(7)
    small = FactorizedModularCore(num_entities=128, num_relations=16, width=64, num_heads=4, seed=7)
    large = FactorizedModularCore(num_entities=128, num_relations=16, width=128, num_heads=8, seed=7)
    cases = capacity.branching_family(np.random.default_rng(7), 32, 6, 3, require_branch=False)
    e, q, o, m, alt_o, y = capacity.branch_tensor_batch(cases, torch.device("cpu"))
    with torch.no_grad():
        pre = small(e, q, o, m, alt_o).clone()
    expand_modular_fmc(small, large)
    with torch.no_grad():
        post = large(e, q, o, m, alt_o)
    assert float((pre - post).abs().max()) < 1e-5

    # Verify new capacity receives nonzero gradients on Stage-B branching tasks
    b_cases = capacity.branching_family(np.random.default_rng(19), 32, 10, 5, require_branch=True)
    be, bq, bo, bm, balt, by = capacity.branch_tensor_batch(b_cases, torch.device("cpu"))
    large.train()
    loss = F.nll_loss(large(be, bq, bo, bm, balt).clamp_min(1e-30).log(), by)
    loss.backward()
    assert large.router.weight.grad is not None and float(large.router.weight.grad.abs().sum()) > 0.0
    assert large.cond_proj.weight.grad is not None and float(large.cond_proj.weight.grad.abs().sum()) > 0.0


def test_s2_deconfounded_curriculum_exact_multiset_match():
    staged = capacity.curriculum_schedule(7, 512, "staged_curriculum")
    shuffled = capacity.curriculum_schedule(7, 512, "shuffled_curriculum")
    assert len(staged) == len(shuffled) == 512
    assert Counter(staged) == Counter(shuffled)
    assert staged != shuffled


def test_s6_absent_memory_and_bellman_dp():
    rng = np.random.default_rng(7)
    k_t, v_t, a_t, q_t, m_t, y_t, ops = cognition._memory_batch(rng, 8, 10, torch.device("cpu"))
    for op, y in zip(ops, y_t.tolist()):
        if op == "erase_relevant":
            assert y == TemporalAbsentMemory.ABSENT_ID == 64
        else:
            assert 0 <= y < 64
    # Bellman DP check
    prior = np.array([0.4, 0.3, 0.2, 0.1])
    mats = cognition.channels(np.array([0.85, 0.75, 0.65]))
    costs = np.array([0.05, 0.08, 0.12])
    dp = cognition.solve_exact_acquisition_bellman(prior, mats, costs, horizon=2)
    assert dp["dp_value"] >= 0.4 and dp["exact_q_max"] >= 0.4


def test_split_disjointness_production_quota_and_planted_leak():
    ds = y9_module.build_y9_dataset({"seed": 7, "train_families": 16, "eval_families": 16}, cpu_canary=False)
    res = verify_split_disjointness(
        {
            "train": ds["train_worlds"],
            "dev": ds["eval_worlds"],
            "confirm": ds["multihop_worlds"],
            "transfer": ds["probe_train_worlds"],
        },
        structural_hash_fn=lambda w: canonical_graph_isomorphism_hash(w["live_rows"]),
        min_per_family=8,
    )
    assert res["passed"] is True

    # Planted leak must fail closed
    leaked_dev = list(ds["eval_worlds"])
    leaked_dev[0] = dict(ds["train_worlds"][0], family="leaked_fam")
    with pytest.raises(ValueError, match="SPLIT_DISJOINTNESS_VIOLATION"):
        verify_split_disjointness(
            {"train": ds["train_worlds"], "dev": leaked_dev},
            structural_hash_fn=lambda w: canonical_graph_isomorphism_hash(w["live_rows"]),
            min_per_family=8,
        )


def test_batched_vs_serial_eval_parity():
    torch.manual_seed(7)
    fmc = FactorizedModularCore(num_entities=32, num_relations=8, width=32, num_heads=4, seed=7)
    fmc.eval()
    cases = capacity.branching_family(np.random.default_rng(7), 32, 8, 4, require_branch=True)
    e, q, o, m, alt_o, _ = capacity.branch_tensor_batch(cases, torch.device("cpu"))
    with torch.no_grad():
        batched = fmc(e, q, o, m, alt_o)
        serial = torch.cat([fmc(e[i : i + 1], q[i : i + 1], o[i : i + 1], m[i : i + 1], alt_o[i : i + 1]) for i in range(len(cases))], dim=0)
    torch.testing.assert_close(batched, serial, atol=1e-4, rtol=1e-4)


def test_u0000_all_architectures_fp16_and_0xB5_decode():
    smoke = run_u0000_all_architectures_smoke()
    assert smoke["passed"] is True
    assert len(smoke["architectures"]) == 12
    assert smoke["byte_decoder"]["passed"] is True


def test_all_six_worker_modules_canary():
    rows = plan.registry()
    sample_ids = [
        "S1-S1_compact-native-w96-s7",
        "S1-S1_expansion-expanded_unfrozen-w96-s7",
        "S2-useful-fmc_small-w96-s7",
        "S3-expanded_replay_consolidation-s7",
        "S4-slot_corrective-s7",
        "S5-continual-expanded_modular_replay-s7",
        "S6-memory_absent_recency-s7",
    ]
    ident = {"source": "test_sha", "protocol": protocol_digest(rows)}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for jid in sample_ids:
            receipt = run_worker(rows[jid], root, "cpu", ident, canary=True)
            assert receipt["result"]["status"] == "COMPLETED"
            assert (root / "jobs" / jid / "DONE.json").is_file()


def test_full_207_job_mocked_dual_gpu_dispatch_deferral_resume_and_confirm_guard():
    rows = plan.registry()
    ident_proto = protocol_digest(rows)
    mock_sha = "a" * 40
    seen_jobs: list[str] = []
    seen_devices: set[str] = set()
    clock_ticks = [0.0]

    def fake_clock() -> float:
        clock_ticks[0] += 0.25
        return clock_ticks[0]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "work"
        out = Path(td) / "out"

        def mock_runner(job, env, cmd):
            jid = cmd[cmd.index("--worker") + 1]
            dev = str(env.get("PLANTHIR_ASSIGNED_DEVICE", getattr(job, "device", "cuda:0")))
            target_root = Path(cmd[cmd.index("--root") + 1])
            seen_jobs.append(jid)
            seen_devices.add(dev)
            wdir = target_root / "jobs" / jid
            wdir.mkdir(parents=True, exist_ok=True)
            ckpt = wdir / f"{jid}.pt"
            ckpt.write_bytes(b"mock_pt")
            res = {"id": jid, "status": "COMPLETED", "seed": rows[jid]["seed"]}
            (wdir / "RESULT.json").write_text(json.dumps(res), encoding="utf-8")
            files = {
                p.relative_to(wdir).as_posix(): sha256_file(p)
                for p in wdir.rglob("*")
                if p.is_file() and p.name != "DONE.json"
            }
            done = {
                "identity": {"source": mock_sha, "protocol": ident_proto},
                "config_digest": hashlib.sha256(json.dumps(rows[jid], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "files": files,
                "result": res,
            }
            (wdir / "DONE.json").write_text(json.dumps(done), encoding="utf-8")
            return 0

        # Session 1: tight clock triggers PARTIAL deferral + PENDING_QUEUE.json + ConfirmLock refusal
        res1 = dispatch(
            root,
            Path(td) / "no_inputs",
            out,
            minutes=0.25,
            canary=True,
            devices=("cuda:0", "cuda:1"),
            in_process_runner=mock_runner,
            source_sha=mock_sha,
            clock_fn=fake_clock,
            run_confirmation=False,
        )
        assert res1["status"] == "PARTIAL"
        assert res1["stop_reason"] == "clock_reserve"
        assert len(res1["pending"]) > 0
        assert (root / "PENDING_QUEUE.json").is_file()
        assert not (root / "confirmation" / "scores.json").is_file()

        # Verify ConfirmLock strictly refuses unlock on partial set
        lock = ConfirmLock(root / "confirm.lock.json")
        lock.seal(sorted(rows.keys()), protocol_sha256=ident_proto, source_commit=mock_sha)
        assert lock.unlock_if_ready(res1["completed"])["unlocked"] is False

        # Session 2: copy AVENDI_V8_Y9_RUN_FULL.zip to fresh resume dir and complete all 207 jobs
        resume_in = Path(td) / "resume_in"
        resume_in.mkdir()
        (out / "AVENDI_V8_Y9_RUN_FULL.zip").replace(resume_in / "AVENDI_V8_Y9_RUN_FULL.zip")
        root2 = Path(td) / "work2"
        out2 = Path(td) / "out2"
        clock_ticks2 = [0.0]
        res2 = dispatch(
            root2,
            resume_in,
            out2,
            minutes=600.0,
            canary=True,
            devices=("cuda:0", "cuda:1"),
            in_process_runner=mock_runner,
            source_sha=mock_sha,
            clock_fn=lambda: clock_ticks2[0],
            run_confirmation=False,
        )
        assert res2["status"] == "COMPLETE"
        assert len(res2["completed"]) == 207
        assert set(seen_jobs) == set(rows.keys())
        assert {"cuda:0", "cuda:1"}.issubset(seen_devices)
        ev = verify_y9_evidence(out2 / "AVENDI_V8_Y9_RUN_FULL.zip", expected_source_commit=mock_sha)
        assert ev["verified"] is True
        assert ev["completed"] == 207


def test_sealed_confirmation_and_checkpoint_rescore():
    rows = {k: v for k, v in plan.registry().items() if v["stage"] == "S1_compact"}
    sha_hex = "c" * 40
    ident_proto = protocol_digest(rows)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "work"
        out = Path(td) / "out"

        def real_runner(job, env, cmd):
            jid = cmd[cmd.index("--worker") + 1]
            run_worker(rows[jid], root, "cpu", {"source": sha_hex, "protocol": ident_proto}, canary=True)
            return 0

        res = dispatch(
            root,
            Path(td) / "no_in",
            out,
            minutes=60.0,
            canary=True,
            devices=("cuda:0", "cuda:1"),
            in_process_runner=real_runner,
            rows_override=rows,
            source_sha=sha_hex,
            run_confirmation=True,
        )
        assert res["status"] == "COMPLETE"
        assert (root / "confirmation" / "scores.json").is_file()
        ev = verify_y9_evidence(out / "AVENDI_V8_Y9_RUN_FULL.zip", expected_source_commit=sha_hex)
        assert ev["verified"] is True
        assert ev["confirmation_rescored"] is True
        assert ev["checkpoints_indexed"] == 3


def test_three_targeted_recovery_and_custody_cases():
    rows = plan.registry()
    rec_sha = "b" * 40
    ident = {"source": rec_sha, "protocol": protocol_digest(rows)}
    jid = "S1-S1_compact-native-w96-s7"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Mid-update resume parity for S1 scaling.run
        job = dict(rows[jid], updates=4, families=8, dev_families=8, batch_size=4, canary=False)
        out_unint = root / "unint"
        torch.manual_seed(7)
        res_full = scaling.run(job, out_unint, "cpu")
        assert res_full["updates_completed"] == 4

        out_res = root / "resumed"
        job_half = dict(job, updates=2)
        scaling.run(job_half, out_res, "cpu")
        res_cont = scaling.run(job, out_res, "cpu")
        assert res_cont["updates_completed"] == 4
        assert abs(res_full["loss"] - res_cont["loss"]) < 1e-5

        # 2. Swapped config hash / tampered artifact rejection
        wdir = root / "tamper"
        run_worker(rows[jid], wdir, "cpu", ident, canary=True)
        (wdir / "jobs" / jid / "RESULT.json").write_text('{"tampered": true}', encoding="utf-8")
        with pytest.raises(ValueError, match="artifact sha mismatch"):
            validate_done(wdir / "jobs" / jid, rows[jid], ident)

        # 3. Single-lane failure preserves peer work and exports valid PARTIAL archive
        sub_rows = {
            "S1-S1_compact-native-w96-s7": rows["S1-S1_compact-native-w96-s7"],
            "S1-S1_compact-native-w96-s19": rows["S1-S1_compact-native-w96-s19"],
        }
        sub_ident = {"source": rec_sha, "protocol": protocol_digest(sub_rows)}

        def one_fail_runner(wjob, env, cmd):
            wj = cmd[cmd.index("--worker") + 1]
            if wj.endswith("s19"):
                return 1
            run_worker(sub_rows[wj], root / "fail_work", "cpu", sub_ident, canary=True)
            return 0

        res_fail = dispatch(
            root / "fail_work",
            root / "empty_in",
            root / "fail_out",
            minutes=60.0,
            canary=True,
            devices=("cuda:0", "cuda:1"),
            in_process_runner=one_fail_runner,
            rows_override=sub_rows,
            source_sha=rec_sha,
            run_confirmation=False,
        )
        assert res_fail["status"] == "PARTIAL"
        assert "S1-S1_compact-native-w96-s7" in res_fail["completed"]
        assert "S1-S1_compact-native-w96-s19" in res_fail["failed"]
        v = verify_session_archive(
            root / "fail_out" / "AVENDI_V8_Y9_RUN_FULL.zip",
            expected_source_commit=rec_sha,
            required_members=("SESSION.json", "Y9_INDEX.json"),
        )
        assert v["verified"] is True


def test_notebook_generation_ast_valid():
    nb = build_y9_notebook("0" * 40)
    assert nb["cells"]
    import ast
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
