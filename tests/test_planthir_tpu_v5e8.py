"""Tests for Kaggle TPU v5e-8 execution, XLA bucketing, BF16 gate, 8-way/SPMD orchestration, and GAUNTLET v4 bridge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from anra_v5.palantiri import (
    GauntletBridge,
    StaticShapeBucketer,
    StateProviderRegistry,
    TPU_V5E_8_SPEC,
    TpuCampaignLauncher,
    TpuJobItem,
    TpuStepEngine,
    TpuWorkQueue,
    XlaCompileGuard,
    audit_tpu_xla_hygiene,
    build_pinned_kaggle_tpu_notebook,
    build_tpu_env,
    build_tpu_gauntlet_adapter,
    compute_spmd_batch_plan,
    decode_generated_bytes,
    detect_tpu_runtime,
    estimate_tpu_hbm_budget,
    plan_tpu_v5e8_sessions,
    planthir_doctor,
    run_tpu_u0000_preflight_gate,
    save_portable_tpu_checkpoint,
    serialize_pinned_notebook,
    shard_indices_for_ordinal,
    validate_bf16_tpu_forward_backward,
    verify_pinned_notebook_bytes,
    verify_spmd_weight_parity,
)
from anra_v5.planthir.__main__ import main as planthir_cli_main
from gauntlet.v4.calibration import _CleanCausalLM, _make_clean_adapter, _oracle_choice_fn


def test_tpu_runtime_detection_env_and_doctor() -> None:
    rt = detect_tpu_runtime()
    assert rt["target_hardware_spec"]["accelerator"] == "tpu_v5e_8"
    assert rt["target_hardware_spec"]["num_chips"] == 8
    assert rt["target_hardware_spec"]["hbm_gb_per_chip"] == 16.0
    if not rt["tpu_available"]:
        assert rt["honesty_tag"] == "TPU_RUNTIME_UNMEASURED_ON_NON_TPU_HOST"
        assert rt["num_chips"] == 0

    env = build_tpu_env(cache_dir="/tmp/xla_cache", debug_compile=True)
    assert env["PJRT_DEVICE"] == "TPU"
    assert env["XLA_PERSISTENT_CACHE_PATH"] == "/tmp/xla_cache"
    assert env["PT_XLA_DEBUG_LEVEL"] == "2"

    doc = planthir_doctor()
    assert doc["green_signal"] is True
    assert doc["status"] == "GREEN_SIGNAL"
    tr = doc["checks"]["tpu_v5e8_readiness"]
    assert tr["passed"] is True
    assert tr["target_accelerator"] == "tpu_v5e_8"
    assert tr["bf16_gate_status"] == "BF16_GATE_PASS"
    assert tr["hygiene_guard_active"] is True


def test_static_shape_bucketer_mxu_and_compile_guard() -> None:
    buck = StaticShapeBucketer(seq_buckets=(64, 128, 256), batch_size=4, mxu_multiple=128, pad_id=0)
    assert buck.select_bucket(17) == 64
    assert buck.select_bucket(64) == 64
    assert buck.select_bucket(65) == 128
    assert buck.select_bucket(300) == 384

    toks, mask, meta = buck.pad_batch([[1, 2, 3], [4, 5]])
    assert toks.shape == (4, 64)
    assert mask.shape == (4, 64)
    assert int(mask.sum().item()) == 5
    assert meta["shape_signature"] == (4, 64)

    mxu_ok = buck.check_mxu_alignment(hidden_dim=512, vocab_size=256, per_chip_batch=128)
    assert mxu_ok["all_aligned"] is True
    mxu_bad = buck.check_mxu_alignment(hidden_dim=300, vocab_size=264)
    assert mxu_bad["all_aligned"] is False
    assert mxu_bad["dimensions"]["hidden_dim"]["nearest_aligned"] == 384

    guard = XlaCompileGuard(max_post_warmup_compiles=0, warmup_steps=2)
    guard.record_step((4, 64))
    guard.record_step((4, 128))
    guard.record_step((4, 64))
    with pytest.raises(RuntimeError, match="XLA_RECOMPILE_STORM_DETECTED"):
        guard.record_step((4, 192))


def test_audit_tpu_xla_hygiene_blocking_and_warnings(tmp_path: Path) -> None:
    bad_src = """
import torch
scaler = torch.amp.GradScaler('cuda')
if torch.cuda.is_available():
    x = torch.tensor([1.0], dtype=torch.float16).half()
    idx = x.nonzero()
for step in range(4):
    val = x.item()
    s = x.masked_fill(x > 0, -1e9)
"""
    res_bad = audit_tpu_xla_hygiene(bad_src)
    codes = {f["code"] for f in res_bad["findings"]}
    assert res_bad["passed"] is False
    assert {
        "GRAD_SCALER_FORBIDDEN_ON_TPU_BF16",
        "CUDA_API_IN_TPU_CODE",
        "FLOAT16_DTYPE_ON_TPU",
        "HALF_CAST_ON_TPU",
        "DYNAMIC_NONZERO_ON_XLA",
        "HOST_SYNC_INSIDE_STEP_LOOP",
        "MASKED_FILL_WITHOUT_FP32_CAST",
    }.issubset(codes)

    clean_file = tmp_path / "clean_tpu_step.py"
    clean_file.write_text(
        """
import torch

def train_step(model, toks, mask):
    with torch.autocast("xla", dtype=torch.bfloat16):
        logits = model(toks)
        logits = logits.float().masked_fill(~mask, -1e9)
        return (logits ** 2).mean()
""",
        encoding="utf-8",
    )
    res_clean = audit_tpu_xla_hygiene(clean_file)
    assert res_clean["passed"] is True
    assert res_clean["blocking_count"] == 0
    assert res_clean["warning_count"] == 0


def test_validate_bf16_tpu_forward_backward_pass_nan_and_state_restore() -> None:
    net = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 2))
    net.eval()
    net[0].weight.grad = torch.ones_like(net[0].weight) * 5.0
    x = torch.ones((2, 8), dtype=torch.float32)

    ok = validate_bf16_tpu_forward_backward(net, lambda m: (m(x) ** 2).mean())
    assert ok["passed"] is True
    assert ok["status"] == "BF16_GATE_PASS"
    assert ok["grad_scaler_used"] is False
    assert ok["nonzero_grad_count"] >= 4
    assert net.training is False
    assert float(net[0].weight.grad.mean().item()) == pytest.approx(5.0)

    bad = validate_bf16_tpu_forward_backward(net, lambda m: m(x).sum() * float("nan"))
    assert bad["passed"] is False
    assert bad["status"] == "INSTRUMENT_DEFECT_DETECTED"
    assert any("nonfinite_bf16_loss" in d for d in bad["defects"])
    assert net.training is False


def test_tpu_sweep_8way_simulated_dag_partial_failure_and_portable_ckpt(tmp_path: Path) -> None:
    jobs = [
        TpuJobItem(job_id="seed_0", work_root=str(tmp_path / "jobs" / "seed_0"), updates=10),
        TpuJobItem(job_id="seed_1", work_root=str(tmp_path / "jobs" / "seed_1"), updates=10),
        TpuJobItem(job_id="bad_root", work_root=str(tmp_path / "jobs" / "bad_root"), updates=10),
        TpuJobItem(job_id="child_ok", work_root=str(tmp_path / "jobs" / "child_ok"), depends_on=("seed_0",), updates=10),
        TpuJobItem(job_id="child_blocked", work_root=str(tmp_path / "jobs" / "child_blocked"), depends_on=("bad_root",), updates=10),
        TpuJobItem(job_id="seed_2", work_root=str(tmp_path / "jobs" / "seed_2"), updates=10),
    ]

    def _worker(job: TpuJobItem, ordinal: int, device: str, env: dict[str, str]) -> dict[str, str]:
        assert env["PJRT_DEVICE"] == "TPU"
        assert env["PLANTHIR_TPU_ORDINAL"] == str(ordinal)
        if job.job_id == "bad_root":
            raise RuntimeError("synthetic worker crash")
        model = nn.Linear(4, 2)
        ckpt_rec = save_portable_tpu_checkpoint(
            Path(job.work_root) / "portable_ckpt.pt",
            {"model_state_dict": model.state_dict(), "job_id": job.job_id},
        )
        loaded = torch.load(ckpt_rec["path"], map_location="cpu", weights_only=True)
        assert loaded["job_id"] == job.job_id
        return {"device": device, "ckpt_sha256": ckpt_rec["sha256"]}

    launcher = TpuCampaignLauncher(tmp_path / "coord")
    receipt = launcher.run_sweep_8way(jobs, _worker, simulate_cpu_chips=4)
    assert receipt["execution_backend"] == "SIMULATED_CPU_CHIPS"
    assert receipt["status"] == "PARTIAL_FAILURE"
    assert receipt["done_count"] == 4
    assert set(receipt["done_ids"]) == {"seed_0", "seed_1", "seed_2", "child_ok"}
    assert receipt["failed_ids"] == ["bad_root"]
    assert receipt["blocked_upstream_ids"] == ["child_blocked"]
    assert (tmp_path / "coord" / "TPU_SWEEP_RECEIPT.json").is_file()


def test_spmd_batch_plan_and_disjoint_ordinal_sharding() -> None:
    plan = compute_spmd_batch_plan(global_effective_batch=128, num_chips=8, per_chip_microbatch=8)
    assert plan["matched"] is True
    assert plan["grad_accum_steps"] == 2

    with pytest.raises(ValueError, match="divisible by num_chips"):
        compute_spmd_batch_plan(global_effective_batch=10, num_chips=8)

    items = list(range(103))
    shards = [shard_indices_for_ordinal(items, i, world_size=8, drop_last=True) for i in range(8)]
    lengths = {len(s) for s in shards}
    assert lengths == {12}
    combined = [idx for s in shards for idx in s]
    assert len(combined) == len(set(combined)) == 96


def test_build_tpu_gauntlet_adapter_runs_v4_stage0_and_stage1(tmp_path: Path) -> None:
    base_adp = _make_clean_adapter()
    buck = StaticShapeBucketer(seq_buckets=(64, 128), batch_size=8)
    tpu_adp = build_tpu_gauntlet_adapter(
        model_id="tpu-clean-lm",
        architecture_id="CleanCausalLM_TPU",
        io_contract="choice_scorer",
        module=_CleanCausalLM(),
        bucketer=buck,
        score_choices_fn=_oracle_choice_fn,
        ablate_fn=base_adp._ablate_fn,
        stopping_diag_fn=base_adp._stopping_diag_fn,
        training_metadata={"attempted_updates": 500, "successful_updates": 500, "effective_batch_size": 64},
        xla_compile_count=2,
    )
    assert tpu_adp.training_metadata["accelerator"] == "tpu_v5e_8"
    assert tpu_adp.training_metadata["xla_compile_count"] == 2
    assert "cpu_mirror_parameter_sha256" in tpu_adp.training_metadata

    s0 = GauntletBridge.run_v4_stage0_preflight(
        tpu_adp,
        loss_fn=lambda w: (w ** 2).sum(),
        weighted_loss_fn=lambda ws: torch.tensor(ws).mean(),
        train_step_fn=lambda mode: torch.tensor([1.0, 2.0]),
        out_dir=tmp_path / "tpu_s0",
    )
    assert s0["passed"] is True
    assert s0["has_adapter_error"] is False

    s1 = GauntletBridge.run_v4_stage1_checkpoint(
        tpu_adp,
        batch_size=32,
        out_dir=tmp_path / "tpu_s1",
        leaderboard_path=tmp_path / "GAUNTLET_LEADERBOARD.jsonl",
    )
    assert s1["passed"] is True
    assert s1["counts"]["ADAPTER_ERROR"] == 0
    assert (tmp_path / "tpu_s1" / "GAUNTLET_GPU_SCORECARD.md").is_file()


def test_tpu_notebook_hbm_session_plan_and_cli(tmp_path: Path, capsys) -> None:
    hbm_ok = estimate_tpu_hbm_budget(param_count=20_000_000, per_chip_batch=16, seq_len=256, hidden_dim=512, n_layers=8)
    assert hbm_ok["fits_16gb_hbm"] is True
    assert hbm_ok["per_chip_limit_gb"] == TPU_V5E_8_SPEC.hbm_gb_per_chip

    hbm_huge = estimate_tpu_hbm_budget(param_count=2_000_000_000, per_chip_batch=32, seq_len=512, hidden_dim=2048, n_layers=24)
    assert hbm_huge["fits_16gb_hbm"] is False

    sess = plan_tpu_v5e8_sessions(
        jobs=[{"job_id": f"j{i}", "updates": 1000} for i in range(16)],
        mode="sweep_8way",
    )
    assert sess["tpu_chips"] == 8
    assert sess["parallel_workers"] == 8
    assert sess["recommended_notebooks"] == 1

    nb = build_pinned_kaggle_tpu_notebook(
        source_commit="a" * 40,
        title="TPU v5e-8 Test Sweep",
        launch_command="python -m experiments.x10.launch",
        owner_authorized=False,
        hygiene_audit_files=["experiments/x10/worker.py"],
    )
    assert nb["metadata"]["planthir_accelerator"] == "tpu_v5e_8"
    nb_path = tmp_path / "tpu_v5e8.ipynb"
    nb_path.write_bytes(serialize_pinned_notebook(nb))
    ver = verify_pinned_notebook_bytes(nb_path, nb)
    assert ver["match"] is True

    capsys.readouterr()
    assert planthir_cli_main(["tpu-info"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["spec"]["accelerator"] == "tpu_v5e_8"

    clean_src = tmp_path / "ok_tpu.py"
    clean_src.write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    assert (
        planthir_cli_main(
            [
                "tpu-preflight",
                "--source",
                str(clean_src),
                "--mode",
                "sweep_8way",
                "--num-jobs",
                "16",
                "--updates",
                "1000",
                "--params-millions",
                "20",
            ]
        )
        == 0
    )
    pf_ok = json.loads(capsys.readouterr().out)
    assert pf_ok["passed"] is True

    bad_src = tmp_path / "bad_tpu.py"
    bad_src.write_text("import torch\ns = torch.amp.GradScaler('cuda')\n", encoding="utf-8")
    assert planthir_cli_main(["tpu-preflight", "--source", str(bad_src), "--mode", "spmd_8chip"]) == 1
    pf_bad = json.loads(capsys.readouterr().out)
    assert pf_bad["passed"] is False
    assert pf_bad["hygiene_passed"] is False


def test_expanded_tpu_hygiene_pjrt_pin_memory_dynamic_ops_and_strict_mode() -> None:
    pjrt_bad = """
import torch
import torch.nn as nn
xmp.spawn(worker_fn, nprocs=8)
dl = DataLoader(ds, pin_memory=True)
y = torch.masked_select(x, x > 0)
z = torch.where(x > 0)
m = model.to("cuda:0")
class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(8, 8, 3, padding=1)
def decode_bad(out):
    return UTF8.decode(out)
torch.save(m.state_dict(), "raw.pt")
"""
    res = audit_tpu_xla_hygiene(pjrt_bad, strict=False)
    assert res["passed"] is False
    codes = {f["code"] for f in res["findings"]}
    assert {
        "PJRT_NPROCS_INVALID",
        "PIN_MEMORY_TRUE_ON_TPU",
        "DYNAMIC_OP_ON_XLA",
        "CUDA_DEVICE_STRING_IN_TPU_CODE",
        "CAUSAL_CONV1D_NONZERO_PADDING",
        "UNSAFE_UTF8_DECODE_ON_NEURAL_OUTPUT",
        "RAW_TORCH_SAVE_ON_TPU",
    }.issubset(codes)

    warn_only = "for i in range(3):\n    v = x.item()\n"
    assert audit_tpu_xla_hygiene(warn_only, strict=False)["passed"] is True
    assert audit_tpu_xla_hygiene(warn_only, strict=True)["passed"] is False


def test_tpu_stale_claim_recovery_and_budget_preemption_pending_queue(tmp_path: Path) -> None:
    jobs = [
        TpuJobItem(job_id="j_stale", work_root=str(tmp_path / "j_stale"), updates=100),
        TpuJobItem(job_id="j_done", work_root=str(tmp_path / "j_done"), updates=100),
        TpuJobItem(job_id="j_dep", work_root=str(tmp_path / "j_dep"), depends_on=("j_stale",), updates=100),
    ]
    q_dir = tmp_path / "coord_rec" / "tpu_queue"
    q = TpuWorkQueue(q_dir, jobs)
    # Simulate dead crashed worker lock with fake nonexistent PID 999999
    (q_dir / "claims" / "j_stale.lock").write_text(
        json.dumps({"job_id": "j_stale", "ordinal": 2, "pid": 999999}),
        encoding="utf-8",
    )
    rec = q.reconcile_stale_claims()
    assert rec["released_job_ids"] == ["j_stale"]
    assert (q_dir / "RECOVERY_LOG.jsonl").is_file()

    # Run full launcher with session_minutes=0 so wall-clock reserve preempts cleanly without crashing
    launcher = TpuCampaignLauncher(tmp_path / "coord_preempt")
    p_jobs = [
        TpuJobItem(job_id="p0", work_root=str(tmp_path / "p0"), updates=500),
        TpuJobItem(job_id="p1", work_root=str(tmp_path / "p1"), depends_on=("p0",), updates=500),
    ]
    rep = launcher.run_sweep_8way(
        p_jobs,
        lambda job, ord_i, dev, env: {"ok": True},
        simulate_cpu_chips=2,
        session_minutes=10.0,
        reserve_minutes=20.0,
        xla_warmup_seconds=5.0,
    )
    assert rep["deferred_count"] == 2
    assert set(rep["deferred_budget_ids"]) == {"p0", "p1"}
    pq = json.loads((tmp_path / "coord_preempt" / "PENDING_QUEUE.json").read_text(encoding="utf-8"))
    assert set(pq["deferred_budget_ids"]) == {"p0", "p1"}


def test_tpu_step_engine_accum_hook_nonfinite_and_exact_resume(tmp_path: Path) -> None:
    import copy

    torch.manual_seed(7)
    base_model = nn.Linear(8, 4)
    m1 = copy.deepcopy(base_model)
    m2 = copy.deepcopy(base_model)
    assert verify_spmd_weight_parity([m1, m2])["passed"] is True

    hook_calls: list[int] = []
    reg = StateProviderRegistry()
    counter_state = {"val": 10}
    reg.register("custom_ctr", lambda _eng: dict(counter_state), lambda _eng, d: counter_state.update(d))

    guard = XlaCompileGuard(max_post_warmup_compiles=0, warmup_steps=4)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-2)
    eng1 = TpuStepEngine(
        m1,
        opt1,
        mode="spmd_8chip",
        grad_accum_steps=2,
        use_bf16=True,
        post_optimizer_step_hook=lambda mod, opt: hook_calls.append(1),
        compile_guard=guard,
    )
    mb_a = torch.ones((2, 8))
    mb_b = torch.full((2, 8), 2.0)

    def _loss(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return (mod(x) ** 2).mean()

    step1 = eng1.train_step([mb_a, mb_b], _loss, shape_signature=(2, 8))
    assert step1["step_applied"] is True
    assert step1["successful_updates"] == 1
    assert len(hook_calls) == 1

    # Non-finite gradient/loss step must skip cleanly and increment skipped_nonfinite_updates
    bad_step = eng1.train_step([mb_a], lambda m, x: (m(x).sum()) * float("nan"), shape_signature=(2, 8))
    assert bad_step["step_applied"] is False
    assert bad_step["reason"] == "NONFINITE_LOSS_OR_GRAD"
    assert bad_step["attempted_updates"] == 2
    assert bad_step["successful_updates"] == 1
    assert bad_step["skipped_nonfinite_updates"] == 1

    # Save exact checkpoint, take step 2 uninterrupted, then restore into fresh engine and verify parity
    ckpt_p = tmp_path / "exact_tpu.pt"
    counter_state["val"] = 42
    eng1.save_exact_checkpoint(ckpt_p, sampler_cursor={"epoch": 1, "idx": 5}, state_providers=reg)
    s2_ref = eng1.train_step([mb_a, mb_b], _loss, shape_signature=(2, 8))

    m_res = nn.Linear(8, 4)
    opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-2)
    counter_state["val"] = 0
    eng_res = TpuStepEngine(m_res, opt_res, mode="spmd_8chip", grad_accum_steps=2, use_bf16=True)
    rest = eng_res.restore_exact_checkpoint(ckpt_p, state_providers=reg)
    assert rest["sampler_cursor"] == {"epoch": 1, "idx": 5}
    assert counter_state["val"] == 42
    s2_res = eng_res.train_step([mb_a, mb_b], _loss, shape_signature=(2, 8))
    assert abs(s2_ref["loss"] - s2_res["loss"]) < 1e-5
    assert verify_spmd_weight_parity([m1, m_res])["passed"] is True

    # Weights-only checkpoint must be rejected for exact resume
    weights_only_p = tmp_path / "weights_only.pt"
    save_portable_tpu_checkpoint(weights_only_p, {"model_state_dict": m1.state_dict(), "checkpoint_type": "inference_only"})
    with pytest.raises(ValueError, match="WEIGHTS_ONLY_CANNOT_EXACT_RESUME"):
        eng_res.restore_exact_checkpoint(weights_only_p)


def test_run_tpu_u0000_preflight_gate_and_hardened_notebook(tmp_path: Path) -> None:
    clean_src = tmp_path / "clean_worker.py"
    clean_src.write_text("import torch\ndef step(m, x):\n    return (m(x) ** 2).mean()\n", encoding="utf-8")
    adp = _make_clean_adapter()

    gate_ok = run_tpu_u0000_preflight_gate(
        model_factory=lambda: nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2)),
        optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3),
        microbatch_fn=lambda s: torch.full((2, 8), float(s + 1)),
        loss_fn=lambda m, x: (m(x) ** 2).mean(),
        source_files=[clean_src],
        strict_hygiene=True,
        byte_decode_fn=decode_generated_bytes,
        arm_records=[
            {"stage": "s1", "arm_id": "base", "init_seed": 1, "order_seed": 1},
            {"stage": "s2", "arm_id": "base", "init_seed": 1, "order_seed": 1},
        ],
        gauntlet_adapter=adp,
        mode="spmd_8chip",
        global_batch=64,
        per_chip_microbatch=4,
        out_dir=tmp_path / "u0000_ok",
    )
    assert gate_ok["passed"] is True
    assert gate_ok["blocking_defects"] == []
    assert (tmp_path / "u0000_ok" / "TPU_U0000_GATE_RECEIPT.json").is_file()

    # Planted bad source file must fail closed
    bad_src = tmp_path / "bad_worker.py"
    bad_src.write_text("xmp.spawn(fn, nprocs=8)\n", encoding="utf-8")
    gate_bad = run_tpu_u0000_preflight_gate(
        model_factory=lambda: nn.Linear(8, 2),
        optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3),
        microbatch_fn=lambda s: torch.ones((2, 8)),
        loss_fn=lambda m, x: (m(x) ** 2).mean(),
        source_files=[bad_src],
        tmp_dir=tmp_path / "u0000_bad",
    )
    assert gate_bad["passed"] is False
    assert "TPU_XLA_HYGIENE_FAILED" in gate_bad["blocking_defects"]

    # Hardened Kaggle TPU notebook defaults to /tmp/xla_cache, strict-hygiene, and mirrors TPU receipts
    nb = build_pinned_kaggle_tpu_notebook(
        source_commit="b" * 40,
        title="Hardened TPU v5e-8",
        launch_command="python -m experiments.x10.launch",
        owner_authorized=False,
        strict_hygiene=True,
        hygiene_audit_files=["experiments/x10/worker.py"],
    )
    cell1 = "".join(nb["cells"][1]["source"])
    cell2 = "".join(nb["cells"][2]["source"])
    assert "XLA_CACHE_DIR = '/tmp/xla_cache'" in cell1
    assert "--strict-hygiene" in cell2
    assert "TPU_U0000_GATE_RECEIPT.json" in cell2
    assert "PENDING_QUEUE.json" in cell2
