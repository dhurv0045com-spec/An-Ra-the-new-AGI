# Kaggle TPU v5e-8 Execution Constitution (`research/planthir/TPU_V5E8_GUIDE.md`)

> **Zero-Tolerance Engineering Manual for AN-RA Experiments on Kaggle TPU v5e-8 (`anra_v5.planthir.tpu`).**
> A single silent dynamic shape, wrong PJRT `nprocs`, `/kaggle/working` XLA cache overflow, or per-step `.item()` can ruin an entire 9-hour Kaggle TPU session. Follow every rule below literally.

---

## 1. Kaggle TPU v5e-8 Hardware Envelope & Constraints

| Property | Exact Spec / Limit | Mandatory Action |
|---|---|---|
| Accelerator | `tpu_v5e_8` (`8` chips × `16 GB` HBM = `128 GB`) | Always verify `detect_tpu_runtime()["tpu_available"]` & `num_chips >= 8` on launch; stay honest (`TPU_RUNTIME_UNMEASURED_ON_NON_TPU_HOST`) locally. |
| Matrix Unit (MXU) | `128 × 128` systolic array | Prefer `hidden_dim`, `vocab_size`, and `per_chip_batch` divisible by `128` (`StaticShapeBucketer.check_mxu_alignment`). |
| Precision | Native `bfloat16` | Use `torch.autocast("xla", dtype=torch.bfloat16)` + **NO `GradScaler`**; verify via `validate_bf16_tpu_forward_backward`. |
| Session Time | `540 min` (9 hr hard Kaggle cutoff) | Budget `reserve_minutes=45` so pre-cutoff checkpointing, `PENDING_QUEUE.json`, and ZIP exports finish cleanly. |
| Disk Quotas | `/kaggle/working` (`~19.5 GB`) vs `/tmp` (large scratch) | **Always** set `XLA_PERSISTENT_CACHE_PATH=/tmp/xla_cache` (`build_tpu_env`), never `/kaggle/working/xla_cache`. Keep `>= 2 GB` free reserve. |

---

## 2. Mode Decision Matrix (`SWEEP_8WAY` vs `SPMD_8CHIP`)

1. **`TpuExecutionMode.SWEEP_8WAY` (Default for `<= 50M` parameter sweeps / seeds / arms):**
   - Each of the 8 chips claims independent DAG jobs from `TpuWorkQueue` and runs **1 job per chip** with zero all-reduce overhead (~8× throughput).
   - Seed RNG strictly from `job_id` / `init_seed` (`PLANTHIR_JOB_SEED_ISOLATED`), **NEVER** from chip ordinal.
2. **`TpuExecutionMode.SPMD_8CHIP` (For large single models or high global batch):**
   - All 8 chips train the same model in data-parallel lockstep via `TpuStepEngine(..., mode="spmd_8chip")` (`xm.reduce_gradients`).
   - Enforce `compute_spmd_batch_plan(global_effective_batch=..., num_chips=8, per_chip_microbatch=...)`, `shard_indices_for_ordinal(..., drop_last=True)` (identical step count on all 8 chips to avoid XLA hang), and `verify_spmd_weight_parity` before training.

---

## 3. Ten Zero-Tolerance TPU Red Lines (Forbidden Without Exception)

1. **NEVER pass `nprocs=8` (or any int `> 1`) to `xmp.spawn` on PJRT** → crashes immediately (`PJRT_NPROCS_INVALID`). Use `TpuCampaignLauncher.run_sweep_8way`, `torch_xla.launch` (no `start_method="fork"`), or `xmp.spawn(..., nprocs=None)`.
2. **NEVER put `XLA_PERSISTENT_CACHE_PATH` inside `/kaggle/working`** → fills the 19.5 GB export quota and fails artifact saves. Use `/tmp/xla_cache`.
3. **NEVER use `GradScaler`, `torch.float16`, `.half()`, `torch.cuda.*`, `.to("cuda")`, `DataLoader(..., pin_memory=True)`, `.nonzero()`, `torch.masked_select()`, `torch.unique()`, or 1-arg `torch.where(cond)`** → caught automatically by `audit_tpu_xla_hygiene`.
4. **NEVER feed unbucketed variable sequence lengths or fluctuating tail batches** → pad with `StaticShapeBucketer` and enforce `XlaCompileGuard(max_post_warmup_compiles=0)` so recompilation storms fail fast instead of burning 9 hours.
5. **NEVER call `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, or tensor `print()` inside the step loop** → forces full XLA barrier per step; log metrics only on step intervals outside the inner loop.
6. **NEVER seed data order or init from chip ordinal in `SWEEP_8WAY`** → breaks seed reproducibility across hardware.
7. **NEVER launch Kaggle TPU training before `run_tpu_u0000_preflight_gate` and `tpu-preflight --source ... --strict-hygiene` pass.**
8. **NEVER train past the 45-minute reserve or below the 2 GB free disk reserve** → `TpuWorkQueue` + `TpuCampaignLauncher` stop claiming cleanly and emit `PENDING_QUEUE.json`.
9. **NEVER `torch.save` live XLA tensors directly** → use `save_portable_tpu_checkpoint` / `TpuStepEngine.save_exact_checkpoint` so checkpoints detach to CPU, enforce `exact_resume` vs `inference_only`, and reload anywhere.
10. **NEVER conflate GAUNTLET `ADAPTER_ERROR` with model `FAIL`** → use `build_tpu_gauntlet_adapter` (SHA-verified CPU mirror + `tpu_mark_step()`) and `GauntletBridge.v4_report_to_diagnostics_payload`.

---

## 4. Canonical Copy-Paste End-to-End Skeleton

```python
from anra_v5.palantiri import (
    GauntletBridge, StaticShapeBucketer, TpuCampaignLauncher, TpuJobItem, TpuStepEngine,
    XlaCompileGuard, build_pinned_kaggle_tpu_notebook, build_tpu_gauntlet_adapter,
    compute_spmd_batch_plan, run_tpu_u0000_preflight_gate, shard_indices_for_ordinal,
)

# 1. Pre-launch u0000 gate (aborts locally on CPU before burning TPU hours)
gate = run_tpu_u0000_preflight_gate(
    model_factory=build_model,
    optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=3e-4),
    microbatch_fn=make_microbatch,
    loss_fn=compute_loss,
    source_files=["experiments/my_tpu/worker.py"],
    mode="sweep_8way",
    out_dir=run_dir,
)
assert gate["passed"], gate["blocking_defects"]

# 2. Training engine with static shape guard + BF16 + exact resume
buck = StaticShapeBucketer(seq_buckets=(64, 128, 256), batch_size=16)
guard = XlaCompileGuard(max_post_warmup_compiles=0, warmup_steps=3)
engine = TpuStepEngine(model, opt, mode="sweep_8way", grad_accum_steps=2, compile_guard=guard)
# engine.train_step([mb0, mb1], compute_loss, shape_signature=meta["shape_signature"])
# engine.save_exact_checkpoint(ckpt_path, sampler_cursor=cursor, state_providers=providers)

# 3. Seamless GAUNTLET v4 Stage 0/1/2 + offline .zip bundle
adp = build_tpu_gauntlet_adapter(
    model_id=job_id, architecture_id=arch_id, io_contract="choice_scorer",
    module=model, bucketer=buck, score_choices_fn=score_fn, xla_compile_count=0,
)
s1 = GauntletBridge.run_v4_stage1_checkpoint(adp, out_dir=run_dir / "s1", leaderboard_path=lb_path)
```
