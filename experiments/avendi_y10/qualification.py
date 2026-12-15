"""CPU/GPU engineering qualification for all 19 Avendi Y10 architecture/world groups."""
from __future__ import annotations

import io
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from anra_v5 import palantiri as p
from gauntlet.adapters.models import DatasetAdapter

from . import TRANSFER, models, training, worlds
from .plan import registry, scope


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _count_parameters(model: torch.nn.Module) -> int:
    return sum(int(x.numel()) for x in model.parameters())


def _profile_fit(job: dict[str, Any], device: torch.device, *, measured_updates: int = 4) -> dict[str, Any]:
    """Measure real optimizer updates after a warmup, plus active-param & FP16 AMP validation."""
    model = models.build(job["world"], job["arm"], int(job["seed"])).to(device)
    params = _count_parameters(model)
    if params > 2_000_000:
        raise RuntimeError(f"{job['world']}-{job['arm']} has {params} parameters (>2M cap)")

    # Validate 100% active trainable parameter gradients + FP16 autocast stability on u0000.
    active_contract = {n for n, param in model.named_parameters() if param.requires_grad}
    smoke_batch = training.batch(job, 0, device)
    grad_check = p.validate_model_and_gradients(
        model,
        lambda m: models.loss(m, smoke_batch, job["arm"], 0),
        active_param_contract=active_contract,
        check_fp16_autocast=True,
    )
    if not grad_check.get("passed"):
        raise RuntimeError(f"gradient/FP16 defect for {job['group']}: {grad_check}")

    opt = torch.optim.AdamW([prm for prm in model.parameters() if prm.requires_grad], lr=3e-4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    durations: list[float] = []
    finite: list[bool] = []
    loss = torch.tensor(0.0, device=device)
    for u in range(measured_updates + 1):
        b = training.batch(job, (u % 4) * max(1, int(job["updates"]) // 4), device)
        opt.zero_grad(set_to_none=True)
        _sync(device)
        start = time.perf_counter()
        loss = models.loss(model, b, job["arm"], u)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise RuntimeError(f"non-finite scalar loss for {job['group']} at update {u}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _sync(device)
        elapsed = time.perf_counter() - start
        finite.append(all(x.grad is None or torch.isfinite(x.grad).all().item() for x in model.parameters()))
        if u:
            durations.append(elapsed)
    if not all(finite):
        raise RuntimeError(f"non-finite gradient in {job['group']}")
    return {
        "model": model,
        "params": params,
        "trainable_params": sum(int(x.numel()) for x in model.parameters() if x.requires_grad),
        "grad_amp_passed": True,
        "fit_p95_seconds_per_update": float(max(durations) if len(durations) < 20 else statistics.quantiles(durations, n=20)[18]),
        "fit_update_samples_seconds": [float(x) for x in durations],
        "fit_warmup_updates": 1,
        "fit_measured_updates": len(durations),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "last_loss": float(loss.detach().cpu()),
    }


def _transfer_fixture(world: str, device: torch.device, unfamiliar: bool = False) -> dict[str, torch.Tensor]:
    raw = worlds.panel(world, seed=10_000_019, split="transfer", depth=32, count=8, offset=700_001, unfamiliar=unfamiliar)
    return {k: v.to(device) for k, v in raw.items()}


def _profile_score(model: torch.nn.Module, fixture: dict[str, torch.Tensor], world: str, device: torch.device) -> dict[str, Any]:
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(4):
            _sync(device)
            start = time.perf_counter()
            out = model(fixture)
            _sync(device)
            times.append(time.perf_counter() - start)
    if not torch.isfinite(out["logits"]).all():
        raise RuntimeError(f"non-finite depth-32 transfer output for {world}")
    total_case_steps = 6 * (128 * (4 + 8 + 12) + 512 * (8 + 12 + 16 + 24 + 32))
    measured_case_steps = int(fixture["ops"].shape[0] * fixture["ops"].shape[1])
    per_step = statistics.median(times[1:]) / max(1, measured_case_steps)
    return {
        "score_estimated_seconds_per_checkpoint": float(per_step * total_case_steps),
        "score_fixture_seconds": [float(x) for x in times],
        "score_fixture_rows": int(fixture["ops"].shape[0]),
        "score_fixture_depth": int(fixture["ops"].shape[1]),
        "score_estimation_case_steps": total_case_steps,
    }


def _reload_check(model: torch.nn.Module, fixture: dict[str, torch.Tensor]) -> dict[str, Any]:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    state = torch.load(buf, map_location="cpu", weights_only=True)
    clone = models.build(model.world, model.arm, 1)
    missing, unexpected = clone.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"strict state reload mismatch: missing={missing}, unexpected={unexpected}")
    clone.to(next(model.parameters()).device).eval()
    model.eval()
    with torch.no_grad():
        before = model(fixture)
        after = clone(fixture)
    if not torch.equal(before["logits"], after["logits"]):
        if not torch.allclose(before["logits"], after["logits"], atol=1e-5, rtol=1e-5):
            raise RuntimeError("strictly reloaded checkpoint changed logits")
    return {"strict_checkpoint_reload": True, "state_dict_tensors": len(state)}


def _dataset_adapter() -> DatasetAdapter:
    """Build a multi-split GAUNTLET adapter covering both train and dev Y10 fixtures."""
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    for split in ("train", "dev"):
        for world in ("register", "graph"):
            if split == "train":
                batch = worlds.train_batch(world, 10_000_019, 0, batch_size=8)
            else:
                batch = worlds.panel(world, 10_000_019, "dev", 4, 2, offset=11)
            for idx in range(min(8, int(batch["y"].shape[0]))):
                payload = {key: value[idx].tolist() for key, value in batch.items() if key not in {"trace", "y"}}
                splits[split].append(
                    {
                        "case_id": f"y10-{split}-{world}-{idx:03d}",
                        "parent_id": f"y10-{split}-{world}-family-{idx // 2:03d}",
                        "family": f"Y10_{world.upper()}_{split.upper()}",
                        "renderer": "compact_kv_v1",
                        "ladder_level": "L1",
                        "prompt": json.dumps(payload, sort_keys=True, separators=(",", ":")),
                        "available_actions": ["ANSWER", "ABSTAIN"],
                        "gold_op": "ANSWER",
                        "gold_payload": str(int(batch["y"][idx])),
                        "structural_key": f"y10:{split}:{world}:{idx}",
                    }
                )
    return DatasetAdapter(
        subject_id="avendi_y10_public_samples",
        splits=splits,
        intended_recipe={"worlds": ["register", "graph"], "source": "local generated stream", "seed_namespace": 10_000_019},
        intended_claim="Audit shortcut and split controls over freshly generated Y10 samples",
    )


def preflight(root: Path, device: torch.device) -> dict[str, Any]:
    """Profile all 19 world/arm groups, active grads/FP16 AMP, Level-7/8 shields & Gauntlet."""
    root = Path(root)
    device = torch.device(device)
    root.mkdir(parents=True, exist_ok=True)
    device_index = int(device.index or 0)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    rows = registry()
    scope_info = scope(rows)
    representatives: dict[str, dict[str, Any]] = {}
    for row in rows.values():
        representatives.setdefault(row["group"], row)
    if len(representatives) != 19:
        raise RuntimeError(f"expected 19 registered world-arm groups, got {len(representatives)}")

    fixtures = {
        ("register", False): _transfer_fixture("register", device, unfamiliar=False),
        ("register", True): _transfer_fixture("register", device, unfamiliar=True),
        ("graph", False): _transfer_fixture("graph", device, unfamiliar=False),
    }
    arm_results: dict[str, Any] = {}
    for group, row in sorted(representatives.items()):
        prof = _profile_fit(row, device)
        model = prof.pop("model")
        fx = fixtures[(row["world"], row["arm"] in TRANSFER)]
        score = _profile_score(model, fx, row["world"], device)
        reload = _reload_check(model, fx)
        params, depth = prof["params"], 5
        prof.update(score)
        prof.update(reload)
        prof["flops_per_update_estimate"] = int(6 * params * 32 * depth)
        prof["parameter_count"] = params
        arm_results[group] = {
            "fit": prof["fit_p95_seconds_per_update"],
            "score": prof["score_estimated_seconds_per_checkpoint"],
            **{k: v for k, v in prof.items() if k not in ("fit_p95_seconds_per_update", "score_estimated_seconds_per_checkpoint")},
            "world": row["world"],
            "arm": row["arm"],
        }
        print(device, group, params, "params (trainable", prof["trainable_params"], "), grad+amp ok", flush=True)
        del model, prof
        if device.type == "cuda":
            torch.cuda.empty_cache()

    reg_dense = arm_results["register-dense"]["parameter_count"]
    reg_gru = arm_results["register-gru"]["parameter_count"]
    if abs(reg_gru - reg_dense) / max(1, reg_dense) > 0.05:
        raise RuntimeError(f"GRU parameter mismatch: gru={reg_gru}, dense={reg_dense}")

    audit = worlds.audit()
    from .legacy import probe

    legacy = probe(device)
    decoder = p.validate_byte_decoder_resilience()
    l7_shield = p.run_level7_runtime_shield_suite()
    l8_shield = p.run_level8_scientific_shield_suite()
    if not (l7_shield.get("passed") and l8_shield.get("passed")):
        raise RuntimeError(f"Palantiri shield failure: l7={l7_shield.get('passed')}, l8={l8_shield.get('passed')}")

    gauntlet: dict[str, Any]
    if device.type != "cuda" or device_index == 0:
        adapter = _dataset_adapter()
        out_dir = root / f"gauntlet-profile{device_index}-{time.time_ns()}"
        plan = p.GauntletBridge.plan_for_subject(adapter.manifest, profile="quick", max_tier="T1", requested_tests=("D01", "D06"))
        verdict = p.GauntletBridge.qualify_before_training(
            adapter,
            out_dir=out_dir,
            profile="quick",
            max_tier="T1",
            requested_tests=("D01", "D06"),
            budget_seconds=30.0,
            batch_size=8,
            resume=False,
            write_verify_receipt=True,
        )
        gauntlet = verdict.to_dict()
        gauntlet["plan"] = plan["plan_dict"]
    else:
        gauntlet = {"status": "SKIPPED_NONZERO_GPU", "device_index": device_index}

    result = {
        "schema": "avendi-y10-preflight-v2",
        "device": str(device),
        "device_index": device_index,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "scope": scope_info,
        "groups": len(arm_results),
        "arms": arm_results,
        "world_audit": audit,
        "legacy_probe": legacy,
        "decoder_resilience": decoder,
        "level7_shield": l7_shield,
        "level8_shield": l8_shield,
        "gauntlet_qualification": gauntlet,
        "training_fixture_seed_namespace": 10_000_019,
    }
    out = root / f"profile{device_index}.json"
    tmp = out.with_suffix(".json.writing")
    p.write_json_safe(tmp, result)
    tmp.replace(out)
    return result
