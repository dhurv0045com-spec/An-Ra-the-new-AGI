"""CPU/GPU engineering qualification for the registered Avendi Y10 fits."""
from __future__ import annotations

import io
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from anra_v5 import palantiri as p
from gauntlet.adapters.models import DatasetAdapter

from . import models, training, worlds
from .plan import registry


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _count_parameters(model: torch.nn.Module) -> int:
    return sum(int(x.numel()) for x in model.parameters())


def _profile_fit(job: dict[str, Any], device: torch.device, *, measured_updates: int = 4) -> dict[str, Any]:
    """Measure real optimizer updates after a warmup on the registered stream."""
    model = models.build(job["world"], job["arm"], int(job["seed"])).to(device)
    params = _count_parameters(model)
    if params > 2_000_000:
        raise RuntimeError(f"{job['world']}-{job['arm']} has {params} parameters (>2M cap)")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    durations: list[float] = []
    finite: list[bool] = []
    for u in range(measured_updates + 1):
        batch = training.batch(job, (u % 4) * (int(job["updates"])//4), device)
        opt.zero_grad(set_to_none=True)
        _sync(device)
        start = time.perf_counter()
        loss = models.loss(model, batch, job["arm"], u)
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
        "fit_p95_seconds_per_update": float(max(durations) if len(durations) < 20 else statistics.quantiles(durations, n=20)[18]),
        "fit_update_samples_seconds": [float(x) for x in durations],
        "fit_warmup_updates": 1,
        "fit_measured_updates": len(durations),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "last_loss": float(loss.detach().cpu()),
    }


def _transfer_fixture(world: str, device: torch.device) -> dict[str, torch.Tensor]:
    # Private deterministic fixture namespace; it is not a registered seed and
    # does not consume the actual held-out panel streams.
    raw = worlds.panel(world, seed=10_000_019, split="transfer", depth=32, count=8, offset=700_001)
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
    # Planned panel evaluation: dev 128x{4,8,12}, confirm 512x{12,16},
    # transfer 512x{24,32}; each family has six cases.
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
    """Build a small GAUNTLET input from fresh public training stream examples."""
    rows = []
    for world in ("register", "graph"):
        job = dict(world=world, arm="dense", seed=10_000_019, updates=2)
        batch = training.batch(job, 0, torch.device("cpu"))
        for idx in range(min(8, int(batch["y"].shape[0]))):
            # Trace and answer are targets, never part of a public prompt.
            payload = {key: value[idx].tolist() for key, value in batch.items() if key not in {"trace", "y"}}
            rows.append({
                "case_id": f"y10-{world}-train-{idx:03d}",
                "parent_id": f"y10-{world}-train-family-{idx:03d}",
                "family": f"Y10_{world.upper()}_TRAIN",
                "renderer": "compact_kv_v1",
                "ladder_level": "L1",
                "prompt": json.dumps(payload, sort_keys=True, separators=(",", ":")),
                "available_actions": ["ANSWER", "ABSTAIN"],
                "gold_op": "ANSWER",
                "gold_payload": str(int(batch["y"][idx])),
                "structural_key": f"y10:{world}:training:{idx}",
            })
    return DatasetAdapter(
        subject_id="avendi_y10_public_training_samples",
        splits={"train": rows},
        intended_recipe={"worlds": ["register", "graph"], "source": "local generated training stream", "seed_namespace": 10_000_019},
        intended_claim="Audit shortcut controls over freshly generated public Y10 training examples",
    )


def preflight(root: Path, device: torch.device) -> dict[str, Any]:
    """Profile all 16 world/arm groups, cold reload, controls, and public qualification."""
    root = Path(root)
    device = torch.device(device)
    root.mkdir(parents=True, exist_ok=True)
    device_index = int(device.index or 0)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    rows = registry()
    representatives: dict[str, dict[str, Any]] = {}
    for row in rows.values():
        representatives.setdefault(row["group"], row)
    if len(representatives) != 16:
        raise RuntimeError(f"expected 16 registered world-arm groups, got {len(representatives)}")

    fixtures = {w: _transfer_fixture(w, device) for w in ("register", "graph")}
    arm_results: dict[str, Any] = {}
    for group, row in sorted(representatives.items()):
        prof = _profile_fit(row, device)
        model = prof.pop("model")
        score = _profile_score(model, fixtures[row["world"]], row["world"], device)
        reload = _reload_check(model, fixtures[row["world"]])
        params, depth = prof["params"], 5
        prof.update(score)
        prof.update(reload)
        prof["flops_per_update_estimate"] = int(6 * params * 32 * depth)
        prof["parameter_count"] = params
        arm_results[group] = {
            "fit": prof["fit_p95_seconds_per_update"],
            "score": prof["score_estimated_seconds_per_checkpoint"],
            **{k: v for k, v in prof.items() if k not in ("fit_p95_seconds_per_update", "score_estimated_seconds_per_checkpoint")},
            "world": row["world"], "arm": row["arm"],
        }
        print(device, group, params, "parameters, profile saved in memory",flush=True)
        del model, prof
        if device.type == "cuda":
            torch.cuda.empty_cache()

    audit = worlds.audit()
    from .legacy import probe
    legacy = probe(device)
    decoder = p.validate_byte_decoder_resilience()

    gauntlet: dict[str, Any]
    if device.type != "cuda" or device_index == 0:
        adapter = _dataset_adapter()
        out_dir = root / f"gauntlet-profile{device_index}-{time.time_ns()}"
        plan = p.GauntletBridge.plan_for_subject(adapter.manifest,profile="quick",max_tier="T1",requested_tests=("D06",))
        verdict = p.GauntletBridge.qualify_before_training(
            adapter,
            out_dir=out_dir,
            profile="quick",
            max_tier="T1",
            requested_tests=("D06",),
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
        "schema": "avendi-y10-preflight-v1",
        "device": str(device),
        "device_index": device_index,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "groups": len(arm_results),
        "arms": arm_results,
        "world_audit": audit,
        "legacy_probe": legacy,
        "decoder_resilience": decoder,
        "gauntlet_qualification": gauntlet,
        "training_fixture_seed_namespace": 10_000_019,
        "transfer_fixture": {"seed": 10_000_019, "depth": 32, "rows": 48, "panel": "generated private fixture"},
    }
    out = root / f"profile{device_index}.json"
    tmp = out.with_suffix(".json.writing")
    p.write_json_safe(tmp, result)
    tmp.replace(out)
    return result
