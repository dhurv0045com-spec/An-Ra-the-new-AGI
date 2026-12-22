"""Xavier 6 single-backbone subspace-protected calibration + GAUNTLET v4 qualification."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier5 import Xavier5
from .xavier6 import Xavier6
from .xavier6_neural import _digit_bits, sensor_drifted


def make_adapter(net, name):
    def predict(prompts):
        values = [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts]
        return net.decode(torch.tensor(values, device="cuda"))[0].tolist()

    return Bridge.build_live_adapter(
        model_id=name,
        architecture_id="Xavier6Unified",
        module=net,
        io_contract="numeric_readout",
        device="cuda:0",
        predict_numeric_fn=predict,
    )


@torch.no_grad()
def measure(net, data):
    was = net.training
    net.eval()
    out = {
        name: int(
            (
                torch.cat([net.decode(x.cuda())[0].cpu() for x in views.split(128)])
                == labels
            ).sum()
        )
        for name, (views, labels) in data.items()
    }
    net.train(was)
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(base_path, work_dir, metrics_path, dest_ckpt):
    torch.manual_seed(8101)
    torch.set_num_threads(4)
    work_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    # Upgrade directly from Xavier 5 checkpoint — discards duplicate 22M stream.core!
    agent = Xavier6.load(base_path, "cuda")
    orig_worlds = {k: v.table().clone() for k, v in agent.worlds.items()}
    orig_mem = agent.learner.memory.predict(agent.learner.memory.views).clone()

    valid = agent.learner.memory.answers >= 0
    old_views = agent.learner.memory.views[valid].clone()
    old_gold = agent.learner.memory.answers[valid].long().clone()

    g = torch.Generator().manual_seed(8102)
    evaluation = {}
    for name in ("pilot", "moderate", "stress", "gain_crosstalk", "sign_shear"):
        ids = torch.randint(256, (1024,), generator=g)
        evaluation[name] = (sensor_drifted(ids, g, name), ids)
    evaluation["archive"] = (old_views, old_gold)

    # Training frames ONLY use familiar pilot / moderate / stress + retained archive.
    # gain_crosstalk and sign_shear remain STRICTLY UNSEEN during offline calibration!
    steps = 192
    n_stream = steps * 48
    labels_mod = torch.randint(256, (n_stream,), generator=g)
    views_mod = sensor_drifted(labels_mod, g, "moderate")
    labels_str = torch.randint(256, (n_stream // 4,), generator=g)
    views_str = sensor_drifted(labels_str, g, "stress")
    cal_pilot_ids = torch.randint(256, (512,), generator=g)
    cal_pilot_views = sensor_drifted(cal_pilot_ids, g, "pilot")

    # Calibrate protected orthonormal subspace Q1 strictly from established pilot + archive
    net = agent.unified
    anchor_views = torch.cat([old_views, cal_pilot_views])
    anchor_targets = torch.cat([old_gold, cal_pilot_ids])
    ranks = net.calibrate_subspace(anchor_views, energy_threshold=0.85)
    agent.set_anchors(anchor_views, anchor_targets)

    def rows(x, y):
        return [
            {"facts": v, "parent_id": str(v), "gold": str(t)}
            for v, t in zip(x.tolist(), y.tolist(), strict=True)
        ]

    dataset = {
        "train": rows(torch.cat([views_mod[:256], old_views]), torch.cat([labels_mod[:256], old_gold])),
        "eval": rows(*evaluation["moderate"]),
    }
    ad_before = make_adapter(net, "before")
    gate = Bridge.run_v4_stage0_preflight(
        ad_before,
        fail_fast=True,
        dataset=dataset,
        out_dir=work_dir / "gate",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    if not gate["preflight_passed"]:
        raise RuntimeError(gate["verdicts"][-1])
    live_before = Bridge.run_v4_stage1_checkpoint(ad_before, out_dir=work_dir / "before")
    if live_before["has_adapter_error"]:
        raise RuntimeError(live_before["diagnostics_payload"])

    torch.cuda.reset_peak_memory_stats()
    summary = net.param_summary()
    before = measure(net, evaluation)
    print("preflight", gate["counts"], "params", summary, "before", before, flush=True)

    # Train ONLY the compact Q1-orthogonal adapters — shared 22M learner.core stays intact!
    opt = torch.optim.AdamW(net.adapter_parameters(), lr=6e-4, weight_decay=0.0, foreach=False)
    net.train()
    for i in range(steps):
        p_mod = slice(i * 48, (i + 1) * 48)
        p_str = slice((i * 12) % len(labels_str), (i * 12) % len(labels_str) + 12)
        idx_old = torch.randint(len(old_views), (20,), generator=g)
        idx_pil = torch.randint(len(cal_pilot_ids), (12,), generator=g)
        x = torch.cat([views_mod[p_mod], views_str[p_str], old_views[idx_old], cal_pilot_views[idx_pil]]).cuda()
        y = torch.cat([labels_mod[p_mod], labels_str[p_str], old_gold[idx_old], cal_pilot_ids[idx_pil]]).cuda()
        digits = _digit_bits(y)
        out = net(x).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        errs = (logits.argmax(-1) != digits).float()
        loss = F.cross_entropy(logits.flatten(0, 1), digits.flatten()) + 0.2 * F.binary_cross_entropy_with_logits(out[:, :, 4], errs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            assert any(
                p.grad is not None and p.grad.abs().max() > 0 for p in net.adapter_parameters()
            ), "zero gradients in adapters"
        for ad in net.adapters.values():
            ad.project_fast_grads_()
        torch.nn.utils.clip_grad_norm_(net.adapter_parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        for ad in net.adapters.values():
            ad.project_fast_weights_()
        if (i + 1) % 48 == 0:
            print(f"cal step {i+1}/{steps} loss={float(loss.detach()):.4f}", flush=True)

    # Snapshot consolidated baseline slow weights
    net.snapshot_adapters()
    net.eval()
    after = measure(net, evaluation)
    peak_vram = int(torch.cuda.max_memory_allocated())

    # Confirm ZERO mutation to base shared 22M learner.core weights and original worlds/memory
    x5_ref = Xavier5.load(base_path, "cpu")
    core_unchanged = all(
        torch.equal(a, b.cpu())
        for a, b in zip(x5_ref.learner.core.parameters(), agent.learner.core.parameters(), strict=True)
    )
    assert core_unchanged, "shared base core mutated during adapter calibration!"
    assert all(torch.equal(agent.worlds[k].table(), v) for k, v in orig_worlds.items())
    assert torch.equal(orig_mem, agent.learner.memory.predict(agent.learner.memory.views))

    # Stage 1 & Stage 2 GAUNTLET v4 checks
    live_after = Bridge.run_v4_stage1_checkpoint(make_adapter(net, "updated"), out_dir=work_dir / "after")
    stage2 = Bridge.run_v4_stage2_campaign([live_before, live_after], out_dir=work_dir / "campaign")
    for r in (live_after, stage2):
        if r["has_adapter_error"]:
            raise RuntimeError(r["diagnostics_payload"])

    # Save unified Xavier 6 checkpoint + lightweight GAUNTLET handoff bundle
    agent.save(dest_ckpt)
    handoff_ckpt = work_dir / "unified.pt"
    torch.save(
        {
            "core": agent.learner.core.state_dict(),
            "unified": agent.unified.adapter_state_dict(),
        },
        handoff_ckpt,
    )
    Bridge.export_v4_handoff_bundle(
        out_path=work_dir / "handoff.zip",
        model_id="updated",
        architecture_id="Xavier6Unified",
        source_commit_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        checkpoint_path=handoff_ckpt,
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier6_neural:load_unified_stream",
        snapshot_files=[Path(__file__).with_name("xavier6_neural.py")],
    )

    x5_bytes = base_path.stat().st_size
    x6_bytes = dest_ckpt.stat().st_size
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "steps": steps,
        "params": summary,
        "protected_ranks": ranks,
        "xavier5_checkpoint_bytes": x5_bytes,
        "xavier6_checkpoint_bytes": x6_bytes,
        "memory_reduction_pct": round(100.0 * (1.0 - x6_bytes / x5_bytes), 2),
        "xavier6_checkpoint_sha256": sha256_file(dest_ckpt),
        "peak_cuda_bytes": peak_vram,
        "shared_base_core_unchanged": core_unchanged,
        "original_worlds_preserved": len(orig_worlds),
        "archive_predictions_preserved": len(orig_mem),
        "before": before,
        "after": after,
        "unseen_drift_regimes": ["gain_crosstalk", "sign_shear"],
        "gauntlet": {
            "preflight": gate["counts"],
            "baseline": live_before["counts"],
            "updated": live_after["counts"],
            "campaign": stage2["counts"],
        },
    }
    metrics_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]))
