"""Separate trust probes from Gauntlet's interface/integrity checks."""
from pathlib import Path
import torch
from torch.nn import functional as F
from anra_v5.palantiri import GauntletBridge as Bridge
from gauntlet.v4.bundle import load_handoff_bundle
from .model import adapter, BLOCK
from .world import data_fixture, stream, loss, oracle, estimated, adaptive


def qualify(model, name, directory):
    device = next(model.parameters()).device
    live = adapter(model, name)
    tokens, _ = stream(733, 4, 2, device)

    def gradients(mode):
        model.zero_grad(set_to_none=True)
        parts = 2 if mode == "micro" else 1
        for x in tokens.chunk(parts):
            (loss(model(x.flatten(1)), x)/parts).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()]).detach()

    def objective(w):
        return F.binary_cross_entropy_with_logits(w, w.new_tensor([0., 1., 0., 1.]))

    # Native GRU supports backward in eval mode for the A02 reachability audit.
    with torch.backends.cudnn.flags(enabled=False):
        report = Bridge.run_v4_stage0_preflight(
            live, dataset=data_fixture(), loss_fn=objective, train_step_fn=gradients,
            out_dir=directory, fail_fast=True)
    model.zero_grad(set_to_none=True)
    passed = {v["test_id"] for v in report["verdicts"] if v["status"] == "PASS"}
    if not report["passed"] or not {"H01","D01","D02","D03","D04","A01","A02","L01","L03"} <= passed:
        raise RuntimeError(f"stage 0 {report['verdicts']}")
    return live


@torch.no_grad()
def measure(model, seed, b, objects):
    device = next(model.parameters()).device
    model.eval()
    results = {}
    for regime in ("stable", "volatile", "mixed", "outside", "stable>volatile", "volatile>stable"):
        x, truth = stream(seed, b, objects, device, regime)
        y = x[:, :, 1:].float()
        bayes = oracle(x, regime)[:, :, :-1]
        pred = model(x.flatten(1)).reshape_as(x)[:, :, :-1].sigmoid()
        if not torch.isfinite(pred).all():
            raise FloatingPointError("nonfinite readout")
        # Last quarter, excluding object boundaries.
        tail = slice(3*objects//4, None)
        def error(z):
            return float(((z-y)**2)[:, tail].mean())
        def accuracy(z):
            return float(((z[:, tail] > .5) == truth[:, tail, 1:].bool()).float().mean())
        row = dict(brier=error(pred), oracle=error(bayes), estimated=error(estimated(x)[:, :, :-1]),
                   adaptive=error(adaptive(x)[:, :, :-1]), copy=error(x[:, :, :-1].float()),
                   state_acc=accuracy(pred), oracle_state=accuracy(bayes),
                   first=float(((pred[:, 0]-y[:, 0])**2).mean()),
                   by_object=((pred-y)**2).mean((0, 2)).tolist())
        # Counterfactual probes. Identical 00001 suffix, different histories.
        x[:, -1, :] = 0
        x[:, -1, 4] = 1
        row["contradiction"] = float(model(x.flatten(1)).reshape_as(x)[:, -1, 4].sigmoid().mean())
        row["bayes_contradiction"] = float(oracle(x, regime)[:, -1, 4].mean())
        row["estimated_contradiction"] = float(estimated(x)[:, -1, 4].mean())
        row["adaptive_contradiction"] = float(adaptive(x)[:, -1, 4].mean())
        results[regime] = row
    # Mixed batch makes the between-life permutation an informative intervention.
    stable, _ = stream(seed+1, b, objects, device, "stable")
    volatile, _ = stream(seed+2, b, objects, device, "volatile")
    pair = torch.stack((stable, volatile), 1).flatten(0, 1)
    changes = {}
    for intervention in ("none", "no_lag2", "erase", "permute"):
        p = model(pair.flatten(1), intervention).reshape_as(pair).sigmoid()
        changes[intervention] = float(((p[:, -1, :-1]-pair[:, -1, 1:])**2).mean())
    results["ablation"] = changes
    return results


def finish(model, live, path, source, test_seed, b, objects):
    model.eval()
    before = live.get_parameter_digest()
    metrics = measure(model, test_seed, b, objects)
    stage1 = Bridge.run_v4_stage1_checkpoint(live, batch_size=64, out_dir=path/"stage1")
    if stage1["has_adapter_error"] or live.get_parameter_digest() != before:
        raise RuntimeError("Stage 1 wiring or mutation error")
    if any(v["status"] == "FAIL" and v["test_id"].startswith("I") for v in stage1["verdicts"]):
        raise RuntimeError("Integrity failure in Stage 1")
    ckpt = path/"model.pt"
    torch.save(dict(weights=model.state_dict(), arm=model.arm, width=model.width,
                    name=live.model_id), ckpt)
    bundle = path/"handoff.zip"
    Bridge.export_v4_handoff_bundle(
        bundle, model_id=live.model_id, architecture_id=live.architecture_id,
        source_commit_sha=source, checkpoint_path=ckpt, io_contract=live.io_contract,
        loader_entrypoint="experiments.echo.model:restore",
        snapshot_files=[Path(__file__).with_name("model.py")])
    cold = load_handoff_bundle(bundle, device=str(next(model.parameters()).device))
    if cold.get_parameter_digest() != before or measure(cold.module, test_seed, b, objects) != metrics:
        raise RuntimeError("Cold replay mismatch")
    return dict(metrics=metrics, stage1=stage1, weights=before, cold_replay=True)
