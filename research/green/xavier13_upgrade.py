"""Fit an independent memory on a completed Xavier 13 agent. Preserve its byte-only control."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .xavier13 import Xavier13Agent
from .xavier13_train import Bridge, evaluate, record, revision
from .xavier13_reasoning import hooks, fit_policy, population, utilities, predict
from .xavier8_core import build_xavier8_hooks


def fingerprint(net):
    digest = hashlib.sha256()
    for key, t in sorted(net.state_dict().items()):
        digest.update(key.encode())
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run(source, out, seed):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "agent.pt").resolve() == source.resolve():
        raise ValueError("use a separate directory")
    agent = Xavier13Agent.load(source, "cuda")
    if agent.decision_memory is not None:
        raise ValueError("use the base agent")
    d = {
        "revision": revision(),
        "seed": seed,
        "scientifically_complete": False,
        "device": torch.cuda.get_device_name(),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "network_parameters": agent.network.count(),
        "network_before": fingerprint(agent.network),
    }

    def stage(name, api, gate_only=False):
        ad = Bridge.build_live_adapter(
            model_id=name,
            architecture_id="Xavier13Choice",
            io_contract="choice_scorer",
            device="cuda:0",
            **api,
        )
        key = name + "_gate"
        record(
            d,
            key,
            Bridge.run_v4_stage0_preflight(
                ad,
                fail_fast=True,
                out_dir=out / key,
                loss_fn=lambda w: F.cross_entropy(
                    w.reshape(-1, w.shape[-1]),
                    torch.zeros(
                        w.numel() // w.shape[-1], dtype=torch.long, device=w.device
                    ),
                ),
            ),
            True,
        )
        if not gate_only:
            return record(
                d, name, Bridge.run_v4_stage1_checkpoint(ad, out_dir=out / name)
            )

    stage("initial", hooks(agent), True)
    base = stage("byte", build_xavier8_hooks(agent.network.reason, "cuda"))
    d["retention_before"] = evaluate(agent, seed)
    agent.decision_memory = fit_policy(seed + 101, "cuda")
    d["additional_floats"] = sum(t.numel() for t in agent.decision_memory.values())
    panel = population(16384, seed + 202, "cuda")
    truth = utilities(panel)
    action = predict(panel, agent.decision_memory).argmax(1)
    d["decision_validation"] = {
        "n": len(panel),
        "agreement": (action == truth.argmax(1)).float().mean().item(),
        "mean_regret": (truth.amax(1) - truth.gather(1, action[:, None]).squeeze(1))
        .mean()
        .item(),
    }
    upgraded = stage("hybrid", hooks(agent))
    record(
        d,
        "campaign",
        Bridge.run_v4_stage2_campaign([base, upgraded], out_dir=out / "campaign"),
    )
    path = out / "agent.pt"
    agent.save(path)
    fresh = Xavier13Agent.load(path, "cuda")
    d["network_after"] = fingerprint(fresh.network)
    d["retention_after"] = evaluate(fresh, seed)
    if (
        d["network_before"] != d["network_after"]
        or d["retention_before"] != d["retention_after"]
    ):
        raise RuntimeError("retention mismatch")
    if not all(
        torch.equal(t, fresh.decision_memory[k])
        for k, t in agent.decision_memory.items()
    ):
        raise RuntimeError("decision memory changed")
    bundle = out / "hybrid.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="hybrid",
        architecture_id="Xavier13Choice",
        source_commit_sha=revision(),
        checkpoint_path=path,
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier13_reasoning:load_hybrid",
        snapshot_files=[
            Path(__file__).with_name(f)
            for f in ("xavier13.py", "xavier13_reasoning.py")
        ],
    )
    record(
        d,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    d["agent_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "upgrade.json").write_text(json.dumps(d, indent=2) + "\n")
    print("COMPLETE", d["decision_validation"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=13001)
    a = p.parse_args()
    run(a.agent, a.out, a.seed)
