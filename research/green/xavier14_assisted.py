"""Paired assisted versus unassisted checkpoint evaluation."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from .xavier14 import Xavier14Agent, assisted_hooks
from .xavier14_train import Bridge, record, revision


def run(path, out, prior):
    out.mkdir(parents=True)
    report = {"source": revision()}
    agent = Xavier14Agent.load(path, device="cuda")
    ad = Bridge.build_live_adapter(
        model_id="assisted",
        architecture_id="Xavier14Agent",
        io_contract="choice_scorer",
        device="cuda:0",
        **assisted_hooks(agent),
    )
    record(
        report,
        "gate",
        Bridge.run_v4_stage0_preflight(
            ad,
            fail_fast=True,
            out_dir=out / "gate",
            loss_fn=lambda w: F.cross_entropy(
                w.reshape(-1, w.size(-1)),
                torch.zeros(w.numel() // w.size(-1), dtype=torch.long, device=w.device),
            ),
        ),
        True,
    )
    live = record(
        report, "live", Bridge.run_v4_stage1_checkpoint(ad, out_dir=out / "live")
    )
    original = json.loads((prior / "GAUNTLET_GPU_SCORECARD.json").read_text())["arms"][
        0
    ]
    record(
        report,
        "campaign",
        Bridge.run_v4_stage2_campaign([original, live], out_dir=out / "campaign"),
    )
    bundle = out / "agent.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="assisted",
        architecture_id="Xavier14Agent",
        source_commit_sha=revision(),
        checkpoint_path=path,
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier14:load_assisted",
        snapshot_files=[Path(__file__).with_name("xavier14.py")],
    )
    record(
        report,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
