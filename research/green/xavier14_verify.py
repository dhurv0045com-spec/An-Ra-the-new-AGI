"""Check frozen baseline, new neural layer, and saved online tasks with the same scorer."""

import json
import sys
import zipfile
from pathlib import Path

import torch

from .xavier14_neural import Neural14
from .xavier14_neural_train import stage
from .xavier14_train import Bridge, record, revision


def arm(path):
    return json.loads((path / "GAUNTLET_GPU_SCORECARD.json").read_text())["arms"][0]


def verify(root, prior, out):
    out.mkdir(parents=True)
    report = {"revision": revision(), "scientifically_complete": False}
    base = arm(prior)
    initial = Neural14.load(root / "neural.pt", "cuda")
    final = Neural14.load(root / "continual.pt", "cuda")
    for k, v in initial.state_dict().items():
        if not torch.equal(v, final.state_dict()[k]):
            raise RuntimeError("changed neural state")
    pre = stage(initial, out, "new", report)
    post = stage(final, out, "continual", report)
    record(
        report,
        "campaign",
        Bridge.run_v4_stage2_campaign([base, pre, post], out_dir=out / "campaign"),
    )
    bundle = out / "continual.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="continual",
        architecture_id="Neural14",
        source_commit_sha=revision(),
        checkpoint_path=root / "continual.pt",
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier14_neural:load_bundle",
        snapshot_files=[
            Path(__file__).with_name(k)
            for k in ("xavier14_neural.py", "xavier14_online.py")
        ],
    )
    if zipfile.ZipFile(bundle).testzip() is not None:
        raise RuntimeError("damaged archive")
    record(
        report,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    old = base["case_outcomes"]
    new = arm(out / "new")["case_outcomes"]
    if (
        new != arm(out / "continual")["case_outcomes"]
        or new != arm(out / "cold")["case_outcomes"]
    ):
        raise RuntimeError("case drift")
    if old.keys() != new.keys():
        raise RuntimeError("unpaired panel")
    report["paired"] = {
        "n": len(old),
        "baseline_correct": sum(old.values()),
        "new_correct": sum(new.values()),
        "gains": sum(new[k] and not old[k] for k in old),
        "losses": sum(old[k] and not new[k] for k in old),
    }
    print(report["paired"], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
