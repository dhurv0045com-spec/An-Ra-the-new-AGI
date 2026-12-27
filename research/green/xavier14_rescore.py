"""Re-evaluate saved pilot checkpoints with stable per-request scoring."""

import json
import sys
from pathlib import Path

from .xavier14 import Xavier14
from .xavier14_train import Bridge, gate, record, revision


def run(source, out):
    out.mkdir(parents=True)
    result = {"source": revision()}
    arms = []
    for name in ("fresh", "protected"):
        m = Xavier14.load(source / (name + ".pt"), "cuda")
        ad = gate(m, out, result, name)
        arms.append(
            record(
                result, name, Bridge.run_v4_stage1_checkpoint(ad, out_dir=out / name)
            )
        )
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    record(
        result,
        "campaign",
        Bridge.run_v4_stage2_campaign(arms, out_dir=out / "campaign"),
    )
    bundle = out / "handoff.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="protected",
        architecture_id="Xavier14",
        source_commit_sha=revision(),
        checkpoint_path=source / "protected.pt",
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier14:load_bundle",
        snapshot_files=[Path(__file__).with_name("xavier14.py")],
    )
    record(
        result,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
