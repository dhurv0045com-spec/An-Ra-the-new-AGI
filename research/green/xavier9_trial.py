"""Local exploratory qualification. No sealed confirmation or remote execution."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier7_core import Xavier7Core
from .xavier7_experiences import sensor_v7
from .xavier9 import Xavier9Core, load_xavier9

REGIMES = (
    "adversarial_polarity_flip",
    "gradual_random_walk",
    "gain_crosstalk",
    "channel_dropout",
    "stress",
    "moderate",
    "sign_shear",
    "mild_crosstalk",
    "unseen_signs",
)


def panel(seed, regime, n=512):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(256, (n,), generator=g)
    if regime == "unseen_signs":
        x = sensor_v7(y, g, "mild_crosstalk").view(-1, 4, 4)
        signs = torch.tensor([1 if (seed >> j) & 1 else -1 for j in range(4)])
        return (x * signs).flatten(1), y
    return sensor_v7(y, g, regime), y


@torch.no_grad()
def compare(net, seeds):
    base = Xavier7Core(cfg=net.cfg).cuda().eval()
    base.load_state_dict(
        {k: v for k, v in net.state_dict().items() if not k.startswith("calibrator.")},
        strict=False,
    )
    rows = []
    for seed in seeds:
        for regime in REGIMES:
            x, y = panel(seed, regime)
            x, y = x.cuda(), y.cuda()
            net.calibrator.reset_online()
            base.calibrator.reset_online()
            fixed = net.decode(x)[0]
            prior = []
            for block in x.split(64):
                prior.append(base.decode(block)[0])
                base.calibrator.observe_batch(block)
            online = net.stream_states(x)
            assert torch.equal(online[:64], fixed[:64])
            rows.append(
                {
                    "seed": seed,
                    "regime": regime,
                    "n": len(y),
                    "frozen": int((fixed == y).sum()),
                    "x7": int((torch.cat(prior) == y).sum()),
                    "x9": int((online == y).sum()),
                }
            )
    net.calibrator.reset_online()
    return rows


def run(work, report):
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(9010)
    torch.set_num_threads(4)
    model = Xavier9Core().cuda().eval()

    def adapter(name):
        return Bridge.build_live_adapter(
            model_id=name,
            architecture_id="Xavier9Core",
            module=model,
            io_contract="numeric_readout",
            device="cuda:0",
            predict_numeric_fn=model.numeric,
        )

    data = {}
    for split, seed in (("train", 9011), ("eval", 9012)):
        x, y = panel(seed, "moderate", 128)
        data[split] = [
            {"facts": v, "parent_id": f"{split}-{i}", "gold": str(t)}
            for i, (v, t) in enumerate(zip(x.tolist(), y.tolist(), strict=True))
        ]
    result = {
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": torch.cuda.get_device_name(),
        "steps": 256,
    }

    def record(key, r):
        print(key, r["counts"], flush=True)
        result[key] = r["counts"]
        if (
            r["has_adapter_error"]
            or r["counts"]["FAIL"]
            or not r.get("preflight_passed", True)
        ):
            raise RuntimeError(key)
        return r

    record(
        "gate",
        Bridge.run_v4_stage0_preflight(
            adapter("init"),
            fail_fast=True,
            dataset=data,
            out_dir=work / "gate",
            loss_fn=lambda w: F.cross_entropy(
                w[None], w.new_tensor([1], dtype=torch.long)
            ),
        ),
    )
    before = record(
        "before",
        Bridge.run_v4_stage1_checkpoint(adapter("init"), out_dir=work / "before"),
    )
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 256, eta_min=0.00002)
    x, y = panel(9013, "moderate", 256 * 64)
    for i, (batch, target) in enumerate(
        zip(x.cuda().split(64), y.cuda().split(64), strict=True)
    ):
        opt.zero_grad(set_to_none=True)
        out = model(batch).reshape(-1, 4, 5)
        gold = model.state_digits[target]
        loss = F.cross_entropy(
            out[:, :, :4].flatten(0, 1), gold.flatten()
        ) + 0.2 * F.binary_cross_entropy_with_logits(
            out[:, :, 4], (out[:, :, :4].argmax(-1) != gold).float()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 64 == 0:
            print(i, float(loss.detach()), flush=True)
    model.eval()
    result["rows"] = compare(model, range(9101, 9105))
    after = record(
        "after",
        Bridge.run_v4_stage1_checkpoint(adapter("trained"), out_dir=work / "after"),
    )
    record(
        "campaign",
        Bridge.run_v4_stage2_campaign([before, after], out_dir=work / "campaign"),
    )
    path = work / "Xavier9.pt"
    torch.save(model.export_state(), path)
    bundle = work / "x9.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="trained",
        architecture_id="Xavier9Core",
        source_commit_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkpoint_path=path,
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier9:load_xavier9",
        snapshot_files=[
            Path(__file__).with_name(n) for n in ("xavier7_core.py", "xavier9.py")
        ],
    )
    record(
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=work / "cold", device="cuda:0"
        ),
    )
    loaded = load_xavier9(path, "cuda", None)["module"]
    assert compare(loaded, range(9101, 9105)) == result["rows"]
    report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
