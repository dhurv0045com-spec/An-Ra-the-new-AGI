"""Small CUDA run. Supervision is restricted to calibration and retained records."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier4 import Xavier4
from .xavier5_sensor import StreamEncoder, sensor


def adapter(net, name):
    def predict(prompts):
        values = [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts]
        return net.decode(torch.tensor(values, device="cuda"))[0].tolist()

    return Bridge.build_live_adapter(
        model_id=name,
        architecture_id="Xavier5Stream",
        module=net,
        io_contract="numeric_readout",
        device="cuda:0",
        predict_numeric_fn=predict,
    )


@torch.no_grad()
def measure(net, data):
    return {
        name: int(
            (
                torch.cat([net.decode(x.cuda())[0].cpu() for x in views.split(128)])
                == labels
            ).sum()
        )
        for name, (views, labels) in data.items()
    }


def run(path, work, metrics):
    torch.manual_seed(7101)
    torch.set_num_threads(4)
    original = Xavier4.load(path)
    net = StreamEncoder(original.learner).cuda()
    g = torch.Generator().manual_seed(7102)
    steps = 192
    labels = torch.randint(256, (steps * 48,), generator=g)
    examples = sensor(labels, g)
    valid = original.learner.memory.answers >= 0
    old = original.learner.memory.views[valid]
    gold = original.learner.memory.answers[valid].long()
    evaluation = {}
    for name, offset, sigma in (
        ("pilot", 0.0, 0.30),
        ("shift", 0.55, 0.22),
        ("stress", 0.8, 0.30),
    ):
        ids = torch.randint(256, (1024,), generator=g)
        evaluation[name] = (sensor(ids, g, offset, sigma), ids)
    evaluation["archive"] = old, gold

    def rows(x, y):
        return [
            {"facts": v, "parent_id": str(v), "gold": str(t)}
            for v, t in zip(x.tolist(), y.tolist(), strict=True)
        ]

    dataset = {
        "train": rows(torch.cat([examples, old]), torch.cat([labels, gold])),
        "eval": rows(*evaluation["shift"]),
    }
    ad = adapter(net, "before")
    gate = Bridge.run_v4_stage0_preflight(
        ad,
        fail_fast=True,
        dataset=dataset,
        out_dir=work / "gate",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    if not gate["preflight_passed"]:
        raise RuntimeError(gate["verdicts"][-1])
    print("preflight", gate["counts"], flush=True)
    live = Bridge.run_v4_stage1_checkpoint(ad, out_dir=work / "before")
    if live["has_adapter_error"]:
        raise RuntimeError(live["diagnostics_payload"])
    report = {
        "device": torch.cuda.get_device_name(),
        "steps": steps,
        "gate": gate["counts"],
        "before": measure(net, evaluation),
        "archive_size": len(gold),
        "trainable": sum(p.numel() for p in net.core.parameters()),
    }
    print(report, flush=True)
    opt = torch.optim.AdamW(net.core.parameters(), lr=0.000035, foreach=False)
    net.train()
    for i in range(steps):
        ids = torch.randint(len(old), (16,), generator=g)
        part = slice(i * 48, (i + 1) * 48)
        x = torch.cat([examples[part], old[ids]]).cuda()
        target = torch.cat([labels[part], gold[ids]])
        digits = ((target[:, None] >> torch.tensor([6, 4, 2, 0])) & 3).cuda()
        output = net(x).reshape(-1, 4, 5)
        logits = output[:, :, :4]
        errors = (logits.argmax(-1) != digits).float()
        loss = F.cross_entropy(
            logits.flatten(0, 1), digits.flatten()
        ) + 0.2 * F.binary_cross_entropy_with_logits(output[:, :, 4], errors)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not i:
            assert all(
                p.grad is not None and p.grad.abs().max() > 0
                for p in net.core.parameters()
            )
        torch.nn.utils.clip_grad_norm_(
            net.core.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        if (i + 1) % 48 == 0:
            print(i + 1, float(loss.detach()), flush=True)
    net.eval()
    report["after"] = measure(net, evaluation)
    report["changed_tensors"] = sum(
        not torch.equal(a, b.cpu())
        for a, b in zip(
            original.learner.core.parameters(), net.core.parameters(), strict=True
        )
    )
    report["total_tensors"] = len(list(net.core.parameters()))
    report["peak"] = torch.cuda.max_memory_allocated()
    final = Bridge.run_v4_stage1_checkpoint(
        adapter(net, "updated"), out_dir=work / "after"
    )
    stage2 = Bridge.run_v4_stage2_campaign([live, final], out_dir=work / "campaign")
    for tag, r in zip(
        ("baseline", "updated", "campaign"), (live, final, stage2), strict=True
    ):
        if r["has_adapter_error"]:
            raise RuntimeError(r["diagnostics_payload"])
        report[tag] = r["counts"]
    torch.save(net.state_dict(), work / "stream.pt")
    Bridge.export_v4_handoff_bundle(
        out_path=work / "handoff.zip",
        model_id="updated",
        architecture_id="Xavier5Stream",
        source_commit_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkpoint_path=work / "stream.pt",
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier5_sensor:load_stream",
        snapshot_files=[Path(__file__).with_name("xavier5_sensor.py")],
    )
    print(report)
    metrics.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
