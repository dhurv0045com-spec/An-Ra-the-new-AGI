"""Local synthetic instrument trial. Only the evaluator has access to clean responses."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier9_trial import panel
from .xavier11 import Xavier11, controls


class Instrument:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.matrix = torch.randn(16, 12, generator=g) * 0.35
        self.noise = torch.Generator().manual_seed(seed + 500)
        self.n = 0

    def reference(self, x):
        a, b, c = (x @ self.matrix).chunk(3, dim=1)
        return (a + 0.45 * b * c).tanh()

    def observe(self, x):
        self.n += len(x)
        return self.reference(x) + 0.07 * torch.randn(len(x), 4, generator=self.noise)


@torch.no_grad()
def evaluate(net, tests):
    return [F.mse_loss(net(x.cuda()).cpu(), y).item() for x, y in tests]


def run(source, work, report, design="active"):
    work.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(12001)
    agent = Xavier11.upgrade(source, "cuda")
    initial = agent.lab.model

    def adapter(model, name):
        return Bridge.build_live_adapter(
            model_id=name,
            architecture_id="Xavier11Forecaster",
            module=model,
            io_contract="numeric_readout",
            device="cuda:0",
            predict_numeric_fn=model.numeric,
        )

    data = {}
    g = torch.Generator().manual_seed(12002)
    fixture = Instrument(12003)
    for split in ("train", "eval"):
        x = controls(128, 12, g)
        data[split] = [
            {"facts": v, "parent_id": f"{split}-{i}", "gold": str(t)}
            for i, (v, t) in enumerate(
                zip(x.tolist(), fixture.observe(x).argmax(1).tolist(), strict=True)
            )
        ]
    result = {
        "device": torch.cuda.get_device_name(),
        "forecaster_parameters": sum(p.numel() for p in initial.parameters()),
        "runs": [],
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

    pre = adapter(initial, "init")
    record(
        "gate",
        Bridge.run_v4_stage0_preflight(
            pre,
            fail_fast=True,
            dataset=data,
            out_dir=work / "gate",
            loss_fn=lambda w: F.cross_entropy(
                w[None], w.new_tensor([1], dtype=torch.long)
            ),
        ),
    )
    before = record(
        "before", Bridge.run_v4_stage1_checkpoint(pre, out_dir=work / "before")
    )
    start = deepcopy(agent.lab)
    prior = panel(12004, "stress", 512)[0]
    states = agent.read(prior)
    concepts = agent.concepts
    cx = concepts.centers.cpu().repeat_interleave(128, 0) + torch.randn(
        len(concepts.links) * 128, 16, generator=g
    )
    old = concepts.predict(cx)
    skills = agent.skills.state()
    result["design"] = design
    seeds = (12121, 12122, 12123) if design == "active" else (13201, 13202, 13203)
    for seed in seeds:
        widths = (4, 8, 12) if design == "active" else (12,)
        tests = []
        ref = Instrument(seed)
        for width in widths:
            x = controls(512, width, g)
            tests.append((x, ref.reference(x)))
        for arm in ("head", "random", design):
            agent.lab = deepcopy(start)
            lab = agent.lab
            lab.rng.manual_seed(seed + 700)
            env = Instrument(seed)
            run = {
                "seed": seed,
                "arm": arm,
                "initial": evaluate(lab.model, tests),
                "waves": [],
            }
            for width in widths:
                lab.collect(env.observe, width, "random" if arm == "random" else design)
                r = lab.improve(head_only=arm == "head")
                r["unrouted"] = evaluate(lab.model, tests)
                r["test"] = evaluate(lab.predict, tests)
                for j, previous in enumerate(run["waves"]):
                    assert previous["test"][j] == r["test"][j]
                assert torch.equal(agent.read(prior), states)
                assert torch.equal(concepts.predict(cx), old)
                assert agent.skills.state() == skills
                run["waves"].append(r)
                print(
                    seed,
                    arm,
                    width,
                    r["step"],
                    r["blocks_changed"],
                    [round(v, 4) for v in r["test"]],
                    flush=True,
                )
            assert env.n == 176 * len(widths)
            run["energy"] = [
                float(row[0].square().sum(1).mean()) for row in lab.history
            ]
            run["observations"] = env.n
            result["runs"].append(run)
            if arm == "head":
                trace = lab.history
            if arm == design:
                assert all(
                    torch.equal(a, b)
                    for row, other in zip(trace, lab.history, strict=True)
                    for a, b in zip(row, other, strict=True)
                )
    result["protected"] = {
        "states": len(states),
        "concepts": len(cx),
        "skills": len(agent.skills.logs),
    }
    agent.save(work / "Xavier11.pt")
    restored = Xavier11.load(work / "Xavier11.pt", "cuda")
    assert torch.equal(restored.read(prior), states)
    assert torch.equal(restored.concepts.predict(cx), old)
    assert restored.skills.state() == skills
    assert evaluate(restored.lab.predict, tests) == r["test"]
    assert restored.lab.losses() == lab.losses()
    trained = agent.lab.model
    after = record(
        "after",
        Bridge.run_v4_stage1_checkpoint(
            adapter(trained, "trained"), out_dir=work / "after"
        ),
    )
    record(
        "campaign",
        Bridge.run_v4_stage2_campaign([before, after], out_dir=work / "campaign"),
    )
    path = work / "forecaster.pt"
    torch.save(
        {"cfg": trained.encoder.cfg.__dict__, "weights": trained.state_dict()}, path
    )
    bundle = work / "forecaster.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="trained",
        architecture_id="Xavier11Forecaster",
        source_commit_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkpoint_path=path,
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier11:load_forecaster",
        snapshot_files=[Path(__file__).with_name("xavier11.py")],
    )
    record(
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=work / "cold", device="cuda:0"
        ),
    )
    result["peak_bytes"] = torch.cuda.max_memory_allocated()
    report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *sys.argv[4:])
