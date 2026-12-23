"""Exploratory sequential learning on verified states and noisy sensor readouts."""

import json
import subprocess
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier9_trial import panel
from .xavier91 import SkillBook, Xavier91, rules


def teach_sequence(book):
    rng = Random(10101)
    prior = {}
    rows = []
    control = SkillBook()
    checks = 0
    for i in range(24):
        name = f"skill-{i}"
        bits = rng.sample(range(8), 3)
        mapping = rng.randrange(1, 255)
        target = [
            (mapping >> sum(((s >> b) & 1) << j for j, b in enumerate(bits))) & 1
            for s in range(256)
        ]
        states = rng.sample(range(256), 256)
        pool, test = states[:128], states[128:]
        row = {"name": name, "bits": bits, "mapping": mapping}
        for key, memory in (("active", book), ("random", control)):
            for n in range(128):
                s = memory.request(name, pool) if key == "active" else pool[n]
                if s is None:
                    break
                if memory.teach(name, s, target[s]) == "ready":
                    break
            row[key] = len(memory.logs[name])
            table = memory.table(name)
            row[key + "_hits"] = sum(int(table[s] == target[s]) for s in test)
        prior[name] = book.table(name).copy()
        for k, t in prior.items():
            if k != name:
                np.testing.assert_array_equal(book.table(k), t)
                checks += 1
        rows.append(row)
    return rows, checks


def noisy(agent, kind, seed, adapt=False):
    x, y = panel(seed, kind, 2048)
    name = "skill-0"
    y = agent.skills.table(name)[y.numpy()]
    agent.core.calibrator.reset_online()
    p = (
        agent.skill_stream(name, x)
        if adapt
        else torch.cat([agent.skill_probabilities(name, b) for b in x.split(128)])
    ).tolist()
    agent.core.calibrator.reset_online()
    # Independent audit prefix. No updates during the scored suffix.
    agent.skills.errors[name] = [[0, 0] for _ in range(10)]
    for v, g in zip(p[:1024], y[:1024], strict=True):
        agent.skills.reflect(name, max(v, 1 - v), bool((v >= 0.5) == g))
    counts = {k: {"answers": 0, "errors": 0} for k in ("always", "score", "feedback")}
    for v, g in zip(p[1024:], y[1024:], strict=True):
        decision = agent.skills.decide(name, v, allow_query=False)
        for k, take in (
            ("always", True),
            ("score", max(v, 1 - v) >= 0.95),
            ("feedback", decision["action"] == "answer"),
        ):
            if take:
                counts[k]["answers"] += 1
                counts[k]["errors"] += int((v >= 0.5) != g)
    return counts


def run(source, work, report):
    work.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(10102)
    agent = Xavier91.from_core_checkpoint(source, "cuda")
    model = agent.core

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
        "steps": 0,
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

    probe = panel(10104, "stress", 512)[0]
    original = agent.read(probe)
    result["rules"] = len(rules())
    result["tasks"], result["retention_checks"] = teach_sequence(agent.skills)
    result["noisy"] = {
        k: noisy(agent, k, 10105 + i)
        for i, k in enumerate(
            ("moderate", "stress", "channel_dropout", "adversarial_polarity_flip")
        )
    }
    result["fresh"] = {
        k: {str(a): noisy(agent, k, 10205 + i, a) for a in (False, True)}
        for i, k in enumerate(
            ("moderate", "stress", "channel_dropout", "adversarial_polarity_flip")
        )
    }
    agent.skills.errors["skill-0"] = [[0, 0] for _ in range(10)]
    result["unchanged"] = int((agent.read(probe) == original).sum())
    assert result["unchanged"] == len(probe)
    agent.save(work / "Xavier91.pt")
    loaded = Xavier91.load(work / "Xavier91.pt", "cuda")
    assert torch.equal(loaded.read(probe), original)
    assert loaded.skills.state() == agent.skills.state()
    for row in result["tasks"]:
        np.testing.assert_array_equal(
            loaded.skills.table(row["name"]), agent.skills.table(row["name"])
        )
    print(result["noisy"], flush=True)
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

    report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
