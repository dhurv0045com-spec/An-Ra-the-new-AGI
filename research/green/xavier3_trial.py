"""Exploratory comparisons: active vs random and transfer vs scratch."""

import json
import subprocess
import sys
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier3 import Xavier3, compose, explore


def environment(domain):
    # Only the simulator knows the actuator wiring and prerequisites.
    def step(s, a):
        if domain == "foreign":
            a = (a + 3) % 8
        if a < 4:
            return s ^ (1 << a)
        if domain == "grid":
            return s ^ (1 << a) if (s & 3) == a - 4 else s
        gate = a - 4
        mask = 1 << a
        if domain == "warehouse":
            if a == 6:
                gate = 0
            if a == 7:
                mask |= 1 << 5
        return s ^ mask if s & (1 << gate) else s

    return step


def score(model, step, data, seed):
    table = model.table().tolist()
    known = {(s, a) for s, a, _ in data}
    held = [(s, a) for s in range(256) for a in range(8) if (s, a) not in known]
    rng = Random(seed + 800)
    wins = solved = length = rollouts = 0
    for _ in range(64):
        start, mid, goal = rng.sample(range(256), 3)
        paths = compose(table, start, [mid, goal])
        if paths is not None:
            solved += 1
            state = start
            correct = True
            for path, target in zip(paths, (mid, goal), strict=True):
                length += len(path)
                for a in path:
                    state = step(state, a)
                correct &= state == target
            wins += correct
        true = pred = start
        for _ in range(16):
            action = rng.randrange(8)
            true = step(true, action)
            pred = table[pred][action]
        rollouts += true == pred
    return {
        "distinct": len(known),
        "held": len(held),
        "correct": sum(table[s][a] == step(s, a) for s, a in held),
        "complete": sum(
            table[s][a] == step(s, a) for s in range(256) for a in range(8)
        ),
        "rollout16": rollouts,
        "planned": solved,
        "goals": wins,
        "actions": length,
    }


def adapter(module, name):
    return Bridge.build_live_adapter(
        model_id=name,
        architecture_id="Xavier3Dynamics",
        module=module,
        io_contract="numeric_readout",
        device="cuda:0",
    )


def gate(adp, step, data, directory):
    seen = {(s, a) for s, a, _ in data}
    dataset = {k: [] for k in ("train", "eval")}
    for s in range(256):
        for a in range(8):
            dataset["train" if (s, a) in seen else "eval"].append(
                {"facts": [s, a], "parent_id": f"{s}-{a}", "gold": step(s, a)}
            )
    report = Bridge.run_v4_stage0_preflight(
        adp,
        dataset=dataset,
        fail_fast=True,
        loss_fn=lambda w: F.binary_cross_entropy_with_logits(
            w, w.new_tensor([0, 1, 0, 1])
        ),
        out_dir=directory,
    )
    if not report["preflight_passed"]:
        raise RuntimeError(report["verdicts"][-1])
    return report["counts"]


def run(previous, output, metrics, work, grid=False):
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    agent = Xavier3.load(previous, "cuda")
    rows = []
    checks = []
    reports = []
    for seed in range(5301, 5305) if grid else range(5201, 5205):
        agent.worlds.clear()
        arms = (
            ("source", "panel", None, True, 512),
            ("random", "panel", None, False, 512),
            ("random96", "warehouse", None, False, 96),
            ("scratch", "warehouse", None, True, 96),
            ("adapted", "warehouse", "source", True, 96),
            ("sparse", "warehouse", None, True, 96),
            ("aligned", "warehouse", "source", True, 96),
            ("remapped", "foreign", "source", True, 96),
            ("unrelated", "foreign", "source", True, 96),
            ("foreign_scratch", "foreign", None, True, 96),
        )
        if grid:
            arms = (
                arms[0],
                ("grid_raw", "grid", None, True, 192),
                ("grid_sparse", "grid", None, True, 192),
                ("grid_pairs", "grid", None, True, 192),
                ("grid_transfer", "grid", "source", True, 192),
            )
        for name, domain, parent, active, n in arms:
            torch.manual_seed(seed)
            step = environment(domain)
            data = explore(step, seed % 256, n, seed, active)
            model = agent.add_world(name, parent)
            adp = adapter(model, f"{name}_{seed}")
            folder = work / f"{name}_{seed}"
            s0 = gate(adp, step, data, folder / "preflight")
            mapping = (
                model.align(data)
                if name in ("aligned", "remapped", "grid_transfer")
                else {}
            )
            loss = model.fit(data)
            sparse = (
                model.simplify(data) if name in ("aligned", "sparse", "remapped") else 0
            )
            if name in ("grid_pairs", "grid_transfer", "grid_sparse"):
                sparse = model.simplify(data, pairs_allowed=name != "grid_sparse")
            stats = score(model, step, data, seed)
            rows.append(
                {
                    "seed": seed,
                    "arm": name,
                    "loss": loss,
                    "mapping": mapping,
                    "simplified": sparse,
                    **stats,
                }
            )
            live = Bridge.run_v4_stage1_checkpoint(adp, out_dir=folder / "live")
            if live["has_adapter_error"]:
                raise RuntimeError(live["diagnostics_payload"]["adapter_errors"])
            reports.append(live)
            checks.append(
                {"name": name, "seed": seed, "gate": s0, "live": live["counts"]}
            )
            print(
                seed,
                name,
                stats["complete"],
                stats["goals"],
                live["counts"],
                flush=True,
            )
            if name == "source":
                original = model.table()
            else:
                assert torch.equal(agent.worlds["source"].table(), original)
    campaign = Bridge.run_v4_stage2_campaign(reports, out_dir=work / "campaign")
    print(campaign["counts"])
    if campaign["has_adapter_error"]:
        raise RuntimeError(campaign["diagnostics_payload"]["adapter_errors"])
    if grid:
        if campaign["counts"]["ADAPTER_ERROR"]:
            raise RuntimeError("campaign wiring")
        for name in ("grid_raw", "grid_sparse", "grid_pairs"):
            del agent.worlds[name]
        source_agent = Xavier3.load(previous, "cuda")
        source_agent.worlds["grid"] = agent.worlds["grid_transfer"]
        agent = source_agent
    for name in (
        "random",
        "random96",
        "scratch",
        "foreign_scratch",
        "unrelated",
        "sparse",
        "adapted",
    ):
        if name in agent.worlds:
            del agent.worlds[name]
    agent.save(output)
    restored = Xavier3.load(output)
    for name, m in agent.worlds.items():
        assert torch.equal(restored.worlds[name].table(), m.table())
    selected = "grid" if grid else "aligned"
    torch.save(agent.worlds[selected].state_dict(), work / "dynamics.pt")
    Bridge.export_v4_handoff_bundle(
        out_path=work / "Xavier3-handoff.zip",
        model_id="grid_transfer_5304" if grid else "aligned_5204",
        architecture_id="Xavier3Dynamics",
        source_commit_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkpoint_path=work / "dynamics.pt",
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier3:load_dynamics",
        snapshot_files=[Path(__file__).with_name("xavier3.py")],
    )
    metrics.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "peak": torch.cuda.max_memory_allocated(),
                "rows": rows,
                "checks": checks,
                "campaign": campaign["counts"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), grid="--grid" in sys.argv[5:])
