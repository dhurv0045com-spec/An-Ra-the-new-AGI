"""Matched operation-replay and interface tests for Xavier 4."""

import json
import subprocess
import sys
from pathlib import Path
from random import Random

import torch

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier3 import explore
from .xavier3_trial import adapter, gate, score
from .xavier4 import Xavier4
from .xavier4_env import modified


def update(agent, name, rows, policy):
    used = []
    errors = 0
    for start in range(0, len(rows), 12):
        batch = rows[start : start + 12]
        i = agent.first_error(name, batch)
        errors += int(i is not None)
        if policy == "recent":
            agent.replay.pop(name, None)
        if policy == "prefix":
            _, status = agent.review(name, batch)
            used.extend(batch if i is None else batch[: i + 1])
        else:
            status = agent.repair(name, batch)
            used.extend(batch)
        if status not in ("confirmed", "repaired"):
            raise RuntimeError(status)
    table = agent.worlds[name].table().tolist()
    return {
        "records": len(agent.replay[name]),
        "consumed": len(used),
        "divergences": errors,
        "violations": sum(table[s][a] != t for s, a, t in used),
    }


def run(original, output, work, metrics, follow=False):
    torch.set_num_threads(4)
    agent = Xavier4.load(original, "cuda")
    old = {k: v.table() for k, v in agent.worlds.items()}
    rows = []
    reports = []
    for seed in range(6201, 6209) if follow else range(6101, 6109):
        for kind in ("cargo",) if follow else ("interface", "cargo"):
            step = modified(seed, kind)
            data = explore(
                step,
                seed % 256,
                96 if follow else 64 if kind == "interface" else 192,
                seed,
            )
            folder = work / f"{kind}{seed}"
            gate_counts = gate(
                adapter(agent.worlds["source"], f"source{seed}"),
                step,
                data,
                folder / "preflight",
            )
            modes = (
                ("direct", "action_only", "bind")
                if kind == "interface"
                else ("direct", "recent", "prefix", "full")
            )
            cost = 0
            if follow:
                modes = ("full", "targeted", "random")
            for mode in modes:
                extra = []
                name = f"{kind}_{mode}"
                notes = {}
                if mode == "bind":
                    status = agent.bind(name, "source", data)
                    if status != "bound":
                        raise RuntimeError(status)
                    notes["status"] = status
                else:
                    model = agent.add_world(name, "source")
                    if mode == "action_only":
                        notes["mapping"] = model.align(data)
                    elif mode != "direct":
                        notes.update(update(agent, name, data, mode))
                if mode == "targeted":
                    extra = agent.clarify(name, step, 8)
                    cost = len(extra)
                if mode == "random":
                    pool = sorted(set(range(2048)) - {s * 8 + a for s, a, _ in data})
                    for pair in Random(seed + 400).sample(pool, cost):
                        s, a = divmod(pair, 8)
                        extra.append((s, a, step(s, a)))
                        agent.repair(name, extra[-1:])
                if follow:
                    notes["probes"] = len(extra)
                model = agent.worlds[name]
                stats = score(model, step, data + extra, seed)
                rows.append(
                    {"seed": seed, "domain": kind, "mode": mode, **notes, **stats}
                )
                if mode in ("full", "bind", "targeted", "random"):
                    live = Bridge.run_v4_stage1_checkpoint(
                        adapter(model, f"{name}_{seed}"), out_dir=folder / mode
                    )
                    if live["has_adapter_error"]:
                        raise RuntimeError(live["diagnostics_payload"])
                    reports.append(live)
                    rows[-1].update(gate=gate_counts, live=live["counts"])
                if follow or seed != 6108 or mode not in ("full", "bind"):
                    del agent.worlds[name]
                    agent.replay.pop(name, None)
            assert all(torch.equal(agent.worlds[k].table(), v) for k, v in old.items())
        print(seed, flush=True)
    stage2 = Bridge.run_v4_stage2_campaign(reports, out_dir=work / "campaign")
    if stage2["has_adapter_error"]:
        raise RuntimeError(stage2["diagnostics_payload"])
    if follow:
        metrics.write_text(
            json.dumps(
                {
                    "device": torch.cuda.get_device_name(),
                    "rows": rows,
                    "campaign": stage2["counts"],
                },
                indent=2,
            )
            + "\n"
        )
        return
    agent.save(output)
    loaded = Xavier4.load(output)
    assert loaded.replay == agent.replay
    assert all(
        torch.equal(loaded.worlds[k].table(), v.table())
        for k, v in agent.worlds.items()
    )
    torch.save(agent.worlds["cargo_full"].state_dict(), work / "cargo.pt")
    Bridge.export_v4_handoff_bundle(
        out_path=work / "cargo.zip",
        model_id="cargo_full_6108",
        architecture_id="Xavier3Dynamics",
        source_commit_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkpoint_path=work / "cargo.pt",
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier3:load_dynamics",
        snapshot_files=[Path(__file__).with_name("xavier3.py")],
    )
    metrics.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "rows": rows,
                "campaign": stage2["counts"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), follow="--follow" in sys.argv[5:])
