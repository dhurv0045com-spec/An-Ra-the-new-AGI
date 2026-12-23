"""Continuous open-context benchmark. Only the evaluator knows the generating functions."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier9_trial import panel
from .xavier10 import ConceptNet, Xavier10, fit


def stream(seed):
    g = torch.Generator().manual_seed(seed)
    centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12
    directions = torch.linalg.qr(torch.randn(6, 16, 3, generator=g)).Q
    for wave in range(4):
        ids = torch.arange(3 * wave, 3 * wave + 3)

        def draw(n, noise=0.0, ids=ids):
            truth = ids.repeat_interleave(n)
            truth = truth[torch.randperm(len(truth), generator=g)]
            residual = torch.randn(len(truth), 16, generator=g)
            u, v, w = torch.bmm(residual[:, None], directions[truth % 6]).squeeze(1).T
            labels = (u + 0.65 * v * w > 0).long()
            observed = labels ^ (torch.rand(len(truth), generator=g) < noise).long()
            return residual + centers[truth], observed, truth

        yield draw(256), draw(384, 0.30), draw(768), draw(256), draw(512)


def experiment(agent, seed, initial):
    bank = agent.concepts
    rows = []
    retained = []
    checks = 0
    for wave, (raw, train, verified, audit, test) in enumerate(stream(seed)):
        discovered = bank.discover(raw[0])
        print("wave", seed, wave, discovered, flush=True)
        x, y, truth = test
        routes = bank.route(x).cpu()
        for i in discovered:
            report = bank.learn(i, train[:2], verified[:2], audit[:2], initial)
            take = routes == i
            features = x[take].cuda() - bank.centers[i]
            row = {
                "wave": wave,
                "id": i,
                "n": int(take.sum()),
                "truth": int(truth[take].mode().values),
                "purity_hits": int(truth[take].bincount().max()),
            }
            for k in ("draft", "selected"):
                model = report.pop(k)
                with torch.no_grad():
                    pred = model(features).argmax(1).cpu()
                row[k] = int((pred == y[take]).sum())
            keep = bank.route(verified[0]).cpu() == i
            fresh = fit(
                deepcopy(initial),
                verified[0][keep].cuda() - bank.centers[i],
                verified[1][keep].cuda(),
                48,
                0.004,
            )
            with torch.no_grad():
                row["clean_only"] = int(
                    (fresh(features).argmax(1).cpu() == y[take]).sum()
                )
            row.update(report)
            row["head"] = bank.links[i]
            rows.append(row)
        pred = bank.predict(x).cpu()
        for r in rows:
            if r["wave"] == wave:
                mask = routes == r["id"]
                r["correct"] = int(((pred == y) & mask).sum())
                r["answered"] = int(((pred >= 0) & mask).sum())
        for old_x, old_out in retained:
            now = bank.predict(old_x).cpu()
            assert torch.equal(now, old_out)
            checks += len(now)
        retained.append((x, pred))
    g = torch.Generator().manual_seed(seed + 800)
    ood = torch.randn(512, 16, generator=g)
    midpoint = (bank.centers[0] + bank.centers[1]) / 2
    ambiguous = midpoint + 0.1 * torch.randn(256, 16, generator=g).cuda()
    return {
        "ambiguous_answers": int((bank.predict(ambiguous) >= 0).sum()),
        "seed": seed,
        "rows": rows,
        "retention": checks,
        "heads": len(bank.heads),
        "ood_answers": int((bank.predict(ood) >= 0).sum()),
    }, retained


def run(source, work, report):
    work.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(11001)
    initial = ConceptNet().cuda().eval()

    def adapter(model, name):
        return Bridge.build_live_adapter(
            model_id=name,
            architecture_id="Xavier10Concept",
            module=model,
            io_contract="numeric_readout",
            device="cuda:0",
            predict_numeric_fn=model.numeric,
        )

    first = next(stream(11021))
    data = {}
    for split, (x, y, _) in zip(("train", "eval"), (first[1], first[3]), strict=True):
        data[split] = [
            {"facts": v, "parent_id": f"{split}-{i}", "gold": str(t)}
            for i, (v, t) in enumerate(zip(x.tolist(), y.tolist(), strict=True))
        ]
    result = {
        "device": torch.cuda.get_device_name(),
        "head_params": sum(p.numel() for p in initial.parameters()),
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
    for seed in (11021, 11022, 11023):
        agent = Xavier10.upgrade(source, "cuda")
        original = agent.skills.state()
        old = {k: agent.skills.table(k).copy() for k in agent.skills.logs}
        probe = panel(11020, "stress", 512)[0]
        states = agent.read(probe)
        run_result, retained = experiment(agent, seed, initial)
        assert torch.equal(states, agent.read(probe))
        assert agent.skills.state() == original
        run_result["legacy_skills"] = len(old)
        run_result["unchanged_sensor"] = len(states)
        print(
            "scores",
            *[
                sum(r[k] for r in run_result["rows"])
                for k in ("draft", "selected", "correct", "answered")
            ],
            flush=True,
        )
        result["runs"].append(run_result)
    path = work / "Xavier10.pt"
    agent.save(path)
    loaded = Xavier10.load(path, "cuda")
    assert torch.equal(states, loaded.read(probe))
    assert all((loaded.skills.table(k) == v).all() for k, v in old.items())
    assert all(torch.equal(loaded.concepts.predict(x).cpu(), y) for x, y in retained)
    trained = agent.concepts.heads[0]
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
    path = work / "head.pt"
    torch.save(trained.state_dict(), path)
    bundle = work / "head.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="trained",
        architecture_id="Xavier10Concept",
        source_commit_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        checkpoint_path=path,
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier10:load_head",
        snapshot_files=[Path(__file__).with_name("xavier10.py")],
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
