"""CPU campaign for the Janus 3 reliability readers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from anra_v5.palantiri import GauntletBridge as Bridge
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from experiments import janus3 as mind
from experiments.dia03.active_campaign import ROOT, git, read
from experiments.dia03.loom import digest
from experiments.echo.train import atomic
from experiments.janus3_study import PANELS, corpus, panel_data, score
from gauntlet.v4.bundle import load_handoff_bundle

ARMS = ("neural", "residual")


def loss(model, x, target):
    p = model(x[:, None])[:, 0].softmax(-1)
    return -(p[:, None] * target).sum(-1).clamp_min(1e-30).log().mean()


def step(model, opt, data, seed, i):
    idx = torch.randint(
        len(data[0]), (32,), generator=torch.Generator().manual_seed(seed * 1000 + i)
    )
    opt.zero_grad(set_to_none=True)
    value = loss(model, *(t[idx] for t in data))
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()


def fit(path, arm, seed, steps, source, data, fixture):
    name = path.name
    path.mkdir()
    torch.manual_seed(seed)
    net = mind.Janus3(arm == "residual")
    live = mind.adapter(net, name)
    x, y = (v[:: len(v) // 4][:4] for v in data)

    def grad(mode):
        net.zero_grad(set_to_none=True)
        n = 2 if mode == "micro" else 1
        for a, b in zip(x.chunk(n), y.chunk(n), strict=True):
            (loss(net, a, b) / n).backward()
        return torch.cat([p.grad.flatten() for p in net.parameters()])

    with torch.no_grad():
        net.eval()
        torch.testing.assert_close(
            net(x[:, None]), torch.cat([net(v[:, None]) for v in x.split(1)])
        )
        if not torch.isfinite(net(torch.tensor([[0xB5]]))).all():
            raise ValueError("decode")
    gate = Bridge.run_v4_stage0_preflight(
        live,
        dataset=fixture,
        train_step_fn=grad,
        loss_fn=lambda w: torch.nn.functional.binary_cross_entropy_with_logits(
            w, w.new_tensor([0.0, 1.0, 0.0, 1.0])
        ),
        out_dir=path / "stage0",
        fail_fast=True,
    )
    if (
        not gate["preflight_passed"]
        or gate["has_adapter_error"]
        or gate["counts"]["PASS"] < 9
    ):
        raise ValueError([v for v in gate["verdicts"] if v["status"] != "PASS"])
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for i in range(steps):
        step(net, opt, data, seed, i)
        if i == 0:
            atomic(
                path / "step1.pt",
                {
                    "net": net.state_dict(),
                    "opt": opt.state_dict(),
                    "seed": seed,
                    "next": 1,
                    "rng": torch.get_rng_state(),
                },
            )
        if i == 1:
            saved = torch.load(path / "step1.pt", weights_only=True)
            other = mind.Janus3(arm == "residual")
            other.load_state_dict(saved["net"])
            copy = torch.optim.AdamW(other.parameters())
            copy.load_state_dict(saved["opt"])
            torch.set_rng_state(saved["rng"])
            step(other, copy, data, saved["seed"], saved["next"])
            torch.testing.assert_close(
                net.state_dict(), other.state_dict(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                opt.state_dict(), copy.state_dict(), rtol=0, atol=0
            )
    net.eval()
    before = live.get_parameter_digest()
    hot = Bridge.run_v4_stage1_checkpoint(live, batch_size=32, out_dir=path / "stage1")
    if (
        hot["has_adapter_error"]
        or hot["counts"]["FAIL"]
        or live.get_parameter_digest() != before
    ):
        raise ValueError(hot["counts"])
    atomic(
        path / "weights.pt",
        {"name": name, "residual": net.residual, "weights": net.state_dict()},
    )
    Bridge.export_v4_handoff_bundle(
        path / "handoff.zip",
        model_id=name,
        architecture_id=live.architecture_id,
        source_commit_sha=source,
        checkpoint_path=path / "weights.pt",
        io_contract=live.io_contract,
        loader_entrypoint="experiments.janus3:restore",
        snapshot_files=[Path(mind.__file__)],
    )
    atomic(
        path / "hot.json",
        {
            "stage0": gate["counts"],
            "stage1": hot["counts"],
            "weights": before,
            "parameters": sum(p.numel() for p in net.parameters()),
        },
    )
    print(name, hot["counts"], flush=True)
    return net


def run(folder, smoke, replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("external folder only")
    folder.mkdir(exist_ok=replay)
    source = (
        read(folder / "plan.json")["spec"]["source_commit"]
        if replay
        else git("rev-parse", "HEAD")
    )
    scope = ("experiments", "docs/BALAH/JANUS3_PLAN.md", "gauntlet", "anra_v5")
    if git("status", "--porcelain", "--", *scope) or git(
        "diff", "--name-only", source, "HEAD", "--", *scope
    ):
        raise ValueError("source drift")
    seeds, steps = ((37,), 2) if smoke else ((41, 43, 47), 256)
    plan = compile_campaign_plan(
        CampaignDesignSpec(
            campaign_id=f"BALAH-J3-{steps}",
            source_commit=source,
            question="Can outcome supervision separate faulty sensors from faulty diagrams?",
            rival="Analytic averaging suffices.",
            falsifier="Missing paired gains or regressions",
            arms=tuple(
                {
                    "arm_id": m,
                    "architecture": "janus3",
                    "optimizer": "AdamW",
                    "recipe": m,
                }
                for m in ARMS
            ),
            seeds=seeds,
            blocks=(
                {
                    "block_id": "train",
                    "arms": ARMS,
                    "updates": steps,
                    "seeds": seeds,
                    "scale": "cpu",
                },
            ),
            contrasts=({"control_arm": "neural", "treatment_arm": "residual"},),
            interventions=("noise", "wiring", "repeat"),
            exposure={"effective_batch": 32, "interventions": 2},
            required_observables=("correct", "nll"),
            decision_gates=(
                {"plan": digest((ROOT / "docs/BALAH/JANUS3_PLAN.md").read_text())},
            ),
        )
    )
    if not replay:
        atomic(folder / "plan.json", plan)
    if read(folder / "plan.json") != json.loads(json.dumps(plan)) or len(
        plan["jobs"]
    ) != 2 * len(seeds):
        raise ValueError("plan drift")
    groups = defaultdict(list)
    for panel, a, b in corpus(smoke):
        if panel == "training":
            data, fixture = a, b
        else:
            groups[panel].append((a, b))
    panels = {k: panel_data(cases) for k, cases in groups.items()}
    results = {k: score(v) for k, v in panels.items()}
    receipts = {}
    gates = {}
    for seed in seeds:
        stage = []
        for arm in ARMS:
            name = f"{arm}-{seed}"
            path = folder / name
            if not replay:
                net = fit(path, arm, seed, steps, source, data, fixture)
            cold = load_handoff_bundle(path / "handoff.zip", device="cpu")
            receipts[name] = read(path / "hot.json")
            before = cold.get_parameter_digest()
            for k, v in panels.items():
                metrics = score(v, cold.module)
                if not replay and metrics != score(v, net):
                    raise ValueError("reload drift")
                results[k][name] = metrics
            if (
                before != receipts[name]["weights"]
                or before != cold.get_parameter_digest()
            ):
                raise ValueError("weight drift")
            stage.append(
                {
                    "model_id": name,
                    "device": "cpu",
                    "case_outcomes": {
                        f"{k}/{j}": v
                        for k in PANELS[:4]
                        for j, v in enumerate(results[k][name]["first"])
                    },
                    "training_metadata": {
                        "n_seeds": 1,
                        "seed": seed,
                        "attempted_updates": steps,
                        "successful_updates": steps,
                        "effective_batch_size": 32,
                    },
                }
            )
        g = Bridge.run_v4_stage2_campaign(
            stage, out_dir=folder / f"paired-{seed}-{replay}"
        )
        if (
            g["has_adapter_error"]
            or g["coverage_summary"]["measured"] != 2
            or not any(
                v["test_id"] == "G01" and v["status"] == "PASS" for v in g["verdicts"]
            )
        ):
            raise ValueError(g["counts"])
        gates[str(seed)] = g["counts"]
    if not replay:
        atomic(folder / "metrics.json", results)
    if read(folder / "metrics.json") != results:
        raise ValueError("measurement drift")
    report = summary(results, seeds)
    report.update(
        source=source,
        protocol=plan["protocol_sha256"],
        receipts=receipts,
        stage2=gates,
        digest=digest(results),
        scientifically_complete=False,
    )
    if not replay:
        atomic(folder / "report.json", report)
    if read(folder / "report.json") != report:
        raise ValueError("aggregate drift")
    print(report["decision"], report["digest"])


def summary(results, seeds):
    totals = {}
    n = len(results["clean"]["bayes"]["first"])
    for m in results["clean"]:

        def combine(names, m=m):
            return sum(results[k][m]["correct"] for k in names)

        known = PANELS[:4]
        row = {
            "standard": combine(known),
            "challenge": combine(PANELS[4:]),
            "repeat": combine([k + "_repeat" for k in known]),
            "panels": [combine([k]) for k in PANELS],
        }
        if "change" in results["clean"][m]:
            row["detection"] = sum(
                (p > 0.5) == (k in ("rewired", "both"))
                for k in known
                for p in results[k][m]["change"]
            )
            row["nll"] = sum(results[k][m]["nll"] for k in known) / 4
        totals[m] = row
    decisions = {}
    for arm in ARMS:
        models = [totals[f"{arm}-{s}"] for s in seeds]
        ok = all(
            min(v["standard"] for v in models) > totals[c]["standard"]
            and all(
                sum(v["panels"][i] for v in models) / len(models)
                >= totals[c]["panels"][i] - 0.02 * 5 * n
                for i in range(4)
            )
            for c in ("fixed", "repair", "bayes")
        )
        decisions[arm] = "REPLICATE" if ok and len(seeds) == 3 else "HOLD"
    return {"decision": decisions, "per_panel": n, "totals": totals}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
