"""Replayable milestone 3 transfer pilot."""

import argparse
import time
import json
from pathlib import Path

import numpy as np
import torch

from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from experiments.dia03.active_campaign import ROOT, git, read
from experiments.dia03.loom import digest
from experiments.echo.train import atomic
from experiments.janus_unified.mind import restore
from experiments.janus_unified.train import Bridge, qualify
from experiments.milestone3 import PANELS, READERS, STAGES, lifetime

ARMS = READERS + STAGES


def paired(delta):
    rng = np.random.default_rng(20)
    draws = rng.choice(delta, (10000, len(delta))).mean(1)
    return [
        round(float(x * 100 / 128), 3)
        for x in [np.mean(delta), *np.percentile(draws, [2.5, 97.5])]
    ]


def summary(rows):
    out = {}
    for name, group in [
        ("all", rows),
        ("persistent", rows[::2]),
        ("changed", rows[1::2]),
    ]:
        out[name] = {}
        for panel in PANELS:
            data = [r["panels"][panel] for r in group]
            scores = {
                m: np.array([[x["correct"] for x in r["scores"][m]] for r in data])
                for m in ARMS
            }
            gains = {
                m: paired(scores["hundred"][:, 1] - scores[m][:, 1]) for m in ARMS[:-1]
            }
            gains["one_vs_three"] = paired(
                scores["hundred"][:, 0] - scores["janus"][:, 1]
            )
            for control in ("equal", "hundred"):
                gains["override_vs_" + control] = paired(
                    scores["override"][:, 1] - scores[control][:, 1]
                )
            plans = {
                m: sum(r["plan"][m] for r in data) for m in ("greedy", "lookahead")
            }
            out[name][panel] = {
                "n": len(data) * 128,
                "scores": {m: a.sum(0).tolist() for m, a in scores.items()},
                "gains": gains,
                "plans": plans,
                "planning_gain": paired(
                    [r["plan"]["lookahead"] - r["plan"]["greedy"] for r in data]
                ),
                "recent_parent_hits": sum(r["parents_correct"] for r in data),
            }
        out[name]["choices"] = {
            m: [sum(r["selected"]["hundred"][k] == i for r in group) for k in range(2)]
            for i, m in enumerate(READERS)
        }
    f = out["all"]["fanout"]
    out["reader_pass"] = all(f["gains"][m][1] > 0 for m in READERS)
    out["planning_pass"] = f["planning_gain"][1] > 0
    out["override_pass"] = (
        out["all"]["reversal"]["gains"]["override_vs_hundred"][1] > 0
        and f["gains"]["override_vs_hundred"][0] >= -2
        and f["gains"]["override_vs_equal"][1] > 0
    )
    return out


def freeze_common_offset(model):
    # A shared scalar cancels in softmax. Preserve its exact forward rounding
    # and checkpoint digest while removing the redundant degree of freedom.
    layer = model.edge[-1]
    if layer.out_features != 1:
        raise ValueError("not a common offset")
    offset = layer.bias.detach()
    del layer.bias
    layer.register_buffer("bias", offset)


def run(
    folder,
    weights,
    smoke,
    replay,
    drift=False,
    reset=False,
    trust=False,
    compact=False,
    renewal=False,
    sweep_id=None,
    deadline=None,
):
    renewal = renewal or sweep_id is not None
    compact = compact or renewal
    trust = trust or compact
    if trust and (reset or drift):
        raise ValueError("choose a single protocol")
    drift = drift or reset or trust
    if trust:
        from experiments import dia26

        arms, study, aggregate = dia26.ARMS, dia26.lifetime, dia26.summarize
        contrasts = dia26.PAIRS
        protocol = "docs/BALAH/DIA26_PLAN.md"
        if compact:
            from functools import partial

            arms, contrasts = dia26.COMPACT_ARMS, dia26.COMPACT_PAIRS
            study = partial(study, compact=True, renewal=renewal, sweep_id=sweep_id)
            aggregate = partial(aggregate, compact=True, renewal=renewal)
            protocol = "docs/BALAH/DIA29_PLAN.md"
            if renewal:
                protocol = (
                    "docs/BALAH/DIA30_PLAN.md"
                    if sweep_id is None
                    else "docs/BALAH/DIA31_32_PLAN.md"
                )
                arms = (*arms, "renew")
                contrasts = (*contrasts, ("renew", "compact"), ("renew", "cold"))
    elif drift:
        from experiments import dia24

        arms = dia24.ARMS
        study = dia24.lifetime
        aggregate = dia24.summarize
        protocol = "docs/BALAH/MILESTONE3C_PLAN.md"
        contrasts = [("adaptive", c) for c in arms[:-1]]
        if reset:
            from functools import partial

            study = partial(study, reset=True)
            aggregate = partial(aggregate, reset=True)
            arms = dia24.RESET_ARMS
            contrasts = dia24.RESET_PAIRS
            protocol = "docs/BALAH/DIA25_PLAN.md"
    else:
        arms, study, aggregate = ARMS, lifetime, summary
        protocol = "docs/BALAH/MILESTONE3B_PLAN.md"
        contrasts = [("hundred", c) for c in READERS] + [
            ("override", c) for c in ("equal", "hundred")
        ]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("keep receipts outside repo")
    folder.mkdir(exist_ok=replay)
    stage = folder / ("cold" if replay else "hot")
    stage.mkdir(exist_ok=True)
    source = (
        read(folder / "report.json")["source"] if replay else git("rev-parse", "HEAD")
    )
    scope = ("experiments", protocol, "gauntlet", "anra_v5")
    if git("status", "--porcelain", "--", *scope) or git(
        "diff", "--name-only", source, "HEAD", "--", *scope
    ):
        raise ValueError("source drift")
    adapter = restore(weights, "cpu", "numeric_readout")
    expected = next(
        r["weights"]
        for r in read(ROOT / "Experiment Result/BALAH/JANUS_UNIFIED_B.json")["records"]
        if r["name"] == "conditioned-307"
    )
    if adapter.get_parameter_digest() != expected:
        raise ValueError("wrong checkpoint")
    seeds = tuple(range(4 if smoke else 64))
    plan = compile_campaign_plan(
        CampaignDesignSpec(
            campaign_id=(
                f"BALAH-DIA31-{sweep_id}"
                if sweep_id is not None
                else "BALAH-DIA30"
                if renewal
                else "BALAH-DIA29"
                if compact
                else "BALAH-DIA26-28"
                if trust
                else "BALAH-DIA25"
                if reset
                else "BALAH-M3C"
                if drift
                else "BALAH-M3B"
            )
            + ("-SMOKE" if smoke else ""),
            source_commit=source,
            question="Do past tasks improve strategy selection under transfer?",
            rival="One fixed rule suffices.",
            falsifier="No paired gain against each fixed strategy.",
            focus=("core", "transfer", "measurement", "decisions"),
            arms=tuple(
                {
                    "arm_id": m,
                    "architecture": "JanusUnifiedB",
                    "optimizer": "none",
                    "recipe": m,
                }
                for m in arms
            ),
            seeds=seeds,
            blocks=(
                {
                    "block_id": "life",
                    "arms": arms,
                    "seeds": seeds,
                    "updates": 100,
                    "scale": "cpu",
                },
            ),
            contrasts=tuple(
                {"control_arm": c, "treatment_arm": m} for m, c in contrasts
            ),
            interventions=("noise", "drift", "history")
            if drift
            else ("history", "fanout", "reversal"),
            exposure={"tasks": 100, "purchases": 3},
            decision_gates=(
                {
                    "weights": expected,
                    "plan": digest((ROOT / protocol).read_text()),
                },
            ),
        )
    )
    if not replay:
        atomic(folder / "plan.json", plan)
    if read(folder / "plan.json") != json.loads(json.dumps(plan)) or len(
        plan["jobs"]
    ) != len(seeds) * len(arms):
        raise ValueError("scope drift")
    model = adapter.module.eval()
    freeze_common_offset(model)
    if adapter.get_parameter_digest() != expected:
        raise ValueError("offset conversion altered the checkpoint")
    torch.manual_seed(2400)
    pre = qualify(model, adapter, stage / "stage0")
    rows = []
    for i in seeds:
        if deadline is not None and time.monotonic() >= deadline:
            atomic(
                folder / "interrupted.json", dict(lifetimes=len(rows), replay=replay)
            )
            return False
        row = study(model, i, smoke)
        path = folder / f"life-{i}.json"
        if not replay:
            atomic(path, row)
        if read(path) != row:
            raise ValueError("life drift")
        rows.append(row)
    hot = Bridge.run_v4_stage1_checkpoint(
        adapter, batch_size=32, out_dir=stage / "stage1"
    )
    if (
        hot["has_adapter_error"]
        or hot["counts"]["FAIL"]
        or adapter.get_parameter_digest() != expected
    ):
        raise ValueError(hot["counts"])
    reports = [
        {
            "model_id": m,
            "device": "cpu",
            "case_outcomes": {
                str(i): r["panels"]["gradual" if drift else "fanout"]["scores"][m][1][
                    "first"
                ]
                for i, r in enumerate(rows)
            },
            "training_metadata": {
                "n_seeds": len(rows),
                "attempted_updates": 100,
                "successful_updates": 100,
                "effective_batch_size": len(rows),
                "unit": "public lesson exposures",
            },
        }
        for m in arms
    ]
    gate = Bridge.run_v4_stage2_campaign(reports, out_dir=stage / "stage2")
    if (
        gate["has_adapter_error"]
        or gate["coverage_summary"]["measured"] < 2
        or not any(
            v["test_id"] == "G01" and v["status"] == "PASS" for v in gate["verdicts"]
        )
    ):
        raise ValueError(gate["counts"])
    report = dict(
        aggregate(rows),
        source=source,
        weights=expected,
        stage0=pre,
        stage1=hot["counts"],
        stage2=gate["counts"],
        history_digest=digest(rows),
        scientifically_complete=False,
    )
    if sweep_id is not None:
        report["missing_rate"] = (0.1, 0.3, 0.5, 0.7)[sweep_id % 4]
    if not replay:
        atomic(folder / "report.json", report)
    if read(folder / "report.json") != report:
        raise ValueError("report drift")
    print(
        report["history_digest"],
        report["checks"] if drift else (report["reader_pass"], report["planning_pass"]),
        report["stage2"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--drift", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--trust", action="store_true")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--renewal", action="store_true")
    run(**vars(p.parse_args()))
