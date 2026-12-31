"""Palantiri and GAUNTLET symbolic campaign for DIA-33."""

import argparse
import json
from pathlib import Path

from anra_v5.palantiri import GauntletBridge as Bridge, write_json_safe
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from anra_v5.planthir.native_runtime import audit_serial_vs_batched_parity
from experiments.dia03.active_campaign import ROOT, git, read
from experiments.dia03.active_study import require
from experiments.dia03.loom import digest
from experiments import (
    dia33,
    dia33b,
    dia34,
    dia34b,
    dia35,
    dia36,
    dia37,
    dia38,
    dia39,
    dia40,
    dia41,
)
from experiments.dia33 import (
    FULL,
    probe,
    PANELS,
    world,
    execute,
)

PLAN = "docs/BALAH/DIA33_PLAN.md"


def design(source, cohort, reverse=False, active=False, refresh=False):
    active = active or refresh
    if active and reverse:
        raise ValueError("choose one study")
    arms = (
        dia34b.ARMS
        if refresh
        else dia34.ARMS
        if active
        else dia33b.ARMS
        if reverse
        else dia33.ARMS
    )
    blocks = []
    for j, panel in enumerate(PANELS):
        start = (
            330000
            + 100000 * active
            + 80000 * refresh
            + 40000 * reverse
            + 1000 * j
            + {"smoke": 10000, "study": 0, "repeat": 20000}[cohort]
        )
        blocks.append(
            dict(
                block_id=panel,
                arms=arms,
                updates=36 if active else 48,
                scale="symbolic",
                seeds=list(range(start, start + (4 if cohort == "smoke" else 64))),
            )
        )
    spec = CampaignDesignSpec(
        campaign_id=(
            "BALAH-DIA34B-"
            if refresh
            else "BALAH-DIA34-"
            if active
            else "BALAH-DIA33B-"
            if reverse
            else "BALAH-DIA33-"
        )
        + cohort,
        source_commit=source,
        question="Does regenerating candidates improve adaptive questions?"
        if refresh
        else "Can adaptive queries discriminate rival rules?"
        if active
        else "Can observation-guided search synthesize an unseen executable rule?",
        rival="Reweighting the original candidates suffices."
        if refresh
        else "A fixed question order suffices."
        if active
        else "Blind proposals or fixed selection suffice.",
        falsifier="No paired gain in either fresh cohort.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            dict(arm_id=m, architecture="symbolic", optimizer="none", recipe=m)
            for m in arms
        ),
        blocks=tuple(blocks),
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(
            dict(control_arm="frozen", treatment_arm=m) for m in ("refresh", "explore")
        )
        if refresh
        else tuple(dict(control_arm=m, treatment_arm=arms[0]) for m in arms[1:]),
        required_observables=("program", "exact", "correct"),
        interventions=("feedback", "noise", "composition"),
        decision_gates=(
            {
                "registration": digest(
                    (
                        ROOT
                        / (
                            "docs/BALAH/DIA34B_PLAN.md"
                            if refresh
                            else "docs/BALAH/DIA34_PLAN.md"
                            if active
                            else "docs/BALAH/DIA33B_PLAN.md"
                            if reverse
                            else PLAN
                        )
                    ).read_text()
                )
            },
        ),
        exposure={"initial": 24, "purchases": 12, "unseen": 96}
        if active
        else {"observations": 48, "unseen": 208},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))


def qualify_policy(source, stage, study=dia34b):
    from functools import lru_cache
    from gauntlet.ivil import IvilSubject, IVIL_PROBE_SPECS, execute_ivil_probe
    from anra_v5.planthir.native_runtime import verify_interrupt_resume_bit_exactness
    from anra_v5.planthir.discovery_scorecard import build_three_axis_scorecard

    subject = IvilSubject(
        subject_id=study.__name__.split(".")[-1],
        display_name=study.__name__.split(".")[-1].upper().replace("DIA", "DIA-"),
        model_family="symbolic",
        backend_kind="python",
        source_branch="BALAH",
        source_commit=source,
        device="cpu",
        actual_param_count=getattr(study, "PARAMETERS", 0),
        causal_mask_fn=lru_cache(maxsize=1)(study.causal_probe),
    )
    # ARCH05 applies to the symbolic interview. A small frozen reranker
    # does not expose neural training hooks.
    spec, fn = next(
        pair for pair in IVIL_PROBE_SPECS if pair[0].probe_id == "IVIL-ARCH05"
    )
    hooks = execute_ivil_probe(spec, fn, subject).to_dict()
    write_json_safe(stage / "hooks.json", hooks)
    require(hooks["status"] == "PASS", "IVIL adapter")
    gate = Bridge.run_ivil_stage0_kill_gate(subject)
    write_json_safe(stage / "ivil.json", gate)
    require(gate["passed"] and gate["causal_mask_status"] == "PASS", "causal leak")
    resume = verify_interrupt_resume_bit_exactness(
        study.resume_runner, total_steps=12, resume_at_step=6, loss_atol=0
    )
    write_json_safe(stage / "resume.json", resume)
    require(resume["passed"], "resume drift")
    score = build_three_axis_scorecard(ivil_report={"subjects": [gate]})
    return subject, dict(
        scorecard=score, causal=subject.causal_mask_fn(), resume=resume["status"]
    )


def preflight(blocks, stage, active=False, subject=None, active_world=dia34.world):
    data = {"train": [], "eval": []}
    serial = []
    batch = []
    for b in blocks:
        for seed in b["seeds"]:
            if active:
                target, table, mask, _, _, test = active_world(b["block_id"], seed)
                evaluation = dia34.bits(test)
            else:
                target, table, mask, _ = world(b["block_id"], seed)
                evaluation = FULL ^ mask
            a = [execute(target, x) for x in range(256)]
            z = [table >> x & 1 for x in range(256)]
            serial.append(a)
            batch.append(z)
            for side, mark in (("train", 1), ("eval", 0)):
                x = probe(mask if mark else evaluation, seed)
                data[side].append(
                    dict(
                        parent_id=f"{seed}/{x}",
                        facts=dict(seed=seed, x=x, program=target),
                        gold=str(a[x]),
                        oracle_expected=str(z[x]),
                    )
                )
    data["rows"] = data["train"] + data["eval"]
    gate = Bridge.run_v4_stage0_preflight(
        None,
        dataset=data,
        fail_fast=True,
        causal_subject=subject,
        require_causal_mask=subject is not None,
    )
    write_json_safe(stage / "stage0.json", gate)
    require(
        gate["preflight_passed"]
        and not gate["has_adapter_error"]
        and gate["counts"]["PASS"] == 4,
        "stage0",
    )
    parity = audit_serial_vs_batched_parity(serial, batch, atol=0)
    write_json_safe(stage / "parity.json", parity)
    require(parity["passed"] and serial == batch, "parity")
    return gate["counts"]


def run(
    folder,
    cohort,
    replay,
    reverse=False,
    active=False,
    refresh=False,
    pruning=False,
    unknown_size=False,
    reliability=False,
    recovery=False,
    verification=False,
    transfer=False,
    trust=False,
):
    extended = (
        pruning
        or unknown_size
        or reliability
        or recovery
        or verification
        or transfer
        or trust
    )
    if (
        extended
        and sum(
            (
                active,
                reverse,
                refresh,
                pruning,
                unknown_size,
                reliability,
                recovery,
                verification,
                transfer,
                trust,
            )
        )
        > 1
    ):
        raise ValueError("choose one study")
    active = active or extended or refresh
    study = (
        dia41
        if trust
        else dia40
        if transfer
        else dia39
        if verification
        else dia38
        if recovery
        else dia37
        if reliability
        else dia36
        if unknown_size
        else dia35
        if pruning
        else dia34b
        if refresh
        else dia34
        if active
        else dia33b
        if reverse
        else dia33
    )
    arms = study.ARMS
    require(
        not folder.resolve().is_relative_to(ROOT.resolve()),
        "keep raw histories outside Git",
    )
    folder.mkdir(exist_ok=replay)
    source = (
        read(folder / "plan.json")["spec"]["source_commit"]
        if replay
        else git("rev-parse", "HEAD")
    )
    scope = (
        "experiments",
        "gauntlet",
        "anra_v5",
        PLAN,
        "docs/BALAH/DIA33B_PLAN.md",
        "docs/BALAH/DIA34_PLAN.md",
        "docs/BALAH/DIA34B_PLAN.md",
        "docs/BALAH/DIA35_PLAN.md",
        "docs/BALAH/DIA36_PLAN.md",
        "docs/BALAH/DIA37_PLAN.md",
        "docs/BALAH/DIA38_PLAN.md",
        "docs/BALAH/DIA39_PLAN.md",
        "docs/BALAH/DIA39_CORRECTION.md",
        "docs/BALAH/DIA40_PLAN.md",
        "docs/BALAH/DIA41_PLAN.md",
    )
    require(
        not git("status", "--porcelain", "--", *scope)
        and not git("diff", "--name-only", source, "HEAD", "--", *scope),
        "source drift",
    )
    plan = (
        study.design(source, cohort)
        if extended
        else design(source, cohort, reverse, active, refresh)
    )
    if not replay:
        write_json_safe(folder / "plan.json", plan)
    require(plan == read(folder / "plan.json"), "plan drift")
    stage = folder / ("replay" if replay else "execution")
    stage.mkdir(exist_ok=True)
    blocks = plan["spec"]["blocks"]
    subject, checks = (
        qualify_policy(source, stage, study) if refresh or extended else (None, {})
    )
    pre = preflight(
        blocks, stage, active, subject, study.world if extended else dia34.world
    )
    times = (
        {}
        if recovery or verification or transfer or trust
        else dict.fromkeys(arms, 0.0)
    )
    trial = study.Campaign().trial if trust else study.trial
    rows = []
    jobs = []
    for b in blocks:
        p = b["block_id"]
        for seed in b["seeds"]:
            r = trial(p, seed, times) if extended else trial(p, seed)
            path = folder / f"history-{seed}.json"
            if not replay:
                write_json_safe(path, r)
            require(read(path) == r, "history mismatch")
            rows.append(r)
            jobs.extend(f"{p}-{m}-{seed}" for m in arms)
    require(sorted(jobs) == sorted(j["job_id"] for j in plan["jobs"]), "scope mismatch")
    exposure = {
        m: sum(r["cases"]["late"]["outcomes"][m]["labels"] for r in rows)
        if verification
        else (37 if trust else 36 if active else 48) * len(rows)
        for m in arms
    }
    reports = [
        dict(
            model_id=m,
            device="cpu",
            case_outcomes={str(r["seed"]): r["arms"][m]["first"] for r in rows},
            training_metadata=dict(
                n_seeds=len(rows),
                attempted_updates=exposure[m],
                successful_updates=exposure[m],
                effective_batch_size=1,
            ),
        )
        for m in arms
    ]

    def check_exposure(reports, filename, expected):
        gate = Bridge.run_v4_stage2_campaign(reports)
        write_json_safe(stage / filename, gate)
        require(
            not gate["has_adapter_error"]
            and gate["coverage_summary"]["measured"] == 2
            and any(
                v["test_id"] == "G01" and v["status"] == expected
                for v in gate["verdicts"]
            ),
            filename,
        )
        return gate

    # Variable stopping is an intervention in DIA-39. Keep the full G01
    # failure visible and separately require equal cost for its matched arms.
    mismatch = verification and len(set(exposure.values())) > 1
    gate = check_exposure(reports, "stage2.json", "FAIL" if mismatch else "PASS")
    if verification:
        matched = check_exposure(
            [r for r in reports if r["model_id"] in study.MATCHED],
            "stage2_matched.json",
            "PASS",
        )
        checks.update(stage2_matched=matched["counts"], late_exposure=exposure)
    report = dict(
        study.summarize(rows),
        source=source,
        cohort=cohort,
        protocol=plan["protocol_sha256"],
        history_digest=digest(rows),
        jobs=len(jobs),
        stage0=pre,
        stage2=gate["counts"],
        scientifically_complete=False,
    )
    if unknown_size or reliability:
        costs = study.timing(times, len(rows))
        write_json_safe(stage / "budget.json", costs)
        require(costs["passed"], "CPU allowance exceeded")
    elif pruning or recovery or verification or transfer or trust:
        write_json_safe(stage / "cpu_seconds.json", times)
    if refresh or extended:
        report.update(checks, **study.diagnostics(rows, report["primary"]))
    if not replay:
        write_json_safe(folder / "report.json", report)
    require(read(folder / "report.json") == report, "aggregate mismatch")
    print(cohort, replay, report["history_digest"], report["passes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cohort", choices=("study", "smoke", "repeat"), required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--active", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--pruning", action="store_true")
    parser.add_argument("--unknown-size", action="store_true")
    parser.add_argument("--reliability", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--verification", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--trust", action="store_true")
    run(**vars(parser.parse_args()))
