import pytest
import torch

from experiments.x7.analysis import rescore
from experiments.x7.design import registry, gate, select_objective
from experiments.x7.models import build_x7_model
from experiments.x7.objectives import compute_x7_objective_losses
from experiments.x7.stimuli import special_batch
from experiments.x7.tasks import training_batch
from experiments.x7.evaluation import _icl_panel, evaluate_panel


def test_belief_pairs_straddle_true_decision_boundary():
    for seed in (7, 19, 41):
        for step in range(8):
            rows = special_batch(seed, step, "belief", 16)
            for a, b in zip(rows[::2], rows[1::2]):
                assert a["pair_group_id"] == b["pair_group_id"]
                assert a["private_gold"]["gold_op"] != b["private_gold"]["gold_op"]
                for row in (a, b):
                    vs = row["private_gold"]["action_utility"]
                    assert max(vs, key=vs.get) == row["private_gold"]["gold_op"]


def test_prompt_lengths_do_not_shift_target_distributions():
    model = build_x7_model("Base", "tiny")
    a, b = training_batch(7, 0, "broad_fresh", 2)
    a["pair_group_id"] = b["pair_group_id"] = "p"
    b["pair_relation"] = "equiv_surface"
    b["prompt"] = a["prompt"] + "   "
    b["private_gold"] = a["private_gold"].copy()
    r = compute_x7_objective_losses(model, [a, b], objective="equivariance-v2")
    assert r["pair_count"] == 1 and torch.isfinite(r["aux_loss_t"])
    r["total_loss_t"].backward()


def test_fewshot_query_and_rule_are_constant_as_demonstrations_increase():
    panels = [_icl_panel(117, 6, n) for n in (0, 1, 4, 16)]
    for group in zip(*panels):
        assert len({r["private_gold"]["typed_target"] for r in group}) == 1
        assert len({r["prompt"].split("ASK=")[1] for r in group}) == 1
        for a, b in zip(group, group[1:]):
            assert b["compatible_hypothesis_count"] <= a["compatible_hypothesis_count"]


def test_all_stages_reachable_with_qualified_receipts():
    jobs = registry()
    done = {}
    while len(done) < len(jobs):
        before = len(done)
        for j in jobs:
            selected = select_objective(jobs, done)
            if (
                j.id in done
                or gate(j, jobs, done, selected)
                or (j.parent and j.stage != "S1" and j.parent not in done)
            ):
                continue
            score = 0.71 if j.arch == "D-GRAFT+" else 0.61
            done[j.id] = dict(score=score, initial_score=0.03)
        assert len(done) > before, "DAG deadlock"
    assert {j.stage for j in jobs} == {f"S{i}" for i in range(1, 8)}


def test_scientific_gate_preserves_independent_stages():
    jobs = registry()
    receipts = {
        j.id: dict(score=0.12, initial_score=0.15) for j in jobs if j.stage == "S3"
    }
    assert gate(
        next(j for j in jobs if j.stage == "S5"), jobs, receipts, "pure-ce"
    ).startswith("GATED_")
    assert gate(next(j for j in jobs if j.stage == "S4"), jobs, receipts, None) == ""


def test_independent_rescorer_rejects_edited_prediction():
    model = build_x7_model("Base", "tiny").eval()
    p = evaluate_panel(model, seed=17, per_family=1, families=("X01",))
    for v in p["records"][0]["outcomes"]:
        v["raw_text"] = v["expected"]
    p["records"][0]["four_view_joint"] = False
    with pytest.raises(ValueError, match="disagreement"):
        rescore(p)


def test_actual_sealed_serializer_and_evidence_rescore(tmp_path, monkeypatch):
    import time
    from experiments.x7 import campaign, evaluation, trajectories
    from experiments.x7.worker import run_job
    from experiments.x7.design import Job, bind
    import json

    job = Job("S7", "fixture", 101, scale="tiny", updates=1)
    spec, _ = bind(job, "pure-ce", "fixture")
    run_job(spec, job.id, tmp_path, [], "cpu", time.time() + 120, smoke=True)
    folder = tmp_path / job.id
    receipt = json.loads((folder / "receipt.json").read_text())
    real_panel = evaluation.evaluate_panel
    real_modes = evaluation.evaluate_x7_five_learning_modes
    real_ladder = evaluation.evaluate_x7_l0_l5_profile
    real_trajectory = trajectories.trajectory_panel
    monkeypatch.setattr(
        evaluation,
        "evaluate_panel",
        lambda m, split, seed, n, **kw: real_panel(
            m, split, seed, 1, families=("X01",), **kw
        ),
    )
    monkeypatch.setattr(
        evaluation,
        "evaluate_x7_five_learning_modes",
        lambda m, **kw: real_modes(m, **dict(kw, panel_size=4, adaptation_steps=1)),
    )
    monkeypatch.setattr(
        evaluation,
        "evaluate_x7_l0_l5_profile",
        lambda m, **kw: real_ladder(m, **dict(kw, per_level=1)),
    )
    monkeypatch.setattr(
        trajectories,
        "trajectory_panel",
        lambda m, split, seed, n, d: real_trajectory(m, split, seed, 1, d),
    )
    campaign.sealed_score([tmp_path], tmp_path, job.id, receipt, "cpu")
    sha = json.loads((folder / "sealed.json").read_text())["files"]
    from experiments.x7.custody import file_sha

    assert len(sha) == 6 and all(file_sha(folder / n) == h for n, h in sha.items())
