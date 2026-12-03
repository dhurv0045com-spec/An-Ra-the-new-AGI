from __future__ import annotations

import json

import pytest
import torch

from experiments.avendi_y8 import scale
from experiments.avendi_y7.tasks import build_executor_episodes


def test_scheduler_inventory_is_one_job_per_arm_and_has_six_candidates():
    screen = scale.jobs("screen")
    assert len(scale.SCREEN_CANDIDATES) == 6
    assert len(screen) == 18
    assert len(scale.jobs("factorial")) == 24
    assert len(scale.jobs("scale")) == 36
    assert all(j["split"] == "dev" for j in screen)


def test_candidate_selection_is_dev_only_and_requires_exclusion():
    rows = [
        {"mode": "screen", "split": "dev", "arm": a, "seed": s,
         "metrics": {"axes":{"reasoning":i/10},"answer_accuracy": i / 10, "complete_family_accuracy": i / 10, "elapsed_seconds": 2.0}, "n_parameters": 10}
        for i, a in enumerate(scale.SCREEN_CANDIDATES) for s in (7, 19, 41)
    ]
    result = scale.select_candidates(rows, top_k=5)
    assert result["selected"] == ["hybrid", "transformer", "multihead", "dense", "continuous"]
    with pytest.raises(ValueError, match="development"):
        scale.select_candidates([dict(rows[0], split="confirm")])


@pytest.mark.parametrize("arm", scale.SCREEN_CANDIDATES)
def test_every_candidate_runs_forward_backward(arm):
    episodes = build_executor_episodes(17, 2, "train")[:4]
    model = scale.model_factory(arm, width=64, seed=7)
    model.train()
    loss = (scale._answer_loss(model, episodes) if arm == "transformer"
            else scale.transition_loss_y7(model, episodes))
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and any(g is not None and torch.isfinite(g).all() and torch.count_nonzero(g) for g in grads)


def test_budgeted_worker_writes_rescorable_rows_and_atomic_resume_files(tmp_path):
    out = scale.run_job(mode="screen", arm="categorical", output=tmp_path, device="cpu",
                        seed=7, updates=1, families=2, batch_size=4, budget_seconds=30)
    assert out["status"] == "COMPLETED"
    assert out["metrics"]["updates_completed"] == 1
    assert out["metrics"]["rows_seen"] == 4
    assert out["checkpoint_sha256"]
    pred_path = tmp_path / out["predictions"]
    scored = [json.loads(line) for line in pred_path.read_text().splitlines()]
    assert scored and all({"case_id", "family_id", "prediction", "gold", "correct"} <= row.keys() for row in scored)
    independent = scale.rescore_prediction_file(pred_path)
    assert independent["answer_cases"] == out["metrics"]["answer_cases"]
    assert (tmp_path / out["checkpoint"]).is_file()


def test_resume_and_frozen_eval_do_not_train_or_open_confirmation_early(tmp_path):
    receipt = scale.run_job(mode="screen", arm="categorical", output=tmp_path, device="cpu",
                            seed=19, updates=1, families=2, batch_size=4, budget_seconds=30)
    resumed = scale.run_job(mode="screen", arm="categorical", output=tmp_path, device="cpu",
                            seed=19, updates=2, families=2, batch_size=4, budget_seconds=30, resume=True)
    assert resumed["metrics"]["updates_completed"] == 2
    with pytest.raises(PermissionError, match="coordinator"):
        scale.frozen_eval(resumed, tmp_path / "sealed.jsonl", split="confirm")
    frozen = scale.frozen_eval(resumed, tmp_path / "transfer.jsonl", split="transfer")
    assert frozen["status"] == "COMPLETED"
    assert scale.rescore_prediction_file(tmp_path / "transfer.jsonl")["rows"] > 0


def test_large_candidate_parameter_targets_are_real_trainable_parameters():
    for arm in scale.SCREEN_CANDIDATES:
        width, count = scale.width_for_parameter_target(arm, target=20_000_000)
        assert width > 0
        assert 19_000_000 <= count <= 21_000_000
        model = scale.model_factory(arm, width=width, size="large")
        assert scale.parameter_count(model) == count
