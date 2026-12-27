"""DIA-02 archival checks and a Stage 7 consolidation control."""

import json

import pytest
import torch

from experiments.dia.dia_unified import Optimus1
from experiments.dia.world_dia import STAGE4_IDS, TRAIN_XS, UNSEEN_EVAL_XS
from tools.verify_dia02 import FAMILY, PROOF, verify


def test_archived_lifecycle():
    proof = json.loads(PROOF.read_bytes())
    result = verify(proof)
    assert result["verdicts"][FAMILY] == "PROMOTE"
    assert result["verdicts"]["F3_growth"] == "HOLD_OR_REJECT"
    assert result["lifecycle"]["stage7_s4_unseen_x_acc"] == 0.9385
    assert result["lifecycle"]["stage7_fresh_unseen_x_acc"] == 0.0513


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("seed", 727, "seed sequence"),
        ("stage3_active_k2_eig_acc", float("nan"), "invalid number"),
        ("stage4_revision_acc", 1.1, "invalid rate"),
        ("stage7_s4_steps_to_90", -1, "step count"),
        ("stage7_s4_unseen_x_acc", 0.0, "summary"),
    ],
)
def test_reject_bad_run(field, value, error):
    proof = json.loads(PROOF.read_bytes())
    proof["families"][FAMILY]["runs"][0][field] = value
    with pytest.raises(ValueError, match=error):
        verify(proof)


def test_reject_changed_scorecard():
    proof = json.loads(PROOF.read_bytes())
    proof["gauntlet_dia"]["gates"][FAMILY]["passed"] = False
    with pytest.raises(ValueError, match="checksum"):
        verify(proof)


@torch.no_grad()
def test_stage7_freezing_preserves_fresh_predictions():
    # Historical transfer was scored frozen and fresh was scored unfrozen.
    assert set(TRAIN_XS).isdisjoint(UNSEEN_EVAL_XS)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(701)
        core = Optimus1().skill_core.eval()
        skills = torch.tensor(STAGE4_IDS).repeat_interleave(len(UNSEEN_EVAL_XS))
        inputs = torch.tensor(UNSEEN_EVAL_XS).repeat(len(STAGE4_IDS))
        before = core.forward_single(skills, inputs).clone()
        core.consolidate_skills(STAGE4_IDS)
        assert core.consolidated_mask[STAGE4_IDS].all()
        torch.testing.assert_close(core.forward_single(skills, inputs), before)
