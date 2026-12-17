import pytest

from gauntlet.v3.knowledge import extract_campaign_knowledge
from gauntlet.v3.statistics import crossed_seed_parent_bootstrap, paired_treatment_comparison


def arm(name, seed, correct, recall):
    return {"generation": "V9.1", "treatment": "core:" + name, "seed": seed,
            "decision_scores": {"parent_joint_outcomes": {"p": correct}, "abstain_recall": recall}}


def test_observations_must_follow_effect_direction():
    assert extract_campaign_knowledge([])["findings"] == []
    assert extract_campaign_knowledge([{"causal_intervention": {
        "status": "MEASURED", "joint_drop_under_mute": 0.0}}])["findings"] == []
    a, b = arm("numeric", 7, True, 0), arm("value", 7, False, 0.429)
    result = extract_campaign_knowledge([a, b])
    finding = result["findings"][0]
    assert "worsened paired joint accuracy by -1.000" in finding["claim"]
    assert finding["effect_magnitude"]["delta_abstain_recall"] == pytest.approx(0.429)
    assert finding["uncertainty"]["ci95"] is None
    assert extract_campaign_knowledge([b, a])["findings"] == result["findings"]
    assert extract_campaign_knowledge([a, b, b])["findings"] == []
    assert extract_campaign_knowledge([a, b, arm("numeric", 8, False, None)])["comparison_gaps"]
    a["treatment"], b["treatment"] = b["treatment"], a["treatment"]
    flipped = extract_campaign_knowledge([a, b])["findings"][0]
    assert "improved paired joint accuracy by +1.000" in flipped["claim"]
    assert any("abstain_recall changed by -0.429" in t for t in flipped["tradeoffs"])


def test_do_not_truncate_or_pseudoreplicate():
    with pytest.raises(ValueError):
        paired_treatment_comparison([False], [True, True])
    with pytest.raises(ValueError):
        crossed_seed_parent_bootstrap([[0], [1, 2]])
    pair = paired_treatment_comparison([False, False], [True, True], parent_ids=["p", "p"])
    assert pair["exact_mcnemar"] is None


def test_untrusted_checkpoint_never_retries_unrestricted(monkeypatch):
    from gauntlet.v3 import custody
    calls = []

    def reject(*args, **kwargs):
        calls.append(kwargs["weights_only"])
        raise ValueError("unsupported")

    monkeypatch.setattr(custody.torch, "load", reject)
    with pytest.raises(ValueError):
        custody.safe_load_torch_bytes(b"invalid")
    assert calls == [True]
