import json

from promotion_followup import analyze_retention, analyze_scaling
from register import jid


def _write_job(root, group, arm, scale, seed, metrics):
    folder = root / jid(group, arm, scale, seed)
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text(json.dumps({
        "status": "COMPLETE", "complete_registered_job": True,
    }))
    (folder / "dev_metrics.json").write_text(json.dumps(metrics))


def _scaling_metrics(score, examples):
    endpoints = {f"{family}/composition/32": {
        "both_correct": score, "paired_cases": 4,
    } for family in ("register", "pointer", "prose")}
    endpoints.update({f"{f}/retrieval/{d}": {"accuracy": .9} for f in ("register", "pointer", "prose") for d in (2,16,32)})
    return {"perplexity": 3.0, "endpoints": endpoints, "learning_curve": [
        {"examples_seen": 0, "composition_l32_both": 0.0},
        {"examples_seen": examples, "composition_l32_both": score},
    ]}


def test_scaling_requires_renderer_conjunction_and_20_percent_efficiency(tmp_path):
    for scale in ("S3", "S9", "S20"):
        for seed in (7, 19, 41):
            _write_job(tmp_path, "S", "qios", scale, seed, _scaling_metrics(.82, 80))
            _write_job(tmp_path, "S", "rope", scale, seed, _scaling_metrics(.80, 100))
    report = analyze_scaling(tmp_path, "qios", "rope")
    assert report["eligible"]
    assert report["status"] == "PROMOTION_MET"


def test_retention_requires_old_competence_forgetting_and_both_new_skills(tmp_path):
    for seed in (7, 19, 41):
        _write_job(tmp_path, "R", "dsr", "S3", seed, {"retention": {
            "old_before": .90, "old_after": .89, "new_a": .90, "new_b": .91,
        }})
        _write_job(tmp_path, "R", "finetune", "S3", seed, {"retention": {
            "old_before": .90, "old_after": .86, "new_a": .91, "new_b": .90,
        }})
    report = analyze_retention(tmp_path, "dsr")
    assert report["eligible"]


def test_missing_evidence_is_not_promotion(tmp_path):
    report = analyze_scaling(tmp_path, "qios", "rope")
    assert report["status"] == "INSUFFICIENT_EVIDENCE"
    assert not report.get("eligible", False)

def test_missed_competence_is_not_a_sample_efficiency_win(tmp_path):
    for scale in ("S3", "S9", "S20"):
        for seed in (7, 19, 41):
            _write_job(tmp_path, "S", "qios", scale, seed, _scaling_metrics(.70, 80))
            _write_job(tmp_path, "S", "rope", scale, seed, _scaling_metrics(.80, 100))
    report = analyze_scaling(tmp_path, "qios", "rope")
    assert report["status"] == "PROMOTION_NOT_MET"


def test_each_new_skill_must_hold_up_individually(tmp_path):
    for seed in (7, 19, 41):
        for arm, after, a, b in (("dsr", .90, .70, .92), ("finetune", .85, .90, .70)):
            _write_job(tmp_path, "R", arm, "S3", seed, {"retention": {
                "old_before": .9, "old_after": after, "new_a": a, "new_b": b,
            }})
    assert analyze_retention(tmp_path, "dsr")["status"] == "PROMOTION_NOT_MET"
