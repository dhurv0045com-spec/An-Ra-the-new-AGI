from contextlib import nullcontext
from pathlib import Path

import pytest

from experiments.x8 import gauntlet, launch
from experiments.x8.feedback import (
    EVIDENCE_SCHEMA, build_feedback_gate, duplicate_training_job, feedback_receipt_matches,
    required_evidence, resolve_feedback_job,
)
from experiments.x8.plan import build_x8_registry


def evidence(job):
    return {
        "status": "COMPLETED", "job_id": job.job_id,
        "spec": job.to_dict(), "executed_scale": job.scale, "executed_updates": job.updates,
        "source_commit": "a" * 40, "checkpoint_sha256": "b" * 64,
        "gauntlet_evidence_schema": EVIDENCE_SCHEMA, "flags": ["ROUTER_COLLAPSE"],
    }


def test_requires_both_cohorts_and_refuses_legacy_scoring():
    jobs = build_x8_registry()
    required = required_evidence(jobs)
    assert len(required) == 30
    receipts = {j.job_id: evidence(j) for j in jobs if j.job_id in required}
    dropped = next(jid for jid in required if "HFACT" in jid)
    original = receipts.pop(dropped)
    never = lambda records: pytest.fail("routing on incomplete evidence")
    assert build_feedback_gate(jobs, receipts, never)["missing_job_ids"] == [dropped]
    receipts[dropped] = {**original, "gauntlet_evidence_schema": "legacy"}
    assert build_feedback_gate(jobs, receipts, never)["unqualified_job_ids"] == [dropped]


def test_replay_binds_receipts_and_resolved_spec():
    jobs = build_x8_registry()
    required = required_evidence(jobs)
    records = {j.job_id: evidence(j) for j in reversed(jobs) if j.job_id in required}
    gate = build_feedback_gate(jobs, records, gauntlet.recommend_corrective_action)
    assert gate["status"] == "READY"
    assert build_feedback_gate(jobs, dict(reversed(list(records.items()))), gauntlet.recommend_corrective_action) == gate
    job = resolve_feedback_job(next(j for j in jobs if j.dynamic_gauntlet_routed), gate)
    assert job.objective == "n07-decoupled-ce"
    assert duplicate_training_job(job, jobs) is None
    rec = {**evidence(job), "gauntlet_decision_sha256": gate["decision_sha256"], "spec_sha256": "expected"}
    assert feedback_receipt_matches(rec, job, gate, "expected")
    assert not feedback_receipt_matches({**rec, "spec_sha256": "wrong"}, job, gate, "expected")
    records[required[0]]["checkpoint_sha256"] = "c" * 64
    changed = build_feedback_gate(jobs, records, gauntlet.recommend_corrective_action)
    assert changed["decision_sha256"] != gate["decision_sha256"]
    assert not feedback_receipt_matches(rec, job, changed, "expected")


def test_g_n08_does_not_rerun_identical_h7():
    jobs = build_x8_registry()
    required = required_evidence(jobs)
    records = {
        j.job_id: {**evidence(j), "flags": ["TERMINAL_UNIDENTIFIABILITY"]}
        for j in jobs if j.job_id in required
    }
    gate = build_feedback_gate(jobs, records, gauntlet.recommend_corrective_action)
    job = resolve_feedback_job(next(j for j in jobs if j.dynamic_gauntlet_routed), gate)
    assert "_H7_" in duplicate_training_job(job, jobs)


def test_noop_ablation_is_paired(monkeypatch):
    class Dummy:
        use_dsr = False
        is_sham = False
        def ablate_mechanism(self, _mode):
            return nullcontext()

    def score(_model, panel):
        avg = sum(panel) / len(panel)
        return {"exact_acc": avg, "mean_gold_logp": avg, "frac_alpha_lt_005": 0.0}

    monkeypatch.setattr(gauntlet, "X8HexCoreCognitiveModel", Dummy)
    monkeypatch.setattr(gauntlet, "_evaluate_gold_logp_and_exact", score)
    result = gauntlet.evaluate_complete_model(
        Dummy(), dev_cases=[1]*12 + [0]*12, transfer_cases=[1], voi_cases=[1],
    )
    assert result["dev"]["exact_acc"] == 0.5
    assert result["causal_ablations"]["disable_state_transport"]["acc_drop"] == 0.0
    assert result["causal_ablations"]["disable_state_transport"]["gold_logp_drop"] == 0.0


@pytest.mark.parametrize("outputs, error", [
    ([{"text": "ANSWER:11"}, {"text": "ANSWER:1"}], None),
    ([{"text": "ANSWER:1", "valid_utf8": False}, {"text": "ANSWER:1", "valid_utf8": True}], None),
    ([{"text": "ANSWER:1"}], "one decoder result per case"),
    ([{"text": "ANSWER:1"}, {"text": None}], "requires a string text field"),
])
def test_exact_scorer_validates_decoder_contract(monkeypatch, outputs, error):
    import torch

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, ids, *args, **kwargs):
            return {"log_p_unified": torch.zeros((*ids.shape, 256))}

        def generate_bytes_batch(self, prompts, *, max_new_bytes_list):
            assert max_new_bytes_list == [96, 96]
            return outputs

    # Actual scorer, just stub token encoding to isolate the generated-output check.
    ids = torch.ones((2, 2), dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    monkeypatch.setattr(gauntlet, "_encode", lambda *args, **kwargs: (ids, mask, ids, mask, ids[:, 0]))
    cases = [{"prompt": "same request", "target": "ANSWER:1",
              "private_gold": {"final_answer": "ANSWER:1"}}] * 2
    model = Dummy()
    if error:
        with pytest.raises(ValueError, match=error):
            gauntlet._evaluate_gold_logp_and_exact(model, cases)
        assert model.training
        return
    score = gauntlet._evaluate_gold_logp_and_exact(model, cases, include_predictions=True)
    assert score["exact_acc"] == 0.5
    assert [row["exact"] for row in score["predictions"]] == [False, True]
    assert model.training


@pytest.mark.parametrize("missing,legacy", [(True, False), (False, True), (False, False)])
def test_production_launcher_gates_dispatch(tmp_path, monkeypatch, missing, legacy):
    jobs = build_x8_registry()
    required = required_evidence(jobs)
    corrective = [j for j in jobs if j.dynamic_gauntlet_routed]
    records = {j.job_id: evidence(j) for j in jobs if not j.dynamic_gauntlet_routed}
    if missing:
        records.pop(next(jid for jid in required if "HFACT" in jid))
    if legacy:
        records[corrective[0].job_id] = evidence(corrective[0])
    called = []

    def run(job, **kwargs):
        called.append(job.job_id)
        rec = evidence(job)
        return {**rec, "gauntlet_decision_sha256": kwargs["gauntlet_decision_sha256"],
                "spec_sha256": launch._spec_sha(job, kwargs["source_commit"])}

    monkeypatch.setattr(launch, "discover_prior_receipts", lambda *a: records)
    monkeypatch.setattr(launch, "run_x8_job", run)
    monkeypatch.setattr(launch, "run_negative_discovery_suite", lambda: {"all_passed": True})
    monkeypatch.setattr(launch, "export_session_archives", lambda *a, **kw: {})
    monkeypatch.setattr(launch.torch.cuda, "is_available", lambda: False)
    result = launch.launch_full_campaign(
        partition="X8B", input_dir=tmp_path / "none", output_dir=tmp_path / "out", source_commit="a"*40,
    )
    if missing:
        assert not called
        assert result["status"] == "PARTIAL"
    elif legacy:
        assert corrective[0].job_id not in called
        assert result["gauntlet_feedback_blockers"][corrective[0].job_id] == "LEGACY_OR_DIFFERENT_DECISION_PRESERVED"
    else:
        assert set(called) == {j.job_id for j in corrective}


def test_saved_evidence_replays_without_training(tmp_path, monkeypatch):
    import hashlib
    import json
    import torch

    job = next(j for j in build_x8_registry() if j.stage == "H-FACT")
    inp = tmp_path / "input"
    inp.mkdir()
    checkpoint = inp / "leaf_model.pt"
    rec = evidence(job)
    torch.save({"job_id": job.job_id, "spec": job.to_dict(), "source_commit": rec["source_commit"],
                "scale": job.scale, "updates": job.updates, "model_state_dict": {}}, checkpoint)
    rec["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rec.pop("gauntlet_evidence_schema")
    receipt = inp / "receipt.json"
    receipt.write_text(json.dumps(rec))
    original = receipt.read_bytes()
    monkeypatch.setattr(launch, "current_source_commit", lambda: rec["source_commit"])
    monkeypatch.setattr(launch, "build_x8_model", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(launch, "evaluate_complete_model", lambda *a, **kw: {"flags": []})
    monkeypatch.setattr(launch, "run_x8_job", lambda *a, **kw: pytest.fail("audit launched training"))
    result = launch.audit_saved_feedback(inp, tmp_path / "out")
    assert result["status"] == "AUDIT_ONLY_NO_TRAINING"
    assert result["gate"]["status"] == "DEFERRED_EVIDENCE"
    assert list(result["scores"]) == [job.job_id]
    assert not result["errors"]
    assert receipt.read_bytes() == original


def test_real_x8_decoder_and_scorer_contract_on_cpu(monkeypatch):
    import torch

    from anra_v5.elendril.representation import UTF8
    from experiments.x8.data import make_compositional_case
    from experiments.x8.models import build_x8_model

    model = build_x8_model("P-Ref+", scale="tiny", seed=7)
    target = "ANSWER:1"
    answer_tokens = [*UTF8.encode(target), UTF8.eos_id]

    def fixed_logits(ids, *args, prompt_end_positions, **kwargs):
        offsets = (torch.arange(ids.shape[1])[None, :] - prompt_end_positions[:, None]).clamp(0, len(answer_tokens) - 1)
        next_ids = torch.tensor(answer_tokens)[offsets]
        lp = torch.full((*ids.shape, model.vocab_size), -100.0)
        lp.scatter_(-1, next_ids.unsqueeze(-1), 0.0)
        return {"log_p_unified": lp, "uncertainties": torch.zeros((len(ids), 2)), "telemetry": {}}

    # Use production tokenization and generation; only the model logits are controlled.
    monkeypatch.setattr(model, "forward", fixed_logits)
    case = make_compositional_case(start=0, ops=["INC"], trajectory_supervision=False, case_id="oracle-1")
    result = gauntlet._evaluate_gold_logp_and_exact(model, [case], include_predictions=True)
    assert result["exact_acc"] == result["valid_syntax_rate"] == 1.0
    assert result["predictions"][0]["prediction"] == target
    assert result["predictions"][0]["terminated_by_eos"] is True


def test_frozen_replay_scores_real_tiny_checkpoint(tmp_path, monkeypatch):
    import hashlib
    import json
    from dataclasses import replace

    import torch

    from experiments.x8.data import build_x8_split_catalog
    from experiments.x8.models import build_x8_model

    original = next(j for j in build_x8_registry() if j.stage == "H-FACT")
    job = replace(original, scale="tiny")
    rec = evidence(job)
    inp = tmp_path / "input"
    inp.mkdir()
    cp = inp / "leaf_model.pt"
    model = build_x8_model(job.architecture, scale=job.scale, seed=job.seed)
    torch.save(
        {"job_id": job.job_id, "spec": job.to_dict(), "source_commit": rec["source_commit"],
         "scale": job.scale, "updates": job.updates, "model_state_dict": model.state_dict()},
        cp,
    )
    rec["checkpoint_sha256"] = hashlib.sha256(cp.read_bytes()).hexdigest()
    (inp / "receipt.json").write_text(json.dumps(rec))
    monkeypatch.setattr(launch, "build_x8_registry", lambda *_: [job])
    monkeypatch.setattr(launch, "current_source_commit", lambda: rec["source_commit"])
    monkeypatch.setattr(launch, "build_x8_split_catalog",
                        lambda **kw: build_x8_split_catalog(**{**kw, "per_split": 1}))
    actual_score = gauntlet._evaluate_gold_logp_and_exact
    monkeypatch.setattr(gauntlet, "_evaluate_gold_logp_and_exact",
                        lambda *a, **kw: actual_score(*a, max_new_bytes=8, **kw))
    monkeypatch.setattr(launch, "run_x8_job", lambda *a, **kw: pytest.fail("unexpected training"))

    result = launch.audit_saved_feedback(inp, tmp_path / "audit")
    assert result["errors"] == {}
    assert result["gate"]["status"] == "READY"
    dev = result["scores"][job.job_id]["dev"]
    assert dev["n"] == len(dev["predictions"]) == 1
    assert isinstance(dev["predictions"][0]["prediction"], str)
