import subprocess
import sys

from experiments.avendi_y7 import tasks, plan, models


def test_preflight():
    p = tasks.preflight(7, families=12)
    assert p["passed"] is True


def test_registry_coverage():
    jobs = plan.registry()
    cov = plan.coverage(jobs)
    assert cov["complete"] is True
    assert cov["total_jobs"] == 87


def test_voi_oracle():
    assert tasks.validate_voi_oracle()["passed"] is True


def test_suffix_twins():
    twins = tasks.build_suffix_twins(7, 4, "dev")
    assert all(t["certified"] for t in twins)


def test_state_reset():
    cases = tasks.build_state_reset_cases(7, 4, "dev")
    assert all(len(c["forks"]) == 4 * max(0, c["depth"] - 1) for c in cases)


def test_model_smoke():
    assert models.u0000_smoke_all_y7_models("cpu")["passed"] is True


def test_cli_preflight():
    r = subprocess.run([sys.executable, "-m", "experiments.avendi_y7.module", "--preflight"], capture_output=True, text=True)
    assert r.returncode == 0


def test_adapter_has_gradient_and_correct_width():
    import torch
    model = models.AvendiY7Reader(seed=7, cpu_canary=True)
    model.enable_adapter()
    x = torch.randn(2, 4, int(model.spec.width))
    model.adapter(x).sum().backward()
    assert model.adapter[2].weight.grad.abs().sum() > 0
    assert model.adapter[0].in_features == int(model.spec.width)


def test_halt_override_does_not_change_head():
    import torch
    model = models.AvendiY7Executor("categorical", width=32, seed=7)
    state = model.memory.blank_state(1, torch.device("cpu"))
    out = model.forward_rollout([[("A0", "A1"), ("A1", "A2")]], ["A0"], state, [0.0], [False], max_steps=2, halt_mode="never")
    assert model.halt_mode == "learned_evidence"
    assert len(out["trajectory"]) == 2
    assert out["final_logits"].shape[0] == 1


def test_demo_disjoint_and_wrong_meaning_changes():
    items = tasks.build_reader_items(7, 2, "demo", "train")
    for item in items:
        assert item["demo_prompt"]
        import re
        target = set(re.findall(r"[A-H][0-7]", item["public_prompt"]))
        demonstration = set(re.findall(r"[A-H][0-7]", item["demo_prompt"]))
        assert not target & demonstration
    valid = tasks.render_demonstration([("A0", "A1")], "A0", "G0_arrow", variant="valid")
    wrong = tasks.render_demonstration([("A0", "A1")], "A0", "G0_arrow", variant="reversed")
    assert valid["demo_prompt"].split("MEANING")[0] == wrong["demo_prompt"].split("MEANING")[0]
    assert valid["demo_prompt"] != wrong["demo_prompt"]


def test_memory_edit_is_batch_local():
    import torch
    from experiments.avendi_y7.evaluation import _mem_state
    from experiments.avendi_y4.models import ENT_TO_IDX
    model = models.AvendiY7Executor("categorical", width=32)
    batch = [{"t1_rows": [("A0", "A1")], "edit_rows": [("A0", "A2")]},
             {"t1_rows": [("B0", "B1")], "edit_rows": [("B0", "B2")]}]
    mem = _mem_state(model, batch)
    assert int(mem["vals"][0, 0].argmax()) == ENT_TO_IDX["A2"]
    assert int(mem["vals"][1, 0].argmax()) == ENT_TO_IDX["B2"]


def test_coverage_rejects_one_missing_arm():
    jobs = plan.registry()
    del jobs["X1-crossed-s7"]
    assert not plan.coverage(jobs)["complete"]


def test_rescorer_detects_false_claim(tmp_path):
    import json
    from experiments.avendi_y7.verify import rescore_y7_evidence
    (tmp_path / "dev").mkdir()
    row = {"status":"COMPLETE","result":{"primary":{"family_rate":1.0,"rows":[
        {"family_id":"f","world_id":"w","prediction":"B0","expected":"A0","eos":True,"correct":True}]}}}
    (tmp_path / "dev" / "test.json").write_text(json.dumps(row))
    report = rescore_y7_evidence(tmp_path)
    assert report["mismatches"]
    assert report["reconstructed_family_rates"]["dev/test/primary"]["family_rate"] == 0.0


def test_assignment_changes_endpoint():
    import random
    for q in (0, 1):
        a = tasks.build_latent_graph(7, 3, assignment=0, query_index=q, rng=random.Random(33))
        b = tasks.build_latent_graph(7, 3, assignment=1, query_index=q, rng=random.Random(33))
        assert a["query"] == b["query"]
        assert a["gold"] != b["gold"]
        assert a["latent"]["trajectory"][:-1] == b["latent"]["trajectory"][:-1]


def test_transition_depth_gate_rejects_missing_depth():
    from experiments.avendi_y7.evaluation import depth_gate
    panel = {"depth_families":{"4":{"correct":64,"total":64}}}
    assert not depth_gate(panel, (4,5))
    assert depth_gate(panel, (4,))


def test_transition_loss_backprop():
    import torch
    model = models.AvendiY7Executor("categorical", width=32, seed=7)
    items = tasks.build_executor_episodes(7, 1, "train", complete_only=True)
    loss = models.transition_loss_y7(model, items)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.q_proj.weight.grad is not None
    assert model.q_proj.weight.grad.abs().sum() > 0


def test_donor_loader_rejects_unregistered_and_wrong_digest(tmp_path):
    import pytest
    from experiments.avendi_y7.donors import checked_archive
    with pytest.raises(ValueError,match="unregistered"):
        checked_archive([tmp_path],"unknown.zip")
    (tmp_path/"AVENDI_Y4_FULL.zip").write_bytes(b"not the registered archive")
    with pytest.raises(ValueError,match="hash mismatch"):
        checked_archive([tmp_path],"AVENDI_Y4_FULL.zip")


def test_terminal_certificate_does_not_certify_hidden_key():
    items = tasks.build_executor_episodes(7,72,"train")
    missing = [e for e in items if e["condition"]=="missing_obtainable"]
    assert missing
    for e in missing:
        parsed=tasks.parse_public_prompt(e["public_prompt"])
        assert e["hidden_bridge"]["node"] not in parsed["terminal_nodes"]
        assert e["gold"] in parsed["terminal_nodes"]
        assert tasks.solve_public_episode(e)["answer"] == e["gold"]


def test_halt_loss_has_trainable_head_gradients():
    import torch
    model=models.AvendiY7Executor("categorical",width=32)
    model.freeze_transitions()
    loss=models.halt_loss_y7(model,tasks.build_executor_episodes(7,3,"train"))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.halt_head.weight.grad is not None
    assert model.decision_head[0].weight.grad is not None
    assert model.q_proj.weight.grad is None


def test_matched_exposure_marginals():
    from collections import Counter
    a=tasks.build_executor_episodes(7,72,"train",schedule_mode="diagonal")
    b=tasks.build_executor_episodes(7,72,"train",schedule_mode="crossed_matched")
    assert Counter(x["depth"] for x in a)==Counter(x["depth"] for x in b)
    assert Counter(x["condition"] for x in a)==Counter(x["condition"] for x in b)
    assert len(set((x["depth"],x["condition"]) for x in a))==3
    assert len(set((x["depth"],x["condition"]) for x in b))==9


def test_unified_request_does_not_reveal_bridge_before_query():
    from experiments.avendi_y7.unified import training_items
    items=tasks.build_executor_episodes(7,72,"train")
    ep=next(x for x in items if x["expected_op"]=="QUERY")
    before,after=training_items([ep])
    assert before["expected_answer"]=="QUERY "+ep["hidden_bridge"]["node"]
    assert "OBSERVED EDGE" not in before["unified_prompt"]
    assert "OBSERVED EDGE" in after["unified_prompt"]
    assert after["expected_answer"]==ep["expected_answer"]


def test_adapter_public_route_preserves_old_features():
    import torch
    from anra_v5.elendril.representation import UTF8
    model=models.AvendiY7Reader(seed=7,cpu_canary=True)
    model.eval()
    ids=torch.tensor([list(UTF8.frame("A0->B0; Q:A0","").ids)])
    before=model.encode_features(ids)[1].detach()
    model.enable_adapter()
    with torch.no_grad():
        model.adapter[2].weight.fill_(0.2)
    after=model.encode_features(ids)[1]
    assert torch.equal(before,after)


def test_frozen_optimizer_policy_preserves_backbone_and_strict_default():
    import pytest
    import torch
    from v5_training.optimizer import build_adamw_optimizer, optimizer_group_receipt, validate_parameter_ownership
    model=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.Linear(4,2))
    model[0].requires_grad_(False)
    before={k:v.detach().clone() for k,v in model.named_parameters()}
    with pytest.raises(ValueError, match="all model parameters"):
        build_adamw_optimizer(model)
    opt=build_adamw_optimizer(model,lr=0.01,allow_frozen=True)
    owned={id(p) for group in opt.param_groups for p in group["params"]}
    assert owned=={id(p) for p in model.parameters() if p.requires_grad}
    receipt=optimizer_group_receipt(model,opt,allow_frozen=True)
    assert receipt["frozen_parameter_names"]==["0.bias","0.weight"]
    model(torch.ones(3,4)).square().mean().backward()
    validate_parameter_ownership(model,opt,allow_frozen=True)
    opt.step()
    for name,p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None and torch.equal(p,before[name])
    assert any(not torch.equal(p,before[k]) for k,p in model.named_parameters() if p.requires_grad)
    model[0].requires_grad_(True)
    with pytest.raises(ValueError,match="ownership mismatch"):
        validate_parameter_ownership(model,opt,allow_frozen=True)


def test_y7_frozen_head_real_trainer_checkpoint(tmp_path):
    import torch
    from types import SimpleNamespace
    from anra_v5.planthir.runtime import GenericExperimentTrainer, GenericTrainRecipe
    model=models.AvendiY7Executor("categorical",width=32,seed=7)
    model.freeze_transitions()
    before={k:v.detach().clone() for k,v in model.named_parameters()}
    items=tasks.build_executor_episodes(7,1,"train",complete_only=True)[:2]
    recipe=GenericTrainRecipe(seed=7,total_updates=2,batch_size=2,micro_batch_size=2,lr=1e-3,objective="halt_regression",precision="fp32")
    kwargs=dict(backend_id="avendi_y7",model=model,model_spec=SimpleNamespace(architecture="halt_regression"),
                recipe=recipe,loss_fn=lambda m,b,_:models.halt_loss_y7(m,b),items=items,
                data_provenance={"fixture":"frozen_halt"},order_seed=7,source_commit="a"*40,
                root=tmp_path,lineage="frozen-halt",allow_frozen=True,max_cpu_params=5000000)
    trainer=GenericExperimentTrainer(**kwargs)
    trainer.step()
    trainer.save()
    resumed=GenericExperimentTrainer(**kwargs,resume=True)
    resumed.step()
    resumed.save()
    assert resumed.state.global_update==2
    for name,p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p,before[name])
    assert any(not torch.equal(p,before[k]) for k,p in model.named_parameters() if p.requires_grad)


def test_y7_worker_checkpoint_cutoff_is_deferred(monkeypatch, capsys):
    from experiments.avendi_y7 import module

    def stopped(*args):
        raise module.SessionDeferred("checkpoint saved")

    monkeypatch.setattr(module, "identity", lambda: ("a" * 40, "b" * 64))
    monkeypatch.setattr(module, "worker", stopped)
    assert module.main(["--worker", "X1-crossed-s7"]) == module.DEFERRED_EXIT
    assert "checkpoint saved" in capsys.readouterr().out


def test_y7_notebook_uses_revision_scoped_preflight_and_session_setting():
    import ast
    from experiments.avendi_y7 import module

    notebook = module.build_y7_notebook("a" * 40)
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in cells:
        ast.parse(cell)
    assert "OWNER_AUTHORIZED = True" in cells[0]
    assert "/kaggle/working/y7-preflight-aaaaaaaaaaaa/state" in cells[1]
    assert "Y7_PREFLIGHT_FAILURE.json" in cells[1]
    assert "--donor-preflight" not in cells[1]
    assert "'--minutes', '420'" not in cells[0]


def test_y7_missing_donors_preserve_development_and_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.avendi_y7 import module
    from experiments.avendi_y7.donors import ARCHIVE_PINS

    source, protocol = "a" * 40, "b" * 64
    independent = "X1-exact_solver-s7"
    dependent = "X1-archived_y6-s7"
    registry = module.y7_plan.registry()
    jobs = {jid: registry[jid] for jid in (independent, dependent)}
    args = SimpleNamespace(work_root=tmp_path / "state", output=tmp_path / "out",
                           resume=None, canary=False, gpu_smoke=False, minutes=1, inputs=[])
    custody = {name: {"status": "MISSING"} for name in ARCHIVE_PINS}
    calls = []

    class CompletedWorker:
        returncode = 0

        def __init__(self, command, **kwargs):
            jid = command[command.index("--worker") + 1]
            split = command[command.index("--split") + 1]
            calls.append((split, jid))
            module.publish(module.receipt(args.work_root, split, jid), {
                "job": jobs[jid], "source": source, "protocol": protocol, "split": split,
                "canary": False, "weights": None, "status": "COMPLETE", "result": {},
            })

        def wait(self):
            return self.returncode

    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **kw: "")
    monkeypatch.setattr(module.subprocess, "Popen", CompletedWorker)
    monkeypatch.setattr(module.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(module.y7_verify, "donor_custody", lambda *a, **kw: custody)
    monkeypatch.setattr(module, "checks", lambda: {"ok": True})
    monkeypatch.setattr(module, "export_session_archives", lambda *a, **kw: None)

    assert module.execute(args, jobs, source, protocol) == 0
    assert calls == [("dev", independent)]
    queue = module.read(args.work_root / "PENDING_QUEUE.json")
    assert queue["waiting_for_donors"] == {dependent: ["AVENDI_Y6_FULL.zip"]}
    assert not queue["confirm_locked"]
    assert not module._confirm_lock_path(args.work_root).exists()
    for name in custody:
        custody[name] = {"status": "HASH_VERIFIED"}
    assert module.execute(args, jobs, source, protocol) == 0
    assert calls == [("dev", independent), ("dev", dependent),
                     ("confirm", dependent), ("confirm", independent)]


def test_y7_two_donor_scope(monkeypatch, capsys):
    import json
    from experiments.avendi_y7 import donors, module

    assert module.main(["--inventory", "--donor-scope", "y4-y5"]) == 0
    ledger = json.loads(capsys.readouterr().out)
    registry = module.y7_plan.registry()
    assert set(registry) - set(ledger) == {j for j in registry if "archived_y6" in j}
    assert len(ledger) == 84
    assert all(set(job["depends"]) <= set(ledger) for job in ledger.values())
    monkeypatch.setattr(donors, "checked_archive", lambda *a: (None, {}))
    report = module.y7_verify.donor_custody([], required="y4-y5")
    assert set(report) == {"AVENDI_Y4_FULL.zip", "AVENDI_Y5_FULL.zip"}
    assert not module.pending_donors(ledger, report)
    notebook = module.build_y7_notebook("a" * 40, "y4-y5")
    assert notebook["metadata"]["y7_donor_scope"] == "y4-y5"
    launch = "".join(notebook["cells"][1]["source"])
    assert "OWNER_AUTHORIZED = True" in launch and "y7-y4-y5-state" in launch
