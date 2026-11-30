"""Avendi V8-Y7 campaign coordinator, two-pass global confirmation embargo, Planthir plugin, and CLI."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
from anra_v5.palantiri import (
    CampaignOrchestrator,
    ConfirmLock,
    ExperimentModule,
    GenericExperimentTrainer,
    GenericTrainRecipe,
    SessionJob,
    TypedByteSequenceKernel,
    build_pinned_kaggle_notebook,
    dump_json_safe,
    export_session_archives,
    sanitize_for_json,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)
from anra_v5.planthir.archives import safe_extract_planthir_archive, verify_session_archive
from v5_training.checkpoint import CheckpointStore

from experiments.avendi_y4.models import (
    AvendiY4ByteModel,
    get_y4_byte_spec,
    apply_radial_norm_cap,
)
from experiments.avendi_y4.tasks import ENTITY_64
from experiments.avendi_y7 import plan as y7_plan
from experiments.avendi_y7 import tasks as y7_tasks
from experiments.avendi_y7 import models as y7_models
from experiments.avendi_y7 import evaluation as y7_eval
from experiments.avendi_y7 import verify as y7_verify

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
DEFERRED_EXIT = 75


class SessionDeferred(RuntimeError):
    """A worker saved a resumable checkpoint before the session cutoff."""


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_json_safe(value), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_and_load_weights(root, jid, sha, expected_source=None, expected_updates=None):
    from experiments.avendi_y6.module import verify_and_load_weights as _v
    return _v(root, jid, sha, expected_source=expected_source, expected_updates=expected_updates)


class Context:
    def __init__(self, root, job, split, device, canary, inputs, source):
        self.root = Path(root)
        self.job = dict(job)
        self.split = str(split)
        self.device = str(device)
        self.canary = bool(canary)
        self.inputs = list(inputs)
        self.source = str(source)
        self.trained = None

    def previous(self, job_id):
        return read(self.root / "dev" / f"{job_id}.json")["result"]

    def load_parent(self, job_id, model, *, new_halt_head=False):
        rec = read(self.root / "dev" / f"{job_id}.json")
        info = rec.get("weights")
        if rec.get("source") != self.source or not info:
            raise ValueError(f"missing qualified source weights for {job_id}")
        _, _, model_bytes = verify_and_load_weights(self.root / "weights", job_id, info["checkpoint_sha256"], expected_source=self.source, expected_updates=info["updates"])
        weights = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
        if new_halt_head:
            weights = {k: v for k, v in weights.items() if not k.startswith("halt_head.")}
            missing, unexpected = model.load_state_dict(weights, strict=False)
            if unexpected or any(not k.startswith("halt_head.") for k in missing):
                raise ValueError(f"incompatible transition parent: {missing}, {unexpected}")
        else:
            model.load_state_dict(weights, strict=True)
        model.eval()
        return info

    def train(self, model, items, batches, loss_fn, lr, *, on_step=None, post_step=None, halt_mode=None):
        job = self.job
        if self.split == "confirm":
            info = self.load_parent(job["id"], model)
            self.trained = info
            return dict(info, mode="restore_only")
        if not self.canary and len(batches) != job["updates"]:
            raise ValueError("training exposure differs from registered updates")
        if not batches:
            raise ValueError("invalid batch schedule")
        flat = [i for b in batches for i in b]
        if any(i < 0 or i >= len(items) for i in flat):
            raise ValueError("invalid exposure index")
        batch_size, count = len(batches[0]), len(batches)
        provenance = {"items": digest(items), "actual_batch_order": digest(batches), "split": "train", "parent": [self.previous(p).get("training", {}).get("checkpoint_sha256") for p in job.get("depends", ()) if (self.root / "dev" / f"{p}.json").exists()]}
        prec = "amp" if str(self.device).startswith("cuda") else "fp32"
        recipe = GenericTrainRecipe(seed=job["seed"], total_updates=count, batch_size=batch_size, micro_batch_size=1 if batch_size>=19 else batch_size, lr=lr, objective=job["arm"], precision=prec)
        store = CheckpointStore(self.root / "weights", job["id"])
        trainer = GenericExperimentTrainer(backend_id="avendi_y7", model=model, model_spec=SimpleNamespace(architecture=type(model).__name__), recipe=recipe, loss_fn=lambda m, b, _: loss_fn(m, b), items=list(range(len(flat))), order_seed=job["seed"], data_provenance=provenance, source_commit=self.source, root=self.root / "weights", lineage=job["id"], device=self.device, cpu_canary=self.canary, max_cpu_samples=4096, max_cpu_params=5_000_000, max_cpu_updates=8, allow_frozen=any(not p.requires_grad for p in model.parameters()), resume=store.latest_sha256() is not None)
        slots = [None] * len(flat)
        if len(trainer.plan)!=len(batches) or any(len(a)!=len(b) for a,b in zip(trainer.plan,batches)):
            raise ValueError("registered exposure shape mismatch")
        for indices, selected in zip(trainer.plan, batches):
            for slot, index in zip(indices, selected):
                if slots[slot] is not None and slots[slot]!=items[index]:
                    raise ValueError("conflicting registered exposure slot")
                slots[slot] = items[index]
        if any(x is None for x in slots):
            raise ValueError("registered exposure left an unused slot")
        trainer.items = slots
        milestones = {0, max(1, count // 4), max(1, count // 2), count}
        checkpoints = self.root / "exposure" / job["id"]

        def _observe(u):
            if on_step is not None:
                model.eval()
                with torch.no_grad():
                    tgt = checkpoints / f"observation-{u}.json"
                    if not tgt.exists():
                        publish(tgt, {"update": u, "observation": on_step(u, model)})

        if trainer.state.global_update == 0:
            _observe(0)
        while trainer.state.global_update < count:
            u = trainer.state.global_update + 1
            torch.manual_seed(job["seed"] * 100000 + u)
            meta = trainer.step(post_step_hook=(lambda tr, rec: post_step(rec["update"], tr.model)) if post_step else None)
            stop = time.time() >= float(os.environ.get("AVENDI_Y7_STOP_EPOCH", "inf"))
            if u in milestones:
                _observe(u)
            if u in milestones or stop:
                sha = trainer.save(prune_old=False)
                publish(checkpoints / f"{u}.json", {"update": u, "checkpoint_sha256": sha, "loss": meta["loss"]})
            if stop and u < count:
                raise SessionDeferred("session reserve reached; checkpoint saved for continuation")
        _, _, model_bytes = verify_and_load_weights(self.root / "weights", job["id"], trainer.parent, expected_updates=count)
        weights = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.eval()
        self.trained = {"checkpoint_sha256": trainer.parent, "updates": count, "exposure": len(flat), "unique_items": len(set(flat)), "dataset_items": len(items), **provenance}
        observations = [read(checkpoints / f"observation-{u}.json")["observation"] for u in sorted(milestones)] if on_step else []
        return {**self.trained, "milestones": observations}


def _batches(n, updates, seed, size=16):
    rng = random.Random(int(seed))
    order = []
    out = []
    bsz = min(int(size), max(1, int(n)))
    for _ in range(int(updates)):
        b = []
        while len(b) < bsz:
            if not order:
                order = list(range(n))
                rng.shuffle(order)
            take = min(bsz - len(b), len(order))
            b.extend(order[:take])
            del order[:take]
        out.append(b)
    return out


def _canary_n(canary, full):
    return 1 if canary else full


def run_job(job, ctx):
    stage = str(job["stage"])
    arm = str(job["arm"])
    seed = int(job["seed"])
    canary = ctx.canary
    split = ctx.split
    updates = 2 if canary else int(job["updates"])
    device = ctx.device
    n = _canary_n

    # Y7-0
    if stage == "Y7-0":
        if arm == "repro":
            y6_eps = __import__("experiments.avendi_y6.tasks", fromlist=["build_executor_episodes"]).build_executor_episodes(seed, n(canary, 24), "train")
            # depth x condition histogram
            from collections import Counter
            hist = Counter((e["depth"], e["condition"]) for e in y6_eps)
            corrected = y7_tasks.build_executor_episodes(seed, n(canary, 24), "train")
            corr_hist = Counter((e["depth"], e["condition"]) for e in corrected)
            expected = {(depth, condition) for depth, _ in hist for _, condition in hist}
            return {"status": "COMPLETE", "y6_histogram": {str(k): v for k, v in hist.items()}, "corrected_histogram": {str(k): v for k, v in corr_hist.items()}, "reproduced_defect": bool(expected - hist.keys())}
        # donor
        custody = y7_verify.donor_custody(ctx.inputs, ctx.root, required=getattr(ctx, "donor_scope", "all"))
        return {"status": "COMPLETE", "custody": custody}

    # X1
    if stage == "X1":
        if arm in ("archived_y6", "frozen_y4"):
            from experiments.avendi_y7.donors import load_named, MissingDonor
            from experiments.avendi_y4.models import Y4TypedCompositionModel, encode_y4_typed_batch
            from experiments.avendi_y6.models import AvendiY6HaltingExecutor
            filename = "AVENDI_Y4_FULL.zip" if arm=="frozen_y4" else "AVENDI_Y6_FULL.zip"
            lineage = f"y4-C-categorical_endpoint_only-s{seed}" if arm=="frozen_y4" else f"Y6-X-cat_halt-s{seed}"
            try:
                weights, donor = load_named(ctx.inputs, filename, lineage, expected_updates=1024, cache_root=ctx.root)
            except MissingDonor as exc:
                return {"status":"BLOCKED","verification":"missing_archive","reason":str(exc)}
            width = int(weights["emb.weight"].shape[1])
            model = (Y4TypedCompositionModel("categorical",width,seed=seed) if arm=="frozen_y4"
                     else AvendiY6HaltingExecutor("categorical",width,seed=seed)).to(device)
            model.load_state_dict(weights,strict=True)
            model.eval()
            eps = y7_tasks.build_executor_episodes(seed,n(canary,320), "dev" if split=="dev" else "confirm",complete_only=True)
            rows = []
            with torch.no_grad():
                for depth in sorted({x["depth"] for x in eps}):
                    panel = [x for x in eps if x["depth"]==depth]
                    for start in range(0,len(panel),16):
                        batch=panel[start:start+16]
                        rk,rv,q,mask,gold=encode_y4_typed_batch(batch,torch.device(device))
                        if arm=="frozen_y4":
                            pred=model.forward_trace(rk,rv,q,mask,steps=depth)["final_logits"].argmax(-1)
                        else:
                            # Exact-depth replay of Y6 transition weights, without
                            # its defective historical stopping rule.
                            cur=torch.nn.functional.one_hot(q,model.vocab_size).float()
                            keys=torch.nn.functional.one_hot(rk.clamp_max(model.vocab_size-1),model.vocab_size).float()
                            vals=torch.nn.functional.one_hot(rv.clamp_max(model.vocab_size-1),model.vocab_size).float()
                            for _ in range(depth):
                                cur,_,_=model._step(cur,keys,vals,mask)
                            pred=model._to_logits(cur).argmax(-1)
                        for item,p,g in zip(batch,pred.tolist(),gold.tolist()):
                            rows.append({"world_id":item["world_id"],"family_id":item["family_id"],
                                         "depth":depth,"prediction":str(p),"expected":str(g),
                                         "eos":True,"correct":p==g})
            fam={}
            for row in rows:
                fam.setdefault(row["family_id"],[]).append(row["correct"])
            return {"status":"COMPLETE","verification":"strict_named_donor_restore",
                    "donor":donor,"primary":{"case_rate":sum(r["correct"] for r in rows)/max(1,len(rows)),
                     "family_rate":sum(all(x) for x in fam.values())/max(1,len(fam)),"rows":rows},
                    "limitation":"new fixed-depth panel; archived fixture parity is not established by this replay"}
        if arm == "exact_solver":
            eps = y7_tasks.build_executor_episodes(seed, n(canary, 8), "dev" if split == "dev" else "confirm")
            # solver accuracy
            correct = 0
            for e in eps:
                sol = y7_tasks.solve_public_episode(e)
                if sol["op"] == e["expected_op"] and (sol["op"] != "ANSWER" or sol["answer"] == e["expected_answer"]):
                    correct += 1
            return {"status": "COMPLETE", "solver_case_rate": correct / max(1, len(eps)), "n": len(eps)}
        if arm == "depth_control":
            model=y7_models.AvendiY7Executor("categorical",width=32 if canary else 128,seed=seed).to(device)
            parent=ctx.load_parent(job["checkpoint_parent"],model)
            sp="dev" if split=="dev" else "confirm"
            eps=y7_tasks.build_executor_episodes(seed,n(canary,320),sp,complete_only=True)
            panel=y7_eval.evaluate_executor(model,eps,max_steps=12,depth_hint=True,transition_only=True,device=device)
            return {"status":"COMPLETE","parent":parent,"primary":panel,
                    "mode":"same-checkpoint supplied-depth control; no redundant training",
                    "qualified":y7_eval.depth_gate(panel,y7_tasks.HELD_OUT_DEPTHS)}
        # training arms
        halt_mode = "learned_evidence"
        if arm == "depth_control":
            halt_mode = "learned_evidence"
        arch = "categorical"
        model = y7_models.AvendiY7Executor(arch=arch, width=32 if canary else 128, seed=seed, halt_mode=halt_mode).to(device)
        if arm == "y6_aliased":
            train_eps = y7_tasks.build_executor_episodes(seed, n(canary, 72), "train", schedule_mode="diagonal")
        else:
            train_eps = y7_tasks.build_executor_episodes(seed, n(canary, 72), "train", schedule_mode="crossed_matched")
        batches = _batches(len(train_eps), updates, seed + 1, size=16)
        tr = ctx.train(model, train_eps, batches, y7_models.transition_loss_y7, lr=1e-3)
        ev_sp = "dev" if split == "dev" else "confirm"
        eval_eps = y7_tasks.build_executor_episodes(seed, n(canary, 320), ev_sp, complete_only=True)
        prim = y7_eval.evaluate_executor(model, eval_eps, max_steps=12, depth_hint=True, transition_only=True, device=device)
        trans = y7_eval.evaluate_executor(model, y7_tasks.build_executor_episodes(seed, n(canary, 320), "transfer", complete_only=True), max_steps=12, depth_hint=True, transition_only=True, device=device)
        stress = y7_eval.evaluate_executor(model, y7_tasks.build_executor_episodes(seed, n(canary, 128), ev_sp, depths=(9,12), complete_only=True), max_steps=12, depth_hint=True, transition_only=True, device=device)
        return {"status": "COMPLETE", "training": tr, "primary": prim, "transfer_eval": trans, "stress_eval": stress,
                "exposure": y7_tasks.actual_exposure(train_eps, batches),
                "qualified": y7_eval.depth_gate(prim, y7_tasks.HELD_OUT_DEPTHS)}

    # X2
    if stage == "X2":
        parent = job["checkpoint_parent"]
        model = y7_models.AvendiY7Executor("categorical", width=32 if canary else 128, seed=seed, halt_mode=arm).to(device)
        if not parent:
            raise ValueError("X2 requires a registered parent")
        ctx.load_parent(parent, model, new_halt_head=(arm != "learned_evidence"))
        model.freeze_transitions()
        if arm == "engineered":
            tr = {"mode": "engineered_rule"}
        else:
            train_eps = y7_tasks.build_executor_episodes(seed, n(canary, 24), "train")
            batches = _batches(len(train_eps), updates, seed + 2, size=16)
            tr = ctx.train(model, train_eps, batches, lambda m, b: y7_models.executor_loss_y7(m, b, halt_mode=arm, freeze_transitions=True), lr=1e-3)
        ev_sp = "dev" if split == "dev" else "confirm"
        eval_eps = y7_tasks.build_executor_episodes(seed, n(canary, 320), ev_sp)
        prim = y7_eval.evaluate_executor(model, eval_eps, variant="normal", max_steps=13, device=device, batch_size=16)
        return {"status": "COMPLETE", "training": tr, "primary": prim,
                "qualified": prim["family_rate"] > 0.90 and prim["premature_stop_rate"] < 0.05 and prim["false_abstention_rate"] < 0.05}

    # X3
    if stage == "X3":
        parent = job["checkpoint_parent"]
        model = y7_models.AvendiY7Executor("categorical", width=32 if canary else 128, seed=seed, halt_mode="learned_evidence").to(device)
        if parent and (ctx.root / "dev" / f"{parent}.json").exists():
            ctx.load_parent(parent, model)
        train_eps = y7_tasks.build_executor_episodes(seed, n(canary, 24), "train")
        batches = _batches(len(train_eps), updates, seed + 3, size=16)
        tr = ctx.train(model, train_eps, batches, lambda m, b: y7_models.executor_loss_y7(m, b), lr=1e-3)
        ev_sp = "dev" if split == "dev" else "confirm"
        eval_eps = y7_tasks.build_executor_episodes(seed, n(canary, 320), ev_sp)
        variants = {}
        for v in ("normal", "erase_relevant", "erase_irrelevant", "oracle_memory"):
            variants[v] = y7_eval.evaluate_executor(model, eval_eps, variant=v, max_steps=13, device=device, batch_size=16)
        def memory_rate(panel, edit_only=False):
            fam = {}
            for row in panel["rows"]:
                if row["condition"] == "remembered" and row["expected_op"] == "ANSWER" and (not edit_only or row["memory_op"] == "edit"):
                    fam.setdefault(row["family_id"], []).append(row["correct"])
            return sum(all(x) for x in fam.values()) / max(1,len(fam))
        rates = {k:memory_rate(val) for k,val in variants.items()}
        qualified = (rates["normal"] > 0.90 and rates["normal"]-rates["erase_relevant"] >= 0.30
                     and rates["normal"]-rates["erase_irrelevant"] <= 0.05 and memory_rate(variants["normal"], True) > 0.90)
        return {"status": "COMPLETE", "training": tr, "variants": variants, "memory_rates":rates, "qualified": qualified}

    # X4
    if stage == "X4":
        model = y7_models.AvendiY7VoIAgent(seed=seed, cpu_canary=canary).to(device)
        # training: supervised by oracle optimal action
        costs = [0.0, 0.1, 0.35, 0.7]
        rels = [1.0, 0.8, 0.5, 1.0 / 3.0]
        items = [(c, r) for c in costs for r in rels]
        batches = _batches(len(items), updates, seed + 4, size=8)
        def loss_fn(m, b):
            dev = next(m.parameters()).device
            loss = torch.tensor(0.0, device=dev)
            for c, r in b:
                al, _ = m(float(c), float(r))
                oracle = y7_tasks.voi_enumeration(c, r)
                tgt = m.optimal_action(float(c), float(r))
                decision_loss = torch.nn.functional.cross_entropy(al, torch.tensor([tgt], device=dev))
                post = torch.tensor(oracle["posterior"], device=dev, dtype=torch.float32)
                answer_loss = torch.zeros((), device=dev)
                for obs in range(3):
                    vec = torch.nn.functional.one_hot(torch.tensor([obs], device=dev), 3).float()
                    _, answer = m(float(c), float(r), vec)
                    answer_loss = answer_loss - float(oracle["observation_probability"][obs]) * (post[:, obs] * answer.log_softmax(-1)[0]).sum()
                loss = loss + decision_loss + answer_loss
            return loss / max(1, len(b))
        tr = ctx.train(model, items, batches, loss_fn, lr=1e-3)
        train_grid = y7_eval.evaluate_voi(model, costs, rels, device=device)
        grid_costs = [0.04, 0.18, 0.27, 0.41, 0.60] if split == "dev" else [0.02, 0.16, 0.29, 0.47, 0.63]
        grid_rels = [0.60, 0.72, 0.93, 1.0] if split == "dev" else [0.57, 0.69, 0.91, 1.0]
        res = y7_eval.evaluate_voi(model, grid_costs, grid_rels, device=device)
        return {"status": "COMPLETE", "training": tr, "train_grid": train_grid, "voi": res,
                "qualified": res["positive_value_gain"] > 0 and res["mean_regret"] <= 0.05 and res["noiseless_post_query"] > 0.90}

    # R1
    if stage == "R1":
        demo = (arm == "demo")
        procedural = (arm in ("procedural", "demo"))
        mode = "demo" if arm == "demo" else ("procedural" if arm == "procedural" else "template")
        model = y7_models.AvendiY7Reader(seed=seed, cpu_canary=canary, demo_mode=demo).to(device)
        train_items = y7_tasks.build_reader_items(seed, n(canary, 12), mode, "train", demo_variant="valid" if demo else "none")
        batches = _batches(len(train_items), updates, seed + 5, size=16)
        tr = ctx.train(model, train_items, batches, lambda m, b: y7_models.reader_loss_y7(m, b, demo=demo), lr=3e-4)
        ev_sp = "dev" if split == "dev" else "confirm"
        count = n(canary, 96)
        prim_items = y7_tasks.build_reader_items(seed, count, "procedural", ev_sp, grammar_split="train")
        prim = y7_eval.evaluate_reader(model, prim_items, demo=False, device=device)
        unseen_items = y7_tasks.build_reader_items(seed, count, "procedural", ev_sp, grammar_split=ev_sp)
        unseen = y7_eval.evaluate_reader(model, unseen_items, demo=False, device=device)
        transfer_items = y7_tasks.build_reader_items(seed, count, "procedural", "transfer", grammar_split="transfer")
        transfer = y7_eval.evaluate_reader(model, transfer_items, demo=False, device=device)
        demos = {}
        for variant in ("valid", "irrelevant", "reversed", "empty"):
            items = y7_tasks.build_reader_items(seed, count, "demo", ev_sp, grammar_split="transfer", demo_variant=variant)
            demos[variant] = y7_eval.evaluate_reader(model, items, demo=True, device=device)
        qualified = (prim["family_rate"] >= 0.95 and demos["valid"]["family_rate"] >= 0.90
                     and demos["valid"]["family_rate"] - demos["irrelevant"]["family_rate"] >= 0.15)
        return {"status": "COMPLETE", "training": tr, "primary": prim, "unseen_format": unseen,
                "transfer_eval": transfer, "demonstrations": demos, "qualified": qualified}

    # F: matched new exposure, genuine replay, and a second compatible episode.
    if stage == "F":
        parent=job["checkpoint_parent"]
        model=y7_models.AvendiY7Reader(seed=seed,cpu_canary=canary,demo_mode=True).to(device)
        ctx.load_parent(parent,model)
        initial={k:v.detach().clone() for k,v in model.named_parameters()}
        sp="dev" if split=="dev" else "confirm"
        count=n(canary,96)
        old_ev=y7_tasks.build_reader_items(seed,count,"procedural",sp,grammar_split="train")
        new_ev=y7_tasks.build_reader_items(seed,count,"procedural",sp,grammar_split="train",invert_roles=True)
        compat_ev=y7_tasks.build_reader_items(seed+1000,count,"procedural",sp,grammar_split="dev",task_tag="ADAPT")
        parent_old=y7_eval.evaluate_reader(model,old_ev,device=device)
        parent_new=y7_eval.evaluate_reader(model,new_ev,device=device)
        if split=="dev" and not canary and (parent_old["family_rate"]<=0.90 or parent_new["family_rate"]>=0.50):
            return {"status":"GATED","verification":"F_parent_not_valid_for_adaptation",
                    "parent_old_rate":parent_old["family_rate"],"parent_new_rate":parent_new["family_rate"]}
        old=y7_tasks.build_reader_items(seed,n(canary,72),"procedural","train",grammar_split="train")
        new=y7_tasks.build_reader_items(seed,n(canary,72),"procedural","train",grammar_split="train",invert_roles=True)
        compat=y7_tasks.build_reader_items(seed+1000,n(canary,72),"procedural","train",grammar_split="dev",task_tag="ADAPT")
        if arm in ("adapter","adapter_replay"):
            model.enable_adapter()
            for param in model.parameters():
                param.requires_grad_(False)
            for param in model.adapter.parameters():
                param.requires_grad_(True)
        items=new+compat+old
        half=updates//2
        new_size=min(19,len(new))
        old_offset=len(new)+len(compat)
        replay=arm in ("ordinary_replay","adapter_replay")
        batches=[]
        for phase,(offset,size,length) in enumerate(((0,len(new),half),(len(new),len(compat),updates-half))):
            if arm=="old_rehearsal":
                batches.extend([[old_offset+i for i in b] for b in _batches(len(old),length,seed+6+phase,size=new_size)])
            else:
                fresh=_batches(size,length,seed+6+phase,size=new_size)
                old_batches=_batches(len(old),length,seed+106+phase,size=1)
                for a,b in zip(fresh,old_batches):
                    batches.append([offset+i for i in a]+([old_offset+b[0]] if replay else []))
        def observe(update,mod):
            return {"old":y7_eval.evaluate_reader(mod,old_ev,device=device)["family_rate"],
                    "new":y7_eval.evaluate_reader(mod,new_ev,device=device)["family_rate"],
                    "compatible":y7_eval.evaluate_reader(mod,compat_ev,device=device)["family_rate"]}
        def cap(step,mod):
            apply_radial_norm_cap(mod,initial,max_rel_norm=0.001)
        tr=ctx.train(model,items,batches,lambda mod,b:y7_models.reader_loss_y7(mod,b),lr=3e-4,
                     on_step=observe,post_step=cap if arm=="cap" else None)
        old_ep=y7_eval.evaluate_reader(model,old_ev,device=device)
        new_ep=y7_eval.evaluate_reader(model,new_ev,device=device)
        compat_ep=y7_eval.evaluate_reader(model,compat_ev,device=device)
        flat=[i for batch in batches for i in batch]
        return {"status":"COMPLETE","training":tr,"old_endpoint":old_ep,"new_endpoint":new_ep,
                "compatible_endpoint":compat_ep,"parent_new_family_rate":parent_new["family_rate"],
                "replay_samples":sum(i>=old_offset for i in flat) if replay else 0,
                "new_samples":sum(i<old_offset for i in flat),
                "adapter_routing":"public task tag" if model.adapter is not None else "none",
                "qualified":min(old_ep["family_rate"],new_ep["family_rate"],compat_ep["family_rate"])>0.90}

    # U: shared public two-turn protocol; frozen modular composition only
    # after component qualification, no private graph fallback.
    if stage == "U":
        from experiments.avendi_y7 import unified
        from dataclasses import replace
        sp="dev" if split=="dev" else "confirm"
        panels=unified.build_panels(seed,n(canary,64),sp)
        if arm in ("mono_s3","mono_s20"):
            prof="S20" if arm=="mono_s20" else "S3"
            spec=replace(get_y4_byte_spec(prof,cpu_canary=canary),context_length=512)
            model=AvendiY4ByteModel(spec,seed=seed,use_aux=False).to(device)
            base=y7_tasks.build_executor_episodes(seed,n(canary,72),"train")
            train=unified.training_items(base+[unified.with_demo(e,seed) for e in base])
            batches=_batches(len(train),updates,seed+7,size=8)
            tr=ctx.train(model,train,batches,unified.loss,lr=3e-4)
            scores={name:unified.evaluate_mono(model,items) for name,items in panels.items()}
            return {"status":"COMPLETE","training":tr,"panels":scores,"primary":scores["familiar"],
                    "parameters":sum(x.numel() for x in model.parameters()),
                    "comparison_scope":"same public protocol; training compute is not matched"}
        executor=y7_models.AvendiY7Executor("categorical",width=32 if canary else 128,seed=seed,halt_mode="learned_evidence").to(device)
        reader=y7_models.AvendiY7Reader(seed=seed,cpu_canary=canary,demo_mode=True).to(device)
        policy=y7_models.AvendiY7VoIAgent(seed=seed,cpu_canary=canary).to(device)
        parents={}
        for jid,model in ((f"X3-memory-s{seed}",executor),(f"R1-demo-s{seed}",reader),(f"X4-voi-s{seed}",policy)):
            parents[jid]=ctx.load_parent(jid,model)
        scores={name:unified.compose(reader,executor,policy,items,device=device) for name,items in panels.items()}
        return {"status":"COMPLETE","training":{"mode":"frozen_composition"},"parents":parents,
                "panels":scores,"primary":scores["familiar"],
                "parameters":sum(x.numel() for mod in (reader,executor,policy) for x in mod.parameters()),
                "qualified":min(scores["familiar"]["family_rate"],scores["unseen_one"]["family_rate"])>0.90,
                "comparison_scope":"same public protocol; component supervision and training compute differ"}

    # D1
    if stage == "D1":
        parent = job["checkpoint_parent"]
        model = y7_models.AvendiY7Executor("categorical", width=32 if canary else 128, seed=seed, halt_mode="learned_evidence").to(device)
        if parent and (ctx.root / "dev" / f"{parent}.json").exists():
            ctx.load_parent(parent, model)
        cases = y7_tasks.build_state_reset_cases(seed, n(canary, 4), "dev" if split == "dev" else "confirm")
        diag = y7_eval.state_reset_diagnostics(model, cases, device=device)
        inject = model.validate_injection()
        return {"status": "COMPLETE", "diagnostics": diag, "injection_validation": inject}

    # D2
    if stage == "D2":
        parent = job["checkpoint_parent"]
        model = y7_models.AvendiY7Executor("categorical", width=32 if canary else 128, seed=seed, halt_mode="learned_evidence").to(device)
        if parent and (ctx.root / "dev" / f"{parent}.json").exists():
            ctx.load_parent(parent, model)
        twins = y7_tasks.build_suffix_twins(seed, n(canary, 4), "dev" if split == "dev" else "confirm")
        reader = y7_models.AvendiY7Reader(seed=seed, cpu_canary=canary).to(device)
        reader_id = f"R1-demo-s{seed}"
        if (ctx.root / "dev" / f"{reader_id}.json").exists():
            ctx.load_parent(reader_id, reader)
        else:
            reader = None
        diag = y7_eval.suffix_twin_diagnostics(model, twins, reader=reader, device=device)
        return {"status": "COMPLETE", "diagnostics": diag}

    # H: named historical Y4 byte model; no guessing from the first ZIP member.
    if stage == "H":
        from experiments.avendi_y7.donors import load_named, MissingDonor
        from experiments.avendi_y6.unified import _decode_bytes_batch
        try:
            weights, donor = load_named(ctx.inputs,"AVENDI_Y4_FULL.zip",f"y4-A-ce-s{seed}",
                                        expected_updates=1024,cache_root=ctx.root)
        except MissingDonor as exc:
            return {"status":"BLOCKED","verification":"missing_historical_checkpoint","reason":str(exc)}
        model=AvendiY4ByteModel(get_y4_byte_spec("S3",cpu_canary=False),seed=seed,use_aux=False).to(device)
        model.load_state_dict(weights,strict=True)
        model.eval()
        cases=y7_tasks.build_executor_episodes(seed,n(canary,16),"dev",depths=(1,2,3),complete_only=True)
        rows=[]
        for start in range(0,len(cases),8):
            batch=cases[start:start+8]
            decoded=_decode_bytes_batch(model,[b["public_prompt"] for b in batch],limit=8)
            for item,(pred,eos) in zip(batch,decoded):
                rows.append({"world_id":item["world_id"],"family_id":item["family_id"],
                             "query":item["query"],"prediction":pred,"expected":item["expected_answer"],
                             "eos":bool(eos),"correct":bool(eos and pred==item["expected_answer"])})
        fam={}
        for row in rows:
            fam.setdefault(row["family_id"],[]).append(row["correct"])
        return {"status":"COMPLETE","verification":"strict_named_donor_restore","donor":donor,
                "primary":{"case_rate":sum(r["correct"] for r in rows)/max(1,len(rows)),
                           "family_rate":sum(all(x) for x in fam.values())/max(1,len(fam)),"rows":rows},
                "limitation":"new-format frozen decoding; original fixture and teacher-forced parity pending"}

    return {"status": "BLOCKED", "reason": f"unknown stage {stage}"}


def identity():
    try:
        source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        source = "0" * 40
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))}
    return source, digest([files, y7_plan.registry()])


def checks():
    tp = y7_tasks.preflight()
    up = y7_models.u0000_smoke_all_y7_models("cpu")
    params = y7_models.measure_y7_architecture_params(cpu_canary=True)
    ok = bool(tp.get("passed") and up.get("passed"))
    if not ok:
        raise ValueError(f"Y7 preflight failed: tasks={tp}, u0000={up}")
    return {"ok": ok, "tasks": tp, "u0000_amp_shield": up, "canary_params": params}


def receipt(root, split, jid):
    return Path(root) / split / f"{jid}.json"


def _confirm_lock_path(root):
    return Path(root) / "CONFIRM_LOCK.json"


def _planthir_lock_path(root):
    return Path(root) / "CONFIRM_LOCK.planthir.json"


def verify_global_confirmation_lock(root, job_id, jobs, source, protocol):
    lp = _confirm_lock_path(root)
    if not lp.exists():
        raise ValueError("global confirmation embargo active: CONFIRM_LOCK.json missing")
    lock = read(lp)
    if not lock.get("authorized"):
        raise ValueError("confirmation lock is not authorized")
    if lock.get("source") != source or lock.get("protocol") != protocol or lock.get("scorer_version") != y7_plan.SCORER_VERSION:
        raise ValueError("confirmation lock design/scorer identity mismatch")
    eligible = lock.get("eligible", {})
    if job_id not in eligible:
        raise ValueError(f"job {job_id} not eligible in CONFIRM_LOCK.json")
    dev_rec = read(receipt(root, "dev", job_id))
    exp = eligible[job_id]
    if digest(dev_rec) != exp["dev_sha256"]:
        raise ValueError("development selection changed after global seal")
    if (dev_rec.get("weights") or {}).get("checkpoint_sha256") != exp.get("checkpoint_sha256"):
        raise ValueError("checkpoint SHA changed after global seal")
    return lock


def worker(args, jobs, source, protocol):
    job = jobs[args.worker]
    if args.device.startswith("cuda") and torch.cuda.device_count() > 1:
        args.device = os.environ.get("PLANTHIR_ASSIGNED_DEVICE", args.device)
    design = read(Path(args.work_root) / "DESIGN.json")
    if job["id"] not in design["jobs"]:
        raise ValueError("job outside sealed design")
    # Single-seed engineering smoke trims only the external seed dependencies.
    registered=design["jobs"][job["id"]]
    expected=dict(job)
    if args.canary:
        expected["depends"]=[d for d in job["depends"] if d in design["jobs"]]
    if registered!=expected:
        raise ValueError("worker job differs from registered design")
    job=registered
    ctx = Context(args.work_root, job, args.split, args.device, args.canary, args.inputs, source)
    ctx.donor_scope = args.donor_scope
    if (design["protocol"] != protocol or design["source"] != source
            or design["canary"] != args.canary or design["donor_scope"] != args.donor_scope):
        raise ValueError("worker design mismatch")
    if args.split == "confirm":
        verify_global_confirmation_lock(ctx.root, job["id"], jobs, source, protocol)
    torch.set_num_threads(2)
    torch.manual_seed(job["seed"])
    start = time.monotonic()
    gate = admission_reason(job, ctx)
    result = {"status": "GATED", "reason": gate, "verification": gate} if gate else run_job(job, ctx)
    status = result.get("status", "COMPLETE")
    if status not in ("COMPLETE", "COMPLETED", "GATED", "BLOCKED"):
        raise ValueError(f"unrecognized job status: {status}")
    if args.split == "dev" and job["updates"] and status in ("COMPLETE", "COMPLETED") and not ctx.trained:
        raise ValueError("missing final checkpoint")
    publish(receipt(ctx.root, args.split, job["id"]), {"job": job, "source": source, "protocol": protocol, "split": args.split, "result": result, "status": status, "weights": ctx.trained, "seconds": time.monotonic() - start, "canary": args.canary})


def restored(root, split, job, source, protocol, canary):
    path = receipt(root, split, job["id"])
    if not path.exists():
        return None
    row = read(path)
    if (row["job"], row["source"], row["protocol"], row["split"], row["canary"]) != (job, source, protocol, split, canary):
        raise ValueError(f"incompatible receipt: {path}")
    if row["weights"]:
        upd, src, _ = verify_and_load_weights(Path(root) / "weights", job["id"], row["weights"]["checkpoint_sha256"])
        if upd != row["weights"]["updates"] or src != source:
            raise ValueError("inconsistent completed checkpoint")
    return row


def seal_global_confirmation(root, jobs, dev_rows, source, protocol, split_hashes, *, canary=False):
    if set(dev_rows) != set(jobs):
        return None
    eligible = {}
    exclusions = {}
    diagnostic_dispositions = {}
    checkpoint_shas = {}
    for jid in sorted(jobs):
        job = jobs[jid]
        row = dev_rows[jid]
        status = row.get("status", "COMPLETE")
        role = job.get("role", "primary")
        if role == "diagnostic":
            diagnostic_dispositions[jid] = {"status": status, "dev_sha256": digest(row), "role": role}
            continue
        eval_only = bool(job.get("evaluation_only")) or int(job.get("updates", 0)) == 0
        if status in ("COMPLETE", "COMPLETED") and (row.get("weights") or eval_only):
            if row.get("weights"):
                w = row["weights"]
                verify_and_load_weights(Path(root) / "weights", jid, w["checkpoint_sha256"], expected_source=source, expected_updates=w["updates"])
                eligible[jid] = {"dev_sha256": digest(row), "checkpoint_sha256": w.get("checkpoint_sha256"), "updates": w.get("updates", 0)}
                checkpoint_shas[jid] = w.get("checkpoint_sha256")
            else:
                eligible[jid] = {"dev_sha256": digest(row), "checkpoint_sha256": None, "updates": 0}
            continue
        elif status in ("GATED", "BLOCKED"):
            exclusions[jid] = {"status": status, "reason": (row.get("result") or {}).get("verification") or status, "witness_sha256": digest(row)}
        else:
            return None
    pl_doc = ConfirmLock(_planthir_lock_path(root)).seal(sorted(eligible), protocol_sha256=protocol, source_commit=source, metadata={"scorer_version": y7_plan.SCORER_VERSION, "split_hashes": dict(split_hashes), "exclusions": sorted(exclusions)})
    lock_payload = {"schema": "avendi-y7-global-confirm-lock-v1", "authorized": True, "source": source, "protocol": protocol, "scorer_version": y7_plan.SCORER_VERSION, "split_hashes": dict(split_hashes), "planthir_lock_sha256": pl_doc["lock_sha256"], "eligible": eligible, "exclusions": exclusions, "diagnostic_dispositions": diagnostic_dispositions, "checkpoint_shas": checkpoint_shas}
    lp = _confirm_lock_path(root)
    if lp.exists():
        existing = read(lp)
        if existing.get("eligible") != lock_payload["eligible"] or existing.get("checkpoint_shas") != lock_payload["checkpoint_shas"] or existing.get("source") != lock_payload["source"]:
            raise ValueError("CONFIRM_LOCK_SELECTION_OR_WEIGHTS_MISMATCH")
        return existing
    publish(lp, lock_payload)
    return lock_payload


def admission_reason(job, ctx):
    if ctx.split != "dev" or ctx.canary:
        return None
    stage = job["stage"]
    # Diagnostics remain available on failed parents; only training prerequisites
    # are gated. Never claim integrated success before the registered components pass.
    if stage in ("X2", "X3"):
        parent = job["checkpoint_parent"]
        if not ctx.previous(parent).get("qualified", False):
            return "X1_parent_unqualified"
    if stage == "F":
        parent = ctx.previous(job["checkpoint_parent"])
        if parent.get("primary", {}).get("family_rate", 0.0) < 0.95:
            return "F_parent_unqualified"
    if stage == "U":
        for dep in job["depends"]:
            if dep.startswith("R1-template"):
                continue
            if not ctx.previous(dep).get("qualified",False):
                return "U_prerequisite_gate_failed:"+dep
        for seed in y7_plan.SEEDS:
            demo=ctx.previous(f"R1-demo-s{seed}")
            baseline=ctx.previous(f"R1-template-s{seed}")
            if demo.get("unseen_format",{}).get("family_rate",0)-baseline.get("unseen_format",{}).get("family_rate",0)<0.10:
                return "U_reader_compositional_gain_not_established"
    return None


def pending_donors(jobs, custody):
    from experiments.avendi_y7.donors import ARCHIVE_PINS

    missing = {name for name, row in custody.items() if row["status"] != "HASH_VERIFIED"}
    requirements = {
        "donor": set(ARCHIVE_PINS),
        "archived_y6": {"AVENDI_Y6_FULL.zip"},
        "frozen_y4": {"AVENDI_Y4_FULL.zip"},
        "byte_diag": {"AVENDI_Y4_FULL.zip"},
    }
    return {
        jid: sorted(missing & requirements[job["arm"]])
        for jid, job in jobs.items()
        if missing & requirements.get(job["arm"], set())
    }


def execute(args, jobs, source, protocol):
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        raise ValueError("session minutes must be finite and positive")
    root = Path(args.work_root)
    output_dir = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if (root / "DESIGN.json").exists():
            raise ValueError("resume import requires an empty work root")
        verify_session_archive(args.resume, expected_source_commit=source, require_sidecar_sha256=False, required_members=["DESIGN.json", "CAMPAIGN.json"])
        safe_extract_planthir_archive(args.resume, root)
    donor_scope = getattr(args, "donor_scope", "all")
    donors = {}
    if not args.canary:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE, text=True)
        if dirty.strip():
            raise ValueError("production requires clean tracked sources")
        if torch.cuda.device_count() < 2:
            raise ValueError("owner campaign requires two GPUs")
        donors = y7_verify.donor_custody(args.inputs, root, required=donor_scope)
        publish(root / "DONOR_INPUTS.json", donors)
        print(dump_json_safe(donors), flush=True)
    waiting_for_donors = pending_donors(jobs, donors)
    if waiting_for_donors:
        print("Historical archives pending. Running independent development. Confirmation stays sealed.", flush=True)
    split_hashes = y7_plan.split_design_hashes(jobs)
    design = {"source": source, "protocol": protocol, "scorer_version": y7_plan.SCORER_VERSION, "split_hashes": split_hashes, "canary": args.canary, "jobs": jobs, "ledger": y7_plan.registry_manifest(jobs)}
    design["donor_scope"] = donor_scope
    if (root / "DESIGN.json").exists() and read(root / "DESIGN.json") != design:
        raise ValueError("resume design mismatch")
    publish(root / "DESIGN.json", design)
    publish(root / "PREFLIGHT.json", checks())
    if args.gpu_smoke and torch.cuda.device_count()<2:
        raise ValueError("dual CUDA engineering smoke requires two GPUs")
    devices = ["cpu"] if args.canary and not args.gpu_smoke else ["cuda:0", "cuda:1"]
    reserve = min(30.0, float(args.minutes) * 0.10)
    deadline = time.time() + 60.0 * (float(args.minutes) - reserve)
    os.environ["AVENDI_Y7_STOP_EPOCH"] = str(deadline)
    rows = {s: {} for s in ("dev", "confirm")}
    for sp, bucket in rows.items():
        for jid, job in jobs.items():
            rec = restored(root, sp, job, source, protocol, args.canary)
            if rec is not None:
                bucket[jid] = rec
    errors = []
    deferred = []
    lock_doc = None

    def run_wave(split, ids):
        processes = []
        for jid, device in zip(ids, devices):
            log = root / "waves" / split / f"{jid}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = log.open("ab")
            cmd = [sys.executable, "-m", "experiments.avendi_y7.module", "--worker", jid,
                   "--split", split, "--device", device, "--work-root", str(root), "--donor-scope", donor_scope,
                   "--inputs", *[str(x) for x in args.inputs]]
            if args.canary:
                cmd.append("--canary")
            env = dict(os.environ, PLANTHIR_ASSIGNED_DEVICE=device)
            try:
                proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)
            except Exception:
                handle.close()
                raise
            processes.append((jid, device, proc, handle, log))
        for jid, device, proc, handle, log in processes:
            try:
                code = proc.wait()
            finally:
                handle.close()
            rec = restored(root, split, jobs[jid], source, protocol, args.canary)
            if code == DEFERRED_EXIT and rec is None:
                deferred.append(jid)
                print(f"DEFERRED {split}/{jid}: checkpoint saved at session cutoff", flush=True)
            elif code != 0 or rec is None:
                errors.append({"split": split, "job": jid, "device": device, "returncode": code, "log": str(log)})
                print(f"WORKER FAILURE {split}/{jid}: {log.read_text(encoding='utf-8', errors='replace')[-5000:]}", flush=True)
            else:
                rows[split][jid] = rec
        publish(root / "waves" / f"{split}-{time.time_ns()}.json",
                {"split": split, "jobs": [{"job": j, "device": d, "returncode": p.returncode} for j,d,p,_,_ in processes]})

    if _confirm_lock_path(root).exists() and not waiting_for_donors:
        lock_doc = seal_global_confirmation(root, jobs, rows["dev"], source, protocol, split_hashes, canary=args.canary)
    else:
        attempted = set()
        while time.time() < deadline:
            ready = sorted(j for j in jobs if j not in rows["dev"] and j not in attempted
                           and j not in waiting_for_donors
                           and all(dep in rows["dev"] for dep in jobs[j]["depends"]))
            if not ready:
                break
            wave = ready[:len(devices)]
            attempted.update(wave)
            run_wave("dev", wave)
        if set(rows["dev"]) == set(jobs) and not errors and not waiting_for_donors:
            lock_doc = seal_global_confirmation(root, jobs, rows["dev"], source, protocol, split_hashes, canary=args.canary)
    if lock_doc is not None:
        if set(rows["confirm"]) - set(lock_doc["eligible"]):
            raise ValueError("confirmation receipt outside sealed cohort")
        attempted = set()
        while time.time() < deadline:
            ready = sorted(j for j in lock_doc["eligible"] if j not in rows["confirm"] and j not in attempted)
            if not ready:
                break
            wave = ready[:len(devices)]
            attempted.update(wave)
            run_wave("confirm", wave)
    pending = sorted(set(jobs) - set(rows["dev"]))
    confirm_pending = sorted(j for j in (lock_doc["eligible"] if lock_doc else []) if j not in rows["confirm"])
    (root / "PENDING_QUEUE.json").write_text(dump_json_safe({"schema": "avendi-y7-pending-queue-v1", "confirm_locked": lock_doc is not None, "pending_dev": pending, "pending_confirm": confirm_pending, "waiting_for_donors": waiting_for_donors, "deferred_at_cutoff": deferred, "errors": errors}), encoding="utf-8")
    analysis = y7_verify.summarize_y7({sp: {j: {**r["result"], "engineering_canary": args.canary, "stage": jobs[j]["stage"], "arm": jobs[j]["arm"], "seed": jobs[j]["seed"]} for j, r in bucket.items()} for sp, bucket in rows.items()})
    status = "PARTIAL" if pending or confirm_pending or errors or lock_doc is None else "FINISHED"
    data = {"execution": status, "scientific_status": "SEE_PER_CONTRAST", "engineering_canary": args.canary, "global_confirm_lock_sealed": lock_doc is not None, "scorer_version": y7_plan.SCORER_VERSION, "jobs": len(jobs), "dev": len(rows["dev"]), "confirm": len(rows["confirm"]), "pending": pending, "confirm_pending": confirm_pending, "waiting_for_donors": waiting_for_donors, "errors": errors}
    data["donor_scope"] = donor_scope
    for name, val in [("CAMPAIGN", data), ("ANALYSIS", analysis)]:
        (root / f"{name}.json").write_text(dump_json_safe(val), encoding="utf-8")
    rescore_doc = y7_verify.rescore_y7_evidence(root, strict=False)
    if rescore_doc.get("mismatches"):
        status = "PARTIAL"
        data["execution"] = status
        data["evidence_errors"] = rescore_doc["mismatches"]
        (root / "CAMPAIGN.json").write_text(dump_json_safe(data), encoding="utf-8")
    summary = {k: root / k for k in ("DESIGN.json", "PREFLIGHT.json", "CAMPAIGN.json", "ANALYSIS.json", "PENDING_QUEUE.json", "DONOR_INPUTS.json") if (root / k).exists()}
    if (root / "CONFIRM_LOCK.json").exists():
        summary["CONFIRM_LOCK.json"] = root / "CONFIRM_LOCK.json"
    evidence = dict(summary)
    for folder in ("dev", "confirm", "locks", "exposure", "waves"):
        if (root / folder).exists():
            for p in (root / folder).rglob("*"):
                if p.is_file() and (p.suffix in (".json", ".log") or p.name.endswith(".txt")):
                    evidence[p.relative_to(root).as_posix()] = p
    if (root / "CONFIRM_LOCK.planthir.json").exists():
        evidence["CONFIRM_LOCK.planthir.json"] = root / "CONFIRM_LOCK.planthir.json"
    full = dict(evidence)
    if (root / "weights").exists():
        full.update({p.relative_to(root).as_posix(): p for p in (root / "weights").rglob("*") if p.is_file()})
    prefix = "AVENDI_Y7_Y4_Y5" if donor_scope == "y4-y5" else "AVENDI_Y7"
    export_session_archives(root, output_dir, prefix=prefix, summary_files=summary, evidence_files=evidence, full_files=full, status=status, source_commit=source, protocol_sha256=protocol, rescore=rescore_doc)
    print(dump_json_safe({k: data[k] for k in ("execution", "jobs", "dev", "confirm", "errors")}))
    # A production time slice can succeed with valid resumable work pending.
    # Engineering smoke must still complete its whole registered slice.
    return int(bool(errors or data.get("evidence_errors") or (args.canary and status != "FINISHED")))


def _plugin_model_factory(arch, model_cfg, seed):
    return y7_models.AvendiY7Reader(seed=int(seed), cpu_canary=bool(model_cfg.get("cpu_canary", True)))


def _plugin_dataset_factory(cfg, cpu_canary):
    seed = int(cfg.get("seed", 7))
    n = 1 if cpu_canary else int(cfg.get("num_families", 4))
    tr_i = y7_tasks.build_reader_items(seed, n, "procedural", "train")[: (4 if cpu_canary else 32)]
    ev_i = y7_tasks.build_reader_items(seed, 1, "procedural", "dev")[:4]
    cf_i = y7_tasks.build_reader_items(seed, 1, "unseen", "confirm")[:4]
    pr_i = y7_tasks.build_reader_items(seed, 1, "unseen", "transfer")[:4]

    def _w(items):
        return [{"world_id": x["world_id"], "family_id": x["family_id"], "canon_sig": x["canon_sig"], "public_prompt": x["public_prompt"], "hidden": {"expected": x["gold"], "expected_operation": "ANSWER"}} for x in items]

    ds_id = digest([x["canon_sig"] for x in tr_i])
    train_data = SimpleNamespace(items=tuple(tr_i), data_identity=ds_id, dataset_name=str(cfg.get("dataset_name", "avendi_y7_reader")), manifest={"data_identity": ds_id, "count": len(tr_i)})
    return {"train_data": train_data, "train_worlds": tuple(_w(tr_i)), "eval_worlds": tuple(_w(ev_i)), "multihop_worlds": tuple(_w(cf_i)), "probe_train_worlds": tuple(_w(pr_i))}


def _plugin_loss_fn(model, batch, recipe):
    obj = str(getattr(recipe, "objective", "ce"))
    return y7_models.reader_loss_y7(model, batch, demo=("demo" in obj), sham=("sham" in obj))


def register_planthir_backends():
    return ExperimentModule(backend_id="avendi_y7", backend_version="7.0", program="AVENDI-Y7", architectures=("avendi7_reader", "avendi7_executor"), objectives=("ce", "pointer", "sham"), model_factory=_plugin_model_factory, dataset_factory=_plugin_dataset_factory, loss_fn=_plugin_loss_fn, kernel_factory=lambda: TypedByteSequenceKernel(structural_hash_fn=lambda w: w.get("canon_sig")), default_dataset_config={"dataset_name": "avendi_y7_reader", "num_families": 4, "seed": 7}, default_model_config={"cpu_canary": True}, treatment_architecture="avendi7_executor", treatment_model_config={"cpu_canary": True}, supports_fp16=True).register()


AVENDI_Y7_BACKEND = register_planthir_backends()


def build_y7_notebook(source_commit, donor_scope="all"):
    globs = ("*.zip", "*.sha256", "FINAL_STATUS.json", "PENDING_QUEUE.json", "RESULTS.md", "METRICS.json", "CONFIRM_LOCK.json", "ANALYSIS.json", "CAMPAIGN.json")
    smoke_dir = f"/kaggle/working/y7-preflight-{source_commit[:12]}"
    two_donors = donor_scope == "y4-y5"
    launch = ("python -m experiments.avendi_y7.module --work-root /kaggle/working/y7-y4-y5-state "
              "--output /kaggle/working --donor-scope y4-y5") if two_donors else (
              "python -m experiments.avendi_y7.module --work-root /kaggle/working/y7-state --output /kaggle/working")
    inputs = ("AVENDI_Y4_FULL.zip", "AVENDI_Y5_FULL.zip")
    if not two_donors:
        inputs += ("AVENDI_Y6_FULL.zip",)
    notebook = build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title="Avendi V8-Y7 | Foundation of General Cognition (Kaggle 2xT4)",
        launch_command=launch,
        inventory_command="python -m experiments.avendi_y7.module --inventory",
        owner_authorized=True, repo_url=REPO_URL, repo_dir="/kaggle/working/anra_avendi_y7_src",
        campaign_mode="FULL", session_minutes=420,
        discover_kaggle_inputs=inputs,
        mirror_outputs_to_working=True,
        preflight_commands=(
            "python -m experiments.avendi_y7.module --preflight",
            f"python -m experiments.avendi_y7.module --smoke --gpu-smoke --work-root {smoke_dir}/state --output {smoke_dir}/output --minutes 30 --inputs {smoke_dir}/no-donors",
        ),
        require_dual_gpu=True, emit_file_links=True, working_export_globs=globs,
        backend_modules=("experiments.avendi_y7.module",),
    )
    notebook["metadata"]["y7_donor_scope"] = donor_scope
    scope_note = "This Y4/Y5 cohort omits the three archived Y6 checkpoint replays. " if two_donors else ""
    notebook["cells"][0]["source"].append(
        f"Enable 2xT4 and Internet, then Run All. Attach {', '.join(inputs)}. {scope_note}"
        "Independent development starts after the GPU smoke passes, including when archives are pending. "
        "Use RESUME_INPUT with a same-revision Y7 FULL archive to continue in a fresh session.\n"
    )
    gate = notebook["cells"][2]["source"]
    start = next(i for i, line in enumerate(gate) if line.startswith("if REQUIRE_DUAL_GPU"))
    end = next(i for i, line in enumerate(gate[start:], start) if line.startswith("if PREFLIGHT_BACKEND"))
    gate[start:end] = [
        "import json\n",
        "try:\n",
        "    assert torch.cuda.device_count() == 2, f'Select Kaggle GPU T4 x2 (visible GPUs={torch.cuda.device_count()})'\n",
        "    subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'doctor'])\n",
        "    for pf_cmd in PREFLIGHT_COMMANDS:\n",
        "        subprocess.check_call([sys.executable, *pf_cmd[1:]])\n",
        "except Exception as exc:\n",
        "    Path('/kaggle/working/Y7_PREFLIGHT_FAILURE.json').write_text(json.dumps({'source': SOURCE_SHA, 'error': str(exc)}, indent=2), encoding='utf-8')\n",
        "    raise\n",
        "else:\n",
        "    Path('/kaggle/working/Y7_PREFLIGHT_FAILURE.json').unlink(missing_ok=True)\n",
    ]
    return notebook


def main(argv=None):
    parser = argparse.ArgumentParser("Avendi V8-Y7 coordinator and worker")
    parser.add_argument("--worker")
    parser.add_argument("--split", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--work-root", type=Path, default=Path("work/avendi_y7"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--inputs", nargs="*", type=Path, default=[Path("/kaggle/input")])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu-smoke", action="store_true", help="run all one-seed engineering arms on both CUDA devices")
    parser.add_argument("--donor-preflight",action="store_true")
    parser.add_argument("--donor-scope", choices=("all", "y4-y5"), default="all")
    parser.add_argument("--minutes", type=float, default=float(os.environ.get("PLANTHIR_SESSION_MINUTES", 420)))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--write-notebook", type=Path)
    parser.add_argument("--check-notebook", type=Path)
    parser.add_argument("--source-commit", type=str)
    args = parser.parse_args(argv)
    args.work_root = args.work_root.resolve()
    if args.gpu_smoke and not args.smoke:
        parser.error("--gpu-smoke requires --smoke")
    if args.donor_preflight:
        report = y7_verify.donor_custody(args.inputs, args.work_root, required=args.donor_scope)
        print(dump_json_safe(report))
        if any(x["status"] != "HASH_VERIFIED" for x in report.values()):
            return 1
        source, _ = identity()
        torch.set_num_threads(2)
        for job in y7_plan.registry().values():
            if job["arm"] not in ("archived_y6", "frozen_y4", "byte_diag"):
                continue
            if args.donor_scope == "y4-y5" and job["arm"] == "archived_y6":
                continue
            ctx = Context(args.work_root, job, "dev", "cpu", True, args.inputs, source)
            result = run_job(job, ctx)
            if result["status"] not in ("COMPLETE", "COMPLETED"):
                raise ValueError(f"donor replay failed for {job['id']}: {result}")
            print(dump_json_safe({"job": job["id"], "donor": result["donor"]}))
        return 0
    if args.preflight:
        print(dump_json_safe(checks()))
        return 0
    if args.write_notebook:
        commit = args.source_commit or identity()[0]
        nb = build_y7_notebook(commit, args.donor_scope)
        args.write_notebook.parent.mkdir(parents=True, exist_ok=True)
        args.write_notebook.write_bytes(serialize_pinned_notebook(nb))
        print(dump_json_safe({"written": str(args.write_notebook), "source_commit": commit}))
        return 0
    if args.check_notebook:
        nb_doc = json.loads(Path(args.check_notebook).read_bytes().decode("utf-8"))
        pin_sha = str(args.source_commit or (nb_doc.get("metadata") or {}).get("planthir_source_commit") or identity()[0])
        scope = nb_doc.get("metadata", {}).get("y7_donor_scope", "all")
        rep = verify_pinned_notebook_bytes(args.check_notebook, build_y7_notebook(pin_sha, scope))
        head_sha = identity()[0]
        if pin_sha != head_sha:
            anc = subprocess.run(["git", "merge-base", "--is-ancestor", pin_sha, head_sha], cwd=HERE)
            if anc.returncode != 0:
                rep["match"] = False
                rep["ancestor_ok"] = False
        print(dump_json_safe(rep))
        return 0 if rep.get("match") else 1
    jobs = y7_plan.registry()
    if args.donor_scope == "y4-y5":
        jobs = {jid: job for jid, job in jobs.items() if job["arm"] != "archived_y6"}
    if args.smoke:
        args.canary=True
        selected={j for j,x in jobs.items() if x["seed"]==7}
        jobs={j:dict(x,depends=[d for d in x["depends"] if d in selected])
              for j,x in jobs.items() if j in selected}
    if args.inventory:
        print(dump_json_safe(y7_plan.registry_manifest(jobs)))
        return 0
    source, protocol = identity()
    if args.worker:
        try:
            worker(args, jobs, source, protocol)
        except SessionDeferred as exc:
            print(str(exc), flush=True)
            return DEFERRED_EXIT
        return 0
    if os.environ.get("PLANTHIR_RESUME_INPUT") and not args.resume:
        args.resume = Path(os.environ["PLANTHIR_RESUME_INPUT"])
    return execute(args, jobs, source, protocol)


if __name__ == "__main__":
    raise SystemExit(main())
