"""Avendi V8-Y6 campaign coordinator, two-pass global confirmation embargo, Planthir plugin, and CLI."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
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
    prune_completed_job_artifacts,
    sanitize_for_json,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)
from anra_v5.planthir.archives import safe_extract_planthir_archive, verify_session_archive
from v5_training.checkpoint import CheckpointStore

from experiments.avendi_y4.models import (
    AvendiY4ByteModel,
    Y4TypedCompositionModel,
    apply_radial_norm_cap,
    get_y4_byte_spec,
    p4_y4_loss,
)
from experiments.avendi_y5 import composition as y5_comp
from experiments.avendi_y6 import models as y6_models
from experiments.avendi_y6 import plan as y6_plan
from experiments.avendi_y6 import tasks as y6_tasks
from experiments.avendi_y6 import unified as y6_unified
from experiments.avendi_y6 import verify as y6_verify

HERE = Path(__file__).resolve().parent


def encode(value: Any) -> bytes:
    return y6_plan.encode_json_bytes(sanitize_for_json(value))


def digest(value: Any) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def publish(path: Path | str, value: Any) -> None:
    """Publish deterministic immutable record. Reject conflicting overwrites at the same path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = sanitize_for_json(value)
    raw = y6_plan.encode_json_bytes({"content": sanitized, "sha256": y6_plan.canonical_digest(sanitized)})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if raw != path.read_bytes():
                raise ValueError(f"conflicting immutable record: {path}")
    finally:
        tmp.unlink(missing_ok=True)


def read(path: Path | str) -> Any:
    doc = json.loads(Path(path).read_bytes())
    if not isinstance(doc, Mapping) or "content" not in doc or "sha256" not in doc:
        raise ValueError(f"damaged receipt: {path}")
    if y6_plan.canonical_digest(doc["content"]) != doc["sha256"]:
        raise ValueError(f"damaged receipt: {path}")
    return doc["content"]


def verify_and_load_weights(
    weights_root: Path | str,
    job_id: str,
    sha: str,
    *,
    expected_source: str | None = None,
    expected_updates: int | None = None,
) -> tuple[int, str, bytes]:
    """Verify full CheckpointStore object OR leaf-compacted (weights-only) object strictly."""
    weights_root = Path(weights_root)
    obj_dir = weights_root / job_id / "objects" / sha
    comp_rec = obj_dir / "COMPACTION_RECEIPT.json"
    if not (comp_rec.is_file() and not (obj_dir / "optimizer.bin").exists()):
        state, payloads = CheckpointStore(weights_root, job_id).restore(sha)
        if expected_updates is not None and state.global_update != expected_updates:
            raise ValueError("restored update or source identity mismatch")
        if expected_source is not None and state.identities.source_commit != expected_source:
            raise ValueError("restored update or source identity mismatch")
        return state.global_update, state.identities.source_commit, payloads["model.bin"]

    comp = json.loads(comp_rec.read_text(encoding="utf-8"))
    if comp.get("object_sha") != sha or comp.get("stripped_components") != ["optimizer.bin"]:
        raise ValueError("invalid compaction receipt")
    manifest_bytes = (obj_dir / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != sha:
        raise ValueError("checkpoint manifest hash mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest.get("lineage_id") != job_id:
        raise ValueError("checkpoint lineage mismatch")
    st = manifest["state"]
    upd = int(st["global_update"])
    src = str(st["identities"]["source_commit"])
    if expected_updates is not None and upd != expected_updates:
        raise ValueError("restored update or source identity mismatch")
    if expected_source is not None and src != expected_source:
        raise ValueError("restored update or source identity mismatch")
    payloads: dict[str, bytes] = {}
    for item in manifest["components"]:
        name = item["name"]
        if name == "optimizer.bin":
            continue
        raw = (obj_dir / name).read_bytes()
        if len(raw) != int(item["byte_size"]) or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"checkpoint component corrupt: {name}")
        payloads[name] = raw
    if "model.bin" not in payloads:
        raise ValueError("missing model.bin in compacted checkpoint")
    return upd, src, payloads["model.bin"]


def prune_job_checkpoints(
    root: Path | str,
    job_id: str,
    *,
    completed_updates: int,
    full_job_updates: int,
    downstream_children: Sequence[str] = (),
    strip_optimizer: bool = False,
) -> dict[str, Any]:
    lin_dir = Path(root) / "weights" / job_id
    store = CheckpointStore(Path(root) / "weights", job_id)
    latest = store.latest_sha256()
    if latest is not None:
        comp_rec = lin_dir / "objects" / latest / "COMPACTION_RECEIPT.json"
        if comp_rec.is_file() and not (lin_dir / "objects" / latest / "optimizer.bin").exists():
            return {"job_root": str(lin_dir), "already_compacted": True, "optimizer_stripped": True}
        verify_and_load_weights(Path(root) / "weights", job_id, latest, expected_updates=int(completed_updates))
    return prune_completed_job_artifacts(
        lin_dir,
        keep_latest=True,
        keep_milestones=True,
        strip_final_optimizer=bool(strip_optimizer and not downstream_children),
        preserve_final_optimizer=not bool(strip_optimizer and not downstream_children),
        child_job_ids=list(downstream_children),
        completed_updates=int(completed_updates),
        full_job_updates=int(full_job_updates),
    )


class Context:
    def __init__(self, root: Path | str, job: Mapping[str, Any], split: str, device: str, canary: bool, inputs: Sequence[Path], source: str):
        self.root = Path(root)
        self.job = dict(job)
        self.split = str(split)
        self.device = str(device)
        self.canary = bool(canary)
        self.inputs = list(inputs)
        self.source = str(source)
        self.trained: dict[str, Any] | None = None

    def previous(self, job_id: str) -> dict[str, Any]:
        return read(self.root / "dev" / f"{job_id}.json")["result"]

    def load_parent(self, job_id: str, model: torch.nn.Module) -> dict[str, Any]:
        rec = read(self.root / "dev" / f"{job_id}.json")
        info = rec.get("weights")
        if rec.get("source") != self.source or not info:
            raise ValueError(f"missing qualified source weights for {job_id}")
        _, _, model_bytes = verify_and_load_weights(
            self.root / "weights",
            job_id,
            info["checkpoint_sha256"],
            expected_source=self.source,
            expected_updates=info["updates"],
        )
        weights = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.eval()
        return info

    def train(
        self,
        model: torch.nn.Module,
        items: Sequence[Any],
        batches: Sequence[Sequence[int]],
        loss_fn,
        lr: float,
        *,
        on_step=None,
        post_step=None,
    ) -> dict[str, Any]:
        job = self.job
        if self.split == "confirm":
            info = self.load_parent(job["id"], model)
            self.trained = info
            return dict(info, mode="restore_only")
        if not self.canary and len(batches) != job["updates"]:
            raise ValueError("training exposure differs from registered updates")
        if not batches or any(len(b) != len(batches[0]) for b in batches):
            raise ValueError("invalid batch schedule")
        flat = [i for b in batches for i in b]
        if any(i < 0 or i >= len(items) for i in flat):
            raise ValueError("invalid exposure index")

        batch_size, count = len(batches[0]), len(batches)
        provenance = {
            "items": digest(items),
            "actual_batch_order": digest(batches),
            "split": "train",
            "parent": [self.previous(p).get("training", {}).get("checkpoint_sha256") for p in job.get("depends", ())],
        }
        prec = "amp" if str(self.device).startswith("cuda") else "fp32"
        recipe = GenericTrainRecipe(
            seed=job["seed"],
            total_updates=count,
            batch_size=batch_size,
            micro_batch_size=batch_size,
            lr=lr,
            objective=job["arm"],
            precision=prec,
        )
        store = CheckpointStore(self.root / "weights", job["id"])
        trainer = GenericExperimentTrainer(
            backend_id="avendi_y6",
            model=model,
            model_spec=SimpleNamespace(architecture=type(model).__name__),
            recipe=recipe,
            loss_fn=lambda m, b, _: loss_fn(m, b),
            items=list(range(len(flat))),
            order_seed=job["seed"],
            data_provenance=provenance,
            source_commit=self.source,
            root=self.root / "weights",
            lineage=job["id"],
            device=self.device,
            cpu_canary=self.canary,
            max_cpu_samples=4096,
            max_cpu_params=3_000_000,
            max_cpu_updates=8,
            resume=store.latest_sha256() is not None,
        )
        slots = [None] * len(flat)
        for indices, selected in zip(trainer.plan, batches):
            for slot, index in zip(indices, selected):
                slots[slot] = items[index]
        trainer.items = slots

        milestones = {0, max(1, count // 4), max(1, count // 2), count}
        checkpoints = self.root / "exposure" / job["id"]

        def _observe(u: int) -> None:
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
            crash_spec = os.environ.get("AVENDI_Y6_CRASH_POINT", "").strip()
            if crash_spec and crash_spec in (f"{job['id']}:{u}", f"stage:{job['stage']}:{u}", job["id"]):
                sha = trainer.save(prune_old=False)
                publish(checkpoints / f"{u}.json", {"update": u, "checkpoint_sha256": sha, "loss": meta["loss"]})
                raise RuntimeError(f"injected crash at {crash_spec}")
            stop = time.time() >= float(os.environ.get("AVENDI_Y6_STOP_EPOCH", "inf"))
            if u in milestones:
                _observe(u)
            if u in milestones or stop:
                sha = trainer.save(prune_old=False)
                publish(checkpoints / f"{u}.json", {"update": u, "checkpoint_sha256": sha, "loss": meta["loss"]})
            if stop and u < count:
                raise TimeoutError("session reserve reached; checkpoint saved for continuation")

        _, _, model_bytes = verify_and_load_weights(self.root / "weights", job["id"], trainer.parent, expected_updates=count)
        weights = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
        if any(not torch.equal(t.cpu(), weights[k]) for k, t in model.state_dict().items()):
            raise ValueError("evaluated weights differ from final checkpoint")
        model.eval()
        self.trained = {
            "checkpoint_sha256": trainer.parent,
            "updates": count,
            "exposure": len(flat),
            "unique_items": len(set(flat)),
            "dataset_items": len(items),
            **provenance,
        }
        observations = [read(checkpoints / f"observation-{u}.json")["observation"] for u in sorted(milestones)] if on_step else []
        return {**self.trained, "milestones": observations}


def _batches(n: int, updates: int, seed: int, size: int = 16) -> list[list[int]]:
    rng = random.Random(int(seed))
    order: list[int] = []
    out: list[list[int]] = []
    bsz = min(int(size), max(1, int(n)))
    for _ in range(int(updates)):
        b: list[int] = []
        while len(b) < bsz:
            if not order:
                order = list(range(n))
                rng.shuffle(order)
            take = min(bsz - len(b), len(order))
            b.extend(order[:take])
            del order[:take]
        out.append(b)
    return out


def run_job(job: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    """Execute one dev or confirm job for any of the 6 Y6/Y5.5 stages."""
    stage = str(job["stage"])
    arm = str(job["arm"])
    seed = int(job["seed"])
    canary = ctx.canary
    split = ctx.split
    updates = 2 if canary else int(job["updates"])

    if stage == "Y55-Bridge":
        return y6_verify.run_optional_y4_y5_bridge(job, ctx)

    if stage == "Y55-C":
        model = Y4TypedCompositionModel("categorical", 32 if canary else 128, seed=seed).to(ctx.device)
        if arm == "parent_ep":
            train = y5_comp.panel(16 if canary else 256, 7000 + seed, 1) + y5_comp.panel(16 if canary else 256, 7100 + seed, 2)
            batches = _batches(len(train), updates, seed + 1, size=16)
            tr = ctx.train(model, train, batches, lambda m, b: p4_y4_loss(m, b, supervision="endpoint_only"), lr=1e-3)
            ev_s = 9000 if split == "dev" else 10000
            panels = {str(d): y5_comp.measure(model, y5_comp.panel(16 if canary else 256, ev_s + d, d), ctx.device) for d in (3, 4)}
            scout_p = {str(d): y5_comp.measure(model, y5_comp.panel(16 if canary else 256, ev_s + 500 + d, d), ctx.device) for d in (5, 6)}
            n_s = sum(v["total"] for v in scout_p.values())
            c_s = sum(v["correct"] for v in scout_p.values())
            return {
                "status": "COMPLETE",
                "training": tr,
                "panels": panels,
                "scout_panels": scout_p,
                "headroom": (n_s - c_s) / max(1, n_s),
                "has_headroom": True,
                "qualified": all(v["correct"] / max(1, v["total"]) >= 0.90 for v in panels.values()),
            }
        ctx.load_parent(job["depends"][0], model)
        pairs_tr = y5_comp.pairs(32 if canary else 512, 7500 + seed, depth=2)
        batches = _batches(len(pairs_tr), updates, seed + 2, size=16)
        tr = ctx.train(model, pairs_tr, batches, lambda m, b: y5_comp.intervention_loss(m, b, arm), lr=1e-4)
        ev_s = 9200 if split == "dev" else (10200 if split == "confirm" else 12200)
        panels = {str(d): y5_comp.measure(model, y5_comp.panel(16 if canary else 256, ev_s + d, d), ctx.device) for d in (5, 6)}
        swaps = {str(d): y5_comp.measure_interventions(model, y5_comp.pairs(8 if canary else 128, ev_s + 100 + d, depth=d), ctx.device) for d in (2, 3, 4)}
        return {"status": "COMPLETE", "training": tr, "panels": panels, "interventions": swaps}

    if stage == "Y6-R":
        mode = "fixed3" if arm == "fixed3" else "procedural"
        sham = ("sham" in arm)
        model = y6_models.AvendiY6SyntaxReader(seed=seed, cpu_canary=canary).to(ctx.device)
        train_items = y6_tasks.build_reader_items(seed, 2 if canary else 128, mode, "train")
        batches = _batches(len(train_items), updates, seed, size=16)
        tr = ctx.train(model, train_items, batches, lambda m, b: y6_models.reader_loss(m, b, sham=sham), lr=3e-4)
        ev_sp = "dev" if split == "dev" else "confirm"
        prim = y6_unified.evaluate_reader_batched(model, y6_tasks.build_reader_items(seed, 2 if canary else 16, mode, ev_sp), batch_size=32, verify_serial_n=8)
        unseen = y6_unified.evaluate_reader_batched(model, y6_tasks.build_reader_items(seed, 2 if canary else 16, "unseen", ev_sp), batch_size=32, verify_serial_n=8)
        transfer = y6_unified.evaluate_reader_batched(model, y6_tasks.build_reader_items(seed, 2 if canary else 16, "unseen", "transfer"), batch_size=32, verify_serial_n=8)
        return {"status": "COMPLETE", "training": tr, "primary": prim, "unseen_format": unseen, "transfer_eval": transfer, "qualified": prim["family_rate"] >= 0.80}

    if stage == "Y55-F":
        prev = ctx.previous(job["depends"][0])
        if not canary and not (prev.get("primary") or {}).get("family_rate", 0.0) >= 0.80:
            return {"status": "GATED", "verification": "F_parent_unqualified", "reason": "Y6-R procedural parent below 0.80"}
        model = y6_models.AvendiY6SyntaxReader(seed=seed, cpu_canary=canary).to(ctx.device)
        ctx.load_parent(job["depends"][0], model)
        initial = {k: v.detach().clone() for k, v in model.named_parameters()}
        old_items_ev = y6_tasks.build_reader_items(seed, 2 if canary else 16, "procedural", "dev" if split == "dev" else "confirm", invert_roles=False)
        new_items_ev = y6_tasks.build_reader_items(seed, 2 if canary else 16, "procedural", "dev" if split == "dev" else "confirm", invert_roles=True)
        parent_new = y6_unified.evaluate_reader_batched(model, new_items_ev, batch_size=32, verify_serial_n=8)
        tr_items = y6_tasks.build_reader_items(seed, 2 if canary else 128, "procedural", "train", invert_roles=(arm != "old_control"))
        batches = _batches(len(tr_items), updates, seed + 5, size=16)

        def _post(_step, m):
            if arm == "new_cap":
                apply_radial_norm_cap(m, initial, max_rel_norm=0.001)

        tr = ctx.train(model, tr_items, batches, lambda m, b: y6_models.reader_loss(m, b, sham=False), lr=3e-4, post_step=_post if arm == "new_cap" else None)
        old_ep = y6_unified.evaluate_reader_batched(model, old_items_ev, batch_size=32, verify_serial_n=8)
        new_ep = y6_unified.evaluate_reader_batched(model, new_items_ev, batch_size=32, verify_serial_n=8)
        return {
            "status": "COMPLETE",
            "training": tr,
            "old_endpoint": old_ep,
            "new_endpoint": new_ep,
            "parent_new_family_rate": parent_new["family_rate"],
            "new_family_gain": new_ep["family_rate"] - parent_new["family_rate"],
        }

    if stage == "Y6-X":
        arch = "categorical" if "cat" in arm else ("continuous" if "cont" in arm else "dense")
        sham = ("sham" in arm)
        model = y6_models.AvendiY6HaltingExecutor(arch=arch, width=32 if canary else 128, seed=seed, sham=sham).to(ctx.device)
        train_eps = y6_tasks.build_executor_episodes(seed, 4 if canary else 96, "train")
        batches = _batches(len(train_eps), updates, seed + 9, size=16)
        tr = ctx.train(model, train_eps, batches, lambda m, b: y6_models.executor_loss(m, b, sham=sham), lr=1e-3)
        ev_sp = "dev" if split == "dev" else "confirm"
        prim = y6_unified.evaluate_executor_batched(model, y6_tasks.build_executor_episodes(seed, 4 if canary else 64, ev_sp), batch_size=32, verify_serial_n=8)
        trans = y6_unified.evaluate_executor_batched(model, y6_tasks.build_executor_episodes(seed, 4 if canary else 64, "transfer"), batch_size=32, verify_serial_n=8)
        return {"status": "COMPLETE", "training": tr, "primary": prim, "transfer_eval": trans}

    # stage == 'Y6-U'
    ev_sp = "dev" if split == "dev" else "confirm"
    ev_eps = y6_tasks.build_executor_episodes(seed, 4 if canary else 48, ev_sp, grammar_mode="unseen")
    trans_eps = y6_tasks.build_executor_episodes(seed, 4 if canary else 48, "transfer", grammar_mode="unseen")
    if arm in ("mono_s3", "mono_s20"):
        prof = "S20" if arm == "mono_s20" else "S3"
        model = AvendiY4ByteModel(get_y4_byte_spec(prof, cpu_canary=canary), seed=seed, use_aux=False).to(ctx.device)
        tr_eps = y6_tasks.build_executor_episodes(seed, 4 if canary else 96, "train", grammar_mode="procedural")
        batches = _batches(len(tr_eps), updates, seed + 13, size=16)
        tr = ctx.train(model, tr_eps, batches, lambda m, b: y6_unified.monolithic_loss(m, b), lr=3e-4)
        prim = y6_unified.evaluate_monolithic_unified_batched(model, ev_eps, batch_size=32, verify_serial_n=8)
        trans = y6_unified.evaluate_monolithic_unified_batched(model, trans_eps, batch_size=32, verify_serial_n=8)
        return {"status": "COMPLETE", "training": tr, "primary": prim, "transfer_eval": trans}

    arch = "continuous" if "cont" in arm else "categorical"
    sham = ("sham" in arm)
    agent = y6_unified.AvendiY6UnifiedAgent(arch=arch, seed=seed, cpu_canary=canary, sham=sham).to(ctx.device)
    if len(job.get("depends", ())) == 2 and ctx.split == "dev":
        ctx.load_parent(job["depends"][0], agent.reader)
        ctx.load_parent(job["depends"][1], agent.executor)
    tr_eps = y6_tasks.build_executor_episodes(seed, 4 if canary else 96, "train", grammar_mode="procedural")
    batches = _batches(len(tr_eps), updates, seed + 17, size=16)
    tr = ctx.train(agent, tr_eps, batches, lambda m, b: y6_unified.unified_loss(m, b, sham=sham), lr=2e-4)
    prim = y6_unified.evaluate_unified_agent_batched(agent, ev_eps, batch_size=32, verify_serial_n=8)
    trans = y6_unified.evaluate_unified_agent_batched(agent, trans_eps, batch_size=32, verify_serial_n=8)
    return {"status": "COMPLETE", "training": tr, "primary": prim, "transfer_eval": trans}


def identity() -> tuple[str, str]:
    try:
        source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        source = "0" * 40
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))}
    return source, digest([files, y6_plan.registry()])


def checks() -> dict[str, Any]:
    tp = y6_tasks.preflight()
    up = y6_models.u0000_smoke_all_y6_models("cpu")
    params = y6_models.measure_y6_architecture_params(cpu_canary=True)
    ok = bool(tp.get("passed") and up.get("passed"))
    if not ok:
        raise ValueError(f"Y6 preflight failed: tasks={tp}, u0000={up}")
    return {"ok": ok, "tasks": tp, "u0000_amp_shield": up, "canary_params": params}


def receipt(root: Path | str, split: str, jid: str) -> Path:
    return Path(root) / split / f"{jid}.json"


def _confirm_lock_path(root: Path | str) -> Path:
    return Path(root) / "CONFIRM_LOCK.json"


def _planthir_lock_path(root: Path | str) -> Path:
    return Path(root) / "CONFIRM_LOCK.planthir.json"


def verify_global_confirmation_lock(root: Path | str, job_id: str, jobs: Mapping[str, Any], source: str, protocol: str) -> dict[str, Any]:
    lp = _confirm_lock_path(root)
    if not lp.exists():
        raise ValueError("global confirmation embargo active: CONFIRM_LOCK.json missing")
    lock = read(lp)
    if not lock.get("authorized"):
        raise ValueError("confirmation lock is not authorized")
    if lock.get("source") != source or lock.get("protocol") != protocol or lock.get("scorer_version") != y6_plan.SCORER_VERSION:
        raise ValueError("confirmation lock design/scorer identity mismatch")
    eligible = lock.get("eligible", {})
    if job_id not in eligible:
        raise ValueError(f"job {job_id} not eligible in CONFIRM_LOCK.json")
    pl_rep = ConfirmLock(_planthir_lock_path(root)).inspect(
        completed_job_ids=sorted(eligible),
        expected_lock_sha256=lock.get("planthir_lock_sha256"),
    )
    if pl_rep.get("defects"):
        raise ValueError(f"ConfirmLock defects detected: {pl_rep['defects']}")
    dev_rec = read(receipt(root, "dev", job_id))
    exp = eligible[job_id]
    if digest(dev_rec) != exp["dev_sha256"]:
        raise ValueError("development selection changed after global seal")
    if (dev_rec.get("weights") or {}).get("checkpoint_sha256") != exp.get("checkpoint_sha256"):
        raise ValueError("checkpoint SHA changed after global seal")
    return lock


def worker(args, jobs: Mapping[str, Any], source: str, protocol: str) -> None:
    job = jobs[args.worker]
    if args.device.startswith("cuda") and torch.cuda.device_count() > 1:
        args.device = os.environ.get("PLANTHIR_ASSIGNED_DEVICE", args.device)
    design = read(Path(args.work_root) / "DESIGN.json")
    if job["id"] not in design["jobs"]:
        raise ValueError("job outside sealed design")
    ctx = Context(args.work_root, job, args.split, args.device, args.canary, args.inputs, source)
    if design["protocol"] != protocol or design["source"] != source or design["canary"] != args.canary:
        raise ValueError("worker design mismatch")
    if args.split == "confirm":
        verify_global_confirmation_lock(ctx.root, job["id"], jobs, source, protocol)
    torch.set_num_threads(2)
    torch.manual_seed(job["seed"])
    start = time.monotonic()
    result = run_job(job, ctx)
    status = result.get("status", "COMPLETE")
    if status not in ("COMPLETE", "COMPLETED", "GATED", "BLOCKED"):
        raise ValueError(f"unrecognized job status: {status}")
    if args.split == "dev" and job["updates"] and status in ("COMPLETE", "COMPLETED") and not ctx.trained:
        raise ValueError("missing final checkpoint")
    publish(
        receipt(ctx.root, args.split, job["id"]),
        {
            "job": job,
            "source": source,
            "protocol": protocol,
            "split": args.split,
            "result": result,
            "status": status,
            "weights": ctx.trained,
            "seconds": time.monotonic() - start,
            "canary": args.canary,
        },
    )


def restored(root: Path | str, split: str, job: Mapping[str, Any], source: str, protocol: str, canary: bool) -> dict[str, Any] | None:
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


def seal_global_confirmation(
    root: Path | str,
    jobs: Mapping[str, Any],
    dev_rows: Mapping[str, Mapping[str, Any]],
    source: str,
    protocol: str,
    split_hashes: Mapping[str, Any],
    *,
    canary: bool = False,
) -> dict[str, Any] | None:
    if set(dev_rows) != set(jobs):
        return None
    eligible: dict[str, Any] = {}
    exclusions: dict[str, Any] = {}
    diagnostic_dispositions: dict[str, Any] = {}
    checkpoint_shas: dict[str, str] = {}

    for jid in sorted(jobs):
        job = jobs[jid]
        row = dev_rows[jid]
        status = row.get("status", "COMPLETE")
        role = job.get("role", "diagnostic" if jid.startswith("Y55-Bridge") else "primary")
        if role == "diagnostic":
            diagnostic_dispositions[jid] = {"status": status, "dev_sha256": digest(row), "role": role}
            continue
        if status in ("COMPLETE", "COMPLETED") and row.get("weights"):
            w = row["weights"]
            verify_and_load_weights(Path(root) / "weights", jid, w["checkpoint_sha256"], expected_source=source, expected_updates=w["updates"])
            eligible[jid] = {"dev_sha256": digest(row), "checkpoint_sha256": w["checkpoint_sha256"], "updates": w["updates"]}
            checkpoint_shas[jid] = w["checkpoint_sha256"]
        elif status in ("GATED", "BLOCKED"):
            exclusions[jid] = {
                "status": status,
                "reason": (row.get("result") or {}).get("verification") or status,
                "witness_sha256": digest(row),
            }
        else:
            return None

    pl_doc = ConfirmLock(_planthir_lock_path(root)).seal(
        sorted(eligible),
        protocol_sha256=protocol,
        source_commit=source,
        metadata={"scorer_version": y6_plan.SCORER_VERSION, "split_hashes": dict(split_hashes), "exclusions": sorted(exclusions)},
    )
    lock_payload = {
        "schema": "avendi-y6-global-confirm-lock-v1",
        "authorized": True,
        "source": source,
        "protocol": protocol,
        "scorer_version": y6_plan.SCORER_VERSION,
        "split_hashes": dict(split_hashes),
        "planthir_lock_sha256": pl_doc["lock_sha256"],
        "eligible": eligible,
        "exclusions": exclusions,
        "diagnostic_dispositions": diagnostic_dispositions,
        "checkpoint_shas": checkpoint_shas,
    }
    lp = _confirm_lock_path(root)
    if lp.exists():
        existing = read(lp)
        if (
            existing.get("eligible") != lock_payload["eligible"]
            or existing.get("checkpoint_shas") != lock_payload["checkpoint_shas"]
            or existing.get("scorer_version") != lock_payload["scorer_version"]
            or existing.get("source") != lock_payload["source"]
            or existing.get("protocol") != lock_payload["protocol"]
        ):
            raise ValueError("CONFIRM_LOCK_SELECTION_OR_WEIGHTS_MISMATCH")
        return existing
    publish(lp, lock_payload)
    return lock_payload


def _compact_ready_leaf_jobs(root: Path | str, jobs: Mapping[str, Any], dev_rows: Mapping[str, Any], canary: bool) -> dict[str, Any]:
    res = {}
    for jid, row in sorted(dev_rows.items()):
        if not row.get("weights"):
            continue
        unresolved = [cid for cid, cv in jobs.items() if jid in cv["depends"] and cid not in dev_rows]
        if unresolved:
            continue
        all_children = [cid for cid, cv in jobs.items() if jid in cv["depends"]]
        is_leaf = (len(all_children) == 0)
        res[jid] = prune_job_checkpoints(
            root,
            jid,
            completed_updates=row["weights"]["updates"],
            full_job_updates=1 if canary else max(1, jobs[jid]["updates"]),
            downstream_children=all_children,
            strip_optimizer=(is_leaf and not canary),
        )
    return res


def _admit_wave_nonstarving(coordinator, queue, jobs, rows, devices, root, output_dir, canary, start, total_minutes):
    specs_all = [
        SessionJob(jid, jobs[jid]["stage"], jobs[jid]["seed"], jobs[jid]["seed"], max(1, jobs[jid]["updates"] if split == "dev" and not canary else 1))
        for split, jid in queue
    ]
    rem = total_minutes - (time.monotonic() - start) / 60.0
    estimates = {
        jid: (max([r["seconds"] / max(1, r["job"]["updates"]) for r in rows["dev"].values() if r.get("weights") and r["job"]["profile_group"] == jobs[jid]["profile_group"]], default=0.25) if split == "dev" else 2.0)
        for split, jid in queue
    }
    wbytes = sum(p.stat().st_size for p in (Path(root) / "weights").rglob("*") if p.is_file()) if (Path(root) / "weights").exists() else 0
    avail = min(shutil.disk_usage(root).free, shutil.disk_usage(output_dir).free)
    plan = coordinator.admit_slice(
        specs_all,
        measured_seconds_per_update=0.25,
        per_job_seconds_per_update=estimates,
        per_job_disk_bytes=100_000 if canary else 240_000_000,
        parallel_workers=len(devices),
        outer_remaining_minutes=rem,
        startup_overhead_seconds=5,
        export_reserve_bytes=wbytes,
        available_disk_bytes=avail,
    )
    allowed = set(plan["admitted_job_ids"])
    admitted_q = [x for x in queue if x[1] in allowed]
    if not admitted_q:
        return [], [], plan
    wave = admitted_q[: len(devices)]
    if len(wave) == 2 and jobs[wave[0][1]]["stage"] == jobs[wave[1][1]]["stage"]:
        alt = next((x for x in admitted_q[1:] if jobs[x[1]]["stage"] != jobs[wave[0][1]]["stage"]), None)
        if alt is not None:
            wave[1] = alt
    smap = {s.job_id: s for s in specs_all}
    wave_specs = []
    for idx, (_, jid) in enumerate(wave):
        s = smap[jid]
        assigned = "cpu" if canary else devices[idx % max(1, len(devices))]
        wave_specs.append(SessionJob(s.job_id, s.architecture, s.init_seed, s.order_seed, s.updates, session=s.session, device=assigned, extra=s.extra))
    return wave, wave_specs, plan


def execute(args, jobs: Mapping[str, Any], source: str, protocol: str) -> int:
    root = Path(args.work_root)
    output_dir = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if (root / "DESIGN.json").exists():
            raise ValueError("use an empty work root to import FULL, or omit --resume for in-place continuation")
        verify_session_archive(args.resume, expected_source_commit=source, require_sidecar_sha256=False, required_members=["DESIGN.json", "CAMPAIGN.json"])
        safe_extract_planthir_archive(args.resume, root)
    if not args.canary:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE, text=True)
        if dirty.strip():
            raise ValueError("production requires clean tracked sources")
        if torch.cuda.device_count() < 2:
            raise ValueError("owner campaign requires two GPUs")

    split_hashes = y6_plan.split_design_hashes(jobs)
    design = {
        "source": source,
        "protocol": protocol,
        "scorer_version": y6_plan.SCORER_VERSION,
        "split_hashes": split_hashes,
        "canary": args.canary,
        "jobs": jobs,
        "ledger": y6_plan.registry_manifest(jobs),
    }
    publish(root / "DESIGN.json", design)
    publish(root / "PREFLIGHT.json", checks())

    devices = ["cpu"] if args.canary else ["cuda:0", "cuda:1"]
    start = time.monotonic()
    reserve = min(30.0, float(args.minutes) * 0.10)
    os.environ["AVENDI_Y6_STOP_EPOCH"] = str(time.time() + 60.0 * (float(args.minutes) - reserve))
    coordinator = CampaignOrchestrator(
        campaign_id="avendi_y6",
        source_commit=source,
        work_dir=root / "coordinator",
        max_minutes=args.minutes,
        reserve_minutes=reserve,
        min_disk_bytes=0 if args.canary else 1024**3,
    )
    rows: dict[str, dict[str, Any]] = {s: {} for s in ("dev", "confirm")}
    for sp, bucket in rows.items():
        for jid, job in jobs.items():
            r = restored(root, sp, job, source, protocol, args.canary)
            if r is not None:
                bucket[jid] = r

    errors: list[dict[str, Any]] = []
    admission: list[dict[str, Any]] = []
    attempted_dev: set[tuple[str, str]] = set()
    lock_doc: dict[str, Any] | None = None

    # --- PASS 1: DEVELOPMENT ONLY ---
    if _confirm_lock_path(root).exists():
        lock_doc = seal_global_confirmation(root, jobs, rows["dev"], source, protocol, split_hashes, canary=args.canary)
    else:
        while True:
            queue = [("dev", j) for j, v in jobs.items() if j not in rows["dev"] and all(p in rows["dev"] for p in v["depends"]) and ("dev", j) not in attempted_dev]
            if not queue or time.monotonic() - start >= (float(args.minutes) - reserve) * 60.0:
                break
            queue.sort(key=lambda x: (bool(jobs[x[1]]["updates"]), len(jobs[x[1]]["depends"]), x[1]))
            wave, specs, plan = _admit_wave_nonstarving(coordinator, queue, jobs, rows, devices, root, output_dir, args.canary, start, float(args.minutes))
            admission.append(plan)
            if not specs:
                break
            attempted_dev.update(wave)

            def _cmd_dev(s: SessionJob, _wroot: Path) -> tuple[str, ...]:
                flags = ["--canary"] if args.canary else []
                return (sys.executable, "-m", "experiments.avendi_y6.module", "--worker", s.job_id, "--split", "dev", "--device", str(s.device), "--work-root", str(root), *flags, "--inputs", *[str(p) for p in args.inputs])

            wid = f"dev-{time.time_ns()}"
            runner = CampaignOrchestrator(campaign_id="avendi_y6", source_commit=source, work_dir=root / "waves" / wid)
            try:
                runner.run_waves(specs, command_builder=_cmd_dev, devices=devices)
            except Exception as exc:
                errors.append({"split": "dev", "wave": wid, "error": f"{type(exc).__name__}: {exc}"})
            for _, jid in wave:
                row = restored(root, "dev", jobs[jid], source, protocol, args.canary)
                if row is None:
                    errors.append({"split": "dev", "job": jid, "wave": wid})
                else:
                    rows["dev"][jid] = row
            _compact_ready_leaf_jobs(root, jobs, rows["dev"], args.canary)

        if set(rows["dev"]) == set(jobs) and not errors:
            lock_doc = seal_global_confirmation(root, jobs, rows["dev"], source, protocol, split_hashes, canary=args.canary)

    # --- PASS 2: CONFIRMATION ONLY (strictly gated behind global CONFIRM_LOCK.json) ---
    attempted_confirm: set[tuple[str, str]] = set()
    if lock_doc is not None:
        eligible_ids = sorted(lock_doc.get("eligible", {}))
        if any(j not in lock_doc["eligible"] for j in rows["confirm"]):
            raise ValueError("confirm receipt outside frozen global CONFIRM_LOCK")
        while True:
            c_queue = [("confirm", j) for j in eligible_ids if j not in rows["confirm"] and ("confirm", j) not in attempted_confirm]
            if not c_queue or time.monotonic() - start >= (float(args.minutes) - reserve) * 60.0:
                break
            wave, specs, plan = _admit_wave_nonstarving(coordinator, c_queue, jobs, rows, devices, root, output_dir, args.canary, start, float(args.minutes))
            admission.append(plan)
            if not specs:
                break
            attempted_confirm.update(wave)

            def _cmd_conf(s: SessionJob, _wroot: Path) -> tuple[str, ...]:
                flags = ["--canary"] if args.canary else []
                return (sys.executable, "-m", "experiments.avendi_y6.module", "--worker", s.job_id, "--split", "confirm", "--device", str(s.device), "--work-root", str(root), *flags, "--inputs", *[str(p) for p in args.inputs])

            wid = f"confirm-{time.time_ns()}"
            runner = CampaignOrchestrator(campaign_id="avendi_y6", source_commit=source, work_dir=root / "waves" / wid)
            try:
                runner.run_waves(specs, command_builder=_cmd_conf, devices=devices)
            except Exception as exc:
                errors.append({"split": "confirm", "wave": wid, "error": f"{type(exc).__name__}: {exc}"})
            for _, jid in wave:
                row = restored(root, "confirm", jobs[jid], source, protocol, args.canary)
                if row is None:
                    errors.append({"split": "confirm", "job": jid, "wave": wid})
                else:
                    rows["confirm"][jid] = row

    pending = sorted(set(jobs) - set(rows["dev"]))
    confirm_pending = sorted(j for j in (lock_doc["eligible"] if lock_doc is not None else [k for k, v in jobs.items() if v.get("role", "primary") != "diagnostic"]) if j not in rows["confirm"])
    (root / "PENDING_QUEUE.json").write_text(
        dump_json_safe(
            {
                "schema": "avendi-y6-pending-queue-v1",
                "confirm_locked": lock_doc is not None,
                "confirm_embargo_status": "SEALED_GLOBAL_COHORT" if lock_doc is not None else "EMBARGOED_PENDING_DEV",
                "pending_dev": pending,
                "pending_confirm": confirm_pending,
                "errors": errors,
            }
        ),
        encoding="utf-8",
    )

    analysis = y6_verify.summarize_y6(
        {sp: {j: {**r["result"], "engineering_canary": args.canary, "stage": jobs[j]["stage"], "arm": jobs[j]["arm"], "seed": jobs[j]["seed"]} for j, r in bucket.items()} for sp, bucket in rows.items()}
    )
    dispositions = {j: r["status"] for j, r in rows["dev"].items()}
    status = "PARTIAL" if pending or confirm_pending or errors or lock_doc is None else ("FINISHED_WITH_BLOCKS" if "BLOCKED" in dispositions.values() else "FINISHED")
    data = {
        "execution": status,
        "scientific_status": "SEE_PER_CONTRAST",
        "engineering_canary": args.canary,
        "global_confirm_lock_sealed": (lock_doc is not None),
        "scorer_version": y6_plan.SCORER_VERSION,
        "jobs": len(jobs),
        "dev": len(rows["dev"]),
        "confirm": len(rows["confirm"]),
        "dispositions": dispositions,
        "pending": pending,
        "confirm_pending": confirm_pending,
        "errors": errors,
        "admission": admission,
    }
    for name, val in [("CAMPAIGN", data), ("ANALYSIS", analysis)]:
        (root / f"{name}.json").write_text(dump_json_safe(val), encoding="utf-8")

    rescore_doc = y6_verify.rescore_y6_evidence(root, strict=False)
    summary = {k: root / k for k in ("DESIGN.json", "PREFLIGHT.json", "CAMPAIGN.json", "ANALYSIS.json", "PENDING_QUEUE.json") if (root / k).exists()}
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
    export_session_archives(root, output_dir, prefix="AVENDI_Y6", summary_files=summary, evidence_files=evidence, full_files=full, status=status, source_commit=source, protocol_sha256=protocol, rescore=rescore_doc)
    print(dump_json_safe({k: data[k] for k in ("execution", "jobs", "dev", "confirm", "errors")}))
    return int(bool(errors))


def _plugin_model_factory(arch: str, model_cfg: Mapping[str, Any], seed: int) -> torch.nn.Module:
    return y6_models.AvendiY6SyntaxReader(seed=int(seed), cpu_canary=bool(model_cfg.get("cpu_canary", True)))


def _plugin_dataset_factory(cfg: Mapping[str, Any], cpu_canary: bool) -> dict[str, Any]:
    seed = int(cfg.get("seed", 7))
    n = 1 if cpu_canary else int(cfg.get("num_families", 4))
    tr_i = y6_tasks.build_reader_items(seed, n, "procedural", "train")[: (4 if cpu_canary else 32)]
    ev_i = y6_tasks.build_reader_items(seed, 1, "procedural", "dev")[:4]
    cf_i = y6_tasks.build_reader_items(seed, 1, "unseen", "confirm")[:4]
    pr_i = y6_tasks.build_reader_items(seed, 1, "unseen", "transfer")[:4]

    def _w(items):
        return [{"world_id": x["world_id"], "family_id": x["family_id"], "canon_sig": x["canon_sig"], "public_prompt": x["public_prompt"], "hidden": {"expected": x["gold"], "expected_operation": "ANSWER"}} for x in items]

    ds_id = digest([x["canon_sig"] for x in tr_i])
    train_data = SimpleNamespace(items=tuple(tr_i), data_identity=ds_id, dataset_name=str(cfg.get("dataset_name", "avendi_y6_reader")), manifest={"data_identity": ds_id, "count": len(tr_i)})
    return {"train_data": train_data, "train_worlds": tuple(_w(tr_i)), "eval_worlds": tuple(_w(ev_i)), "multihop_worlds": tuple(_w(cf_i)), "probe_train_worlds": tuple(_w(pr_i))}


def _plugin_loss_fn(model: y6_models.AvendiY6SyntaxReader, batch: Sequence[Any], recipe: Any) -> torch.Tensor:
    obj = str(getattr(recipe, "objective", "ce"))
    return y6_models.reader_loss(model, batch, sham=("sham" in obj))


def register_planthir_backends() -> ExperimentModule:
    return ExperimentModule(
        backend_id="avendi_y6",
        backend_version="6.0",
        program="AVENDI-Y6",
        architectures=("avendi6_reader", "avendi6_unified"),
        objectives=("ce", "pointer", "sham"),
        model_factory=_plugin_model_factory,
        dataset_factory=_plugin_dataset_factory,
        loss_fn=_plugin_loss_fn,
        kernel_factory=lambda: TypedByteSequenceKernel(structural_hash_fn=lambda w: w.get("canon_sig")),
        default_dataset_config={"dataset_name": "avendi_y6_reader", "num_families": 4, "seed": 7},
        default_model_config={"cpu_canary": True},
        treatment_architecture="avendi6_unified",
        treatment_model_config={"cpu_canary": True},
        supports_fp16=True,
    ).register()


AVENDI_Y6_BACKEND = register_planthir_backends()

REPO_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"


def build_y6_notebook(source_commit: str) -> dict[str, Any]:
    """Generate the single source-pinned Kaggle 2xT4 notebook for Avendi V8-Y6 (Y5.5 + Y6 unified)."""
    globs = (
        "*.zip",
        "*.sha256",
        "FINAL_STATUS.json",
        "PENDING_QUEUE.json",
        "RESULTS.md",
        "METRICS.json",
        "CONFIRM_LOCK.json",
        "ANALYSIS.json",
        "CAMPAIGN.json",
    )
    return build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title="Avendi V8-Y6 · Y5.5 Closure & Unified Cognitive Architecture (Kaggle 2×T4)",
        launch_command="python -m experiments.avendi_y6.module --work-root /kaggle/working/y6-state --output /kaggle/working --minutes 660",
        inventory_command="python -m experiments.avendi_y6.module --inventory",
        owner_authorized=True,
        repo_url=REPO_URL,
        repo_dir="/kaggle/working/anra_avendi_y6_src",
        campaign_mode="FULL",
        session_minutes=660,
        discover_kaggle_inputs=("AVENDI_Y4_FULL.zip", "AVENDI_Y5_FULL.zip"),
        mirror_outputs_to_working=True,
        preflight_canary_backend="avendi_y6",
        preflight_commands=("python -m experiments.avendi_y6.module --preflight",),
        require_dual_gpu=True,
        emit_file_links=True,
        working_export_globs=globs,
        backend_modules=("experiments.avendi_y6.module",),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser("Avendi V8-Y6 coordinator and worker")
    parser.add_argument("--worker")
    parser.add_argument("--split", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--work-root", type=Path, default=Path("work/avendi_y6"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--inputs", nargs="*", type=Path, default=[Path("/kaggle/input")])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--minutes", type=float, default=float(os.environ.get("PLANTHIR_SESSION_MINUTES", 660)))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--write-notebook", type=Path)
    parser.add_argument("--check-notebook", type=Path)
    parser.add_argument("--source-commit", type=str)
    args = parser.parse_args(argv)
    args.work_root = args.work_root.resolve()
    if args.preflight:
        print(dump_json_safe(checks()))
        return 0
    if args.write_notebook:
        commit = args.source_commit or identity()[0]
        nb = build_y6_notebook(commit)
        args.write_notebook.parent.mkdir(parents=True, exist_ok=True)
        args.write_notebook.write_bytes(serialize_pinned_notebook(nb))
        print(dump_json_safe({"written": str(args.write_notebook), "source_commit": commit}))
        return 0
    if args.check_notebook:
        nb_doc = json.loads(Path(args.check_notebook).read_bytes().decode("utf-8"))
        pin_sha = str(args.source_commit or (nb_doc.get("metadata") or {}).get("planthir_source_commit") or identity()[0])
        rep = verify_pinned_notebook_bytes(args.check_notebook, build_y6_notebook(pin_sha))
        head_sha = identity()[0]
        if pin_sha != head_sha:
            anc = subprocess.run(["git", "merge-base", "--is-ancestor", pin_sha, head_sha], cwd=HERE)
            if anc.returncode != 0:
                rep["match"] = False
                rep["ancestor_ok"] = False
        print(dump_json_safe(rep))
        return 0 if rep.get("match") else 1
    jobs = y6_plan.registry()
    if args.smoke:
        args.canary = True
        wanted = {
            "Y55-C-parent_ep-s7",
            "Y55-C-iit-s7",
            "Y55-Bridge-s7",
            "Y6-R-procedural-s7",
            "Y55-F-new_cap-s7",
            "Y6-X-cat_halt-s7",
            "Y6-U-avendi6_cat-s7",
            "Y6-U-mono_s3-s7",
        }
        jobs = {k: v for k, v in jobs.items() if k in wanted}
    if args.inventory:
        print(dump_json_safe(y6_plan.registry_manifest(jobs)))
        return 0
    source, protocol = identity()
    if args.worker:
        worker(args, jobs, source, protocol)
        return 0
    if os.environ.get("PLANTHIR_RESUME_INPUT") and not args.resume:
        args.resume = Path(os.environ["PLANTHIR_RESUME_INPUT"])
    return execute(args, jobs, source, protocol)


if __name__ == "__main__":
    raise SystemExit(main())
