"""Structured full-batch adapter for Palantiri's deterministic trainer."""
import hashlib
import json
from pathlib import Path
import time

import torch
from anra_v5 import palantiri as p
from . import RECOVERY, TRANSFER, models, worlds
from .plan import digest


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    p.write_json_safe(tmp, data)
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for piece in iter(lambda: f.read(2**20), b""):
            h.update(piece)
    return h.hexdigest()


def tensors_digest(values):
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        h.update((name + str(tuple(value.shape)) + str(value.dtype)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def batch(job, u, device):
    child = job["arm"] in RECOVERY
    unfamiliar = job["arm"] in TRANSFER
    b = worlds.train_batch(
        job["world"],
        job["seed"] + (50000 if child else 0),
        u,
        shuffled=job["arm"].endswith("-shuffled"),
        batch_size=32,
        updates=job["updates"],
        unfamiliar=unfamiliar,
    )
    return {k: v.to(device) for k, v in b.items()}


def _load_parent_into(model: models.SlotExecutor, arm: str, src: Path, parent_sha: str) -> None:
    if sha(src / "model.pt") != parent_sha:
        raise ValueError("donor mismatch")
    donor_state = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(donor_state, strict=False)
    if arm in RECOVERY:
        if unexpected or any(not k.startswith("verifier.") for k in missing):
            raise ValueError(f"unexpected state diff for recovery fork: missing={missing}, unexpected={unexpected}")
    elif arm == "transfer-adapt":
        if unexpected or any(not k.startswith(("alt_op_embed.", "alt_bit_embed.")) for k in missing):
            raise ValueError(f"unexpected state diff for transfer-adapt: missing={missing}, unexpected={unexpected}")
        model.configure_transfer_freeze()
    else:
        if missing or unexpected:
            raise ValueError(f"strict parent load mismatch: missing={missing}, unexpected={unexpected}")


def trainer(job, root, device, identity):
    home = root / "jobs" / job["id"]
    home.mkdir(parents=True, exist_ok=True)
    model = models.build(job["world"], job["arm"], job["seed"])
    parent_sha = None
    if job["parent"]:
        src = root / "jobs" / job["parent"]
        parent_sha = read(src / "DONE.json")["model_sha"]
        _load_parent_into(model, job["arm"], src, parent_sha)
    count = sum(t.numel() for t in model.parameters())
    if count > 2_000_000:
        raise ValueError("parameter budget exceeded")
    state = dict(stream=[], steps=[], initial=tensors_digest(model.state_dict()), params=count, tokens=0)
    spec = p.GenericModelSpec(job["arm"], job, count, "avendi_y10")
    recipe = p.GenericTrainRecipe(
        seed=job["seed"],
        total_updates=job["updates"],
        batch_size=32,
        micro_batch_size=32,
        lr=0.0003,
        clip=1.0,
        schedule="constant",
    )

    def objective(m, items, recipe):
        u = tr.state.global_update
        b = batch(job, u, "cpu")
        state["stream"].append(tensors_digest(b))
        state["tokens"] += b["ops"].shape[0] * b["ops"].shape[1]
        return models.loss(m, {k: v.to(device) for k, v in b.items()}, job["arm"], u)

    def create(resume):
        return p.GenericExperimentTrainer(
            backend_id="avendi_y10",
            model=model,
            model_spec=spec,
            recipe=recipe,
            loss_fn=objective,
            items=list(range(32)),
            order_seed=job["seed"],
            data_provenance=dict(identity=identity, job=job),
            source_commit=identity["source"],
            root=home,
            lineage="current",
            device=str(device),
            cpu_canary=job["smoke"],
            max_cpu_params=2_000_000,
            allow_frozen=True,
            resume=resume,
            capture_full_rng_state=True,
            mechanism_state_fn=lambda _: state,
            restore_mechanism_state_fn=lambda _, d: state.update(d),
        )

    current = home / "current"
    try:
        tr = create((current / "LATEST").exists())
    except Exception:
        # Roll back corrupt latest pointer to intact older content-addressed checkpoint if present.
        objs_dir = current / "objects"
        if not objs_dir.is_dir():
            raise
        candidates = sorted(
            [d for d in objs_dir.iterdir() if d.is_dir() and (d / "optimizer.bin").is_file()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        if len(candidates) < 2:
            raise
        fallback_sha = candidates[1].name
        (current / "LATEST").write_text(fallback_sha + "\n", encoding="utf8")
        tr = create(True)
        state["fallback"] = True
    if tr.state.global_update != len(state["stream"]):
        raise ValueError("stream cursor mismatch")
    return tr, state, parent_sha


def save(tr, *, parent_sha=None):
    ckpt_sha = tr.save(prune_old=False)
    p.write_typed_checkpoint_manifest(
        tr.store.lineage_root / "objects" / ckpt_sha,
        checkpoint_type="exact_resume",
        model_sha256=ckpt_sha,
        global_update=int(tr.state.global_update),
        optimizer_included=True,
        scaler_included=True,
        rng_included=True,
        cursor_included=True,
        mechanism_state_included=True,
        parent_checkpoint_sha256=parent_sha,
        source_architecture=str(tr.model.arm),
        target_architecture=str(tr.model.arm),
    )
    return ckpt_sha


def fit(job, root, device, identity, deadline=float("inf"), stop_at=None):
    home = Path(root) / "jobs" / job["id"]
    tr, state, parent_sha = trainer(job, Path(root), device, identity)
    start = time.monotonic()
    fixed = batch(job, 0, device)
    if tr.state.global_update == 0:
        state["gradient_start"] = models.diagnostics(tr.model, fixed, job["arm"])
    target = job["updates"]
    while tr.state.global_update < target:
        if time.time() >= deadline or (stop_at is not None and tr.state.global_update >= stop_at):
            if tr.state.global_update > tr.published_update:
                save(tr, parent_sha=parent_sha)
            return None
        rec = tr.step()
        u = tr.state.global_update
        if u in (1, max(1, target // 2), target) or u % 128 == 0:
            state["steps"].append(rec)
        if u == max(1, target // 2):
            state["gradient_middle"] = models.diagnostics(tr.model, fixed, job["arm"])
        if u % 128 == 0 and u < target:
            save(tr, parent_sha=parent_sha)
    if tr.successful_updates != target:
        raise RuntimeError("incomplete successful updates")
    state["gradient_end"] = models.diagnostics(tr.model, fixed, job["arm"])
    state["fit_seconds_this_session"] = time.monotonic() - start
    state["stream_sorted"] = digest(sorted(state["stream"]))
    state["stream_ordered"] = digest(state.pop("stream"))
    state["runtime"] = tr.actual_runtime_receipt()
    state["checkpoint_kind"] = "adaptation" if job["arm"] == "transfer-adapt" else "inference_only"
    model_path = home / "model.pt"
    torch.save({k: v.detach().cpu() for k, v in tr.model.state_dict().items()}, home / "model.writing")
    (home / "model.writing").replace(model_path)
    model_sha = sha(model_path)
    # Record Level-8 typed checkpoint manifest and strip bulky optimizer state now that fit is complete.
    p.write_typed_checkpoint_manifest(
        home,
        checkpoint_type=state["checkpoint_kind"],
        model_sha256=model_sha,
        global_update=target,
        optimizer_included=False,
        scaler_included=False,
        rng_included=False,
        cursor_included=False,
        mechanism_state_included=False,
        parent_checkpoint_sha256=parent_sha,
        source_architecture=str(job["arm"]),
        target_architecture=str(job["arm"]),
    )
    from .evaluation import evaluate

    dev = evaluate(tr.model, job, "dev", home, smoke=job["smoke"])
    write(home / "dev.json", dev)
    receipt = dict(
        job_id=job["id"],
        source_commit=identity["source"],
        spec_sha256=digest(job),
        completed_updates=target,
        eval_rows=sum(x["count"] for x in dev["depths"].values()),
        model_sha=model_sha,
        dev_sha=sha(home / "dev.json"),
        **state,
    )
    write(home / "DONE.json", receipt)
    tr.store.prune(keep=set())
    if (home / "current").exists():
        import shutil
        shutil.rmtree(home / "current")
    return receipt
