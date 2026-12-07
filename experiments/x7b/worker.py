"""Single-lane X7 training with deterministic exposure and verified continuation."""

import io
import random
import time
import zipfile
from pathlib import Path

import torch

from experiments.x6.eval import evaluate_x6_counterbalanced_panel
from experiments.x6.models import build_x6_model
from experiments.x6.schedule import build_x6_b1_schedule
from .custody import digest, file_sha, locate, restore, save_checkpoint, write_json
from .models import build_x7b_model
from .data import training_batch


def make_model(spec, device):
    factory = build_x6_model if spec["stage"] == "S1" else build_x7b_model
    return factory(spec["arch"], spec["scale"], seed=spec["seed"]).to(device)


def donor_model(path, key, expected):
    import hashlib

    with zipfile.ZipFile(path) as archive:
        raw = archive.read(f"jobs/{key}/leaf_model.pt")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("X6 donor does not match the audited leaf")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def use_fp16_objective(device: torch.device, objective: str) -> bool:
    # The historical calibration objective consumes probabilities through BCELoss.
    # CUDA autocast rejects that operator, so keep this objective in full precision.
    return device.type == "cuda" and objective != "verify-calib-v2"


def run_job(
    spec,
    job_id,
    output,
    inputs,
    device_name,
    deadline,
    parent_path=None,
    donor=None,
    smoke=False,
):
    torch.set_num_threads(1)
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(spec["seed"])
    random.seed(spec["seed"])
    root = Path(output)
    fold = root / job_id
    fold.mkdir(parents=True, exist_ok=True)
    key = digest(spec)
    model = make_model(spec, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=128.)
    step = 0
    state = dict(
        spec=key,
        step=0,
        successful=0,
        target_bytes=0,
        input_bytes=0,
        exposure=digest([]),
        landmarks={},
        compute_seconds=0.0,
        examples=0,
        l0=[],
        auxiliary_rows=0,
        auxiliary_magnitude=0.0,
        worker_seconds=0.0,
    )
    ck = locate([root, *inputs], job_id, key)
    if ck:
        state = restore(ck, model, optimizer, scaler, key)
        step = state["step"]
    elif spec.get("kind") == "evaluation":
        if parent_path is None or not Path(parent_path).is_file():
            raise ValueError("Evaluation job requires its registered checkpoint parent")
        expected = spec.get("parent_sha256", "")
        if expected and file_sha(parent_path) != expected:
            raise ValueError("Evaluation checkpoint parent digest mismatch")
        parent_state = torch.load(parent_path, map_location="cpu", weights_only=True)
        model.load_state_dict(parent_state["model"], strict=True)
        del parent_state
    elif spec["parent"]:
        if spec["stage"] == "S1":
            model.load_state_dict(
                donor_model(donor, spec["parent"], spec["parent_sha256"]), strict=True
            )
        else:
            if file_sha(parent_path) != spec["parent_sha256"]:
                raise ValueError("Graft parent digest mismatch")
            parent = torch.load(parent_path, map_location="cpu", weights_only=True)
            model.graft_from_parent_state_dict(parent["model"])
            del parent
    teacher = None
    if spec["arm"] in ("parent-replay", "permuted-parent-replay"):
        teacher = (
            build_x7b_model("D-GRAFT+-Parent", spec["scale"], seed=spec["seed"])
            .to(device)
            .eval()
        )
        teacher.load_state_dict(
            torch.load(parent_path, map_location="cpu", weights_only=True)["model"]
        )
        teacher.requires_grad_(False)
    n = 1 if smoke else spec["dev_parents_per_family"]
    families = ("X01",) if smoke else None

    base_depth = getattr(model, "u_default_steps", 4)

    def measure(i):
        if spec["arch"] == "C-DEPTH+":
            model.u_default_steps = base_depth
        if spec["stage"] == "S1":
            ev = evaluate_x6_counterbalanced_panel(
                model,
                per_family=1 if smoke else 16,
                batch_size=8,
                device=str(device),
                families=families,
                run_trajectories=False,
            )
            val = ev["macro_joint_y"]
        else:
            if spec.get("kind") == "evaluation":
                from .ladders import evaluate_ladder
                ev = evaluate_ladder(model, device=device, seed=spec["seed"],
                                     per_cell=32, families=(spec["arm"],),
                                     levels=spec.get("levels"))
                val = sum(r["correct"] for r in ev["records"]) / max(1, ev["cases"])
                write_json(fold / f"ladder-{i}.json", ev)
                state["landmarks"][str(i)] = dict(score=val,
                    gpu_seconds=state["compute_seconds"], examples=state["examples"],
                    target_bytes=state["target_bytes"])
                return val
            from .evaluation import evaluate_resumable
            ev = evaluate_resumable(model, "dev", spec["dev_seed"], n,
                                    device=str(device), folder=fold, step=i,
                                    spec_hash=key, deadline=deadline, families=families,
                                    batch_size=8)
            val = ev["four_view_joint"]["rate"]
        write_json(fold / f"dev-{i}.json", ev)
        # The validated joined artifact is durable. Drop redundant shards from this local session.
        shard_dir=fold/"eval-chunks"/str(i)
        if shard_dir.is_dir():
            for fam in ev.get("families",[]):
                (shard_dir/(fam+".json")).unlink(missing_ok=True)

        state["landmarks"][str(i)] = dict(
            score=val,
            gpu_seconds=state["compute_seconds"],
            examples=state["examples"],
            target_bytes=state["target_bytes"],
        )
        return val

    if "0" not in state["landmarks"]:
        try:
            measure(0)
        except TimeoutError:
            if ck is None:
                save_checkpoint(fold, model, optimizer, scaler, state)
            return "DEFERRED_TIME"
    schedule = None
    until = spec["updates"]
    # A durable update can coincide with a partially completed evaluation.
    # Finish its remaining shards before beginning the next update.
    if step and step in (256, 512, 1024, 2048, 4096, until) and str(step) not in state["landmarks"]:
        try:
            measure(step)
        except TimeoutError:
            if ck is None:
                save_checkpoint(fold, model, optimizer, scaler, state)
            return "DEFERRED_TIME"
    if spec.get("kind") == "evaluation" and not state["landmarks"]:
        score = measure(0)
        state["landmarks"]["0"] = dict(score=score, gpu_seconds=0.0,
                                         examples=0, target_bytes=0)
        save_checkpoint(fold, model, optimizer, scaler, state)
    for i in range(step, until):
        if time.time() >= deadline:
            if i > step or ck is None:
                save_checkpoint(fold, model, optimizer, scaler, state)
            return "DEFERRED_TIME"
        iteration_start = time.monotonic()
        if spec["stage"] == "S1":
            start = 0 if i < 1024 else 1024
            if schedule is None or i == start:
                schedule = build_x6_b1_schedule(
                    coverage="broad",
                    exposure=spec["arm"],
                    init_seed=spec["seed"],
                    steps=1024 if start == 0 else 2048,
                    step_offset=start + 1024,
                )["batches"]
            cases = schedule[i - start]["cases"]
        elif spec["recipe"] in ("first_error_practice","random_prefix_practice"):
            from experiments.x7.primitives import corrective_batch
            cases=corrective_batch(model,spec["seed"],i,spec["recipe"],spec["effective_batch"])
        else:
            cases = training_batch(
                spec["seed"],
                i,
                recipe=spec["recipe"],
                batch_size=spec["effective_batch"],
            )
        if spec["objective"] == "ecco-v2":
            from experiments.x6.tasks import infer_x6_public_bound

            model.eval()
            preds = model.generate_bytes_batch(
                [c["prompt"] for c in cases],
                max_new_bytes_list=[infer_x6_public_bound(c["prompt"]) for c in cases],
            )
            for c, pred in zip(cases, preds, strict=True):
                c["private_gold"]["diagnostic_checked"] = True
                truth = c["private_gold"]["typed_target"].encode()
                obs = pred["text"].encode()
                first = next(
                    (k for k in range(min(len(obs), len(truth))) if obs[k] != truth[k]),
                    min(len(obs), len(truth)),
                )
                if obs != truth:
                    c["private_gold"]["diagnosed_error_span"] = [first, first + 1]
        if spec["arch"] == "C-DEPTH+":
            model.u_default_steps = (1, 2, 4, 8)[i % 4]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        micro = spec["microbatch"]
        objective = spec["objective"]
        if objective.endswith("-x7b-v1") and objective!="pure-ce-x7b-v1" and i in (0,256,512):
            from .math import measure_gradient_conflict
            # Evaluation mode and a forked RNG leave training randomness unchanged.
            rng_devs = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=rng_devs):
                model.eval()
                probe=measure_gradient_conflict(model,cases[:micro],objective=objective,
                                                gate_open=i>=256,max_length=model.max_ctx)
                model.train()
            write_json(fold/f"gradient-{i}.json",probe)
        token_weighted = objective == "token-ce" or spec["stage"] == "S1"
        # Count actual eligible tokenizer positions, including termination.
        from experiments.x4.models import encode_prompt_and_target_pair

        def length(c):
            return sum(
                encode_prompt_and_target_pair(
                    c["prompt"],
                    c["private_gold"]["typed_target"],
                    max_length=model.max_ctx,
                )[1]
            )

        lengths = [length(c) for c in cases]
        synchronize(device)
        begin = time.monotonic()
        use_fp16 = use_fp16_objective(device, objective)
        for j in range(0, len(cases), micro):
            chunk = cases[j : j + micro]
            with torch.autocast(
                device.type, dtype=torch.float16, enabled=use_fp16
            ):
                if objective.endswith("-x7b-v1"):
                    from .math import compute_x7b_objective_losses
                    losses = compute_x7b_objective_losses(
                        model, chunk,
                        objective="pure-ce-x7b-v1" if token_weighted else objective, gate_open=i>=256,
                        reduction="token" if token_weighted else "example",
                        max_length=model.max_ctx,
                    )
                else:
                    from experiments.x7.objectives import compute_x7_objective_losses
                    losses = compute_x7_objective_losses(
                        model, chunk,
                        objective="pure-ce" if token_weighted else objective,
                        reduction="token" if token_weighted else "example",
                        max_length=model.max_ctx,
                    )
                weight = (
                    sum(lengths[j : j + micro]) / sum(lengths)
                    if token_weighted
                    else len(chunk) / len(cases)
                )
                loss = losses["total_loss_t"] * weight
            state["auxiliary_rows"] += int(
                losses.get("episode_rows", losses.get("pair_count", 0))
            )
            state["auxiliary_magnitude"] += abs(float(losses["aux_loss"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {job_id} at {i}")
            scaler.scale(loss).backward()
        if teacher is not None:
            from experiments.x7.objectives import _encode

            anchors = training_batch(spec["seed"], i % 64, "broad_fresh", 2)
            toks, eligible, pos, attn, ends = _encode(
                anchors, max_length=model.max_ctx, device=device
            )
            with torch.no_grad():
                targets = teacher(toks, pos, attn, prompt_end_positions=ends)[
                    "p_unified"
                ][torch.arange(len(anchors), device=device), ends]
                if spec["arm"] == "permuted-parent-replay":
                    targets = targets.flip(0)
            student = model(toks, pos, attn, prompt_end_positions=ends)[
                "log_p_unified"
            ][torch.arange(len(anchors), device=device), ends]
            penalty = torch.nn.functional.kl_div(
                student.float(), targets.float(), reduction="batchmean"
            )
            scaler.scale(0.1 * penalty).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=device.type != "cuda"
        )
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        synchronize(device)
        state["compute_seconds"] += time.monotonic() - begin
        state["worker_seconds"] += time.monotonic() - iteration_start
        state["step"] = i + 1
        state["successful"] += int(scaler.get_scale() >= before)
        state["target_bytes"] += sum(lengths)
        state["input_bytes"] += sum(len(c["prompt"].encode()) for c in cases)
        state["examples"] += len(cases)
        state["exposure"] = digest(
            [
                state["exposure"],
                [
                    (c["case_id"], c["prompt"], c["private_gold"]["typed_target"])
                    for c in cases
                ],
            ]
        )
        if i == 0:
            state["l0"] = [
                dict(
                    prompt=c["prompt"],
                    target=c["private_gold"]["typed_target"],
                    case_id=c["case_id"],
                )
                for c in cases
            ]
        if i + 1 in (256, 512, 1024, 2048, 4096, until):
            try:
                measure(i + 1)
            except TimeoutError:
                save_checkpoint(fold, model, optimizer, scaler, state)
                return "DEFERRED_TIME"
        if (i + 1) % 128 == 0 or i + 1 == until:
            save_checkpoint(fold, model, optimizer, scaler, state)
    if spec["stage"] in ("S3", "S6") and not smoke:
        from experiments.x7.interventions import (
            evaluate_frozen_depth_transitions,
            evaluate_representation_swaps,
            evaluate_named_lesions,
        )
        from experiments.x6.tasks import build_x6_split

        probe = build_x6_split(
            split="dev",
            per_family=32,
            families=("C05_RELATIONAL_GRAPH_CF", "C07_HIERARCHICAL_LISTOPS"),
            rng_namespace="x7_mechanism",
        )
        if spec["arch"] == "C-DEPTH+":
            write_json(
                fold / "depth.json",
                evaluate_frozen_depth_transitions(model, probe, device=str(device)),
            )
        if spec["arch"] == "C-TRANSPORT+":
            blocks = [
                evaluate_representation_swaps(
                    model, [c], [d], device=str(device), seed=i
                )
                for i, (c, d) in enumerate(zip(probe, probe[1:] + probe[:1]))
            ]
            write_json(fold / "interchange.json", blocks)
        mode = {
            "P-Ref+": "disable_pointer",
            "C-READ+": "disable_recurrence",
            "C-REL+": "disable_relation",
            "C-OP+": "disable_operator",
            "C-MEM+": "disable_memory",
            "D-GRAFT+": "disable_donor",
        }.get(spec["arch"])
        if mode:
            write_json(
                fold / "lesion.json",
                evaluate_named_lesions(
                    model, probe, lesions={"off": mode}, device=str(device)
                ),
            )
    if spec["stage"] == "S4":
        from experiments.x7.primitives import assess

        write_json(
            fold / "primitives.json",
            assess(model, 928319, 1 if smoke else 64, state["l0"]),
        )
    if spec["stage"]=="TRACE" and not smoke:
        from .ladders import evaluate_ladder
        write_json(fold/"unassisted.json",evaluate_ladder(model,device=device,seed=928319,per_cell=64,
                   families=["C02_FST_RULE_COMPOSITION","C04_COMPOSITIONAL_SCAN","C07_HIERARCHICAL_LISTOPS","C10_LANGUAGE_MATH_TRANSFER"]))
    if spec["stage"]=="S2" and not smoke:
        from .archive_probe import belief_check
        model.eval()
        write_json(fold/"belief.json",belief_check(model))
    if spec["arch"].startswith("BindingRead") and not smoke:
        from .models import binding_intervention
        write_json(fold/"binding.json",binding_intervention(model,training_batch(97731,0,"broad_fresh",8)))
    last = locate([root, *inputs], job_id, key)
    receipt = dict(
        id=job_id,
        spec=spec,
        spec_sha256=key,
        checkpoint=file_sha(last),
        score=state["landmarks"][str(until)]["score"],
        initial_score=state["landmarks"]["0"]["score"],
        state=state,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        peak_allocated=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        peak_reserved=torch.cuda.max_memory_reserved(device)
        if device.type == "cuda"
        else None,
    )
    if (
        spec["objective"] not in ("token-ce", "pure-ce", "pure-ce-x7b-v1")
        and state["auxiliary_rows"] == 0
    ):
        raise ValueError("No qualifying auxiliary supervision across completed run")
    if state["successful"] == 0:
        raise RuntimeError("No successful parameter updates")
    write_json(fold / "receipt.json", receipt)
    return "COMPLETE"
