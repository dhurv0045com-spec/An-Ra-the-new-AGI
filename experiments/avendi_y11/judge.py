"""Run the v4 mirror in an isolated CPU process, outside JAX's TPU client."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from anra_v5 import palantiri as p

from . import data as d
from . import mirror, model
from .custody import read, sha, write
from .mirror import Decoder
from .study import JOBS

bridge = p.GauntletBridge


def dataset():
    rows = []
    for name, view, index in [
        ("base", "random", 0),
        ("relevant_edit", "random", 2),
        ("irrelevant_edit", "sham", 0),
        ("equivalent_render", "reverse", 0),
    ]:
        x, y = d.panel(3, view, 32, 1)
        solved = d.oracle(x)
        for i in range(len(x)):
            rows.append(
                {
                    "prompt": x[i, index, :99].tolist(),
                    "parent_id": f"dev{i}",
                    "view": name,
                    "gold": int(y[i, index]),
                    "oracle_expected": int(solved[i, index]),
                }
            )
    return {
        "train": [
            {"prompt": x[:99].tolist(), "parent_id": f"train{i}"}
            for i, x in enumerate(d.batch(7, 0, 32))
        ],
        "eval": rows,
    }


def losses(z, targets):
    ce = F.cross_entropy(z.transpose(1, 2), targets, reduction="none")
    return (ce.sum(1) + 7 * ce[:, 98::4].sum(1)) / 184


def objective(net, x):
    return losses(net(x[:, :128]), x[:, 1:]).mean()


def adapter(net, key, meta):
    a = p.build_tpu_gauntlet_adapter(
        model_id=key,
        architecture_id="Y11_" + key.split("-")[0],
        io_contract="choice_scorer",
        module=net,
        bucketer=p.StaticShapeBucketer(seq_buckets=(128,), batch_size=64),
        training_metadata=meta,
        score_choices_fn=net.choices,
    )
    if any(
        not torch.equal(a.module.state_dict()[k], v)
        for k, v in net.state_dict().items()
    ):
        raise ValueError("mirror weights changed")
    return a


def initial(seed, strength, tiny):
    import jax

    params = model.init(seed, tiny)
    return Decoder(
        [np.asarray(x) for x in jax.tree_util.tree_leaves(params)], strength
    ).eval(), params


def preflight(root, tiny=False):
    torch.manual_seed(111)
    batch = torch.tensor(d.batch(7, 0, 4), dtype=torch.long)
    for arm, bias in [("plain", 0.0), ("induction", 3.0)]:
        with tempfile.TemporaryDirectory() as tmp:
            gate = p.run_tpu_u0000_preflight_gate(
                model_factory=lambda bias=bias: initial(7, bias, True)[0],
                optimizer_factory=lambda m: torch.optim.AdamW(
                    m.parameters(), lr=0.0005, betas=(0.9, 0.95)
                ),
                microbatch_fn=lambda i: torch.tensor(
                    d.batch(7, i, 2), dtype=torch.long
                ),
                loss_fn=objective,
                source_files=[Path(__file__).with_name("model.py")],
                strict_hygiene=True,
                byte_decode_fn=p.decode_generated_bytes,
                mode="spmd_8chip",
                global_batch=512,
                per_chip_microbatch=64,
                param_count_for_budget=model.count(),
                seq_len=128,
                hidden_dim=512,
                n_layers=16,
                out_dir=tmp,
            )
            write(root / f"{arm}.u0000.json", gate)
            if not gate["passed"]:
                raise RuntimeError(gate["blocking_defects"])
        net, params = initial(7, bias, tiny)
        with torch.no_grad():
            logits = net(batch[:, :128])
            ref = np.asarray(model.logits(params, d.batch(7, 0, 4)[:, :128], bias))
            cosine = float(
                F.cosine_similarity(
                    logits.flatten(), torch.tensor(ref).flatten(), dim=0
                )
            )
            if not cosine > 0.995:
                raise ValueError(f"JAX vs torch cosine {cosine}")

        # Audit the actual weighted CE at the head, holding the decoder fixed.
        def grad(mode, logits=logits):
            total = torch.zeros(256)
            for values, labels in zip(
                logits.split(4 if mode == "full" else 2),
                batch[:, 1:].split(4 if mode == "full" else 2),
                strict=True,
            ):
                b = torch.zeros(256, requires_grad=True)
                total += torch.autograd.grad(losses(values + b, labels).sum() / 4, b)[0]
            return total

        def direction(w, logits=logits):
            return losses(logits.double() + F.pad(w, (0, 252)), batch[:, 1:]).mean()

        def weighted(ws, logits=logits):
            return (losses(logits, batch[:, 1:]) * torch.tensor(ws)).mean()

        a = adapter(
            net, arm, {"phase": "initialization", "jax_torch_logit_cosine": cosine}
        )
        report = bridge.run_v4_stage0_preflight(
            a,
            dataset=dataset(),
            loss_fn=direction,
            weighted_loss_fn=weighted,
            train_step_fn=grad,
            fail_fast=True,
        )
        report["jax_torch_logit_cosine"] = cosine
        write(root / f"{arm}.stage0.json", report)
        print(arm, "Stage 0", report["counts"], cosine, flush=True)
        if (
            not report["passed"]
            or report["has_adapter_error"]
            or report["counts"].get("PASS") != 10
        ):
            raise RuntimeError(report["verdicts"][-1])


def evaluate(root, out):
    for seed in d.SEEDS:
        pair = []
        for arm in ("plain", "induction"):
            key = f"{arm}-{seed}"
            job = JOBS[key]
            rec = read(root / (key + ".done.json"))
            path = root / (key + ".weights.npz")
            if (
                sha(path) != rec["checkpoint"]
                or rec["spec"]["job"] != job
                or rec["steps"] != job["steps"]
            ):
                raise ValueError(key)
            net = mirror.loader(path, "cpu", None, job["strength"])["module"]
            meta = {
                "attempted_updates": rec["steps"],
                "successful_updates": rec["steps"],
                "effective_batch_size": d.BATCH,
                "seed": seed,
                "training_tokens": rec["tokens"],
                "checkpoint_sha256": rec["checkpoint"],
                "evaluation": "CPU mirror, auxiliary UTF8 choice transfer",
            }
            a = adapter(net, key, meta)
            report = bridge.run_v4_stage1_checkpoint(a, batch_size=64)
            report["training_metadata"] = dict(a.training_metadata)
            with np.load(root / (key + ".pred.npz")) as z:
                pred = z["3-random-native"]
                y = d.panel(3, "random", len(pred))[1]
                report["case_outcomes"] = {
                    str(i): bool(ok) for i, ok in enumerate((pred == y).all(1))
                }
            write(root / f"{key}.stage1.json", report)
            if report["has_adapter_error"]:
                raise RuntimeError(report["adapter_errors"])
            print(key, "Stage 1", report["counts"], flush=True)
            pair.append(report)
            bundle = bridge.export_v4_handoff_bundle(
                out / f"Y11_{key}_V4.zip",
                model_id=key,
                architecture_id="Y11_" + arm,
                source_commit_sha=rec["spec"]["identity"]["source"],
                checkpoint_path=path,
                io_contract="choice_scorer",
                loader_entrypoint="experiments.avendi_y11.mirror:loader",
                init_kwargs={"strength": job["strength"]},
                training_metadata=meta,
                snapshot_files=[mirror.__file__],
                as_zip=True,
            )
            write(root / f"{key}.bundle.json", bundle)
        report = bridge.run_v4_stage2_campaign(
            pair,
            out_dir=out / f"v4-{seed}",
            leaderboard_path=out / "GAUNTLET_LEADERBOARD.jsonl",
        )
        write(root / f"pair-{seed}.stage2.json", report)
        if report["has_adapter_error"]:
            raise RuntimeError(report["adapter_errors"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    phase, root, out = sys.argv[1:]
    if phase == "preflight":
        preflight(Path(root))
    elif phase == "evaluate":
        evaluate(Path(root), Path(out))
    else:
        raise ValueError(phase)
