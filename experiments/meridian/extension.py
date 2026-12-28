"""Palantiri paired reliability experiments and restartable independent replications."""

import json
import shutil
import time

import torch
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from experiments.echo.train import atomic
from experiments.janus_unified.lessons import episode, teach

SEEDS = (401, 409, 419)
COURSES = ("clean", "corrupt")
WIDTHS = (512, 0)


def jobs():
    return [
        dict(
            arm="united",
            name=f"robust-{w}-{seed}-{course}",
            seed=seed,
            width=w,
            depth=6 if w else 0,
            steps=4096,
            batch=64,
            course=course,
        )
        for seed in SEEDS
        for w in WIDTHS
        for course in COURSES
    ]


def design(source):
    arms = tuple(f"{w}-{c}" for w in WIDTHS for c in COURSES)
    return compile_campaign_plan(
        CampaignDesignSpec(
            campaign_id="BALAH-DIA32",
            source_commit=source,
            question="Does training with corrupted demonstrations improve transfer?",
            rival="Noise damages clean performance without increasing resilience.",
            falsifier="Missing seed gain at 30% or clean loss above one point.",
            focus=("core", "transfer", "measurement", "decisions"),
            arms=tuple(
                dict(arm_id=a, architecture="JanusUnited", optimizer="AdamW", recipe=a)
                for a in arms
            ),
            seeds=SEEDS,
            blocks=(
                dict(
                    block_id="robust", arms=arms, seeds=SEEDS, updates=4096, scale="gpu"
                ),
            ),
            contrasts=tuple(
                dict(control_arm=f"{w}-clean", treatment_arm=f"{w}-corrupt")
                for w in WIDTHS
            ),
            interventions=("noise", "history"),
            exposure={"tasks": 4096, "purchases": 3},
            decision_gates=({"min_positive_seeds": 3, "max_clean_loss_pp": 1},),
        )
    )


def flip(h, seed, rate):
    out = h.clone()
    y = out[:, 10:, 8:16]
    mask = torch.rand(y.shape, generator=torch.Generator().manual_seed(seed)) < rate
    y[mask] *= -1
    return out


@torch.no_grad()
def robustness(model, seed, n=128):
    device = next(model.parameters()).device
    scores = {}
    for i, panel in enumerate(
        ("rare", "third", "alternating", "stay", "switch", "independent")
    ):
        key = 820000000 + seed * 100 + i
        h, pool, labels, q, y = episode(key, n, panel)
        for turn in range(3):
            teach(h, turn, pool[:, turn], labels[:, turn])
        scores[panel] = {}
        for rate in (0, 15, 30):
            x = flip(h, key + 100000, rate / 100)
            p = model(x.to(device), q.to(device))[0].cpu()
            if not torch.isfinite(p).all():
                raise ValueError("non-finite robust predictions")
            exact = ((p > 0.5) == y.bool()).all(-1)
            scores[panel][str(rate)] = {
                "correct": int(exact.sum()),
                "n": exact.numel(),
                "first": exact[:, 0].tolist(),
            }
    return scores


def compare(results):
    records = {}
    for w in WIDTHS:
        rows = []
        for seed in SEEDS:
            names = [f"robust-{w}-{seed}-{c}" for c in COURSES]
            if not all(k in results for k in names):
                continue

            def score(name, rate):
                m = results[name]["metrics"]["robustness"]
                return sum(
                    m[p][rate]["correct"] for p in ("rare", "third", "alternating")
                )

            rows.append(
                {
                    "seed": seed,
                    **{
                        r: score(names[1], r) - score(names[0], r)
                        for r in ("0", "15", "30")
                    },
                }
            )
        records[str(w)] = {
            "extra_correct_of_3072": rows,
            "pass": None
            if len(rows) < 3
            else all(r["30"] > 0 for r in rows)
            and sum(r["0"] for r in rows) >= -0.01 * 3072 * 3,
        }
    return records


def sweep(root, deadline):
    """A late interruption never turns an incomplete round into evidence."""
    from experiments.milestone3_run import run
    from experiments.meridian.late import reference

    if time.monotonic() >= deadline:
        return
    folder = root / "sweep"
    weights = reference(folder)
    folder.mkdir(exist_ok=True)
    index = 0
    while time.monotonic() < deadline:
        dest = folder / f"round-{index:05}"
        if (dest / "verified.json").exists():
            index += 1
            continue
        if shutil.disk_usage(folder).free < 2_000_000_000:
            raise RuntimeError("Low storage. Reserve space for export.")
        dest.mkdir(exist_ok=True)
        attempt = dest / str(time.time_ns())
        attempt.mkdir()
        for size in ("smoke", "study"):
            for replay in (False, True):
                if time.monotonic() >= deadline:
                    return
                if (
                    run(
                        attempt / size,
                        weights,
                        size == "smoke",
                        replay,
                        sweep_id=index,
                        deadline=deadline,
                    )
                    is False
                ):
                    return
        report = json.loads((attempt / "study/report.json").read_text())
        paired = report["missing_after"]["paired"]
        receipt = dict(
            round=index,
            rate=report["missing_rate"],
            run=attempt.name,
            digest=report["history_digest"],
            compact=paired["renew_vs_compact"],
            reset=paired["renew_vs_cold"],
        )
        atomic(dest / "verified.json", receipt)
        print("DIA31", receipt, flush=True)
        index += 1


def summary(root):
    rows = [
        json.loads(p.read_text())
        for p in sorted((root / "sweep").glob("round-*/verified.json"))
    ]
    primary = next((r for r in rows if r["round"] == 1), None)
    return dict(
        rounds=rows,
        primary_pass=None
        if primary is None or len(rows) < 4
        else primary["compact"][1] > 0 and primary["reset"][1] > 0,
    )


if __name__ == "__main__":
    import sys
    import traceback
    from pathlib import Path

    root = Path(sys.argv[1])
    try:
        sweep(root, float(sys.argv[2]))
        (root / "sweep.error.json").unlink(missing_ok=True)
    except Exception:
        atomic(root / "sweep.error.json", dict(error=traceback.format_exc()))
        raise
