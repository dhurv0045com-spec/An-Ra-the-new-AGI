"""Summarize the v4.0 replay and the paired development panel."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gauntlet.v4 import testers as t
from gauntlet.v4.io_contract import GAUNTLET_V4_VERSION
from janus_nova_two.archive import ARCHIVE, SHA, SOURCE, Campaign, check
from tools.nova12_audit import save
from tools.nova12_probes import diagnose_original, panels


def visibility():
    check(GAUNTLET_V4_VERSION == "4.0.0", "Use the v4.0 worktree per NOVA12_AUDIT.md")
    out = {}
    for k, fn in enumerate(
        [
            "compositional",
            "relational",
            "memory_revision",
            "active_acquisition",
            "four_view_counterfactual",
            "fewshot",
            "compositional",
        ],
        start=1,
    ):
        rows = getattr(t, f"build_{fn}_tasks")()
        renderer = t.NATIVE_KV_RENDERER
        if k == 7:
            rows = rows[:16]
            renderer = t.UNSEEN_PROSE_RENDERER
        prompts = [renderer.render(c).encode() for c in rows]
        groups = defaultdict(Counter)
        for p, c in zip(prompts, rows):
            groups[(p[:223], tuple(sorted(c.candidates)))][c.gold] += 1
        out[f"C0{k}"] = {
            "n": len(rows),
            "over_limit": sum(len(p) > 223 for p in prompts),
            "longest": max(map(len, prompts)),
            "distinct": len(groups),
            "conflicting": sum(len(v) > 1 for v in groups.values()),
            "best_deterministic": sum(max(v.values()) for v in groups.values()),
        }
    return out


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def metrics(scores, examples, paired=True):
    pred = [max(s, key=s.get) for s in scores]
    ok = [p == e["gold"] for p, e in zip(pred, examples, strict=True)]
    res = {"n": len(ok), "hits": sum(ok), "decisions": dict(Counter(pred))}
    if paired:
        res.update(
            both=sum(a and b for a, b in zip(ok[::2], ok[1::2])),
            flips=sum(a != b for a, b in zip(pred[::2], pred[1::2])),
        )
    return res, np.array(ok, dtype=float), pred


def summarize(root, c):
    reference = json.loads(json.dumps(panels()))
    runs = {}
    observed = {}
    for key, r in c.jobs.items():
        folder = root / key
        rep = read(folder / "replay.json")
        verdicts = read(folder / "stage1" / "GAUNTLET_GPU_SCORECARD.json")["arms"][0][
            "verdicts"
        ]
        run = {
            "params": r["param_count"],
            "metadata": r["training_metadata"],
            "original_nova": r["gauntlet_nova"],
            "original_correct": sum(r["case_outcomes"].values()),
            "gate": read(folder / "gate.json")["kill_reasons"],
            "changed": len(rep["changed"]),
            "parity_flips": rep["parity"]["changed"],
            "max_abs": rep["parity"]["max_abs"],
            "counts": rep["counts"],
            "failures": {
                v["test_id"]: [
                    v["value"],
                    {k: x for k, x in v["submetrics"].items() if k != "eval_ms"},
                ]
                for v in verdicts
                if v["status"] == "FAIL"
            },
        }
        runs[key] = run
        if not (folder / "panel.json").exists():
            continue
        panel = read(folder / "panel.json")
        check(rep["sha256_fp32"] == panel["sha256_fp32"], "weight mismatch")
        run.update(
            half_life_bytes=panel["half_life_bytes"],
            digest=rep["sha256_fp32"],
            panel={},
            ablation={},
            peak_MiB=max(x["peak_MiB"] for x in [rep, panel]),
            max_sample_C=max(g["temp_C"] for g in rep["gpu"] + panel["gpu"]),
            elapsed_s=round(rep["elapsed_s"] + panel["elapsed_s"], 2),
            max_future_leak=max(x["causal"]["max_future_leak"] for x in [rep, panel]),
        )
        observed[key] = {}
        base = panel["scores"]["intact"]
        for name, examples in panel["groups"].items():
            stats, ok, pred = metrics(
                base[name], examples, name not in ("direction", "T6")
            )
            run["panel"][name] = stats
            if name == "codebook":
                stats["by_sign_and_key"] = [int(ok[j::4].sum()) for j in range(4)]
            if name in ("distant", "recent", "renamed"):
                stats["last_write_picks"] = sum(
                    p == e["cheap"] for p, e in zip(pred, examples)
                )
            if name != "T6":
                check(examples == reference[name], "case drift")
                observed[key][name] = ok
            for mode, scores in panel["scores"].items():
                if mode == "intact" or name not in scores:
                    continue
                altered, _, other = metrics(scores[name], examples, name != "T6")
                gaps = [
                    max(abs(s[k] - a[k]) for k in s)
                    for s, a in zip(base[name], scores[name])
                ]
                run["ablation"].setdefault(mode, {})[name] = {
                    "lost": stats["hits"] - altered["hits"],
                    "flipped": sum(a != b for a, b in zip(pred, other)),
                    "max_abs": max(gaps),
                    "both": altered.get("both"),
                    "changed": sum(g > 1e-5 for g in gaps),
                }
    return runs, observed


def comparisons(runs, observed):
    out = {}
    rng = np.random.default_rng(7144)
    for a in runs:
        if not a.startswith("nova1"):
            continue
        b = a.replace("nova1", "nova2")
        check(runs[a]["metadata"] == runs[b]["metadata"], "exposure mismatch")
        delta = {k: observed[b][k] - v for k, v in observed[a].items()}
        out[a[6:]] = {
            "saved_hits_delta": runs[b]["original_correct"]
            - runs[a]["original_correct"],
            "tasks": {},
        }
        for name, v in delta.items():
            if name != "direction":
                v = v.reshape(-1, 2).mean(1)
            draw = rng.choice(v, (4000, len(v))).mean(axis=1)
            out[a[6:]]["tasks"][name] = [
                round(100 * float(u), 2)
                for u in (v.mean(), *np.quantile(draw, [0.025, 0.975]))
            ]
    return out


def direction_controls():
    import re

    rows = panels()["direction"]
    rules = Counter()
    for e in rows:
        a, b, seq = re.search(
            r"a=([^;]+); b=([^;]+); seq=([^\n]+)", e["prompt"]
        ).groups()
        prev, last = map(float, seq.split(",")[-2:])
        forecast = float(a) * last + float(b) * prev - 0.15 * last**2
        for rule, up in [
            ("toward_zero", last <= 0),
            ("show_equation", forecast >= last),
            ("use_sign_bit", seq.split(",")[-1].startswith("-")),
        ]:
            rules[rule] += int(("UP" if up else "DOWN") == e["gold"])
    return dict(rules)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    c = Campaign(args.archive)
    runs, obs = summarize(args.root, c)
    check(len(obs) == 10, "incomplete")
    control = {}
    for name, examples in panels().items():
        control[name] = {
            "n": len(examples),
            "hits": sum(e["gold"] == e["cheap"] for e in examples),
        }
    control["direction"].update(direction_controls())
    # Preserve every Stage 2 verdict including the inapplicable tests.
    stage2 = {}
    for name in ["original", "s20-7", "s20-19", "s50-7", "s100-7"]:
        card = read(args.root / "stage2" / name / "GAUNTLET_GPU_SCORECARD.json")
        stage2[name] = {
            v["test_id"]: v["status"] for v in card["cross_arm_comparison"]["verdicts"]
        }
    save(
        args.dest,
        {
            "archive_sha256": SHA,
            "source": SOURCE,
            "replay": "d0c617b4",
            "judge": "v4.0",
            "classification": "development only",
            "visibility": visibility(),
            "stage2": stage2,
            "templates": {s: diagnose_original(s) for s in [7, 19]},
            "cheap": control,
            "matched_delta_pp_and_paired_case_95pct": comparisons(runs, obs),
            "runs": runs,
        },
    )


if __name__ == "__main__":
    main()
