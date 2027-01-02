"""Train only the intervention table on top of frozen trace pilots. Then cold-score."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from janus_nova_three.dia108 import TraceReader
from janus_nova_three.dia109 import (
    JanusAgent,
    Route,
    assess,
    decision,
    interact,
    posterior,
)
from janus_nova_three.world_v2 import JanusWorldV2, WorldConfigV2
from tools.run_dia110 import (
    OUT,
    SEED,
    audit,
    evaluate,
    gate,
    panel,
    save_json,
    score,
    sha,
)


def gap(part, symbol):
    def change(e):
        return replace(e, history=e.history.replace("~", symbol))

    return [], [(f, change(a), change(b)) for f, a, b in part[1] if f in "ADFIK"]


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["schema"] == "janus110-v1":
        m = JanusAgent()
    elif ck["schema"] == "trace-v1":
        m = TraceReader(
            flexible=ck.get("flexible", False), attention=ck.get("attention", False)
        )
    else:
        raise ValueError("unsupported checkpoint")
    m.load_state_dict(ck["state_dict"], strict=True)
    assert sha(m) == ck["sha"]
    return m.eval()


def original(agent):
    # Apply the learned sensor-0 model to the original TEST_SWITCH pulse. Motor
    # programs are supplied, so include the direct activation reference too.
    rates = agent.effects.detach().sigmoid()[0, :1].tolist()
    results = {}
    for policy in ["probe", "activate_first"]:
        for feasible in [True, False]:
            hits, probes, total = 0, 0, 0.0
            for ep in range(24):
                env = JanusWorldV2(
                    WorldConfigV2(
                        family="unseen_combo_v2",
                        horizon=12,
                        confounder_flip_prob=0.1,
                        force_feasible=feasible,
                    ),
                    seed=105900 + ep,
                )
                env.reset(105900 + ep)
                if policy == "probe":
                    p = 0.5
                    for i in range(3):
                        if decision(p, rates, 3 - i)[1] is None:
                            break
                        obs, r, _, _ = env.step(5)
                        probes += 1
                        total += r
                        p = posterior(p, rates[0], float(obs[10]))
                    actions = [4, 1, 2, 3, 1, 1] if p >= 0.5 else [6]
                else:
                    obs, r, _, _ = env.step(4)
                    total += r
                    actions = [1, 2, 3, 1, 1] if obs[7] else [6]
                for a in actions:
                    _, r, done, info = env.step(a)
                    total += r
                    if done:
                        hits += int(info["reached_goal"] or info["correct_infeasible"])
                        break
            results[f"{policy}_{feasible}"] = {
                "hits": hits,
                "n": 24,
                "tests": probes,
                "mean_return": round(total / 24, 4),
            }
    return results


def train_agents(suite):
    gate(suite, TraceReader(flexible=True))
    for seed in (7, 19, 31):
        model = JanusAgent()
        parent = load(OUT / f"mixed-{seed}-0.0.pt")
        model.reader.load_state_dict(parent.state_dict())
        train = model.fit_interventions(seed)
        assert sha(parent) == sha(model.reader)
        path = OUT / f"janus110-{seed}.pt"
        torch.save(
            {
                "schema": "janus110-v1",
                "seed": seed,
                "sha": sha(model),
                "state_dict": model.state_dict(),
                "train": train,
                "parent": sha(parent),
            },
            path,
        )
        agent = load(path)
        val = assess(agent, "DEV_STRESS", 110200, 48)
        print(seed, train, val["2_active"], flush=True)
        save_json(OUT / f"agent-dev-{seed}.json", {"train": train, "dev": val})


def test(suite, split):
    part = suite[split]
    report = {"audit": audit(suite), "controls": {}, "runs": {}}
    report["controls"]["first"] = score(part, lambda xs: [0] * len(xs))[0]
    report["controls"]["last"] = score(
        part, lambda xs: [len(x.choices) - 1 for x in xs]
    )[0]

    def literal(xs):
        # Strong structured baseline: match the queried name and copy the last
        # literal value. Ignores deletes, restores, links and order reversals.
        import re

        answers = []
        for e in xs:
            values = re.findall(r"(?:^|[,;|])" + e.query + r"[=:~]([0-3])", e.history)
            answers.append(int(values[-1]) if values else 0)
        return answers

    report["controls"]["literal_latest"] = score(part, literal)[0]
    if split == "LOCKED_TEST":
        # Different training task and input interface. A cold transfer reference
        # only; this archived pilot is never used to select a new model.
        legacy = ROOT.parent / "JanusNova3-Work" / "nova3_v3_pilot_best.pt"
        if legacy.is_file():
            from janus_nova_three.nova3_v3 import JanusNovaThreeV3, Nova3V3Spec

            ck = torch.load(legacy, weights_only=True, map_location="cpu")
            old = JanusNovaThreeV3(Nova3V3Spec(**ck["spec"])).eval()
            old.load_state_dict(ck["state_dict"], strict=True)

            def cold(xs):
                scores = old.score_choices(
                    [e.prompt for e in xs], [e.choices for e in xs]
                )
                return [
                    e.choices.index(max(y, key=y.get))
                    for e, y in zip(xs, scores, strict=True)
                ]

            report["controls"]["v3_transfer"] = score(part, cold)[0]
            report["legacy_weight_digest"] = ck["weight_sha256"]
    for seed in (7, 19, 31):
        paths = [
            f"{tag}-{seed}-{weight}.pt"
            for tag in ("revision", "flexible")
            for weight in (0.0, 0.4)
        ]
        paths.append(f"attention-{seed}-0.0.pt")
        paths.append(f"mixed-{seed}-0.0.pt")
        paths.append(f"matched-{seed}-0.0.pt")
        for path in paths:
            model = load(OUT / path)
            by, preds = evaluate(model, part)
            rep = {"scores": by, "sha": sha(model)}
            for name, sep in [("spaced", " = "), ("word", " is "), ("far", " ->  ")]:
                rep[name] = evaluate(model, gap(part, sep))[0]["changed"]
            report["runs"][path] = rep
            print(
                path, by["changed"], rep["spaced"], rep["word"], rep["far"], flush=True
            )
            save_json(OUT / f"{split}-{path}-predictions.json", preds)
        agent = load(OUT / f"janus110-{seed}.pt")
        before = sha(agent)
        rep = {"sha": before, "params": sum(p.numel() for p in agent.parameters())}
        for mode in ("", "no_address", "no_revision"):
            rep[mode or "normal"] = evaluate(agent, part, mode)[0]
        assert rep["normal"] == report["runs"][f"mixed-{seed}-0.0.pt"]["scores"]
        assert sha(agent) == before
        rep["worlds"] = assess(
            agent, split, 110700 if split == "LOCKED_TEST" else 110200
        )
        rep["original"] = original(agent)
        report["runs"][f"agent-{seed}"] = rep
        save_json(
            OUT / f"demo-{split}-{seed}.json", interact(agent, Route(11099, 2, split))
        )
    save_json(OUT / f"{split}.json", report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "dev", "final", "demo"])
    parser.add_argument("--seed", type=int, default=11099)
    args = parser.parse_args()
    if args.stage == "demo":
        print(
            json.dumps(
                interact(
                    load(OUT / "janus110-7.pt"), Route(args.seed, 2, "DEV_STRESS")
                ),
                indent=2,
            )
        )
    elif args.stage == "train":
        train_agents(panel(SEED))
    else:
        final = args.stage == "final"
        if final and (OUT / "LOCKED_TEST.json").exists():
            raise RuntimeError("Final already evaluated. Preserve the receipt.")
        test(panel(SEED, final=final), "LOCKED_TEST" if final else "DEV_STRESS")
