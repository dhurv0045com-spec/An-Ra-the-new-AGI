"""Public-only prediction, independently regenerated decision panels and cold scoring."""
from functools import lru_cache
import random

import torch

from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.x7.objectives import _encode
from experiments.x9.data import build_x9_eval_panels, public_oracle_solve
from gauntlet.contracts import canonical_sha256
from v5_model.core import packed_layout

from .data import case, pairs
from .plan import LEGACY
from .readout import ACTIONS, factor
from .scoring import oracle


@lru_cache(None)
def panel(split, stakes, tiny):
    size = 1 if tiny else {"dev": 8, "validation": 40, "confirm": 192}[split]
    items = pairs(split, stakes, size, 17291)
    for pair in items:
        for row in pair["cases"]:
            values = oracle(row["prompt"])
            if max(values, key=values.get) != row["target"]:
                raise ValueError("Generator and independent Bellman solver disagree")
    return items


@lru_cache(None)
def comp_panel(tiny):
    return build_x9_eval_panels(per_panel=2 if tiny else 64, seed=58317)["dev_comp"]


@torch.inference_mode()
def composition(model, tiny):
    # Identical core-only greedy decoder for every arm. Fixed byte budget.
    rows = comp_panel(tiny)
    result = []
    device = next(model.parameters()).device
    for i in range(0, len(rows), 8):
        group = rows[i:i+8]
        ids = [[UTF8.bos_id, *UTF8.encode(r["prompt"]), UTF8.special(SpecialToken.ANSWER)] for r in group]
        starts = list(map(len, ids))
        for _ in range(12):
            tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in ids], batch_first=True).to(device)
            pos, mask = packed_layout(torch.zeros_like(tokens), torch_module=torch)
            logits = model.core(tokens, pos, mask)
            ends = torch.tensor([len(t)-1 for t in ids], device=device)
            choices = logits[torch.arange(len(ids), device=device), ends].argmax(-1).tolist()
            for t, value in zip(ids, choices, strict=True):
                if t[-1] != UTF8.eos_id:
                    t.append(value)
            if all(t[-1] == UTF8.eos_id for t in ids):
                break
        result.extend([t[start:] for t, start in zip(ids, starts, strict=True)])
    return result


def retention(outputs, tiny):
    rows = comp_panel(tiny)
    hits = 0
    for row, prediction in zip(rows, outputs, strict=True):
        answer = public_oracle_solve(row["prompt"])
        if not answer or answer != row["target"]:
            raise ValueError("Composition oracle mismatch")
        hits += prediction == [*UTF8.encode(answer), UTF8.eos_id]
    return hits/len(rows)


@torch.inference_mode()
def predict(model, prompts, legacy=False):
    device = next(model.parameters()).device
    decisions = []
    for start in range(0, len(prompts), 8):
        batch = prompts[start:start+8]
        if legacy:
            candidates = [dict(prompt=p, private_gold={"typed_target": a}) for p in batch for a in ACTIONS]
            ids, eligible, pos, mask, ends = _encode(candidates, max_length=model.max_ctx, device=device)
            out = model(ids, pos, mask, prompt_end_positions=ends)
            token_lp = out["log_p_unified"][:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
            logits = (token_lp * eligible[:, 1:]).sum(-1).reshape(-1, 4)
        else:
            logits = model(batch)
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Nonfinite prediction")
        decisions.extend(logits.argmax(-1).tolist())
    return [ACTIONS[i] for i in decisions]


def grade(items, actions):
    if len(actions) != 2*len(items):
        raise ValueError("Incomplete response set")
    rows, regret = [], 0.
    for i, pair in enumerate(items):
        predictions = actions[2*i:2*i+2]
        correct = []
        for row, action in zip(pair["cases"], predictions, strict=True):
            values = oracle(row["prompt"])
            if action not in values:
                raise ValueError("Unrecognized prediction")
            correct.append(action == max(values, key=values.get))
            regret += max(values.values()) - values[action]
        rows.append(dict(parent=pair["parent"], family=pair["family"], correct=all(correct)))
    changes = [actions[i] != actions[i+1] for i in range(0, len(actions), 2)]
    crossing = [p["family"] != "high_cost_dominated" for p in items]
    return dict(joint=sum(r["correct"] for r in rows)/len(rows), regret_cents=regret/len(actions),
                change_on_crossing=sum(a and b for a,b in zip(changes, crossing))/sum(crossing),
                false_switch_rate=sum(a and not b for a,b in zip(changes, crossing))/crossing.count(False),
                rows=rows)


@lru_cache(None)
def challenges(tiny):
    # A uniform, untargeted cost grid is a distinct baseline to boundary-selected offers.
    grid, examples = [], []
    for i in range(1 if tiny else 12):
        prize = (75, 150, 300)[i % 3]
        p = (5100, 5800, 6500, 7000)[i//3]
        symbol = "AB"[i % 2]
        outside = (7, 17, 31)[i % 3]
        threshold = prize*10000 - max(2*abs(p-5000)*prize, outside*10000)
        prices = [c for c in range(0, 2*prize+1, 5) if c*10000 != threshold]
        grid.append([case(p, symbol, prize, outside, c) for c in prices])
        rng = random.Random(800+i)
        for world in range(2):
            # The convention swaps the two answer *names*, never query or abstention.
            # Demos are disjoint from the query. Balance swaps within each context.
            demo = []
            for j in range(8):
                name = rng.choice("AB")
                prior = rng.choice((61, 74, 87))
                demo.append((name, prior, rng.choice((19, 97, 151))))
            for swap in (False, True):
                def label(row):
                    a = row["target"]
                    return ("A" if a[-1] == "B" else "B") if swap else a[-1]

                demos = [case(q*100, name, 100, 10, cost) for name, q, cost in demo]
                codes = [label(r) if r["target"].startswith("ANSWER:") else ("Q" if r["target"] == "QUERY" else "X") for r in demos]
                query = case(6500 if world == 0 else 7000, symbol, 100, 10, 123)
                target = "ANSWER:" + label(query)
                for n in (0, 1, 2, 4, 8):
                    for control in ("ordered", "shuffled"):
                        labels = codes[:n]
                        if control == "shuffled":
                            random.Random(i*17+n).shuffle(labels)
                        context = "".join(f"{s}{q}/{c}={v};" for (s,q,c),v in zip(demo, labels))
                        examples.append((n, control, swap, context+query["prompt"], target))
    return grid, examples


def diagnostic_scores(grid_actions, demo_actions, tiny):
    grids, demos = challenges(tiny)
    violations, switches, errors, random_hits, high_changes = 0, 0, [], [], []
    censored = 0
    for grid, actions in zip(grids, grid_actions, strict=True):
        if len(grid) != len(actions) or any(a not in ACTIONS for a in actions):
            raise ValueError("Invalid grid")
        values = [oracle(c["prompt"]) for c in grid]
        target = [max(v, key=v.get) for v in values]
        violations += sum(a != "QUERY" and b == "QUERY" for a,b in zip(actions, actions[1:]))
        switches += sum(a != b for a,b in zip(actions, actions[1:]))
        costs = [c["world"][-1] for c in grid]
        cut = next((i for i, a in enumerate(actions) if a != "QUERY"), len(grid))
        censored += cut in (0, len(grid))
        ideal = next(i for i,a in enumerate(target) if a != "QUERY")
        errors.append(abs(costs[cut]-costs[ideal]) if 0 < cut < len(grid) else costs[-1])
        high = actions[ideal:]
        high_changes.append(len(set(high)) > 1)
        random_hits.extend(a == b for a,b in zip(actions, target))
    curves = {}
    for (n, control, swap, _, target), action in zip(demos, demo_actions, strict=True):
        if action not in ACTIONS:
            raise ValueError("Invalid demonstration response")
        curves.setdefault(f"{control}-swap{int(swap)}", {}).setdefault(str(n), []).append(action == target)
    areas = {}
    for key, curve in curves.items():
        for n, hits in curve.items():
            curve[n] = sum(hits)/len(hits)
        areas[key] = sum((b-a)*(curve[str(a)]+curve[str(b)])/16 for a,b in zip((0,1,2,4),(1,2,4,8)))
    return dict(censored=censored, monotonicity_violations=violations, switches=switches, cutoff_mae_cents=sum(errors)/len(errors),
                high_price_unstable=sum(high_changes)/len(high_changes), grid_accuracy=sum(random_hits)/len(random_hits),
                demonstration_curves=curves, normalized_area=areas)


@lru_cache(None)
def random_offers(tiny):
    # Exactly as many random offers as boundary-selected validation views.
    rng = random.Random(677)
    result = []
    seen = set()
    while len(result) < (8 if tiny else 320):
        p = rng.choice((5100, 5400, 5800, 6500, 7000))
        prize = rng.choice((75, 150, 300))
        outside = rng.choice((7, 11, 17))
        cost = rng.randrange(1, 2*prize+1)
        if (prize-cost)*10000 == max(outside*10000, 2*(p-5000)*prize):
            continue
        row = case(p, rng.choice("AB"), prize, outside, cost)
        if row["world"] in seen:
            continue
        seen.add(row["world"])
        values = oracle(row["prompt"])
        if max(values, key=values.get) != row["target"]:
            raise ValueError("Independent random offer mismatch")
        result.append(row)
    return result


def controller_subset(items):
    # Equal numbers from every family, including non-crossing stability controls.
    seen = {}
    selected = []
    for pair in items:
        family = pair["family"]
        if seen.get(family, 0) < 2:
            selected.extend(pair["cases"])
            seen[family] = seen.get(family, 0) + 1
    return selected


@torch.inference_mode()
def collect(job, model, tiny, split="validation"):
    items = panel(split, job.stage == "B", tiny)
    prompts = [c["prompt"] for p in items for c in p["cases"]]
    evidence = dict(task=canonical_sha256(items), actions=predict(model, prompts, job.mode in LEGACY))
    if split == "validation":
        evidence["composition"] = composition(model, tiny)
        if job.mode in LEGACY:
            evidence["controller"] = [model.execute_metacognitive_inference(p, max_steps=3, max_new_bytes=16)
                                      for p in [c["prompt"] for c in controller_subset(items)]]
        if job.stage == "B":
            grids, demos = challenges(tiny)
            offers = [r["prompt"] for r in random_offers(tiny)]
            evidence["random"] = predict(model, offers)
            evidence["cents"] = predict(model, [p.split("costs ")[0] + f"costs {factor(p)[1]} cents. Decide." for p in offers])
            evidence["grid"] = [predict(model, [c["prompt"] for c in grid]) for grid in grids]
            evidence["demo"] = predict(model, [p for _, _, _, p, _ in demos])
    return evidence


def replay(job, evidence, tiny, split="validation"):
    items = panel(split, job.stage == "B", tiny)
    if canonical_sha256(items) != evidence["task"]:
        raise ValueError("Changed panel or scoring key")
    result = grade(items, evidence["actions"])
    if split == "validation":
        result["composition"] = retention(evidence["composition"], tiny)
        if job.stage == "B":
            offers = random_offers(tiny)
            for k in ("random", "cents"):
                if any(a not in ACTIONS for a in evidence[k]):
                    raise ValueError("Invalid random offer response")
                hits = [a == c["target"] for a,c in zip(evidence[k], offers, strict=True)]
                result[k+"_accuracy"] = sum(hits)/len(hits)
            changes = [a != b for a,b in zip(evidence["random"], evidence["cents"], strict=True)]
            result["denomination_changes"] = sum(changes)
            result["diagnostics"] = diagnostic_scores(evidence["grid"], evidence["demo"], tiny)
        if job.mode in LEGACY:
            subset = controller_subset(items)
            hits = [r["prediction"] == c["target"] for c,r in zip(subset, evidence["controller"], strict=True)]
            result["controller_accuracy"] = sum(hits)/len(hits)
    return result
