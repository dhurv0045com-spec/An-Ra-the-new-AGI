"""Deterministic Y8 mechanism references; these qualify contracts, not learned capability."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from experiments.avendi_y7.tasks import (
    parse_public_prompt, walk_functional_graph, solve_public_episode,
    voi_enumeration,
)

ARM_IDS = (
    "y8.reader.reference", "y8.reader.legacy_decode", "y8.reader.corrected_spans",
    "y8.reader.relation_binding", "y8.reader.oracle_spans_learned_links",
    "y8.reader.learned_spans_oracle_links", "y8.executive.reference",
    "y8.executive.teacher_state", "y8.executive.generated_state",
    "y8.memory.reference", "y8.memory.learned_retrieval",
    "y8.information.reference", "y8.information.learned_sequential",
)


def reader_reference(prompt: str) -> dict[str, Any]:
    """Parse public text and recover directed key/value links without truth labels."""
    parsed = parse_public_prompt(prompt)
    walk = walk_functional_graph(parsed["rows"], parsed["query"])
    return {"rows": parsed["rows"], "query": parsed["query"], "walk": walk,
            "answer": walk["answer"], "grammar": parsed["grammar_guess"]}


def executive_reference(episode: Mapping[str, Any]) -> dict[str, Any]:
    """Public-state controller: answer certified terminal, query valid hidden gap, else abstain."""
    solved = solve_public_episode(episode)
    return {"action": solved["op"], "answer": solved["answer"],
            "steps": solved["walk"]["steps"], "status": solved["walk"]["status"]}


def memory_reference(live_rows: Sequence[tuple[str, str]], memory_rows: Sequence[tuple[str, str]],
                     query: str, *, forget: Sequence[str] = (), edits: Sequence[tuple[str, str]] = (),
                     capacity: int | None = None) -> dict[str, Any]:
    """Deterministic live-over-memory store with explicit overwrite, forget, and capacity policy."""
    live = dict(live_rows)
    memory = dict(memory_rows)
    erased = [key for key in forget if key in memory]
    for key in forget:
        memory.pop(key, None)
    for key, value in edits:
        memory[key] = value
    evicted: list[str] = []
    if capacity is not None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        while len(memory) > capacity:
            key = next(iter(memory))
            memory.pop(key)
            evicted.append(key)
    merged = dict(memory)
    merged.update(live)
    walk = walk_functional_graph(list(merged.items()), query)
    return {"answer": walk["answer"], "walk": walk, "live_rows": live,
            "memory_rows": memory, "retrieved": merged, "erased": erased, "evicted": evicted}


def information_reference(*, cost: float, reliability: float, prior: Sequence[float] | None = None,
                          states: int = 3, abstain_reward: float = 1 / 3) -> dict[str, Any]:
    """Exact single-observation Bayes decision reference."""
    return voi_enumeration(cost, reliability, prior=prior, states=states,
                           abstain_reward=abstain_reward)


def sequential_information_dp(prior: Sequence[float], channels: Sequence[Mapping[str, Any]],
                              *, horizon: int = 2, abstain_reward: float = 1 / 3) -> dict[str, Any]:
    """Exact finite-horizon Bayes planning over distinct noisy information channels."""
    import numpy as np
    p = np.asarray(prior, dtype=np.float64)
    if p.ndim != 1 or np.any(p < 0) or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("prior must be a finite nonnegative vector with positive mass")
    p /= p.sum()
    mats = [np.asarray(c["likelihood"], dtype=np.float64) for c in channels]
    for m in mats:
        if m.shape != (len(p), len(p)) or np.any(m < 0) or not np.isfinite(m).all():
            raise ValueError("channel likelihood must be a finite nonnegative square matrix")
        if not np.allclose(m.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("each channel likelihood row must sum to one")
    def solve(cur: Any, remaining: tuple[int, ...], h: int) -> tuple[float, dict[str, Any]]:
        best = (float(cur.max()), {"action": "ANSWER", "answer": int(cur.argmax()), "value": float(cur.max())})
        if abstain_reward > best[0]:
            best = (float(abstain_reward), {"action": "ABSTAIN", "answer": None, "value": float(abstain_reward)})
        if h <= 0:
            return best
        for ci in remaining:
            matrix, cost = mats[ci], float(channels[ci]["cost"])
            expected = -cost
            branches = []
            for obs in range(len(cur)):
                joint = cur * matrix[:, obs]
                prob = float(joint.sum())
                if prob <= 0:
                    continue
                posterior = joint / prob
                value, plan = solve(posterior, tuple(x for x in remaining if x != ci), h - 1)
                expected += prob * value
                branches.append({"observation": obs, "probability": prob, "posterior": posterior.tolist(), "plan": plan})
            if expected > best[0]:
                best = (expected, {"action": "QUERY", "channel": ci, "value": expected, "branches": branches})
        return best
    value, plan = solve(p, tuple(range(len(channels))), max(0, int(horizon)))
    return {"optimal_value": value, "plan": plan, "prior": p.tolist(), "horizon": max(0, int(horizon))}


def _evaluate_reader_panels(model: Any, seed: int, families: int) -> dict[str, Any]:
    """Cross size and syntax, with explicit oracle-span/link component substitutions."""
    from experiments.avendi_y7.tasks import build_reader_items, walk_functional_graph
    from experiments.avendi_y6.models import _char_spans_to_token_targets
    from anra_v5.elendril.representation import UTF8
    import torch
    plan = (
        ("familiar_size_familiar_syntax", "train", "train"),
        ("larger_graph_familiar_syntax", "dev", "train"),
        ("familiar_size_unseen_syntax", "train", "transfer"),
        ("larger_graph_unseen_syntax", "dev", "transfer"),
    )
    summaries = {}
    device = next(model.parameters()).device
    with torch.no_grad():
        for name, graph_split, syntax_split in plan:
            # Separate namespace prevents any overlap with training family IDs;
            # the same eval seed is shared across syntax cells for paired worlds.
            eval_seed = int(seed) + 1_000_003
            items = build_reader_items(eval_seed, families, "procedural", graph_split, grammar_split=syntax_split)
            outputs = []
            # Calls are chunked to cap temporary prompt memory; extractor does per-prompt inference.
            for start in range(0, len(items), 16):
                chunk = items[start:start+16]
                outputs.extend(model.extract_graph_from_text([x["public_prompt"] for x in chunk]))
            exact_graph = exact_answer = query_ok = oracle_link_answer = 0
            paired_links = paired_correct = role_correct = role_total = overflows = 0
            raw_cases = []
            for item, output in zip(items, outputs):
                pred_rows = list(output.get("rows", []))
                exact_graph += int(set(pred_rows) == set(item["rows"]))
                query_ok += int(output.get("query") == item["query"])
                pred_walk = walk_functional_graph(pred_rows, output.get("query") or "")
                exact_answer += int(pred_walk["answer"] == item["gold"])
                # Oracle-link substitution leaves reader query extraction learned and
                # replaces only the link association with the certified visible graph.
                recovered_entities = {e for row in pred_rows for e in row}
                recovered_entities.add(output.get("query"))
                filtered_oracle_edges = [(k,v) for k,v in item["rows"]
                                         if k in recovered_entities and v in recovered_entities]
                oracle_walk = walk_functional_graph(filtered_oracle_edges, output.get("query") or "")
                oracle_link_answer += int(output.get("query") == item["query"] and oracle_walk["answer"] == item["gold"])
                frame = list(UTF8.frame(item["public_prompt"], "").ids)
                overflow = len(frame) > int(model.spec.context_length) or output.get("reason") == "context_overflow"
                overflows += int(overflow)
                if overflow:
                    raw_cases.append({"world_id":item["world_id"],"prompt":item["public_prompt"],"gold_rows":item["rows"],
                                      "gold_query":item["query"],"gold_answer":item["gold"],"predicted_rows":pred_rows,
                                      "predicted_query":output.get("query"),"predicted_answer":pred_walk["answer"],"context_overflow":True})
                    continue
                target, key_spans, val_spans = _char_spans_to_token_targets(item, len(frame))
                x = torch.tensor(frame, device=device, dtype=torch.long).view(1,-1)
                role_logits, link_logits = model.span_and_link_logits(x, [(key_spans, val_spans)])
                labels = target.to(device)
                role_pred = role_logits[0].argmax(-1)
                mask = labels != 0
                role_correct += int(((role_pred == labels) & mask).sum().item())
                role_total += int(mask.sum().item())
                if link_logits and link_logits[0].numel():
                    score = link_logits[0]
                    for ki in range(min(score.shape[0], score.shape[1])):
                        paired_links += 1
                        paired_correct += int(int(score[ki].argmax().item()) == ki)
                raw_cases.append({"world_id":item["world_id"],"prompt":item["public_prompt"],"gold_rows":item["rows"],
                                  "gold_query":item["query"],"gold_answer":item["gold"],"predicted_rows":pred_rows,
                                  "predicted_query":output.get("query"),"predicted_answer":pred_walk["answer"],
                                  "oracle_link_rows_after_recovery_filter":filtered_oracle_edges,"context_overflow":False})
            n = len(items)
            summaries[name] = {
                "families": int(families), "cases": n, "grammar_ids": sorted({x["grammar"] for x in items}),
                "depths": sorted({int(x["depth"]) for x in items}),
                "graph_exact_accuracy": exact_graph / max(1,n),
                "end_to_end_answer_accuracy": exact_answer / max(1,n),
                "query_accuracy": query_ok / max(1,n),
                "oracle_link_answer_accuracy": oracle_link_answer / max(1,n),
                "oracle_span_learned_link_accuracy": paired_correct / max(1,paired_links),
                "learned_span_oracle_link_role_token_accuracy": role_correct / max(1,role_total),
                "links": paired_links, "role_tokens": role_total, "context_overflows": overflows,
                "denominator_complete": len(outputs) == 8 * families and overflows == 0,
                "raw_cases": raw_cases,
            }
    return {"scope":"crossed reader evaluation", "cells":summaries, "total_cases":sum(x["cases"] for x in summaries.values())}


def run_job(arm: str, seed: int, device: str = "cpu", canary: bool = True,
            output_path: str | None = None, steps: int = 2, evaluate: bool = True,
            evaluation_families: int | None = None) -> dict[str, Any]:
    """Run an actual optimizer-backed mechanism job and return observed training evidence."""
    if arm not in ARM_IDS:
        raise ValueError(f"unknown Y8 mechanism arm {arm!r}; available: {', '.join(ARM_IDS)}")
    import torch
    try:
        dev = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"invalid device {device!r}") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if arm.endswith(".reference"):
        if arm.startswith("y8.reader."):
            from experiments.avendi_y7.tasks import build_latent_graph, render_graph
            world = build_latent_graph(seed, 2, family_index=seed % 17)
            rendered = render_graph(world["rows"], world["query"], "G0_arrow")
            result = reader_reference(rendered["public_prompt"])
            passed = result["answer"] == world["gold"]
        elif arm == "y8.executive.reference":
            from experiments.avendi_y7.tasks import build_executor_episodes
            result = executive_reference(build_executor_episodes(seed, 1, split="dev")[0])
            passed = result["action"] in {"ANSWER", "QUERY", "ABSTAIN"}
        elif arm == "y8.memory.reference":
            result = memory_reference([("A0", "A1")], [("A1", "A2"), ("B0", "B1")], "A0",
                                      forget=("A1",), edits=(("A1", "A3"),))
            passed = result["answer"] == "A3" and result["memory_rows"].get("B0") == "B1"
        else:
            result = information_reference(cost=0.1 + (seed % 4) * 0.05,
                                           reliability=0.55 + (seed % 5) * 0.08)
            passed = result["optimal_action"] in {"ANSWER", "QUERY", "ABSTAIN"}
        return {"arm": arm, "seed": int(seed), "device": "cpu", "canary": bool(canary),
                "reference": True, "passed": bool(passed), "result": result}
    import torch.nn as nn
    import torch.nn.functional as F
    from pathlib import Path
    torch.manual_seed(int(seed))
    reports: list[dict[str, float]] = []
    model: nn.Module
    if arm.startswith("y8.reader.") and arm != "y8.reader.reference":
        from experiments.avendi_y7.models import AvendiY7Reader
        from experiments.avendi_y6.models import _char_spans_to_token_targets
        from anra_v5.elendril.representation import SpecialToken, UTF8
        from experiments.avendi_y7.tasks import build_reader_items
        model = AvendiY7Reader(seed=seed, cpu_canary=bool(canary)).to(dev)
        # Same family IDs and cases for every reader arm: paired development pilot.
        pool = build_reader_items(seed, 2 if canary else 128, "procedural", "train")
        import random
        sampler=random.Random(seed+811)
        items=pool[:16]
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for _ in range(max(1, int(steps))):
            items=sampler.sample(pool,min(16,len(pool)))
            opt.zero_grad(set_to_none=True)
            if arm == "y8.reader.legacy_decode":
                frames = [list(UTF8.frame(x["public_prompt"], "").ids)[:model.spec.context_length] for x in items]
                width = max(map(len, frames))
                ids = torch.full((len(frames), width), UTF8.pad_id, dtype=torch.long, device=dev)
                for i, frame in enumerate(frames):
                    ids[i, :len(frame)] = torch.tensor(frame, device=dev)
                logits, _, _ = model.base.forward_tokens(ids)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                       ids[:, 1:].reshape(-1), ignore_index=UTF8.pad_id)
            else:
                frames, roles, span_pairs = [], [], []
                for item in items:
                    frame = list(UTF8.frame(item["public_prompt"], "").ids)[:model.spec.context_length]
                    target, keys, vals = _char_spans_to_token_targets(item, len(frame))
                    frames.append(frame); roles.append(target); span_pairs.append((keys, vals))
                width = max(map(len, frames))
                ids = torch.full((len(frames), width), UTF8.pad_id, dtype=torch.long, device=dev)
                labels = torch.full((len(frames), width), -100, dtype=torch.long, device=dev)
                for i, (frame, target) in enumerate(zip(frames, roles)):
                    ids[i, :len(frame)] = torch.tensor(frame, device=dev)
                    labels[i, :len(frame)] = target.to(dev)
                role_logits, link_scores = model.span_and_link_logits(ids, span_pairs)
                role_loss = F.cross_entropy(role_logits.reshape(-1, 4), labels.reshape(-1), ignore_index=-100)
                link_losses = [F.cross_entropy(sc, torch.arange(min(sc.shape), dtype=torch.long, device=dev))
                               for sc in link_scores if sc.numel()]
                link_loss = torch.stack(link_losses).mean() if link_losses else role_loss * 0
                # Explicit factorial cells: role/span supervision and key-value binding supervision.
                if arm in ("y8.reader.corrected_spans", "y8.reader.learned_spans_oracle_links"):
                    loss = role_loss
                elif arm == "y8.reader.oracle_spans_learned_links":
                    loss = link_loss
                else:
                    loss = role_loss + 0.5 * link_loss
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            reports.append({"loss": float(loss.detach()), "grad_norm": grad})
        # Reader treatment factors explicitly control whether span/link supervision contributes.
        extraction = model.extract_graph_from_text([x["public_prompt"] for x in items[:2]])
        result = {"scope": "bounded development pilot, not FULL qualification", "updates": len(reports), "train": reports, "items": len(items),
                  "paired_family_ids": sorted({x["family_id"] for x in items}),
                  "depths": sorted({int(x["depth"]) for x in items}),
                  "grammars": sorted({str(x["grammar"]) for x in items}),
                  "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "extraction_valid": sum(bool(x.get("valid")) for x in extraction),
                  "treatment": arm.split(".")[-1], "loss_components": {
                      "role_span": float(role_loss.detach()) if arm != "y8.reader.legacy_decode" else None,
                      "relationship_binding": float(link_loss.detach()) if arm != "y8.reader.legacy_decode" else None,
                  }}
        if evaluate:
            eval_families = int(evaluation_families if evaluation_families is not None else (1 if canary else 128))
            if eval_families < 1:
                raise ValueError("evaluation_families must be positive")
            result["crossed_evaluation"] = _evaluate_reader_panels(model, seed, eval_families)
            result["crossed_evaluation"]["scope"] = ("one-family-per-cell canary" if eval_families == 1 else
                                                       f"{eval_families} families x 8 cases in each of four cells")
    elif arm.startswith("y8.executive.") and arm != "y8.executive.reference":
        from experiments.avendi_y7.models import AvendiY7Executor, halt_loss_y7
        from experiments.avendi_y7.tasks import build_executor_episodes
        model = AvendiY7Executor("categorical", width=32, seed=seed, halt_mode="learned_evidence").to(dev)
        episodes = build_executor_episodes(seed, 2, split="train")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(max(1, int(steps))):
            opt.zero_grad(set_to_none=True)
            if arm == "y8.executive.generated_state":
                from experiments.avendi_y4.models import IDX_TO_ENT
                rows = [x["live_rows"] for x in episodes]
                queries = [x["query"] for x in episodes]
                state = model.memory.blank_state(len(episodes), dev)
                rollout = model.forward_rollout(rows, queries, state, [float(x["cost"]) for x in episodes],
                                                [bool(x["tool_available"]) for x in episodes],
                                                max_steps=5, halt_mode="never", collect_trajectory=True,
                                                terminal_nodes=[x["terminal_nodes"] for x in episodes])
                path_indices = rollout["trajectory"]
                graph_maps = [dict(x) for x in rows]
                losses = []
                for step_i, halt_logits in enumerate(rollout["halt_logits"]):
                    targets = []
                    for bi in range(len(episodes)):
                        idx = int(path_indices[step_i][bi].item())
                        ent = IDX_TO_ENT.get(idx, "")
                        targets.append(int(ent not in graph_maps[bi]))
                    losses.append(F.cross_entropy(halt_logits, torch.tensor(targets, dtype=torch.long,device=dev)))
                loss = torch.stack(losses).mean()
            else:
                loss = halt_loss_y7(model, episodes)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            reports.append({"loss": float(loss.detach()), "grad_norm": grad})
        result = {"scope": "bounded development pilot, not FULL qualification", "updates": len(reports), "train": reports, "episodes": len(episodes),
                  "treatment": arm.split(".")[-1], "supervision": (
                      "halt targets on model-generated rollout states" if arm == "y8.executive.generated_state"
                      else "teacher-forced public-state halt/action targets")}
    elif arm == "y8.memory.learned_retrieval":
        from experiments.avendi_y4.models import ENT_TO_IDX
        # Learned key-query retrieval over fixed-capacity slots, trained on sequence changes.
        class LearnedMemory(nn.Module):
            def __init__(self):
                super().__init__()
                self.key = nn.Embedding(64, 32)
                self.value = nn.Embedding(64, 32)
                self.query = nn.Embedding(64, 32)
                self.out = nn.Linear(32, 64)
            def forward(self, keys, vals, query):
                score = torch.einsum("bd,bnd->bn", self.query(query), self.key(keys)) / (32 ** 0.5)
                weights = score.softmax(-1)
                read = torch.einsum("bn,bnd->bd", weights, self.value(vals))
                return self.out(read)
        model = LearnedMemory().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        # Repeated randomized key/value bindings with non-query distractor slots.
        g = torch.Generator().manual_seed(int(seed))
        for _ in range(max(1, int(steps))):
            # Unique keys per memory avoids contradictory duplicate-key slots.
            keys = torch.stack([torch.randperm(64, generator=g)[:4] for _ in range(32)]).to(dev)
            vals = torch.rand(32, 64, generator=g).argsort(-1)[:, :4].to(dev)
            qslot = torch.randint(0, 4, (32,), generator=g).to(dev)
            query = keys[torch.arange(32,device=dev), qslot]
            target = vals[torch.arange(32,device=dev), qslot]
            opt.zero_grad(set_to_none=True)
            logits = model(keys, vals, query)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            reports.append({"loss": float(loss.detach()), "grad_norm": grad})
        with torch.no_grad():
            keys = torch.stack([torch.randperm(64)[:4] for _ in range(256)]).to(dev)
            vals = torch.randint(0,64,(256,4)).to(dev)
            qslot = torch.randint(0,4,(256,),device=dev)
            query = keys[torch.arange(256,device=dev),qslot]
            target = vals[torch.arange(256,device=dev),qslot]
            logits = model(keys, vals, query)
            probs = logits.softmax(-1)
            eval_acc = float((logits.argmax(-1)==target).float().mean().item())
            eval_confidence = float(probs.max(-1).values.mean().item())
        result = {"scope": "bounded development pilot, not FULL qualification", "updates": len(reports), "train": reports,
                  "slots": 4, "capacity": 4, "heldout_bindings": 256,
                  "heldout_retrieval_accuracy": eval_acc, "heldout_mean_confidence": eval_confidence,
                  "treatment": "learned_key_value_retrieval", "episodes": "random bindings with distractors"}
    elif arm == "y8.information.learned_sequential":
        class SequentialPolicy(nn.Module):
            def __init__(self):
                super().__init__()
                self.policy = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 4))
            def forward(self, features):
                x = features
                return self.policy(x)
        model = SequentialPolicy().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        import random
        rng = random.Random(int(seed) + 31)
        def make_channels(costs, reliabilities):
            r0, r1 = reliabilities
            a = [[r0 if i == j else (1-r0)/2 for j in range(3)] for i in range(3)]
            b = [[0.0]*3 for _ in range(3)]
            for i in range(3):
                b[i][i] = r1
                b[i][(i+1)%3] = (1-r1)*.7
                b[i][(i+2)%3] = (1-r1)*.3
            return ({"cost":costs[0],"likelihood":a}, {"cost":costs[1],"likelihood":b})
        channels = make_channels((.12,.07),(.8,.7))
        priors = ((1/3,1/3,1/3),(.6,.3,.1),(.2,.5,.3),(.1,.2,.7),(.45,.45,.1),(.1,.45,.45))
        for _ in range(max(1, int(steps))):
            features, labels = [], []
            scenarios=[]
            for _case in range(24):
                prior = torch.distributions.Dirichlet(torch.tensor([1.2,1.2,1.2])).sample().tolist()
                costs = (rng.uniform(.01,.35), rng.uniform(.01,.35))
                reliability = (rng.uniform(.4,.95),rng.uniform(.4,.95))
                ch = make_channels(costs,reliability)
                scenarios.append((prior,ch))
            for prior, ch in scenarios:
                root = sequential_information_dp(prior, ch, horizon=2)["plan"]
                root_label = (0 if root["action"] == "ANSWER" else 3 if root["action"] == "ABSTAIN" else 1 + int(root["channel"]))
                costs=[c["cost"] for c in ch]; rel=[c["likelihood"][0][0] for c in ch]
                features.append(list(prior) + costs + rel + [1., 1.]); labels.append(root_label)
                if root["action"] == "QUERY":
                    ci = int(root["channel"])
                    for branch in root["branches"]:
                        remain = [c for ix, c in enumerate(ch) if ix != ci]
                        follow = sequential_information_dp(branch["posterior"], remain, horizon=1)["plan"]
                        if follow["action"] == "QUERY":
                            label = 1 + [ix for ix in range(2) if ix != ci][int(follow["channel"])]
                        else:
                            label = 0 if follow["action"] == "ANSWER" else 3
                        rem = [float(ix != ci) for ix in range(2)]
                        features.append(branch["posterior"] + costs + rel + rem)
                        labels.append(label)
            x = torch.tensor(features, dtype=torch.float32, device=dev)
            y = torch.tensor(labels, dtype=torch.long, device=dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            reports.append({"loss": float(loss.detach()), "grad_norm": grad})
        realized = []
        cases = []
        eval_rng = random.Random(int(seed) + 991)
        def draw_prior():
            mass=[eval_rng.gammavariate(1.2,1.0) for _ in range(3)]
            total=sum(mass)
            return [x/total for x in mass]
        def draw_state(prior):
            u=eval_rng.random(); return next(i for i,p in enumerate(prior) if (u:=u-p)<0)
        def draw_obs(row):
            u=eval_rng.random()
            for i,p in enumerate(row):
                u-=p
                if u < 0: return i
            return len(row)-1
        regrets=[]
        for _ in range(128):
            prior_values=draw_prior()
            prior = torch.tensor(prior_values,device=dev)
            costs=(eval_rng.uniform(.01,.35),eval_rng.uniform(.01,.35))
            reliability=(eval_rng.uniform(.4,.95),eval_rng.uniform(.4,.95))
            channels = make_channels(costs,reliability)
            true = draw_state(prior_values)
            # Presample both observations so policy and baselines share outcomes.
            observations=[draw_obs(ch["likelihood"][true]) for ch in channels]
            posterior = prior.clone()
            remaining = [1.,1.]
            queried_cost = 0.0
            abstained=False
            for _h in range(2):
                rel=[c["likelihood"][0][0] for c in channels]
                x = torch.cat([posterior, torch.tensor([*costs,*rel,*remaining], device=dev)]).view(1,-1)
                action_logits=model(x)[0].clone()
                for ix,available in enumerate(remaining):
                    if not available:action_logits[ix+1]=-torch.inf
                choice = int(action_logits.argmax(-1).item())
                if choice == 0 or choice == 3:
                    abstained = choice == 3
                    break
                ci = choice - 1
                if not remaining[ci]:
                    break
                channel = channels[ci]
                obs = observations[ci]
                matrix = torch.tensor(channel["likelihood"], device=dev)
                posterior = posterior * matrix[:, obs]
                posterior = posterior / posterior.sum().clamp_min(1e-8)
                queried_cost += float(channel["cost"])
                remaining[ci] = 0.
            final_guess = int(posterior.argmax().item())
            reward = (1/3 if abstained else float(final_guess == true)) - queried_cost
            realized.append(reward)
            oracle_value=float(sequential_information_dp(prior_values,channels,horizon=2)["optimal_value"])
            regrets.append(oracle_value-reward)
            direct_reward=float(max(range(3),key=lambda i:prior_values[i])==true)
            def exact_policy_value(belief,available):
                if not any(available):return max(belief)
                x=torch.tensor([list(belief)+list(costs)+list(reliability)+list(available)],device=dev,dtype=torch.float32)
                with torch.no_grad(): lg=model(x)[0].clone()
                for ix,a in enumerate(available):
                    if not a:lg[ix+1]=-torch.inf
                a=int(lg.argmax())
                if a in (0,3):return max(belief) if a==0 else 1/3
                ci=a-1;unused=list(available);unused[ci]=0.
                val=-costs[ci]
                for obs in range(3):
                    mass=[p*channels[ci]["likelihood"][h][obs] for h,p in enumerate(belief)]
                    prob=sum(mass)
                    if prob:val+=prob*exact_policy_value([p/prob for p in mass],unused)
                return val
            expected_policy=exact_policy_value(prior_values,[1.,1.])
            def fixed_policy(indices):
                post=list(prior_values)
                for ci in indices:
                    mass=[p*channels[ci]["likelihood"][h][observations[ci]] for h,p in enumerate(post)]
                    post=[x/sum(mass) for x in mass]
                return float(max(range(3),key=lambda h:post[h])==true)-sum(costs[ci] for ci in indices)
            cases.append({"policy_expected_value":expected_policy,"expected_regret":oracle_value-expected_policy,
                          "brier":sum((float(posterior[h])-(h==true))**2 for h in range(3)),
                          "always_buy_reward":fixed_policy((0,1)),"cheapest_once_reward":fixed_policy((int(costs[1]<costs[0]),)),
                          "prior":prior_values,"channels":[{"cost":c["cost"],"likelihood":c["likelihood"]} for c in channels],
                          "true_state":true,"presampled_observations":observations,"policy_actions":[
                              # The actual sequence of queried channels is reconstructed from nonzero costs.
                              {"channel":ix,"queried":bool(remaining[ ix ]==0)} for ix in range(2)],
                          "paid_cost":queried_cost,"final_map_guess":final_guess,"abstained":abstained,
                          "reward":reward,"direct_answer_baseline_reward":direct_reward,
                          "exact_dp_expected_value":oracle_value,"regret_vs_dp_realization":oracle_value-reward})
        result = {"scope": "bounded development pilot, not FULL qualification", "updates": len(reports), "train": reports,
                  "uncertain_cost_reliability_training_scenarios_per_update": len(scenarios),
                  "realized_cases": len(realized), "mean_realized_reward": sum(realized)/len(realized),
                  "mean_oracle_minus_realized": sum(regrets)/len(regrets),
                  "mean_regret_vs_exact_dp":sum(c["expected_regret"] for c in cases)/len(cases),
                  "treatment": "learned_two_channel_sequential_policy",
                  "policy_actions": ["ANSWER_MAP", "QUERY_CHANNEL_0", "QUERY_CHANNEL_1", "ABSTAIN"],
                  "raw_cases":cases}
    else:
        raise ValueError(f"arm {arm!r} has no trainable implementation")
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": int(seed), "train": reports}, path)
        import json
        path.with_suffix(path.suffix + ".result.json").write_text(json.dumps({"schema":"anra-avendi-y8-mechanism-job-v1","arm":arm,"seed":int(seed),"device":str(dev),"result":result}, indent=2))
    return {"schema": "anra-avendi-y8-mechanism-job-v1", "arm": arm, "seed": int(seed), "device": str(dev), "canary": bool(canary),
            "reference": False, "trained": True, "passed": bool(reports and all(x["grad_norm"] > 0 for x in reports)),
            "result": result, "weights": output_path}
