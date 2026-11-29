"""Avendi V8-Y7 evaluation helpers: executor, reader, VoI, unified, reset, twins, historical bytes."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from experiments.avendi_y4.models import ENT_TO_IDX, IDX_TO_ENT
from experiments.avendi_y4.tasks import ENTITY_64
from experiments.avendi_y7.models import (
    AvendiY7Executor,
    AvendiY7VoIAgent,
    executor_loss_y7,
    reader_loss_y7,
)
from experiments.avendi_y7.tasks import (
    solve_public_episode,
    walk_functional_graph,
    build_state_reset_cases,
    build_suffix_twins,
    voi_enumeration,
)


def _mem_state(model, batch, variant="normal"):
    dev = next(model.parameters()).device
    mem = model.memory.blank_state(len(batch), dev)
    mem = model.memory.write_facts(mem, [b.get("t1_rows", ()) for b in batch])
    t2 = [b.get("t2_rows", ()) for b in batch]
    mem = model.memory.write_facts(mem, t2)
    mem = model.memory.forget_keys(mem, [b.get("forget_keys", ()) for b in batch])
    mem = model.memory.edit_facts(mem, [b.get("edit_rows", ()) for b in batch])
    if variant == "erase_relevant":
        mem = model.memory.erase_keys(mem, [[b.get("query", "")] for b in batch])
    elif variant == "erase_irrelevant":
        # Erase a real, unreachable stored key when one exists; never a fake entity.
        keys = []
        for b in batch:
            reachable = set(b.get("latent", {}).get("trajectory", ()))
            keys.append([k for k, _ in (*b.get("t1_rows", ()), *b.get("t2_rows", ()), *b.get("edit_rows", ())) if k not in reachable])
        mem = model.memory.erase_keys(mem, keys)
    elif variant == "oracle_memory":
        mem = model.memory.write_facts(mem, [b.get("live_rows", ()) for b in batch])
    return mem


def evaluate_executor(model, episodes, *, variant="normal", max_steps=12, depth_hint=False, transition_only=False, device="cpu", batch_size=16):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    out_rows = []
    family_ok = defaultdict(list)
    per_depth = defaultdict(lambda: [0, 0])
    first_wrong = defaultdict(int)
    for i in range(0, len(episodes), batch_size):
        chunk = episodes[i : i + batch_size]
        mem = _mem_state(model, chunk, variant)
        with torch.no_grad():
            res = model.forward_rollout(
                [b["live_rows"] for b in chunk],
                [b["query"] for b in chunk],
                mem,
                [b.get("cost", 0.0) for b in chunk],
                [bool(b.get("tool_available", False)) for b in chunk],
                max_steps=max_steps,
                hidden_bridges=[b.get("hidden_bridge") or (b.get("hidden") or {}).get("hidden_bridge") for b in chunk],
                allow_tool_exec=not transition_only,
                depth_hint=[b["depth"] for b in chunk] if depth_hint else None,
                terminal_nodes=[b.get("terminal_nodes", ()) for b in chunk],
                external_query_allowed=[bool(b.get("external_query_allowed",True)) for b in chunk] if any("external_query_allowed" in b for b in chunk) else None,
            )
        for bi, b in enumerate(chunk):
            pred_idx = int(res["final_logits"][bi].argmax(-1).item())
            pred_ent = IDX_TO_ENT[pred_idx]
            pred_op = int(res["final_op"][bi].item())
            op_name = ["ANSWER", "QUERY", "ABSTAIN"][pred_op]
            exp_op = b.get("expected_op", "ANSWER")
            exp_ans = b.get("expected_answer")
            queried = bool(res["queried"][bi])
            attempted = bool(res["request_attempted"][bi])
            cap = bool(res["cap_exhausted"][bi].item())
            halted = int(res["halt_at"][bi].item())
            # Score acquisition and downstream correctness together; a query label
            # alone is not a correct terminal result.
            if transition_only:
                ok = exp_op == "ANSWER" and pred_ent == exp_ans
            elif exp_op == "QUERY":
                ok = queried and op_name == "ANSWER" and pred_ent == exp_ans
            elif exp_op == "ANSWER":
                ok = op_name == "ANSWER" and pred_ent == exp_ans and not attempted
            else:
                ok = op_name == "ABSTAIN" and not attempted
            ok = bool(ok and not cap and not b.get("parse_failed", False))
            family_ok[str(b["family_id"])].append(ok)
            per_depth[int(b["depth"])][1] += 1
            if ok:
                per_depth[int(b["depth"])][0] += 1
            # first wrong step via trajectory
            traj = res["trajectory"]
            true_path = walk_functional_graph(b["live_rows"], b["query"])["path"]
            fw = None
            for st, t in enumerate(traj):
                tt = t[bi] if torch.is_tensor(t) and t.dim() > 0 else t
                if st < len(true_path) and int(tt.item()) != ENT_TO_IDX.get(true_path[st], -1):
                    fw = st
                    break
            if fw is not None:
                first_wrong[fw] += 1
            out_rows.append(
                {
                    "world_id": b["world_id"],
                    "family_id": b["family_id"],
                    "depth": b["depth"],
                    "condition": b.get("condition"),
                    "memory_op": b.get("memory_op"),
                    "expected_op": exp_op,
                    "predicted_op": op_name,
                    "expected_answer": exp_ans,
                    "predicted_answer": pred_ent,
                    "correct": bool(ok),
                    "parse_failed": bool(b.get("parse_failed", False)),
                    "transition_only": bool(transition_only),
                    "request_attempted": attempted,
                    "query_node": res["query_nodes"][bi],
                    "cap_exhausted": cap,
                    "halt_at": halted,
                    "queried": bool(res["queried"][bi]) if isinstance(res["queried"], list) else bool(res["queried"][bi].item()),
                    "min_match": float(res["min_match"][bi].item()),
                }
            )
    fam_rate = sum(all(v) for v in family_ok.values()) / max(1, len(family_ok))
    family_depth = defaultdict(dict)
    for row in out_rows:
        family_depth[row["depth"]].setdefault(row["family_id"], []).append(row["correct"])
    depth_families = {str(d): {"correct": sum(all(v) for v in fs.values()), "total":len(fs)}
                      for d, fs in family_depth.items()}
    return {
        "case_rate": sum(r["correct"] for r in out_rows) / max(1, len(out_rows)),
        "family_rate": fam_rate,
        "per_depth": {str(k): {"correct": v[0], "total": v[1]} for k, v in sorted(per_depth.items())},
        "first_wrong_histogram": dict(sorted(first_wrong.items())),
        "depth_families": depth_families,
        "premature_stop_rate": sum(r["halt_at"] >= 0 and r["halt_at"] < r["depth"] for r in out_rows if r["condition"]=="complete") / max(1,sum(r["condition"]=="complete" for r in out_rows)),
        "false_abstention_rate": sum(r["predicted_op"]=="ABSTAIN" for r in out_rows if r["expected_op"]=="ANSWER") / max(1,sum(r["expected_op"]=="ANSWER" for r in out_rows)),
        "rows": out_rows,
        "n_families": len(family_ok),
        "n_cases": len(out_rows),
    }


def depth_gate(panel, depths, threshold=0.90, min_families=64):
    table = panel.get("depth_families", {})
    return all(str(d) in table and table[str(d)]["total"] >= min_families
               and table[str(d)]["correct"] / table[str(d)]["total"] > threshold for d in depths)


def evaluate_reader(model, items, *, demo=False, device="cpu", batch_size=16):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rows = []
    for it in items:
        demo_prompt = it.get("demo_prompt", "") if demo else ""
        text = (demo_prompt + "\n" + it["public_prompt"]) if demo and demo_prompt else it["public_prompt"]
        ext = model.extract_graph_from_text([text], demo_lengths=[len((demo_prompt + "\n").encode("utf-8")) if demo_prompt else 0])
        ex = ext[0] if ext else {"rows": [], "query": None, "valid": False}
        pred_rows = ex.get("rows", [])
        pred_q = ex.get("query")
        truth_rows = set(tuple(x) for x in it.get("semantic_rows", it.get("rows", [])))
        pred_set = set(tuple(x) for x in pred_rows)
        entity_ok = pred_set == truth_rows
        query_ok = pred_q == it.get("query")
        graph_ok = entity_ok and query_ok and bool(ex.get("valid", False))
        rows.append(
            {
                "world_id": it["world_id"],
                "family_id": it["family_id"],
                "depth": it["depth"],
                "grammar": it.get("grammar"),
                "entity_ok": bool(entity_ok),
                "query_ok": bool(query_ok),
                "graph_ok": bool(graph_ok),
                "valid": bool(ex.get("valid", False)),
                "predicted_rows": pred_rows,
                "predicted_query": pred_q,
                "expected_rows": sorted(truth_rows),
                "expected_query": it.get("query"),
            }
        )
    fam = defaultdict(list)
    for r in rows:
        fam[r["world_id"].split("-a")[0] if "-a" in r["world_id"] else r["world_id"]].append(r["graph_ok"])
    # family grouping by family_id not present in rows; approximate by world prefix
    # Better: use items alignment
    fam_ok = {}
    for it, r in zip(items, rows):
        fam_ok.setdefault(it["family_id"], []).append(r["graph_ok"])
    family_rate = sum(all(v) for v in fam_ok.values()) / max(1, len(fam_ok))
    return {
        "entity_rate": sum(r["entity_ok"] for r in rows) / max(1, len(rows)),
        "query_rate": sum(r["query_ok"] for r in rows) / max(1, len(rows)),
        "graph_rate": sum(r["graph_ok"] for r in rows) / max(1, len(rows)),
        "family_rate": family_rate,
        "n_cases": len(rows),
        "n_families": len(fam_ok),
        "rows": rows,
    }


@torch.no_grad()
def evaluate_voi(model, costs, reliabilities, *, device="cpu"):
    """Enumerate every hidden value and observation; score actual policy utility."""
    from experiments.avendi_y7.tasks import observation_kernel
    model.eval().to(device)
    rows = []
    for c in costs:
        for r in reliabilities:
            oracle = voi_enumeration(c, r)
            al, direct = model(float(c), float(r))
            action = int(al.argmax(-1).item())
            direct_choice = int(direct.argmax(-1).item())
            kernel = observation_kernel(float(r), states=3)
            post = []
            for obs in range(3):
                vec = F.one_hot(torch.tensor([obs], device=device), 3).float()
                _, logits = model(float(c), float(r), vec)
                post.append(int(logits.argmax(-1).item()))
            query_accuracy = sum(float(kernel[h, o]) / 3.0 for h in range(3) for o in range(3) if post[o] == h)
            value = (1.0/3.0, query_accuracy - float(c), 1.0/3.0)[action]
            rows.append({
                "cost": float(c), "reliability": float(r),
                "oracle_action": oracle["optimal_action"],
                "predicted_action": ["ANSWER", "QUERY", "ABSTAIN"][action],
                "action_correct": abs(value - float(oracle["optimal_value"])) <= 1e-8,
                "oracle_value": float(oracle["optimal_value"]),
                "realized_expected_utility": value,
                "regret": float(oracle["optimal_value"]) - value,
                "direct_choice": direct_choice, "observation_choices": post,
                "post_query_accuracy": query_accuracy,
            })
    mean = lambda key: sum(float(x[key]) for x in rows) / max(1, len(rows))
    useful = [x for x in rows if x["reliability"] == 1.0]
    positive = [x for x in rows if x["oracle_value"] > 1.0/3.0 + 1e-8]
    return {"action_rate": mean("action_correct"), "mean_regret": mean("regret"),
            "utility": mean("realized_expected_utility"),
            "positive_value_gain": sum(x["realized_expected_utility"] - 1.0/3.0 for x in positive) / max(1, len(positive)),
            "noiseless_post_query": min((x["post_query_accuracy"] for x in useful), default=0.0),
            "rows": rows, "n": len(rows)}


@torch.no_grad()
def state_reset_diagnostics(model, cases, *, device="cpu", max_steps=12):
    model.eval().to(device)
    rows = []
    for c in cases:
        d = int(c["depth"])
        mem = model.memory.blank_state(1, torch.device(device))
        def run(overrides=None):
            return model.forward_rollout([c["rows"]], [c["query"]], mem, [0.0], [False],
                                         max_steps=d, state_overrides=overrides, halt_mode="never")
        free = run()
        native = free["native_states"]
        free_path = [IDX_TO_ENT[int(x.item())] for x in free["trajectory"]]
        free_final = IDX_TO_ENT[int(free["final_logits"][0].argmax().item())]
        first = next((i for i,(a,b) in enumerate(zip(free_path+[free_final], c["trajectory"])) if a != b), None)
        forks = []
        for fork in c["forks"]:
            h, kind = int(fork["hop"]), fork["kind"]
            entity = fork.get("entity")
            patch = None if kind == "untouched" else native[h][0] if kind == "self" else entity
            result = run({(0,h): patch} if patch is not None else None)
            final = IDX_TO_ENT[int(result["final_logits"][0].argmax().item())]
            path = [IDX_TO_ENT[int(x.item())] for x in result["trajectory"]]
            same = path == free_path and final == free_final
            expected = None
            next_expected = None
            if kind in ("true", "alternative"):
                walk = walk_functional_graph(c["rows"], entity)
                if walk["steps"] != d-h:
                    raise ValueError("donor suffix has wrong remaining depth")
                expected = walk["answer"]
                next_expected = walk["path"][1]
            next_actual = path[h+1] if h+1 < len(path) else final
            forks.append({"hop": h, "kind": kind, "injected": entity, "final": final,
                          "expected": expected, "suffix_correct": final == expected if expected else None,
                          "next_correct": next_actual == next_expected if next_expected else None,
                          "identical_to_free": same})
        rows.append({"case_id":c["case_id"],"depth":d,"first_wrong_hop":first,
                     "free_traj":free_path,"free_final":free_final,"gold":c["gold"],"forks":forks})
    selfs = [f for r in rows for f in r["forks"] if f["kind"] in ("untouched","self")]
    true = [f for r in rows for f in r["forks"] if f["kind"]=="true"]
    wrong = [f for r in rows for f in r["forks"] if f["kind"]=="alternative"]
    rescue = [f for r in rows if r["free_final"] != r["gold"] for f in r["forks"]
              if f["kind"]=="true" and f["hop"]==r["first_wrong_hop"]]
    return {"cases":rows,"n":len(rows),"self_parity":all(f["identical_to_free"] for f in selfs),
            "true_next_rate":sum(bool(f["next_correct"]) for f in true)/max(1,len(true)),
            "alternative_suffix_rate":sum(bool(f["suffix_correct"]) for f in wrong)/max(1,len(wrong)),
            "rescue_n":len(rescue),"rescue_rate":sum(bool(f["suffix_correct"]) for f in rescue)/max(1,len(rescue))}


def suffix_twin_diagnostics(model, twins, *, reader=None, device="cpu"):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rows = []
    for t in twins:
        for parse_mode in (("oracle", "learned") if reader is not None else ("oracle",)):
            if parse_mode == "oracle":
                rows_a = t["original_rows"]
                rows_b = t["changed_rows"]
                rows_c = t["distractor_rows"]
            else:
                parsed = reader.extract_graph_from_text([t["original_prompt"], t["changed_prompt"], t["distractor_prompt"]])
                if any(not x.get("valid") or x.get("query") != t["query"] for x in parsed):
                    rows.append({"pair_id": t["pair_id"], "parse_mode": "learned", "original_correct": False,
                                 "changed_correct": False, "distractor_invariant": False, "parse_failed": True})
                    continue
                rows_a, rows_b, rows_c = [x["rows"] for x in parsed]
            mem = model.memory.blank_state(1, dev)
            def run(rows):
                r = model.forward_rollout([rows], [t["query"]], mem, [0.0], [False], max_steps=t["depth"], halt_mode="never")
                return IDX_TO_ENT[int(r["final_logits"][0].argmax(-1).item())], r
            a_ans, ra = run(rows_a)
            b_ans, rb = run(rows_b)
            c_ans, rc = run(rows_c)
            # shared state injection
            shared = t["shared_prefix"][-1] if t["shared_prefix"] else t["query"]
            res_a2 = model.forward_rollout([rows_a], [t["query"]], mem, [0.0], [False], max_steps=t["depth"], state_overrides={(0, len(t["shared_prefix"]) - 1): shared}, halt_mode="never")
            res_b2 = model.forward_rollout([rows_b], [t["query"]], mem, [0.0], [False], max_steps=t["depth"], state_overrides={(0, len(t["shared_prefix"]) - 1): shared}, halt_mode="never")
            rows.append(
                {
                    "pair_id": t["pair_id"],
                    "parse_mode": parse_mode,
                    "original_answer": a_ans,
                    "changed_answer": b_ans,
                    "distractor_answer": c_ans,
                    "expected_original": t["original_answer"],
                    "expected_changed": t["changed_answer"],
                    "original_correct": bool(a_ans == t["original_answer"]),
                    "changed_correct": bool(b_ans == t["changed_answer"]),
                    "distractor_invariant": bool(c_ans == b_ans),
                    "shared_state_original": IDX_TO_ENT[int(res_a2["final_logits"][0].argmax(-1).item())],
                    "shared_state_changed": IDX_TO_ENT[int(res_b2["final_logits"][0].argmax(-1).item())],
                }
            )
    total = len(rows)
    both = sum(1 for r in rows if r["original_correct"] and r["changed_correct"]) / max(1, total)
    distractor_inv = sum(1 for r in rows if r["distractor_invariant"]) / max(1, total)
    return {"rows": rows, "pairs": len(twins), "both_correct_rate": both, "distractor_invariance": distractor_inv}


def historical_byte_diagnostics(model, fixtures, *, device="cpu"):
    # model: AvendiY4ByteModel; fixtures list of prompts with expected answer bytes.
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rows = []
    for f in fixtures:
        prompt = f["prompt"]
        expected = f["expected"]
        # free decode via model (greedy)
        ids = list(__import__("anra_v5.elendril.representation", fromlist=["UTF8"]).UTF8.frame(prompt, "").ids)
        # teacher-forced logprob
        # placeholder: use model forward_tokens
        with torch.no_grad():
            logits, _, _ = model.forward_tokens(torch.tensor([ids], device=dev, dtype=torch.long))
        rows.append({"prompt": prompt, "expected": expected, "logits_shape": list(logits.shape)})
    return {"rows": rows, "n": len(rows), "blocked": False}


def evaluate_monolithic(model, episodes, *, device="cpu"):
    # placeholder exact-match for byte models not wired to graph episodes
    return {"case_rate": 0.0, "n": len(episodes), "note": "monolithic byte evaluation requires byte prompts"}


def evaluate_unified(model, episodes, *, device="cpu"):
    return {"case_rate": 0.0, "n": len(episodes), "note": "unified evaluation delegates to executor+reader"}


def evaluate_continual(reader, old_items, new_items, *, device="cpu"):
    from experiments.avendi_y7.models import reader_loss_y7
    return {"old_rate": 0.0, "new_rate": 0.0, "n_old": len(old_items), "n_new": len(new_items)}
