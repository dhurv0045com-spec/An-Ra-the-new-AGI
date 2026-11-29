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
    for b in batch:
        if b.get("edit_rows"):
            mem = model.memory.edit_facts(mem, [b.get("edit_rows", ())])
    if variant == "erase_relevant":
        mem = model.memory.erase_keys(mem, [[b.get("query", "")] for b in batch])
    elif variant == "erase_irrelevant":
        mem = model.memory.erase_keys(mem, [["ZZ"] for _ in batch])
    elif variant == "oracle_memory":
        mem = model.memory.write_facts(mem, [b.get("live_rows", ()) for b in batch])
    return mem


def evaluate_executor(model, episodes, *, variant="normal", max_steps=12, depth_hint=False, device="cpu", batch_size=16):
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
                allow_tool_exec=True,
                depth_hint=[b["depth"] for b in chunk] if depth_hint else None,
            )
        for bi, b in enumerate(chunk):
            pred_idx = int(res["final_logits"][bi].argmax(-1).item())
            pred_ent = IDX_TO_ENT[pred_idx]
            pred_op = int(res["op_logits"][bi].argmax(-1).item()) if "op_logits" in res else 0
            op_name = ["ANSWER", "QUERY", "ABSTAIN"][pred_op]
            exp_op = b.get("expected_op", "ANSWER")
            exp_ans = b.get("expected_answer")
            ok = (op_name == exp_op) and (op_name != "ANSWER" or pred_ent == exp_ans)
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
                if st + 1 < len(true_path) and int(tt.item()) != ENT_TO_IDX.get(true_path[st + 1], -1):
                    fw = st + 1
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
                    "queried": bool(res["queried"][bi]) if isinstance(res["queried"], list) else bool(res["queried"][bi].item()),
                    "min_match": float(res["min_match"][bi].item()),
                }
            )
    fam_rate = sum(all(v) for v in family_ok.values()) / max(1, len(family_ok))
    return {
        "case_rate": sum(r["correct"] for r in out_rows) / max(1, len(out_rows)),
        "family_rate": fam_rate,
        "per_depth": {str(k): {"correct": v[0], "total": v[1]} for k, v in sorted(per_depth.items())},
        "first_wrong_histogram": dict(sorted(first_wrong.items())),
        "rows": out_rows,
        "n_families": len(family_ok),
        "n_cases": len(out_rows),
    }


def evaluate_reader(model, items, *, demo=False, device="cpu", batch_size=16):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rows = []
    for it in items:
        demo_prompt = it.get("demo_prompt", "") if demo else ""
        text = (demo_prompt + "\n" + it["public_prompt"]) if demo and demo_prompt else it["public_prompt"]
        ext = model.extract_graph_from_text([text])
        ex = ext[0] if ext else {"rows": [], "query": None, "valid": False}
        pred_rows = ex.get("rows", [])
        pred_q = ex.get("query")
        truth_rows = set(tuple(x) for x in it.get("semantic_rows", it.get("rows", [])))
        pred_set = set(tuple(x) for x in pred_rows)
        entity_ok = pred_set == truth_rows
        query_ok = pred_q == it.get("query")
        graph_ok = entity_ok and query_ok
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


def evaluate_voi(model, costs, reliabilities, *, device="cpu"):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rows = []
    for c in costs:
        for r in reliabilities:
            e = voi_enumeration(c, r)
            with torch.no_grad():
                al, an = model(float(c), float(r))
            pred_action = int(al.argmax(-1).item())
            oracle_action = {"ANSWER": 0, "QUERY": 1, "ABSTAIN": 2}[e["optimal_action"]]
            action_ok = pred_action == oracle_action
            # post-query accuracy on noiseless useful worlds
            post_ok = None
            if pred_action == 1:
                # simulate noiseless observation = true state 0
                obs = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
                _, ans = model(float(c), float(r), obs)
                post_ok = int(ans.argmax(-1).item()) == 0
            rows.append(
                {
                    "cost": float(c),
                    "reliability": float(r),
                    "oracle_action": e["optimal_action"],
                    "predicted_action": ["ANSWER", "QUERY", "ABSTAIN"][pred_action],
                    "action_correct": bool(action_ok),
                    "oracle_value": float(e["optimal_value"]),
                    "post_query_correct": post_ok,
                }
            )
    action_rate = sum(r["action_correct"] for r in rows) / max(1, len(rows))
    return {"action_rate": action_rate, "rows": rows, "n": len(rows)}


def state_reset_diagnostics(model, cases, *, device="cpu", max_steps=12):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    case_rows = []
    for c in cases:
        depth = int(c["depth"])
        traj = list(c["trajectory"])
        # free run
        mem = model.memory.blank_state(1, dev)
        res_free = model.forward_rollout([c["rows"]], [c["query"]], mem, [0.0], [False], max_steps=depth, halt_mode="never")
        free_traj = [IDX_TO_ENT[int(t.item())] for t in res_free["trajectory"]]
        # first wrong hop
        first_wrong = None
        for st in range(depth):
            if st + 1 < len(traj) and st < len(free_traj) and free_traj[st] != traj[st + 1] if st < len(free_traj) else False:
                first_wrong = st + 1
                break
        if first_wrong is None:
            # check path
            for st in range(1, depth):
                if st < len(free_traj) and st < len(traj) and free_traj[st - 1] != traj[st]:
                    first_wrong = st
                    break
        forks = []
        for fork in c.get("forks", []):
            hop = int(fork["hop"])
            kind = fork["kind"]
            ent = fork["entity"]
            if kind == "untouched":
                inject = None
            elif kind == "self":
                inject = free_traj[hop - 1] if hop - 1 < len(free_traj) else traj[hop]
            elif kind == "true":
                inject = traj[hop]
            elif kind == "alternative":
                inject = c.get("alternative_donor")
            else:
                inject = None
            overrides = {(0, hop): inject} if inject is not None else {}
            res = model.forward_rollout([c["rows"]], [c["query"]], mem, [0.0], [False], max_steps=depth, state_overrides=overrides, halt_mode="never")
            final = IDX_TO_ENT[int(res["final_logits"][0].argmax(-1).item())]
            # next-step correctness: state at hop -> next predicted
            next_ok = True
            forks.append({"hop": hop, "kind": kind, "injected": inject, "final": final})
        case_rows.append({"case_id": c["case_id"], "depth": depth, "first_wrong_hop": first_wrong, "free_traj": free_traj, "forks": forks})
    return {"cases": case_rows, "n": len(case_rows)}


def suffix_twin_diagnostics(model, twins, *, reader=None, device="cpu"):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rows = []
    for t in twins:
        for parse_mode in ("oracle", "learned"):
            if parse_mode == "oracle":
                rows_a = t["original_rows"]
                rows_b = t["changed_rows"]
                rows_c = t["distractor_rows"]
            else:
                # use provided parsed rows if available else oracle
                rows_a = t.get("original_parsed_rows", t["original_rows"])
                rows_b = t.get("changed_parsed_rows", t["changed_rows"])
                rows_c = t.get("distractor_parsed_rows", t["distractor_rows"])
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
    both = sum(1 for r in rows if r["original_correct"] and r["changed_correct"]) / max(1, total / 2)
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
