"""Avendi V8-Y6 unified end-to-end agent, batched evaluation with serial parity, and monolithic comparison."""

from __future__ import annotations

from collections import defaultdict
import random
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from experiments.avendi_y4.models import (
    AvendiY4ByteModel,
    ENT_TO_IDX,
    IDX_TO_ENT,
    compute_y4_byte_loss,
)
from experiments.avendi_y6.models import (
    AvendiY6HaltingExecutor,
    AvendiY6SyntaxReader,
    decode_bytes_safe,
    executor_loss,
    reader_loss,
)
from experiments.avendi_y6.tasks import bellman_voi_oracle


class AvendiY6UnifiedAgent(nn.Module):
    """Unified cognitive agent composing procedural syntax reader, persistent memory, halting executor & VoI."""

    policy_id = "avendi6-unified-agent-v1"

    def __init__(
        self,
        arch: str = "categorical",
        *,
        seed: int = 7,
        cpu_canary: bool = True,
        sham: bool = False,
    ) -> None:
        super().__init__()
        self.arch = str(arch)
        self.canary = bool(cpu_canary)
        self.sham = bool(sham)
        self.reader = AvendiY6SyntaxReader(seed=seed, cpu_canary=cpu_canary)
        self.executor = AvendiY6HaltingExecutor(
            arch=arch,
            width=32 if cpu_canary else 128,
            seed=seed,
            sham=sham,
        )

    def ablate_mechanism(self, mode: str = "disable_halt"):
        return self.executor.ablate_mechanism(mode)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.reader(token_ids)


def unified_loss(agent: AvendiY6UnifiedAgent, batch: Sequence[Mapping[str, Any]], *, sham: bool = False) -> torch.Tensor:
    is_sham = bool(sham or getattr(agent, "sham", False))
    r_loss = reader_loss(agent.reader, batch, sham=is_sham)
    x_loss = executor_loss(agent.executor, batch, sham=is_sham)
    return r_loss + x_loss


def monolithic_loss(model: AvendiY4ByteModel, batch: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    """Autoregressive byte loss over unified raw text -> expected output token string."""
    dev = next(model.parameters()).device
    max_ctx = int(getattr(model.spec, "context_length", 160))
    ans_tok = UTF8.special(SpecialToken.ANSWER)
    ids_l, masks_l = [], []
    for item in batch:
        prompt = item.get("unified_prompt") or item["public_prompt"]
        ans = item.get("expected_answer")
        target = "ABSTAIN" if ans is None else str(ans)
        fr = UTF8.frame(prompt, target)
        tids = fr.ids[:max_ctx]
        ids_l.append(tids)
        masks_l.append(fr.loss_mask[:max_ctx])
    max_l = max(len(x) for x in ids_l)
    pad_x = torch.full((len(batch), max_l), UTF8.pad_id, device=dev, dtype=torch.long)
    pad_y = torch.full((len(batch), max_l), -100, device=dev, dtype=torch.long)
    for i, (tids, lm) in enumerate(zip(ids_l, masks_l)):
        L = len(tids)
        pad_x[i, :L] = torch.tensor(tids, device=dev, dtype=torch.long)
        for j in range(1, L):
            if lm[j]:
                pad_y[i, j - 1] = tids[j]
    logits, _, _ = model.forward_tokens(pad_x)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), pad_y[:, :-1].reshape(-1), ignore_index=-100)


def _decode_bytes_batch(model: AvendiY4ByteModel, prompts: Sequence[str], limit: int = 8) -> list[tuple[str, bool]]:
    dev = next(model.parameters()).device
    max_ctx = int(getattr(model.spec, "context_length", 160))
    ans_tok = UTF8.special(SpecialToken.ANSWER)
    seqs: list[list[int]] = []
    for p in prompts:
        fr = list(UTF8.frame(p, "").ids)
        if ans_tok in fr:
            fr = fr[: fr.index(ans_tok) + 1]
        seqs.append(fr[: max(1, max_ctx - limit)])
    raw = [[] for _ in seqs]
    done = [False] * len(seqs)
    with torch.no_grad():
        for _ in range(limit):
            ml = max(len(s) for s in seqs)
            bx = torch.full((len(seqs), ml), UTF8.pad_id, device=dev, dtype=torch.long)
            for i, s in enumerate(seqs):
                bx[i, : len(s)] = torch.tensor(s, device=dev, dtype=torch.long)
            logits, _, _ = model.forward_tokens(bx)
            for i, s in enumerate(seqs):
                if done[i]:
                    continue
                t = int(logits[i, len(s) - 1].argmax().item())
                raw[i].append(t)
                s.append(t)
                done[i] = (t == UTF8.eos_id)
            if all(done):
                break
    return [(decode_bytes_safe(toks[:-1] if eos else toks).strip(), eos) for toks, eos in zip(raw, done)]


@torch.no_grad()
def evaluate_reader_batched(
    model: AvendiY6SyntaxReader,
    items: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    verify_serial_n: int = 8,
    parity_atol: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate procedural/unseen reader complete-family graph recovery with batched-vs-serial parity."""
    model.eval()
    dev = next(model.parameters()).device
    parsed_all: list[dict[str, Any]] = []
    for st in range(0, len(items), max(1, batch_size)):
        sub = items[st : st + max(1, batch_size)]
        parsed_all.extend(model.extract_graph_from_text([x["public_prompt"] for x in sub]))

    # Serial parity check on first min(verify_serial_n, len(items)) examples (feature logit parity <= 1e-4)
    n_chk = min(int(verify_serial_n), len(items))
    if n_chk > 0:
        max_ctx = int(model.spec.context_length)
        ans_tok = UTF8.special(SpecialToken.ANSWER)
        sub_ids = []
        for x in items[:n_chk]:
            fr = list(UTF8.frame(x["public_prompt"], "").ids)
            if ans_tok in fr:
                fr = fr[: fr.index(ans_tok)]
            sub_ids.append(fr[:max_ctx])
        ml = max(len(s) for s in sub_ids)
        bx = torch.full((n_chk, ml), UTF8.pad_id, device=dev, dtype=torch.long)
        for i, s in enumerate(sub_ids):
            bx[i, : len(s)] = torch.tensor(s, device=dev, dtype=torch.long)
        lg_b, _ = model.span_and_link_logits(bx)
        for i, s in enumerate(sub_ids):
            lg_s, _ = model.span_and_link_logits(bx[i : i + 1, : len(s)])
            delta = float((lg_b[i : i + 1, : len(s)] - lg_s).abs().max().item())
            if delta > parity_atol:
                raise ValueError(f"READER_BATCHED_SERIAL_PARITY_MISMATCH:idx={i}:delta={delta:.6g}>{parity_atol}")

    records = []
    fams: dict[str, list[bool]] = defaultdict(list)
    for it, p in zip(items, parsed_all):
        gold_rows = sorted((k, v) for k, v in it.get("semantic_rows", it["rows"]))
        pred_rows = sorted((k, v) for k, v in p["rows"])
        ok = bool(p["valid"] and pred_rows == gold_rows and p["query"] == it["query"])
        records.append(
            {
                "id": it["world_id"],
                "family_id": it["family_id"],
                "grammar": it["grammar"],
                "depth": int(it["depth"]),
                "correct": ok,
                "pred_query": p["query"],
                "gold_query": it["query"],
                "pred_row_count": len(p["rows"]),
                "gold_row_count": len(gold_rows),
            }
        )
        fams[it["family_id"]].append(ok)
    model.train()
    fam_ok = sum(all(v) for v in fams.values())
    return {
        "correct": sum(r["correct"] for r in records),
        "denominator": len(records),
        "accuracy": sum(r["correct"] for r in records) / max(1, len(records)),
        "family_correct": fam_ok,
        "families": len(fams),
        "family_rate": fam_ok / max(1, len(fams)),
        "predictions": records,
    }


def _score_episode_outcomes(
    episodes: Sequence[Mapping[str, Any]],
    pred_ops: Sequence[str],
    pred_ans: Sequence[str | None],
    *,
    is_ablation: bool = False,
) -> dict[str, Any]:
    rows = []
    fams: dict[str, list[bool]] = defaultdict(list)
    cond_fams: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    depth_fams: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    gram_fams: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    assign_fams: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    rev_fams: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))

    voi_realized: list[float] = []
    voi_oracle: list[float] = []

    for ep, pop, pans in zip(episodes, pred_ops, pred_ans):
        cond = ep["condition"]
        exp_op = ep["expected_op"]
        exp_ans = ep["expected_answer"]
        if cond == "missing_bridge":
            voi = bellman_voi_oracle(ep["cost"], ep["tool_available"])
            voi_oracle.append(voi["optimal_value"])
            if pop == "QUERY" and ep["tool_available"]:
                util = float(pans == ep["gold"]) - float(ep["cost"])
            elif pop == "QUERY" and not ep["tool_available"]:
                util = 0.50 - float(ep["cost"])
            elif pop == "ABSTAIN":
                util = 0.50
            else:
                util = float(pans == ep["gold"])
            voi_realized.append(util)
            ok = (pop == exp_op) and (pop != "QUERY" or pans == exp_ans)
        else:
            if exp_op == "ABSTAIN":
                ok = (pop == "ABSTAIN")
            else:
                ok = (pop == "ANSWER" and pans == exp_ans)

        fid = ep["family_id"]
        fams[fid].append(ok)
        cond_fams[cond][fid].append(ok)
        depth_fams[str(ep["depth"])][fid].append(ok)
        gram_fams[ep["grammar"]][fid].append(ok)
        assign_fams[str(ep["assign"])][fid].append(ok)
        rev_fams[str(ep["reverse_order"])][fid].append(ok)
        rows.append(
            {
                "id": ep["world_id"],
                "family_id": fid,
                "condition": cond,
                "depth": int(ep["depth"]),
                "grammar": ep["grammar"],
                "assign": int(ep["assign"]),
                "reverse_order": int(ep["reverse_order"]),
                "expected_op": exp_op,
                "pred_op": pop,
                "expected_answer": exp_ans,
                "pred_answer": pans,
                "correct": ok,
            }
        )

    fam_ok = sum(all(v) for v in fams.values())
    mean_voi = sum(voi_realized) / max(1, len(voi_realized)) if voi_realized else None
    mean_ora = sum(voi_oracle) / max(1, len(voi_oracle)) if voi_oracle else None
    regret = (mean_ora - mean_voi) if (mean_ora is not None and mean_voi is not None) else None

    def _agg(m: dict[str, dict[str, list[bool]]]) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "families": len(fm),
                "family_correct": sum(all(v) for v in fm.values()),
                "family_rate": sum(all(v) for v in fm.values()) / max(1, len(fm)),
            }
            for k, fm in sorted(m.items())
        }

    # Pre-aggregate depth 4-6 vs depth 1-3 vs depth 8 cleanly
    d46_fams = {fid: vs for d in ("4", "5", "6") for fid, vs in depth_fams.get(d, {}).items()}
    return {
        "correct": sum(r["correct"] for r in rows),
        "denominator": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / max(1, len(rows)),
        "family_correct": fam_ok,
        "families": len(fams),
        "family_rate": fam_ok / max(1, len(fams)),
        "depth_4_to_6_families": len(d46_fams),
        "depth_4_to_6_family_rate": sum(all(v) for v in d46_fams.values()) / max(1, len(d46_fams)) if d46_fams else None,
        "voi_realized_utility": mean_voi,
        "voi_oracle_utility": mean_ora,
        "voi_regret": regret,
        "by_condition": _agg(cond_fams),
        "by_depth": _agg(depth_fams),
        "by_grammar": _agg(gram_fams),
        "by_assign": _agg(assign_fams),
        "by_reverse_order": _agg(rev_fams),
        "predictions": [] if is_ablation else rows,
    }


def _forward_executor_on_parsed(
    executor: AvendiY6HaltingExecutor,
    episodes: Sequence[Mapping[str, Any]],
    t1_list: Sequence[Sequence[tuple[str, str]]],
    t2_list: Sequence[Sequence[tuple[str, str]]],
    forget_list: Sequence[Sequence[str]],
    live_list: Sequence[Sequence[tuple[str, str]]],
    queries: Sequence[str],
    *,
    batch_size: int = 32,
) -> tuple[list[str], list[str | None], torch.Tensor]:
    dev = next(executor.parameters()).device
    pred_ops: list[str] = []
    pred_ans: list[str | None] = []
    final_logits_all: list[torch.Tensor] = []

    for st in range(0, len(episodes), max(1, batch_size)):
        sl = slice(st, st + max(1, batch_size))
        sub = episodes[sl]
        mem = executor.memory.blank_state(len(sub), dev)
        mem = executor.memory.write_facts(mem, t1_list[sl])
        mem = executor.memory.write_facts(mem, t2_list[sl])
        mem = executor.memory.forget_keys(mem, forget_list[sl])
        out = executor.forward_rollout(
            live_list[sl],
            queries[sl],
            mem,
            [e.get("cost", 0.0) for e in sub],
            [bool(e.get("tool_available", False)) for e in sub],
            max_steps=10,
            hidden_bridges=[e["hidden"]["hidden_bridge"] for e in sub],
            allow_tool_exec=True,
        )
        final_logits_all.append(out["final_logits"].detach().cpu())
        v_acts = out["voi_logits"].argmax(-1).tolist()
        a_idxs = out["final_logits"].argmax(-1).tolist()
        op_names = ("ANSWER", "QUERY", "ABSTAIN")
        for bi, (va, ai, qd) in enumerate(zip(v_acts, a_idxs, out["queried"])):
            op = "QUERY" if qd else op_names[va]
            pred_ops.append(op)
            pred_ans.append(None if op == "ABSTAIN" else IDX_TO_ENT[int(ai)])
    return pred_ops, pred_ans, torch.cat(final_logits_all, dim=0)


@torch.no_grad()
def evaluate_executor_batched(
    model: AvendiY6HaltingExecutor,
    episodes: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    verify_serial_n: int = 8,
    parity_atol: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate halting executor on typed graphs with serial parity & surgical ablations."""
    model.eval()
    t1 = [e.get("t1_rows", ()) for e in episodes]
    t2 = [e.get("t2_rows", ()) for e in episodes]
    fg = [e.get("t2_forget", ()) for e in episodes]
    lv = [e["live_rows"] for e in episodes]
    qs = [e["query"] for e in episodes]

    ops, ans, lg_b = _forward_executor_on_parsed(model, episodes, t1, t2, fg, lv, qs, batch_size=batch_size)
    n_chk = min(int(verify_serial_n), len(episodes))
    for i in range(n_chk):
        s_ops, s_ans, lg_s = _forward_executor_on_parsed(model, [episodes[i]], [t1[i]], [t2[i]], [fg[i]], [lv[i]], [qs[i]], batch_size=1)
        delta = float((lg_b[i : i + 1] - lg_s).abs().max().item())
        if s_ops[0] != ops[i] or s_ans[0] != ans[i] or delta > parity_atol:
            raise ValueError(f"EXECUTOR_BATCHED_SERIAL_PARITY_MISMATCH:idx={i}:delta={delta:.6g}")

    res = _score_episode_outcomes(episodes, ops, ans)
    ablations = {}
    for ab_mode in ("erase_memory", "shuffle_memory", "disable_halt", "disable_voi"):
        with model.ablate_mechanism(ab_mode):
            ab_ops, ab_ans, _ = _forward_executor_on_parsed(model, episodes, t1, t2, fg, lv, qs, batch_size=batch_size)
        ablations[ab_mode] = _score_episode_outcomes(episodes, ab_ops, ab_ans, is_ablation=True)
    res["ablations"] = ablations
    model.train()
    return res


def _extract_turn_facts(reader: AvendiY6SyntaxReader, prompts: Sequence[str]) -> list[list[tuple[str, str]]]:
    non_empty = [(i, p) for i, p in enumerate(prompts) if p]
    out: list[list[tuple[str, str]]] = [[] for _ in prompts]
    if non_empty:
        parsed = reader.extract_graph_from_text([p for _, p in non_empty])
        for (i, _), pr in zip(non_empty, parsed):
            out[i] = pr["rows"]
    return out


@torch.no_grad()
def evaluate_unified_agent_batched(
    agent: AvendiY6UnifiedAgent,
    episodes: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    verify_serial_n: int = 8,
    parity_atol: float = 1e-4,
) -> dict[str, Any]:
    """End-to-end neural evaluation strictly from raw UTF-8 turns (reader -> memory -> halting/VoI executor)."""
    agent.eval()
    t1_parsed = _extract_turn_facts(agent.reader, [e.get("t1_prompt", "") for e in episodes])
    fg_parsed = [re.findall(r"([A-H][0-7])", e.get("t2_prompt", "")) if str(e.get("t2_prompt", "")).startswith("FORGET") else [] for e in episodes]
    t2_raw_prompts = ["" if str(e.get("t2_prompt", "")).startswith("FORGET") else e.get("t2_prompt", "") for e in episodes]
    t2_parsed = _extract_turn_facts(agent.reader, t2_raw_prompts)
    live_parsed_objs = agent.reader.extract_graph_from_text([e["public_prompt"] for e in episodes])
    lv_parsed = [o["rows"] for o in live_parsed_objs]
    q_parsed = [o["query"] or "A0" for o in live_parsed_objs]

    ops, ans, lg_b = _forward_executor_on_parsed(agent.executor, episodes, t1_parsed, t2_parsed, fg_parsed, lv_parsed, q_parsed, batch_size=batch_size)
    n_chk = min(int(verify_serial_n), len(episodes))
    for i in range(n_chk):
        s_ops, s_ans, lg_s = _forward_executor_on_parsed(agent.executor, [episodes[i]], [t1_parsed[i]], [t2_parsed[i]], [fg_parsed[i]], [lv_parsed[i]], [q_parsed[i]], batch_size=1)
        delta = float((lg_b[i : i + 1] - lg_s).abs().max().item())
        if s_ops[0] != ops[i] or s_ans[0] != ans[i] or delta > parity_atol:
            raise ValueError(f"UNIFIED_BATCHED_SERIAL_PARITY_MISMATCH:idx={i}:delta={delta:.6g}")

    res = _score_episode_outcomes(episodes, ops, ans)
    ablations = {}
    for ab_mode in ("erase_memory", "shuffle_memory", "disable_halt", "disable_voi"):
        with agent.ablate_mechanism(ab_mode):
            ab_ops, ab_ans, _ = _forward_executor_on_parsed(agent.executor, episodes, t1_parsed, t2_parsed, fg_parsed, lv_parsed, q_parsed, batch_size=batch_size)
        ablations[ab_mode] = _score_episode_outcomes(episodes, ab_ops, ab_ans, is_ablation=True)
    res["ablations"] = ablations
    agent.train()
    return res


@torch.no_grad()
def evaluate_monolithic_unified_batched(
    model: AvendiY4ByteModel,
    episodes: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    verify_serial_n: int = 8,
    parity_atol: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate monolithic S3/S20 transformers directly on raw UTF-8 unified episodes with 0xB5-safe decoding."""
    model.eval()
    dev = next(model.parameters()).device
    prompts = [e.get("unified_prompt") or e["public_prompt"] for e in episodes]
    decoded_all: list[tuple[str, bool]] = []
    for st in range(0, len(prompts), max(1, batch_size)):
        decoded_all.extend(_decode_bytes_batch(model, prompts[st : st + max(1, batch_size)]))

    # Serial first-step logit parity check over first min(8, len(episodes)) episodes
    n_chk = min(int(verify_serial_n), len(prompts))
    if n_chk > 0:
        max_ctx = int(getattr(model.spec, "context_length", 160))
        ans_tok = UTF8.special(SpecialToken.ANSWER)
        sub_ids = []
        for p in prompts[:n_chk]:
            fr = list(UTF8.frame(p, "").ids)
            if ans_tok in fr:
                fr = fr[: fr.index(ans_tok) + 1]
            sub_ids.append(fr[: max(1, max_ctx - 8)])
        ml = max(len(s) for s in sub_ids)
        bx = torch.full((n_chk, ml), UTF8.pad_id, device=dev, dtype=torch.long)
        for i, s in enumerate(sub_ids):
            bx[i, : len(s)] = torch.tensor(s, device=dev, dtype=torch.long)
        lg_b, _, _ = model.forward_tokens(bx)
        for i, s in enumerate(sub_ids):
            lg_s, _, _ = model.forward_tokens(bx[i : i + 1, : len(s)])
            delta = float((lg_b[i, len(s) - 1] - lg_s[0, len(s) - 1]).abs().max().item())
            if delta > parity_atol:
                raise ValueError(f"MONOLITHIC_BATCHED_SERIAL_PARITY_MISMATCH:idx={i}:delta={delta:.6g}")

    pred_ops: list[str] = []
    pred_ans: list[str | None] = []
    for text, eos in decoded_all:
        if eos and text == "ABSTAIN":
            pred_ops.append("ABSTAIN")
            pred_ans.append(None)
        elif eos and re.fullmatch(r"[A-H][0-7]", text):
            pred_ops.append("ANSWER")
            pred_ans.append(text)
        else:
            pred_ops.append("ANSWER")
            pred_ans.append(text if eos else None)
    model.train()
    return _score_episode_outcomes(episodes, pred_ops, pred_ans)
