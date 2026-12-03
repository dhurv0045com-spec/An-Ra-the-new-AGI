"""Y8 staged architecture screen, 2x2x2 learning factorial, and scaling worker.

This module deliberately exposes one independently launchable job at a time.  It
uses the frozen Y7 executor as the historical reference and records development
predictions as rows that can be rescored without loading this worker.

Example::

    python -m experiments.avendi_y8.scale --mode screen --output runs/y8 --device cpu --seed 7 --arm categorical --updates 4 --families 8

CPU/small flags are engineering canaries.  Full jobs should be launched by the
owner on the intended accelerator with fixed updates or a predeclared time cap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.avendi_y6.models import AvendiY6HaltingExecutor
from experiments.avendi_y7.models import AvendiY7Executor, executor_loss_y7, transition_loss_y7
from experiments.avendi_y7.tasks import build_executor_episodes, walk_functional_graph
from experiments.avendi_y4.models import ENT_TO_IDX


ARCHITECTURES = ("categorical", "continuous", "dense", "multihead", "transformer", "hybrid")
SCREEN_CANDIDATES = ARCHITECTURES
FACTORS = {
    "data": ("fixed", "fresh"),
    "algorithm": ("answer_only", "structured"),
    "architecture": ("categorical", "continuous"),
}


class MultiHeadExecutor(AvendiY7Executor):
    """Categorical executor with independent query-key attention heads."""
    def __init__(self, width: int = 128, *, seed: int = 7):
        super().__init__(arch="categorical", width=width, seed=seed)
        # Existing projections are shared across heads; head-specific diagonal
        # gains make the relation matcher genuinely multi-view without unused weights.
        self.head_gain = nn.Parameter(1.0 + 0.05 * torch.randn(4, width))

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        cur_e = self._state_emb(cur)
        q = self.q_proj(cur_e).float().unsqueeze(1)
        all_emb = self.emb.weight[: self.vocab_size].float()
        ke = torch.matmul(edge_k.float(), all_emb)
        k = self.k_proj(ke.to(self.k_proj.weight.dtype)).float()
        if edge_k.shape[1] == 0:
            return cur, torch.full((cur.shape[0],), -10.0, device=cur.device), self._to_logits(cur)
        # Different learned feature subspaces independently vote on edge match.
        width = q.shape[-1]
        head_logits = []
        for gain in self.head_gain:
            score = torch.bmm((q * gain).float(), (k * gain).transpose(1, 2)).squeeze(1) / (width ** .5)
            head_logits.append(score)
        scores = torch.stack(head_logits, dim=0).mean(0)
        scores = scores.masked_fill(~edge_mask, -1e9)
        has = edge_mask.any(-1)
        max_match = torch.where(has, scores.max(-1).values, torch.full_like(scores[:, 0] if scores.shape[1] else has.float(), -10.0)).clamp(-20, 20)
        attn = F.softmax(scores.float(), dim=-1) * edge_mask.float()
        attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
        nxt = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
        return nxt, max_match, self._to_logits(nxt)


class HybridExecutor(AvendiY7Executor):
    """Dense transition plus a recurrent correction path."""
    def __init__(self, width: int = 128, *, seed: int = 7):
        super().__init__(arch="dense", width=width, seed=seed)
        self.correction = nn.GRUCell(width, width)

    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        nxt, match, _ = super()._step(cur, edge_k, edge_v_oh, edge_mask)
        if edge_k.shape[1] == 0:
            return nxt, match, self._to_logits(nxt)
        current = cur if self.arch != "categorical" else torch.matmul(cur, self.emb.weight[:self.vocab_size])
        proposal = nxt if nxt.shape[-1] == self.width else torch.matmul(nxt, self.emb.weight[:self.vocab_size])
        corrected = self.correction(proposal, current)
        logits = self.out_head(corrected).float()
        return corrected, match, logits


class TransformerReference(nn.Module):
    """Conventional 20M-class encoder over the same public relational facts."""
    def __init__(self, width: int = 512, layers: int = 6, heads: int = 8, max_tokens: int = 160):
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(80, width)
        self.pos = nn.Embedding(max_tokens, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(ENT_TO_IDX))

    def forward(self, ids, mask):
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.embed(ids) + self.pos(pos)
        h = self.encoder(h, src_key_padding_mask=~mask)
        return self.head(self.norm(h[:, 0]))


def model_factory(arm: str, *, width: int = 96, seed: int = 7, size: str = "small") -> nn.Module:
    if arm == "categorical":
        return AvendiY7Executor("categorical", width, seed=seed)
    if arm == "continuous":
        return AvendiY7Executor("continuous", width, seed=seed)
    if arm == "dense":
        return AvendiY7Executor("dense", width, seed=seed)
    if arm == "multihead":
        return MultiHeadExecutor(width, seed=seed)
    if arm == "hybrid":
        return HybridExecutor(width, seed=seed)
    if arm == "transformer":
        if size == "large":
            return TransformerReference(512, 6, 8)
        return TransformerReference(128, 2, 4)
    raise ValueError(f"unknown architecture: {arm}")


def parameter_count(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if not trainable_only or p.requires_grad)


def width_for_parameter_target(arm: str, target: int = 20_000_000, *, seed: int = 7) -> tuple[int, int]:
    """Find the closest positive width; reject candidates outside 19–21M."""
    if arm == "transformer":
        n = parameter_count(model_factory(arm, size="large"))
        if not 19_000_000 <= n <= 21_000_000:
            raise ValueError(f"transformer reference has {n} parameters, outside 19–21M")
        return 512, n
    # Executor shapes are quadratic plus linear in width. Estimate the curve
    # from two modest instances, then verify only the nearest candidate widths.
    n256 = parameter_count(model_factory(arm, width=256, seed=seed))
    n512 = parameter_count(model_factory(arm, width=512, seed=seed))
    quadratic = (n512 - n256) / (512**2 - 256**2)
    linear = (n256 - quadratic * 256**2) / 256
    estimate = int(max(8, (-linear + (linear**2 + 4 * quadratic * target) ** .5) / (2 * quadratic)))
    near = range(max(8, estimate - 4), estimate + 6)
    options = [(w, parameter_count(model_factory(arm, width=w, seed=seed))) for w in near]
    width, count = min(options, key=lambda x: abs(x[1] - target))
    if not 19_000_000 <= count <= 21_000_000:
        raise ValueError(f"{arm} has no tested width in 19–21M (closest {width}: {count})")
    return width, count


def jobs(mode: str) -> list[dict[str, Any]]:
    """Return immutable one-launch job specs for the owner scheduler."""
    if mode == "screen":
        return [dict(mode=mode, arm=a, seed=s, split="dev", size="small") for s in (7, 19, 41) for a in SCREEN_CANDIDATES]
    if mode == "factorial":
        out = []
        for d in FACTORS["data"]:
            for a in FACTORS["algorithm"]:
                for arch in FACTORS["architecture"]:
                    for seed in (7, 19, 41):
                        out.append(dict(mode=mode, arm=f"data={d},algorithm={a},architecture={arch}", data=d, algorithm=a, architecture=arch, seed=seed))
        return out
    if mode == "scale":
        return [dict(mode=mode, arm=a, seed=s, size=z, split="transfer" if z == "large" else "dev") for s in (7, 19, 41) for a in SCREEN_CANDIDATES for z in ("small", "large")]
    raise ValueError("mode must be screen, factorial, or scale")


def select_candidates(screen_rows: Sequence[Mapping[str, Any]], top_k: int = 5) -> dict[str, Any]:
    """Select using dev-only complete-family answer accuracy, then compute cost."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in screen_rows:
        if row.get("mode") != "screen" or row.get("split") != "dev":
            raise ValueError("selection accepts development screen rows only")
        grouped.setdefault(str(row["arm"]), []).append(row)
    if set(grouped) != set(SCREEN_CANDIDATES):
        raise ValueError("selection requires the complete registered six-candidate screen")
    summary = []
    for arm, rows in grouped.items():
        seeds = [int(r["seed"]) for r in rows]
        if sorted(seeds) != [7, 19, 41] or len(set(seeds)) != 3:
            raise ValueError(f"{arm} requires exactly registered seeds 7,19,41")
        vals = [float(r["metrics"]["complete_family_accuracy"]) for r in rows]
        summary.append({"arm": arm, "mean_axis_score": float(np.mean([np.mean(list(r["metrics"]["axes"].values())) for r in rows])), "axis_means":{key:float(np.mean([r["metrics"]["axes"][key] for r in rows])) for key in rows[0]["metrics"]["axes"]}, "mean_dev_complete_family_accuracy": float(np.mean(vals)), "mean_dev_answer_accuracy": float(np.mean([float(r["metrics"]["answer_accuracy"]) for r in rows])), "seeds": sorted(seeds), "mean_seconds": float(np.mean([r["metrics"].get("elapsed_seconds", 0) for r in rows])), "n_parameters": int(rows[0]["n_parameters"])})
    summary.sort(key=lambda r: (-r["mean_axis_score"], -r["mean_dev_complete_family_accuracy"], -r["mean_dev_answer_accuracy"], r["mean_seconds"], r["arm"]))
    return {"selection_basis": "development only; mean family accuracy across reasoning, binding, row permutation, displaced memory edge and post-update retention first, then answer accuracy; exactly seeds 7,19,41; ties broken by measured wall time then arm name", "selected": [x["arm"] for x in summary[:top_k]], "ranked": summary}


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _row_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def _sync_device(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def _episode_batch(seed: int, families: int, split: str, grammar: str = "procedural", *, data: str = "fixed"):
    # All architecture arms see answerable complete public graphs. Counterfactual
    # surface variants are paired assignment/order siblings in the Y7 generator.
    schedule_mode = "crossed_matched" if data == "counterfactual" else "balanced"
    return build_executor_episodes(seed, families, split, grammar_mode=grammar,
                                   complete_only=True, schedule_mode=schedule_mode)


def _answer_loss(model, batch):
    if isinstance(model, TransformerReference):
        answerable = [x for x in batch if x.get("expected_op") == "ANSWER"]
        if not answerable:
            return next(model.parameters()).sum() * 0
        ids, mask, targets = _encode_transformer(answerable, next(model.parameters()).device)
        return F.cross_entropy(model(ids, mask), targets)
    answerable = [x for x in batch if x.get("expected_op") == "ANSWER"]
    if not answerable:
        return next(model.parameters()).sum() * 0
    paths = [walk_functional_graph(x.get("live_rows", ()), x["query"])["path"] for x in answerable]
    depths = [max(1, len(path) - 1) for path in paths]
    dev = next(model.parameters()).device
    mem = model.memory.blank_state(len(answerable), dev)
    res = model.forward_rollout([x["live_rows"] for x in answerable], [x["query"] for x in answerable], mem,
                                [x.get("cost", 0.0) for x in answerable], [x.get("tool_available", False) for x in answerable],
                                max_steps=max(depths), halt_mode="never", depth_hint=depths, collect_trajectory=False)
    ys = torch.tensor([ENT_TO_IDX.get(x.get("expected_answer") or x["gold"], 0) for x in answerable], device=dev)
    return F.cross_entropy(res["final_logits"], ys)


def _transformer_structured_loss(model, batch):
    """Same public terminal and reachable one-hop targets as executor treatment."""
    graph_rows, graph_targets, endpoint_mask = [], [], []
    for item in batch:
        rows = list(item.get("live_rows", ()))
        path = walk_functional_graph(rows, item["query"])["path"]
        if len(path) < 2:
            continue
        terminal = dict(item, expected_answer=path[-1], expected_op="ANSWER", _budget=len(path) - 1, _target_kind="answer")
        graph_rows.append(terminal); graph_targets.append(ENT_TO_IDX[path[-1]]); endpoint_mask.append(True)
        for src, dst in zip(path, path[1:]):
            hop = dict(item, query=src, expected_answer=dst, expected_op="ANSWER", _budget=1, _target_kind="hop")
            graph_rows.append(hop); graph_targets.append(ENT_TO_IDX[dst]); endpoint_mask.append(False)
    if not graph_rows:
        return next(model.parameters()).sum() * 0
    ids, mask, _ = _encode_transformer(graph_rows, next(model.parameters()).device)
    targets = torch.tensor(graph_targets, device=ids.device)
    logits = model(ids, mask)
    # Endpoint and one-hop samples receive equal total weight, matching the two
    # terms in transition_loss_y7 rather than weighting longer paths more.
    end_mask = torch.tensor(endpoint_mask, device=ids.device, dtype=torch.bool)
    return F.cross_entropy(logits[end_mask], targets[end_mask]) + F.cross_entropy(logits[~end_mask], targets[~end_mask])


def _rollout_batch(model, batch):
    dev = next(model.parameters()).device
    mem = model.memory.blank_state(len(batch), dev)
    mem = model.memory.write_facts(mem, [x.get("t1_rows", ()) for x in batch])
    mem = model.memory.write_facts(mem, [x.get("t2_rows", ()) for x in batch])
    mem = model.memory.forget_keys(mem, [x.get("forget_keys", ()) for x in batch])
    budgets = [max(1, int(x["depth"])) for x in batch]
    return model.forward_rollout([x["live_rows"] for x in batch], [x["query"] for x in batch], mem, [x.get("cost", 0) for x in batch], [x.get("tool_available", False) for x in batch], max_steps=max(budgets), halt_mode="never", depth_hint=budgets, collect_trajectory=False)


def _encode_transformer(batch, dev):
    seqs, targets = [], []
    for x in batch:
        budget = min(12, max(1, int(x.get("_budget", x.get("depth", 1)))))
        role_token = 77 if str(x.get("_target_kind", "answer")) == "answer" else 78
        ids = [ENT_TO_IDX.get(x["query"], 0), 64 + budget, role_token, 79]
        for a, b in x.get("live_rows", ()):
            ids.extend((ENT_TO_IDX[a], ENT_TO_IDX[b]))
        # Include only memory rows publicly supplied to this episode.
        for a, b in x.get("t1_rows", ()) + x.get("t2_rows", ()):
            ids.extend((ENT_TO_IDX[a], ENT_TO_IDX[b]))
        seqs.append(ids[:160])
        targets.append(ENT_TO_IDX.get(x.get("expected_answer") or x["gold"], 0))
    width = max(map(len, seqs), default=1)
    ids = torch.zeros((len(seqs), width), dtype=torch.long, device=dev)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(seqs):
        ids[i, :len(row)] = torch.tensor(row, device=dev)
        mask[i, :len(row)] = True
    return ids, mask, torch.tensor(targets, device=dev)


def _sample_exposure(pool, rng: random.Random, data: str, count: int) -> list[dict[str, Any]]:
    if data != "counterfactual":
        return [pool[rng.randrange(len(pool))] for _ in range(count)]
    # Keep matched pairs with identical query and row order but changed graph
    # assignment and answer. The number of presentations remains unchanged.
    paired: dict[tuple[str, int, int], dict[int, dict[str, Any]]] = {}
    for item in pool:
        key = (str(item["family_id"]), int(item["query_index"]), int(item["reverse_order"]))
        paired.setdefault(key, {})[int(item["assign"])] = item
    choices = [pair for pair in paired.values() if set(pair) == {0, 1} and pair[0].get("expected_answer") != pair[1].get("expected_answer")]
    rng.shuffle(choices)
    selected: list[dict[str, Any]] = []
    while len(selected) + 1 < count and choices:
        pair = choices.pop()
        selected.extend((pair[0], pair[1]))
    if len(selected) < count:
        selected.extend(pool[rng.randrange(len(pool))] for _ in range(count - len(selected)))
    return selected


def _score(model, episodes, *, mode, arm, seed, split):
    model.eval()
    rows, right, total = [], 0, 0
    with torch.no_grad():
        for start in range(0, len(episodes), 32):
            batch = episodes[start:start + 32]
            if isinstance(model, TransformerReference):
                ids, mask, _ = _encode_transformer(batch, next(model.parameters()).device)
                logits = model(ids, mask)
            else:
                logits = _rollout_batch(model, batch)["final_logits"]
            pred = logits.argmax(-1).detach().cpu().tolist()
            for ep, pi in zip(batch, pred):
                answerable = ep.get("expected_op") == "ANSWER"
                guess = next((k for k, v in ENT_TO_IDX.items() if v == pi), "")
                gold = ep.get("expected_answer") or ep.get("gold")
                ok = bool(answerable and guess == gold)
                if answerable:
                    total += 1
                    right += int(ok)
                rows.append({"mode": mode, "arm": arm, "seed": seed, "split": split, "case_id": ep.get("world_id"), "family_id": ep.get("family_id"), "answerable": answerable, "prediction": guess, "gold": gold, "correct": ok, "depth": ep.get("depth"), "condition": ep.get("condition"), "grammar": ep.get("grammar"), "query": ep.get("query"), "live_rows": ep.get("live_rows"), "public_prompt": ep.get("unified_prompt") or ep.get("public_prompt")})
    model.train()
    fam: dict[str, list[bool]] = {}
    for r in rows:
        if r["answerable"]:
            fam.setdefault(str(r["family_id"]), []).append(bool(r["correct"]))
    complete = sum(all(x) for x in fam.values()) / max(1, len(fam))
    return rows, {"answer_accuracy": right / max(1, total), "answer_cases": total, "complete_family_accuracy": complete, "families": len(fam)}


def screen_axes(model, seed, families, arm, output):
    """Measure five behavioral endpoints on paired forks of the same small model."""
    import copy
    n=max(2,min(32,families))
    original=build_executor_episodes(seed+185771,n,"dev",complete_only=True)
    short=build_executor_episodes(seed+185772,n,"dev",complete_only=True,depths=(1,))
    reverse=[dict(ep,live_rows=list(reversed(ep["live_rows"]))) for ep in original]
    memory=[]
    for ep in original:
        edge=next(e for e in ep["live_rows"] if e[0]==ep["query"])
        memory.append(dict(ep,live_rows=[e for e in ep["live_rows"] if e!=edge],t1_rows=[edge],t2_rows=[]))
    panels={"reasoning":original,"binding":short,"reordered":reverse,"memory":memory}
    evidence=[]
    values={}
    for key,panel in panels.items():
        rows,metrics=_score(model,panel,mode="screen",arm=arm,seed=seed,split="dev")
        values[key]=metrics["complete_family_accuracy"]
        evidence.extend(dict(r,axis=key) for r in rows)
    # Fixed amount of fresh short-depth learning. Measure old held-out families after actual updates.
    fork=copy.deepcopy(model)
    opt=torch.optim.AdamW(fork.parameters(),lr=1e-3)
    training=build_executor_episodes(seed+185773,8,"train",complete_only=True,depths=(1,))
    for i in range(4):
        batch=training[i*8:i*8+8]
        opt.zero_grad();_answer_loss(fork,batch).backward();opt.step()
    rows,metrics=_score(fork,original,mode="screen",arm=arm,seed=seed,split="dev")
    values["retention"]=metrics["complete_family_accuracy"]
    evidence.extend(dict(r,axis="retention") for r in rows)
    _row_jsonl(output,evidence)
    return values


def run_job(*, mode: str, arm: str, output: Path, device: str = "cpu", seed: int = 7,
            updates: int = 100, families: int = 48, batch_size: int = 16,
            budget_seconds: float | None = None, resume: bool = False,
            data: str = "fixed", algorithm: str = "structured", size: str = "small",
            eval_split: str | None = None) -> dict[str, Any]:
    if mode not in ("screen", "factorial", "scale"):
        raise ValueError("unsupported mode")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {device}, CUDA unavailable")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    safe_arm = arm.replace("/", "_").replace("=", "-").replace(",", "_")
    stem = f"{mode}-{safe_arm}-s{seed}" + (f"-{size}" if mode == "scale" else "")
    cp_path = output / f"{stem}.checkpoint.pt"
    receipt_path = output / f"{stem}.receipt.json"
    model_arm = arm if mode != "factorial" else ("categorical" if "architecture=categorical" in arm else "continuous")
    model_size = "large" if mode == "scale" and size == "large" else "small"
    width, expected_params = (width_for_parameter_target(model_arm, seed=seed) if model_size == "large" and model_arm != "transformer" else ((512, 0) if model_size == "large" else (96, 0)))
    model = model_factory(model_arm, width=width, seed=seed, size=model_size).to(device)
    nparams = parameter_count(model)
    if mode == "scale" and model_size == "large" and not 19_000_000 <= nparams <= 21_000_000:
        raise ValueError(f"scaled model parameter count {nparams} outside 19–21M")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    start_step, rows_seen, train_time = 0, 0, 0.0
    exposure_digest = ""
    if resume and cp_path.exists():
        state = torch.load(cp_path, map_location="cpu", weights_only=True)
        if state["arm"] != arm or state["seed"] != seed or state["n_parameters"] != nparams:
            raise ValueError("checkpoint identity mismatch")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        start_step, rows_seen, train_time = state["step"], state["rows_seen"], state["train_time"]
        exposure_digest = str(state.get("exposure_digest", ""))
        random.setstate(state["python_rng"]); torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if updates < 1 or families < 1 or batch_size < 1:
        raise ValueError("updates, families, and batch_size must be positive")
    fixed_train = _episode_batch(seed, families, "train", data=data)
    eval_split = eval_split or ("transfer" if mode == "scale" and model_size == "large" else "dev")
    if eval_split not in ("dev", "transfer"):
        raise ValueError("scale worker supports dev or transfer evaluation; confirmation is outside this worker")
    dev = _episode_batch(seed + 900_001, max(8, families // 2), eval_split)
    # A deterministic exposure schedule makes fixed/fresh data arms comparable.
    started = time.monotonic()
    last_step = start_step
    active_parameter_count = 0
    model.train()
    for step in range(start_step, int(updates)):
        if budget_seconds is not None and train_time >= budget_seconds:
            break
        if mode in ("factorial", "scale") and data == "fresh":
            pool = _episode_batch(seed + 100_003 * (step + 1), max(2, families // 8), "train", data=data)
        else:
            pool = fixed_train
        rng = random.Random(seed * 1000003 + step)
        batch = _sample_exposure(pool, rng, data, min(batch_size, len(pool)))
        semantic_exposure = [{"public_prompt": x.get("unified_prompt") or x.get("public_prompt"), "live_rows": x.get("live_rows"), "query": x.get("query"), "memory_write": x.get("t1_rows"), "memory_update": x.get("t2_rows"), "memory_edit": x.get("edit_rows"), "memory_forget": x.get("forget_keys"), "target_operation": x.get("expected_op"), "target_answer": x.get("expected_answer")} for x in batch]
        event = json.dumps({"step": step, "seed": seed, "data": data, "semantic_exposure": semantic_exposure}, sort_keys=True).encode("utf-8")
        exposure_digest = hashlib.sha256(exposure_digest.encode("ascii") + event).hexdigest()
        _sync_device(device)
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        if mode in ("factorial", "scale") and algorithm == "answer_only":
            loss = _answer_loss(model, batch)
        elif isinstance(model, TransformerReference):
            loss = _transformer_structured_loss(model, batch)
        else:
            # Y7's joint halt objective contains a one-hot-only feature path;
            # this matched reachable-transition objective is valid for both state types.
            loss = transition_loss_y7(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at update {step}")
        loss.backward()
        if step == start_step:
            active_parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad and p.grad is not None and bool(torch.count_nonzero(p.grad).item()))
            if model_size == "large" and active_parameter_count / max(1, nparams) < 0.95:
                raise RuntimeError(f"large model active parameter coverage {active_parameter_count}/{nparams} is below 95%")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _sync_device(device)
        train_time += time.monotonic() - tic
        rows_seen += len(batch)
        last_step = step + 1
        if (step + 1) % 50 == 0 or step + 1 == updates:
            state = {"arm": arm, "seed": seed, "step": step + 1, "rows_seen": rows_seen, "train_time": train_time, "n_parameters": nparams, "exposure_digest": exposure_digest, "model": model.state_dict(), "optimizer": opt.state_dict(), "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            tmp = cp_path.with_suffix(".tmp")
            torch.save(state, tmp); os.replace(tmp, cp_path)
        if budget_seconds is not None and train_time >= budget_seconds:
            break
    elapsed = time.monotonic() - started
    if not cp_path.exists() or start_step < updates:
        state = {"arm": arm, "seed": seed, "step": min(updates, last_step), "rows_seen": rows_seen, "train_time": train_time, "n_parameters": nparams, "exposure_digest": exposure_digest, "model": model.state_dict(), "optimizer": opt.state_dict(), "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        tmp = cp_path.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, cp_path)
    score_rows, metrics = _score(model, dev, mode=mode, arm=arm, seed=seed, split=eval_split)
    if mode=="screen":
        metrics["axes"]=screen_axes(model,seed,families,arm,output/"selection_axes.jsonl")
    metrics.update({"updates_completed": int(state["step"]), "rows_seen": rows_seen, "train_seconds": train_time, "elapsed_seconds": elapsed, "compute_proxy_examples_times_parameters": float(rows_seen * nparams), "active_parameter_count_first_update": active_parameter_count, "active_parameter_coverage_first_update": active_parameter_count / max(1, nparams), "budget_seconds": budget_seconds})
    _row_jsonl(output / f"{stem}.predictions.jsonl", score_rows)
    identity = {"mode": mode, "arm": arm, "model_arm": model_arm, "seed": seed, "data": data, "algorithm": algorithm, "size": model_size, "width": width, "n_parameters": nparams, "updates_requested": updates, "families": families, "device": device, "eval_split": eval_split}
    source = json.dumps(identity, sort_keys=True).encode()
    receipt = {**identity, "split": eval_split, "metrics": metrics, "exposure_digest": state.get("exposure_digest"), "checkpoint": str(cp_path.resolve()), "checkpoint_sha256": hashlib.sha256(cp_path.read_bytes()).hexdigest(), "predictions": str((output / f"{stem}.predictions.jsonl").resolve()), "output_dir": str(output.resolve()), "identity_sha256": hashlib.sha256(source).hexdigest(), "status": "COMPLETED" if state["step"] >= updates else "BUDGET_STOPPED"}
    _atomic_json(receipt_path, receipt)
    return receipt


def frozen_eval(receipt: Mapping[str, Any] | Path, output: Path, device: str = "cpu", split: str = "confirm", *,
                families: int | None = None, confirmation_authorized: bool = False) -> dict[str, Any]:
    """Score a saved model without training; confirm requires the coordinator's lock release."""
    if isinstance(receipt, Path):
        receipt = json.loads(receipt.read_text(encoding="utf-8"))
    receipt = dict(receipt)
    if split not in ("dev", "transfer", "confirm"):
        raise ValueError("split must be dev, transfer, or confirm")
    if split == "confirm" and not confirmation_authorized:
        raise PermissionError("sealed confirmation is unavailable until the coordinator explicitly releases its cohort lock")
    checkpoint = Path(receipt["checkpoint"])
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != receipt["checkpoint_sha256"]:
        raise ValueError("checkpoint is missing or its digest differs from the receipt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arm = str(receipt["model_arm"])
    size = str(receipt["size"])
    model = model_factory(arm, width=int(receipt["width"]), seed=int(receipt["seed"]), size=size).to(device)
    if parameter_count(model) != int(receipt["n_parameters"]):
        raise ValueError("restored model parameter count does not match receipt")
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    eval_families = int(families or receipt.get("families", 48))
    episodes = _episode_batch(int(receipt["seed"]) + 900_001, max(8, eval_families // 2), split)
    rows, metrics = _score(model, episodes, mode="frozen_eval", arm=str(receipt["arm"]), seed=int(receipt["seed"]), split=split)
    metrics["checkpoint_sha256"] = receipt["checkpoint_sha256"]
    target = Path(output); target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, target)
    return {"split": split, "metrics": metrics, "predictions": str(target.resolve()), "checkpoint_sha256": receipt["checkpoint_sha256"], "status": "COMPLETED"}


def rescore_prediction_file(path: Path) -> dict[str, Any]:
    """Independent metric reconstruction from raw prediction rows."""
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    answerable = [r for r in rows if r.get("answerable")]
    for row in rows:
        expected = bool(row.get("answerable") and row.get("prediction") == row.get("gold"))
        if expected != bool(row.get("correct")):
            raise ValueError(f"stored correctness disagrees with row {row.get('case_id')}")
    families: dict[str, list[bool]] = {}
    for row in answerable:
        families.setdefault(str(row["family_id"]), []).append(row["prediction"] == row["gold"])
    return {"answer_cases": len(answerable), "answer_accuracy": sum(r["prediction"] == r["gold"] for r in answerable) / max(1, len(answerable)), "families": len(families), "complete_family_accuracy": sum(all(v) for v in families.values()) / max(1, len(families)), "rows": len(rows)}


def load_screen_rows(output: Path) -> list[dict[str, Any]]:
    """Load only completed registered development screen receipts from a run directory."""
    result = []
    for path in sorted(Path(output).glob("screen-*.receipt.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("mode") == "screen" and row.get("split") == "dev" and row.get("status") == "COMPLETED":
            result.append(row)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("inventory", "screen", "factorial", "scale", "frozen-eval", "rescore"), required=True)
    p.add_argument("--output", type=Path, default=Path("runs/y8-scale"))
    p.add_argument("--device", default="cpu"); p.add_argument("--seed", type=int, default=7)
    p.add_argument("--arm"); p.add_argument("--updates", type=int, default=100)
    p.add_argument("--families", type=int, default=48); p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--budget-seconds", type=float); p.add_argument("--resume", action="store_true")
    p.add_argument("--data", choices=("fixed", "fresh", "counterfactual"), default="fixed")
    p.add_argument("--algorithm", choices=("answer_only", "structured"), default="structured")
    p.add_argument("--size", choices=("small", "large"), default="small")
    p.add_argument("--eval-split", choices=("dev", "transfer", "confirm"))
    p.add_argument("--receipt", type=Path); p.add_argument("--confirmation-authorized", action="store_true")
    a = p.parse_args(argv)
    if a.mode == "inventory":
        print(json.dumps({m: jobs(m) for m in ("screen", "factorial", "scale")}, indent=2)); return 0
    if a.mode == "rescore":
        if not a.receipt: p.error("--receipt must be a prediction JSONL file")
        print(json.dumps(rescore_prediction_file(a.receipt), sort_keys=True, indent=2)); return 0
    if a.mode == "frozen-eval":
        if not a.receipt: p.error("--receipt must be a saved receipt JSON")
        result = frozen_eval(a.receipt, a.output, a.device, a.eval_split or "confirm", confirmation_authorized=a.confirmation_authorized)
        print(json.dumps(result, sort_keys=True, indent=2)); return 0
    if not a.arm:
        p.error("--arm is required for one-job-per-launch execution")
    result = run_job(mode=a.mode, arm=a.arm, output=a.output, device=a.device, seed=a.seed, updates=a.updates, families=a.families, batch_size=a.batch_size, budget_seconds=a.budget_seconds, resume=a.resume, data=a.data, algorithm=a.algorithm, size=a.size, eval_split=a.eval_split)
    print(json.dumps(result, sort_keys=True, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
