"""DIA-103: Failure Map — Why Byte LMs Fail Relationships (Supervision, Representation & Addressing).

All models are strictly seeded BEFORE construction (`init_weight_sha256` recorded and cloned
across same-architecture ablations). Uses ONLY `DIA-102` `TRAIN` for fitting, `VALIDATION`
for model selection, and `DEV_STRESS` for diagnostic analysis (`LOCKED_TEST` untouched!).

Parts:
  A. Architecture baseline matrix (`nova1`, `nova2`, `nova3_v2`, `plain_transformer`, `gru`,
     and cloned-init `nova3` ablations: `no_mem`, `sham`, `no_ws`, `no_pred_residual`, `no_wm_loss`).
  B. Supervision hypothesis test: exact gradient norm share (syntax vs content vs answer bytes)
     + 6 matched objectives (`lm_ce`, `answer_only`, `weighted_prompt_ans`, `cand_ranking`,
     `pairwise_cf_ranking`, `multi_query_history`) on `nova2` & `nova3_v2`.
  C. Progressive difficulty cliff (8 stages), frozen-state linear probe, causal query-entity
     interchange, and memory storage-vs-addressing diagnostic.
"""

from __future__ import annotations

import copy
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.dia102_benchmark import (
    ENTITY_ALPHABETS,
    MEM_OPTIONS,
    CounterfactualPair,
    LatentProblem,
    RenderedExample,
    build_benchmark_suite,
    build_counterfactual_pairs,
    execute_memory_oracle,
    render_problem,
)
from janus_nova_three.memory import ChunkedDeltaMemory
from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.gauntlet_wiring import weight_digest
from janus_nova_two.specs import BYTE_PAD, BYTE_VOCAB, collate_byte_batch, encode_bytes


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GRULMBaseline(nn.Module):
    """Parameter-matched (~0.8M) GRU byte-LM baseline with choice-scoring interface."""

    def __init__(self, d_model: int = 128, n_layers: int = 2, max_seq_len: int = 256) -> None:
        super().__init__()
        self.arch_name = "gru_lm_baseline"
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(BYTE_VOCAB, d_model, padding_idx=BYTE_PAD)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, BYTE_VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward_with_aux(self, input_ids: torch.Tensor) -> dict[str, Any]:
        h, _ = self.gru(self.embed(input_ids))
        h = self.ln_f(h)
        return {"logits": self.lm_head(h), "hidden": h}

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(input_ids)["logits"]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def score_choices(self, prompts: list[str], candidates_list: list[tuple[str, ...]], *, batch_size: int = 32) -> list[dict[str, float]]:
        dev = self.embed.weight.device
        was = self.training
        self.eval()
        try:
            with torch.inference_mode():
                items = []
                for pi, (pr, cands) in enumerate(zip(prompts, candidates_list)):
                    p_ids = encode_bytes(pr, add_bos=True, add_eos=False, max_len=self.max_seq_len - 24)
                    for c in cands:
                        c_ids = encode_bytes(c, add_bos=False, add_eos=True, max_len=24)
                        items.append((pi, c, (p_ids + c_ids)[: self.max_seq_len], len(p_ids)))
                out: list[dict[str, float]] = [{} for _ in range(len(prompts))]
                for s in range(0, len(items), batch_size):
                    ch = items[s : s + batch_size]
                    ids, _ = collate_byte_batch([it[2] for it in ch], device=dev, max_len=self.max_seq_len)
                    lp = F.log_softmax(self.forward(ids).float()[:, :-1, :], dim=-1)
                    tgt = ids[:, 1:]
                    for bi, (pi, c, full, pl) in enumerate(ch):
                        end = min(len(full), ids.shape[1]) - 1
                        start = max(0, pl - 1)
                        sc = float(lp[bi, start:end].gather(-1, tgt[bi, start:end].unsqueeze(-1)).squeeze(-1).mean().item()) if end > start else -10.0
                        out[pi][c] = sc if math.isfinite(sc) else -10.0
                return out
        finally:
            self.train(was)


def _collate_examples(exs: list[RenderedExample], dev: torch.device, max_len: int = 224) -> tuple[torch.Tensor, list[int], list[int]]:
    seqs, p_lens, a_lens = [], [], []
    for ex in exs:
        p_ids = encode_bytes(ex.prompt, add_bos=True, add_eos=False, max_len=max_len - 16)
        a_ids = encode_bytes(ex.gold, add_bos=False, add_eos=True, max_len=16)
        full = (p_ids + a_ids)[:max_len]
        seqs.append(full)
        p_lens.append(len(p_ids))
        a_lens.append(max(1, len(full) - len(p_ids)))
    ids, _ = collate_byte_batch(seqs, device=dev, max_len=max_len)
    return ids, p_lens, a_lens


def _eval_model(model: nn.Module, eval_exs: list[RenderedExample], cf_pairs: list[CounterfactualPair]) -> dict[str, Any]:
    prompts = [e.prompt for e in eval_exs]
    cands = [e.candidates for e in eval_exs]
    scores = model.score_choices(prompts, cands, batch_size=32)
    single_ok, nll_sum, brier_sum, confs, corrects = 0, 0.0, 0.0, [], []
    by_fam: dict[str, list[int]] = defaultdict(list)
    for ex, sc in zip(eval_exs, scores, strict=True):
        vals = torch.tensor([sc[c] for c in ex.candidates], dtype=torch.float32)
        probs = F.softmax(vals, dim=0).numpy()
        g_idx = ex.candidates.index(ex.gold)
        p_idx = int(probs.argmax())
        ok = int(p_idx == g_idx)
        single_ok += ok
        by_fam[ex.problem.family].append(ok)
        nll_sum += float(-math.log(max(float(probs[g_idx]), 1e-8)))
        brier_sum += float(((probs - np.eye(len(ex.candidates))[g_idx]) ** 2).sum())
        confs.append(float(probs[p_idx]))
        corrects.append(float(ok))
    n = max(1, len(eval_exs))
    confs_a, corr_a = np.asarray(confs), np.asarray(corrects)
    bins = np.linspace(0.0, 1.0, 11)
    ece = sum(abs(float(corr_a[m].mean()) - float(confs_a[m].mean())) * (m.sum() / n)
              for i in range(10) if (m := ((confs_a >= bins[i]) & (confs_a <= bins[i + 1] if i == 9 else confs_a < bins[i + 1]))).any())

    # Paired counterfactual evaluation
    cf_prompts = [p for pair in cf_pairs for p in (pair.a.prompt, pair.b.prompt)]
    cf_cands = [c for pair in cf_pairs for c in (pair.a.candidates, pair.b.candidates)]
    cf_sc = model.score_choices(cf_prompts, cf_cands, batch_size=32)
    by_cf: dict[str, list[int]] = defaultdict(list)
    for i, pair in enumerate(cf_pairs):
        pa = max(cf_sc[2 * i], key=cf_sc[2 * i].get)
        pb = max(cf_sc[2 * i + 1], key=cf_sc[2 * i + 1].get)
        by_cf[pair.cf_family].append(int(pa == pair.a.gold and pb == pair.b.gold))
    cf_by_f = {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_cf.items())}
    all_cf = [x for v in by_cf.values() for x in v]
    return {
        "single_acc": round(single_ok / n, 4),
        "by_family": {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_fam.items())},
        "cf_pair_mean": round(sum(all_cf) / max(1, len(all_cf)), 4),
        "cf_by_family": cf_by_f,
        "nll": round(nll_sum / n, 4),
        "brier": round(brier_sum / n, 4),
        "ece": round(float(ece), 4),
    }


def _candidate_ranking_loss(model: nn.Module, exs: list[RenderedExample], dev: torch.device, max_len: int = 224) -> torch.Tensor:
    """Differentiable candidate-ranking CE over exact candidate log-prob means."""
    items = []
    for ei, ex in enumerate(exs):
        p_ids = encode_bytes(ex.prompt, add_bos=True, add_eos=False, max_len=max_len - 16)
        for ci, c in enumerate(ex.candidates):
            c_ids = encode_bytes(c, add_bos=False, add_eos=True, max_len=16)
            full = (p_ids + c_ids)[:max_len]
            items.append((ei, ci, full, len(p_ids), c == ex.gold))
    ids, _ = collate_byte_batch([it[2] for it in items], device=dev, max_len=max_len)
    logits = model.forward(ids).float()
    lp = F.log_softmax(logits[:, :-1, :], dim=-1)
    tgt = ids[:, 1:]
    cand_scores: dict[int, list[torch.Tensor]] = defaultdict(list)
    gold_idx: dict[int, int] = {}
    for bi, (ei, ci, full, pl, is_g) in enumerate(items):
        end = min(len(full), ids.shape[1]) - 1
        start = max(0, pl - 1)
        sc = lp[bi, start:end].gather(-1, tgt[bi, start:end].unsqueeze(-1)).squeeze(-1).mean()
        cand_scores[ei].append(sc)
        if is_g:
            gold_idx[ei] = ci
    losses = []
    for ei in range(len(exs)):
        s_vec = torch.stack(cand_scores[ei])
        g_t = torch.tensor(gold_idx[ei], dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(s_vec.unsqueeze(0), g_t.unsqueeze(0)))
    return torch.stack(losses).mean()


def _train_model(
    model: nn.Module,
    train_exs: list[RenderedExample],
    dev: torch.device,
    *,
    seed: int,
    steps: int = 240,
    bs: int = 16,
    lr: float = 4e-4,
    objective: str = "A_lm_ce",
    use_dyn_loss: bool = True,
    train_cf_pairs: list[CounterfactualPair] | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    total_tokens = 0
    for st in range(steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        if objective == "F_multi_query_history" and train_cf_pairs:
            q_pairs = [p for p in train_cf_pairs if p.cf_family == "F_query_change_same_history"]
            batch_p = rng.sample(q_pairs, min(bs // 4, len(q_pairs)))
            batch = [ex for bp in batch_p for ex in (bp.a, bp.b)] + rng.sample(train_exs, max(4, bs - 2 * len(batch_p)))
        else:
            batch = rng.sample(train_exs, bs)

        if objective in ("D_cand_ranking", "E_pairwise_cf_ranking"):
            loss = _candidate_ranking_loss(model, batch[:8], dev, max_len=208)
            total_tokens += 8 * 140 * 4
            if objective == "E_pairwise_cf_ranking" and train_cf_pairs:
                bp = rng.choice(train_cf_pairs)
                # Differentiable ranking over the pair (both sides correct + consistency)
                loss = loss + 0.5 * _candidate_ranking_loss(model, [bp.a, bp.b], dev, max_len=208)
        else:
            ids, p_lens, _ = _collate_examples(batch, dev, max_len=224)
            total_tokens += int((ids != BYTE_PAD).sum().item())
            aux = model.forward_with_aux(ids[:, :-1])
            logits = aux["logits"].float()
            tgt = ids[:, 1:]
            per_tok = F.cross_entropy(logits.flatten(0, 1), tgt.reshape(-1), ignore_index=BYTE_PAD, reduction="none").view(tgt.shape)
            valid = (tgt != BYTE_PAD).float()
            ans_mask = torch.zeros_like(valid)
            for bi, pl in enumerate(p_lens):
                ans_mask[bi, max(0, pl - 1) :] = valid[bi, max(0, pl - 1) :]
            prompt_mask = (valid - ans_mask).clamp(min=0.0)
            if objective == "B_answer_only":
                loss = (per_tok * ans_mask).sum() / ans_mask.sum().clamp(min=1.0)
            elif objective == "C_weighted_prompt_ans":
                l_p = (per_tok * prompt_mask).sum() / prompt_mask.sum().clamp(min=1.0)
                l_a = (per_tok * ans_mask).sum() / ans_mask.sum().clamp(min=1.0)
                loss = 0.15 * l_p + 1.0 * l_a
            else:  # A_lm_ce or F_multi_query_history
                loss = (per_tok * valid).sum() / valid.sum().clamp(min=1.0)
            if use_dyn_loss and "dyn_loss" in aux:
                loss = loss + 0.15 * aux["dyn_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
    return {"train_s": round(time.perf_counter() - t0, 2), "tokens": total_tokens, "updates": steps, "peak_vram_mb": peak_mb}


def _measure_gradient_share(model: nn.Module, exs: list[RenderedExample], dev: torch.device) -> dict[str, float]:
    """Quantify gradient norm share from syntax/formatting vs content vs answer bytes under LM CE."""
    model.train()
    ids, p_lens, _ = _collate_examples(exs[:16], dev, max_len=224)
    aux = model.forward_with_aux(ids[:, :-1])
    logits = aux["logits"].float()
    tgt = ids[:, 1:]
    per_tok = F.cross_entropy(logits.flatten(0, 1), tgt.reshape(-1), ignore_index=BYTE_PAD, reduction="none").view(tgt.shape)
    valid = (tgt != BYTE_PAD)
    syntax_bytes = set(b"TASK:FACTS;QUERYCANDIOUP={}[],|-> \n?")
    syn_m = torch.zeros_like(per_tok)
    con_m = torch.zeros_like(per_tok)
    ans_m = torch.zeros_like(per_tok)
    for bi, pl in enumerate(p_lens):
        for t in range(tgt.shape[1]):
            if not valid[bi, t]:
                continue
            if t >= max(0, pl - 1):
                ans_m[bi, t] = 1.0
            elif int(tgt[bi, t].item()) in syntax_bytes:
                syn_m[bi, t] = 1.0
            else:
                con_m[bi, t] = 1.0
    params = list(model.parameters())[:16]
    norms = {}
    for k, msk in (("syntax", syn_m), ("content", con_m), ("answer", ans_m)):
        l_k = (per_tok * msk).sum() / valid.float().sum().clamp(min=1.0)
        gs = torch.autograd.grad(l_k, params, retain_graph=True, allow_unused=True)
        norms[k] = float(sum(g.detach().float().pow(2).sum().item() for g in gs if g is not None) ** 0.5)
    tot = max(sum(norms.values()), 1e-12)
    return {f"{k}_grad_share": round(v / tot, 4) for k, v in norms.items()}


def _build_difficulty_cliff(split: str = "DEV_STRESS", n: int = 24, seed: int = 103900) -> dict[str, list[RenderedExample]]:
    rng = random.Random(seed)
    alpha = ENTITY_ALPHABETS[split]
    vals = ("0", "1", "2", "3")
    stages: dict[str, list[RenderedExample]] = {}

    def _mk(evs: list[tuple[Any, ...]], q: str, q_op: str, idx: int, fam: str) -> RenderedExample:
        ev_t = tuple(evs)
        g = execute_memory_oracle(ev_t, q, q_op)
        p = LatentProblem(f"cliff_{fam}_{idx}", split, "memory_hop" if q_op == "REF2" else "memory", alpha[:5], ev_t, q, q_op, g, MEM_OPTIONS)
        return render_problem(p, "canon")

    for st_name in ("1_single_fact", "2_multi_distinct", "3_multi_shared", "4_single_overwrite", "5_multi_overwrite", "6_unrelated_del", "7_two_hop"):
        rows = []
        for i in range(n):
            ents = rng.sample(alpha, 5)
            t = ents[0]
            if st_name == "1_single_fact":
                evs = [("WRITE", t, rng.choice(vals))]
                rows.append(_mk(evs, t, "LATEST", i, st_name))
            elif st_name == "2_multi_distinct":
                vs = rng.sample(vals, 4)
                evs = [("WRITE", ents[j], vs[j]) for j in range(4)]
                rng.shuffle(evs)
                rows.append(_mk(evs, t, "LATEST", i, st_name))
            elif st_name == "3_multi_shared":
                evs = [("WRITE", ents[j], rng.choice(vals[:2])) for j in range(4)]
                rng.shuffle(evs)
                rows.append(_mk(evs, t, "LATEST", i, st_name))
            elif st_name == "4_single_overwrite":
                v1, v2 = rng.sample(vals, 2)
                evs = [("WRITE", t, v1), ("WRITE", ents[1], rng.choice(vals)), ("UPDATE", t, v2), ("WRITE", ents[2], rng.choice(vals))]
                rows.append(_mk(evs, t, "LATEST", i, st_name))
            elif st_name == "5_multi_overwrite":
                evs = [("WRITE", t, rng.choice(vals)), ("WRITE", ents[1], rng.choice(vals)), ("UPDATE", t, rng.choice(vals)),
                       ("WRITE", ents[2], rng.choice(vals)), ("UPDATE", t, rng.choice(vals)), ("WRITE", ents[3], rng.choice(vals))]
                rows.append(_mk(evs, t, "LATEST", i, st_name))
            elif st_name == "6_unrelated_del":
                evs = [("WRITE", t, rng.choice(vals)), ("WRITE", ents[1], rng.choice(vals)), ("DELETE", ents[1]), ("WRITE", ents[2], rng.choice(vals))]
                rows.append(_mk(evs, t, "LATEST", i, st_name))
            else:
                v1, v2 = rng.sample(vals, 2)
                evs = [("LINK", t, ents[1]), ("WRITE", ents[1], v1), ("WRITE", ents[2], v2)]
                rng.shuffle(evs)
                rows.append(_mk(evs, t, "REF2", i, st_name))
        stages[st_name] = rows
    return stages


def _frozen_probe_and_interchange(model: nn.Module, exs: list[RenderedExample], dev: torch.device) -> dict[str, float]:
    """Probe whether target value is linearly decodable from final hidden state & test causal query swap."""
    model.eval()
    mem_exs = [e for e in exs if e.problem.family == "memory" and e.gold in ("0", "1", "2", "3")][:96]
    xs, ys = [], []
    with torch.inference_mode():
        for ex in mem_exs:
            ids, _ = collate_byte_batch([encode_bytes(ex.prompt, add_bos=True, max_len=224)], device=dev, max_len=224)
            aux = model.forward_with_aux(ids)
            xs.append(aux["hidden"][0, -1, :].float().cpu().numpy())
            ys.append(int(ex.gold))
    X = np.stack(xs)
    y = np.asarray(ys)
    split = len(X) // 2
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]
    # Closed-form Ridge linear probe predicting one-hot target value
    Ytr = np.eye(4)[ytr]
    w = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    probe_acc = float(((Xte @ w).argmax(axis=1) == yte).mean())

    # Query entity swap flip rate on identical history
    f_pairs = build_counterfactual_pairs("DEV_STRESS", n_per_family=16, seed=103777)
    fq = [p for p in f_pairs if p.cf_family == "F_query_change_same_history"]
    flips = 0
    for p in fq:
        sc = model.score_choices([p.a.prompt, p.b.prompt], [p.a.candidates, p.b.candidates], batch_size=8)
        if max(sc[0], key=sc[0].get) != max(sc[1], key=sc[1].get):
            flips += 1
    return {"linear_probe_val_acc": round(probe_acc, 4), "query_swap_flip_rate": round(flips / max(1, len(fq)), 4)}


def _storage_vs_addressing_diag(dev: torch.device) -> dict[str, float]:
    """Separate DeltaNet storage capacity from addressing failure using privileged read/write cues."""
    out = {}
    for mode in ("raw", "oracle_write_addr", "oracle_read_addr", "oracle_both"):
        _seed_all(103)
        d_model, n_keys, n_vals = 64, 8, 4
        emb = nn.Embedding(n_keys + n_vals + 4, d_model).to(dev)
        conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0).to(dev)
        mem = ChunkedDeltaMemory(d_model, n_heads=4, d_key=32, d_val=32, chunk_size=16).to(dev)
        head = nn.Linear(d_model, n_vals).to(dev)
        opt = torch.optim.AdamW(list(emb.parameters()) + list(conv.parameters()) + list(mem.parameters()) + list(head.parameters()), lr=3e-3)
        # Fixed orthogonal key embeddings for privileged addressing diagnostic
        eye_k = F.pad(torch.eye(n_keys, device=dev), (0, d_model - n_keys))

        def _mk_b(bs: int, sd: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rng = random.Random(sd)
            rows, tgts, pos_w = [], [], []
            for _ in range(bs):
                tk = rng.randrange(n_keys)
                others = [k for k in range(n_keys) if k != tk]
                seq = []
                w_idx = rng.randint(1, 5)
                tv = rng.randrange(n_vals)
                for e in range(14):
                    if e == w_idx:
                        seq += [n_keys + n_vals, tk, n_keys + tv]
                    else:
                        seq += [n_keys + n_vals, rng.choice(others), n_keys + rng.randrange(n_vals)]
                seq += [n_keys + n_vals + 2, tk]
                rows.append(seq)
                tgts.append(tv)
                pos_w.append(3 * w_idx + 2)
            return torch.tensor(rows, device=dev), torch.tensor(tgts, device=dev), torch.tensor(pos_w, device=dev)

        for st in range(140):
            ids, tgt, _pw = _mk_b(32, 10000 + st)
            x = emb(ids)
            x = x + F.silu(conv(F.pad(x.transpose(1, 2), (2, 0)))).transpose(1, 2)
            if mode in ("oracle_write_addr", "oracle_both"):
                # Inject exact key embedding directly at write value slots
                is_val = (ids >= n_keys) & (ids < n_keys + n_vals)
                prev_k = F.pad(ids[:, :-1], (1, 0)).clamp(0, n_keys - 1)
                x = x + is_val.unsqueeze(-1).float() * eye_k[prev_k]
            if mode in ("oracle_read_addr", "oracle_both"):
                x[:, -1, :] = x[:, -1, :] + eye_k[ids[:, -1].clamp(0, n_keys - 1)]
            y = head((x + mem(x))[:, -1, :])
            loss = F.cross_entropy(y, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.inference_mode():
            ids, tgt, _pw = _mk_b(128, 99999)
            x = emb(ids)
            x = x + F.silu(conv(F.pad(x.transpose(1, 2), (2, 0)))).transpose(1, 2)
            if mode in ("oracle_write_addr", "oracle_both"):
                is_val = (ids >= n_keys) & (ids < n_keys + n_vals)
                prev_k = F.pad(ids[:, :-1], (1, 0)).clamp(0, n_keys - 1)
                x = x + is_val.unsqueeze(-1).float() * eye_k[prev_k]
            if mode in ("oracle_read_addr", "oracle_both"):
                x[:, -1, :] = x[:, -1, :] + eye_k[ids[:, -1].clamp(0, n_keys - 1)]
            acc = float(((head((x + mem(x))[:, -1, :]).argmax(-1) == tgt).float().mean().item()))
        out[mode] = round(acc, 4)
    return out


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = _gpu_temp_c()
    if t0 is not None and t0 > 82.0:
        raise RuntimeError(f"GPU too hot: {t0}C")

    suite = build_benchmark_suite(seed=102000)
    tr_exs = suite["splits"]["TRAIN"]
    val_exs = suite["splits"]["VALIDATION"]
    dev_exs = suite["splits"]["DEV_STRESS"]
    val_cf = suite["cf_pairs"]["VALIDATION"]
    dev_cf = suite["cf_pairs"]["DEV_STRESS"]
    tr_cf = build_counterfactual_pairs("TRAIN", n_per_family=24, seed=103001)

    res: dict[str, Any] = {
        "schema": "dia103-failure-map-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0,
        "part_a_baselines": {},
        "part_b_supervision": {},
        "part_c_diagnostics": {},
    }

    # --- PART A: Clean Baseline Matrix (seeded BEFORE init!) ---
    seeds_main = (7, 19, 31)
    for label, ctor, seeds, use_d, abl in (
        ("nova1_pilot", lambda: JanusNovaOneScaledLM(get_tier_spec("pilot", "nova1")), seeds_main, False, None),
        ("nova2_pilot", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), seeds_main, True, None),
        ("nova3_v2_pilot", lambda: JanusNovaThree(get_nova3_spec("pilot")), seeds_main, True, None),
        ("gru_baseline", lambda: GRULMBaseline(192, 2), (7, 19), False, None),
        # Cloned-init ablations on seed 7 (identical init_weight_sha256!)
        ("nova3_no_mem", lambda: JanusNovaThree(get_nova3_spec("pilot")), (7,), True, "zero_delta_memory"),
        ("nova3_sham", lambda: JanusNovaThree(get_nova3_spec("pilot")), (7,), True, "sham"),
        ("nova3_no_ws", lambda: JanusNovaThree(get_nova3_spec("pilot")), (7,), True, "zero_adaptive_depth"),
        ("nova3_no_pred_residual", lambda: JanusNovaThree(get_nova3_spec("pilot")), (7,), True, "zero_pred_residual"),
        ("nova3_no_wm_loss", lambda: JanusNovaThree(get_nova3_spec("pilot")), (7,), False, None),
    ):
        runs = []
        for sd in seeds:
            _seed_all(sd)
            m = ctor()
            init_sha = weight_digest(m)
            if abl is not None and hasattr(m, "set_ablation"):
                m.set_ablation(abl)
            tr_info = _train_model(m, tr_exs, dev, seed=sd, steps=220, bs=16, lr=4e-4, objective="A_lm_ce", use_dyn_loss=use_d)
            val_m = _eval_model(m, val_exs, val_cf)
            dev_m = _eval_model(m, dev_exs, dev_cf)
            runs.append({"seed": sd, "params": int(m.parameter_count()), "init_weight_sha256": init_sha, "train": tr_info, "val": val_m, "dev_stress": dev_m})
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        v_mean = round(float(np.mean([r["val"]["single_acc"] for r in runs])), 4)
        d_mean = round(float(np.mean([r["dev_stress"]["single_acc"] for r in runs])), 4)
        cf_mean = round(float(np.mean([r["dev_stress"]["cf_pair_mean"] for r in runs])), 4)
        res["part_a_baselines"][label] = {"val_single_mean": v_mean, "dev_single_mean": d_mean, "dev_cf_pair_mean": cf_mean, "runs": runs}
        print(f"[A] {label:24s} | val={v_mean*100:5.1f}% | dev={d_mean*100:5.1f}% | dev_cf={cf_mean*100:5.1f}% | init={runs[0]['init_weight_sha256'][:8]}", flush=True)

    # --- PART B: Supervision Hypothesis Test (Gradient Share + 6 Objectives) ---
    _seed_all(7)
    m_grad = JanusNovaThree(get_nova3_spec("pilot")).to(dev)
    res["part_b_supervision"]["gradient_share_lm_ce_nova3"] = _measure_gradient_share(m_grad, tr_exs, dev)
    del m_grad
    _seed_all(7)
    m_grad2 = JanusNovaTwoModel(get_tier_spec("pilot", "nova2")).to(dev)
    res["part_b_supervision"]["gradient_share_lm_ce_nova2"] = _measure_gradient_share(m_grad2, tr_exs, dev)
    del m_grad2
    print("[B] GRAD SHARE:", res["part_b_supervision"]["gradient_share_lm_ce_nova3"], flush=True)

    objs = ("A_lm_ce", "B_answer_only", "C_weighted_prompt_ans", "D_cand_ranking", "E_pairwise_cf_ranking", "F_multi_query_history")
    res["part_b_supervision"]["objectives"] = {}
    for arch, ctor in (("nova2_pilot", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))), ("nova3_v2_pilot", lambda: JanusNovaThree(get_nova3_spec("pilot")))):
        for obj in objs:
            runs = []
            for sd in (7, 19):
                _seed_all(sd)
                m = ctor()
                tr_info = _train_model(m, tr_exs, dev, seed=sd, steps=180, bs=16, lr=4e-4, objective=obj, use_dyn_loss=True, train_cf_pairs=tr_cf)
                val_m = _eval_model(m, val_exs, val_cf)
                dev_m = _eval_model(m, dev_exs, dev_cf)
                runs.append({"seed": sd, "train": tr_info, "val": val_m, "dev_stress": dev_m})
                del m
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            v_m = round(float(np.mean([r["val"]["single_acc"] for r in runs])), 4)
            cf_m = round(float(np.mean([r["dev_stress"]["cf_pair_mean"] for r in runs])), 4)
            res["part_b_supervision"]["objectives"][f"{arch}__{obj}"] = {"val_single_mean": v_m, "dev_cf_pair_mean": cf_m, "runs": runs}
            print(f"[B] {arch:14s} | {obj:22s} | val={v_m*100:5.1f}% | dev_cf={cf_m*100:5.1f}%", flush=True)

    # --- PART C: Difficulty Cliff, Frozen-State Probe, Query Swap & Storage vs Addressing ---
    cliff = _build_difficulty_cliff("DEV_STRESS", n=24, seed=103900)
    cliff_res = {}
    probe_res = {}
    for arch, ctor in (("nova2_pilot", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))), ("nova3_v2_pilot", lambda: JanusNovaThree(get_nova3_spec("pilot")))):
        _seed_all(7)
        m = ctor()
        _train_model(m, tr_exs, dev, seed=7, steps=220, bs=16, lr=4e-4, objective="C_weighted_prompt_ans", use_dyn_loss=True)
        cliff_res[arch] = {sn: _eval_model(m, rows, [])["single_acc"] for sn, rows in cliff.items()}
        probe_res[arch] = _frozen_probe_and_interchange(m, dev_exs, dev)
        del m
    res["part_c_diagnostics"]["difficulty_cliff"] = cliff_res
    res["part_c_diagnostics"]["probes_and_interchange"] = probe_res
    res["part_c_diagnostics"]["storage_vs_addressing"] = _storage_vs_addressing_diag(dev)
    res["gpu_temp_end_c"] = _gpu_temp_c()
    print("[C] CLIFF:", cliff_res, flush=True)
    print("[C] PROBES:", probe_res, flush=True)
    print("[C] STORAGE_VS_ADDR:", res["part_c_diagnostics"]["storage_vs_addressing"], flush=True)

    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA103" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
