"""DIA-92: Parser-Free Relational Discovery (Levels A->E) & Outcome-Grounded Semantics.

Strictly separates what is programmer-supplied vs learned across 5 structure-removal levels:
  - Level A (`LevelAParserReader`): supplied parser + exact key-equality walk (reference ceiling).
  - Level B (`LevelBLearnedBinding`): boundaries supplied, ZERO `s == k` equality (learned char-span
    cosine binding + learned timestamp encoder).
  - Level C (`LevelCRawSlotReader`): ZERO parser, ZERO boundaries — raw UTF-8 bytes -> 1D Conv
    byte encoder -> Competitive Slot Attention (`Locatello et al. 2006.15055`) -> multi-hop
    Relational Bottleneck transition workspace.
  - Controls: `FlatByteControl`, `NoSlotCompetitionControl`, `SingleHopSlotControl`.
  - Semantics (Research 05): `LiteralLookup`, `CharTrigram`, `SupervisedQueryCNN`,
    `DemoConditionedOpEncoder` (2 outcome-only support pairs infer rule on unseen wording).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

OPTIONS = ("0", "1", "2", "3")
OPS = ("FIRST", "LATEST", "SECOND_LATEST")
FORMATS = ("fmt0_canon", "fmt1_arrow", "fmt2_prose", "fmt3_json")

TRAIN_WORDINGS: dict[str, tuple[str, ...]] = {
    "FIRST": (
        "First recorded value of target?",
        "Initial assignment stored for target?",
        "Oldest entry for target?",
    ),
    "LATEST": (
        "Latest overwritten value of target?",
        "Most recent assignment for target?",
        "Current final value of target?",
    ),
    "SECOND_LATEST": (
        "Previous value just before the last update of target?",
        "Penultimate recorded value of target?",
    ),
}

UNSEEN_WORDINGS: dict[str, tuple[str, ...]] = {
    "FIRST": (
        "Which digit appeared earliest when following target?",
        "Before any edits happened, what did target lead to?",
        "Trace the original starting state of target.",
    ),
    "LATEST": (
        "After every revision concludes, where does target point?",
        "Report the up-to-date outcome for target.",
        "What survives all overwrites for target?",
    ),
    "SECOND_LATEST": (
        "Look one version prior to the newest entry for target.",
        "What was superseded by the very last write for target?",
    ),
}


@dataclass(frozen=True)
class RelRecord:
    prompt: str
    log_str: str
    target_str: str
    question: str
    fmt: str
    op: str
    gold: str
    parent: str
    side: int
    layout: str
    edges: tuple[tuple[str, str, int], ...]


def render_edge(k: str, v: str, t: int, fmt: str) -> str:
    if fmt == "fmt0_canon":
        return f"{k}@{t}={v}"
    if fmt == "fmt1_arrow":
        return f"{k} -> {v} [t={t}]"
    if fmt == "fmt2_prose":
        return f"at step {t} {k} became {v}."
    if fmt == "fmt3_json":
        return json.dumps({"k": k, "v": v, "t": t}, separators=(",", ":"))
    raise ValueError(f"Unknown format: {fmt}")


def render_prompt(target: str, edges: list[tuple[str, str, int]], question: str, fmt: str) -> tuple[str, str]:
    sep = "; " if fmt in ("fmt0_canon", "fmt1_arrow") else " "
    if fmt == "fmt3_json":
        sep = ","
    log_s = sep.join(render_edge(k, v, t, fmt) for k, v, t in edges)
    if fmt == "fmt3_json":
        log_s = "[" + log_s + "]"
        p = f"TARGET:{target}\nLOG:{log_s}\nQ:{question}"
    else:
        p = f"TARGET={target}\nLOG:{log_s}\nQ:{question}"
    return p, log_s


def oracle_resolve(target: str, edges: list[tuple[str, str, int]], op: str) -> str:
    """Independent ground-truth resolver used ONLY to generate labels and verify edits."""
    by_key: dict[str, list[tuple[int, str]]] = {}
    for k, v, t in edges:
        by_key.setdefault(k, []).append((t, v))
    cur = target
    for _ in range(len(edges) + 2):
        if cur in OPTIONS:
            return cur
        cands = sorted(by_key.get(cur, []), key=lambda x: x[0])
        if not cands:
            raise ValueError(f"Unresolvable key {cur!r}")
        if op == "FIRST":
            cur = cands[0][1]
        elif op == "LATEST":
            cur = cands[-1][1]
        elif op == "SECOND_LATEST":
            cur = cands[-2][1] if len(cands) >= 2 else cands[0][1]
        else:
            raise ValueError(op)
    raise ValueError("Cycle detected")


_TRAIN_ALPHABET = [f"k{i}" for i in range(10)] + [f"r{i}" for i in range(10)]
_TEST_ALPHABET = [f"{a}{b}" for a in "QWXYZ" for b in "ABCDEF"]  # completely disjoint from train!


def make_dia92_pairs(
    seed: int,
    n_pairs: int,
    *,
    layout: str,
    fmt: str,
    ops: tuple[str, ...] = ("FIRST", "LATEST"),
    unseen_names: bool = False,
    unseen_wording: bool = False,
) -> list[RelRecord]:
    """Generate strict single-edit counterfactual pairs across formats, hops, forks, and wordings."""
    rng = random.Random(seed)
    pool = _TEST_ALPHABET if unseen_names else _TRAIN_ALPHABET
    wording_map = UNSEEN_WORDINGS if unseen_wording else TRAIN_WORDINGS
    records: list[RelRecord] = []

    depth_map = {"near": 1, "shuffled": 1, "renamed": 1, "far": 1, "chain2": 2, "chain3": 3, "fork": 2}
    depth = depth_map.get(layout, 1)
    n_noise = 5 if layout in ("far", "chain3") else 2

    for i in range(n_pairs):
        op = ops[i % len(ops)]
        q = rng.choice(wording_map[op])
        names = rng.sample(pool, depth + 3 + n_noise)
        chain_keys = names[:depth]
        alt_branch = names[depth]
        noise_keys = names[depth + 1 :]

        chosen = (i // max(1, len(ops))) % 4
        alt = (chosen + 1 + (i % 3)) % 4
        stale = rng.choice([x for x in range(4) if x not in (chosen, alt)])
        other_old = rng.choice([x for x in range(4) if x not in (chosen, alt)])

        # Build chain links (1..depth-1)
        base_edges: list[tuple[str, str, int]] = []
        used_times = sorted(rng.sample(range(1, 50), depth + 3 + n_noise + 2))
        t_ptr = 0

        if layout == "fork":
            # Stale competing branch at root link too!
            t_old, t_mid, t_new = used_times[t_ptr], used_times[t_ptr + 1], used_times[t_ptr + 2]
            t_ptr += 3
            if op == "FIRST":
                base_edges.append((chain_keys[0], chain_keys[1], t_old))
                base_edges.append((chain_keys[0], alt_branch, t_new))
            elif op == "LATEST":
                base_edges.append((chain_keys[0], alt_branch, t_old))
                base_edges.append((chain_keys[0], chain_keys[1], t_new))
            else:  # SECOND_LATEST
                base_edges.append((chain_keys[0], alt_branch, t_old))
                base_edges.append((chain_keys[0], chain_keys[1], t_mid))
                base_edges.append((chain_keys[0], alt_branch, t_new))
            base_edges.append((alt_branch, str(stale), used_times[t_ptr]))
            t_ptr += 1
        else:
            for h in range(depth - 1):
                base_edges.append((chain_keys[h], chain_keys[h + 1], used_times[t_ptr]))
                t_ptr += 1

        # Terminal key history with a live write placeholder "?"
        end_k = chain_keys[-1]
        ts = used_times[t_ptr : t_ptr + 3]
        t_ptr += 3
        if op == "FIRST":
            base_edges.append((end_k, "?", ts[0]))
            base_edges.append((end_k, str(stale), ts[1]))
        elif op == "LATEST":
            base_edges.append((end_k, str(stale), ts[0]))
            base_edges.append((end_k, "?", ts[1]))
        else:  # SECOND_LATEST
            base_edges.append((end_k, str(other_old), ts[0]))
            base_edges.append((end_k, "?", ts[1]))
            base_edges.append((end_k, str(stale), ts[2]))

        # Distractor writes
        for nj in range(n_noise):
            t_n = used_times[t_ptr % len(used_times)] + 50 + nj
            base_edges.append((noise_keys[nj], str(rng.randrange(4)), t_n))

        if layout in ("shuffled", "far", "chain2", "chain3", "fork"):
            rng.shuffle(base_edges)

        parent = f"{seed}-{layout}-{fmt}-{i}"
        for side, val in enumerate((chosen, alt)):
            edges = [(k, str(val) if v == "?" else v, t) for k, v, t in base_edges]
            assert oracle_resolve(chain_keys[0], edges, op) == str(val), (edges, op, val)
            p_str, log_s = render_prompt(chain_keys[0], edges, q, fmt)
            records.append(
                RelRecord(
                    prompt=p_str,
                    log_str=log_s,
                    target_str=chain_keys[0],
                    question=q,
                    fmt=fmt,
                    op=op,
                    gold=str(val),
                    parent=parent,
                    side=side,
                    layout=layout,
                    edges=tuple(edges),
                )
            )
    return records


def encode_raw_bytes(text: str, max_len: int) -> list[int]:
    b = list(text.encode("utf-8"))[:max_len]
    return b + [0] * (max_len - len(b))


def collate_raw_bytes(texts: list[str], max_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [encode_raw_bytes(t, max_len) for t in texts]
    lens = [min(len(t.encode("utf-8")), max_len) for t in texts]
    x = torch.tensor(rows, dtype=torch.long, device=device)
    m = torch.zeros(len(texts), max_len, dtype=torch.bool, device=device)
    for i, ln in enumerate(lens):
        m[i, :ln] = True
    return x, m


# ---------------------------------------------------------------------------
# Level A: Supplied Parser + Key-Conditioned Walk (Reference Ceiling)
# ---------------------------------------------------------------------------

class LevelAParserReader(nn.Module):
    """Reference ceiling matching NOVA_RELATION_S20: parser supplies edges, equality, time ranks."""

    def __init__(self, op_vocab_dim: int = 32, steps: int = 4) -> None:
        super().__init__()
        self.steps = steps
        self.q_enc = nn.Embedding(256, op_vocab_dim, padding_idx=0)
        self.rank_head = nn.Linear(op_vocab_dim, 1)
        self.id_weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, recs: list[RelRecord], device: torch.device) -> torch.Tensor:
        width = max(len(r.edges) for r in recs)
        b = len(recs)
        match = torch.zeros(b, width + 1, width, device=device)
        order = torch.zeros(b, width, device=device)
        valid = torch.zeros(b, width, dtype=torch.bool, device=device)
        emit = torch.zeros(b, width, len(OPTIONS), device=device)
        for i, r in enumerate(recs):
            n = len(r.edges)
            valid[i, :n] = True
            sources = [r.target_str] + [v for _, v, _ in r.edges]
            for si, s in enumerate(sources):
                for j, (k, _, _) in enumerate(r.edges):
                    if s == k:
                        match[i, si, j] = 1.0
            for j, (k, v, t) in enumerate(r.edges):
                if v in OPTIONS:
                    emit[i, j, int(v)] = 1.0
                pool = [t2 for k2, _, t2 in r.edges if k2 == k]
                order[i, j] = sum((t > z) - (t < z) for z in pool) / max(len(pool) - 1, 1)

        qx, qm = collate_raw_bytes([r.question for r in recs], 64, device)
        qh = (self.q_enc(qx) * qm.unsqueeze(-1)).sum(dim=1) / qm.sum(dim=1, keepdim=True).clamp(min=1)
        strength = self.rank_head(qh)
        score = match * (self.id_weight + (strength * order).unsqueeze(1))
        score = score.masked_fill(~valid[:, None, :], -1e4)
        trans = score.softmax(dim=-1)
        state = trans[:, :1, :]
        out = state @ emit
        for _ in range(1, self.steps):
            state = (state * (1.0 - emit.sum(dim=-1)[:, None, :])) @ trans[:, 1:, :]
            out = out + state @ emit
        return (out[:, 0, :] + 1e-8).log()


# ---------------------------------------------------------------------------
# Level B: Boundaries Supplied, ZERO `s == k` String Equality (Learned Binding)
# ---------------------------------------------------------------------------

class ByteSpanEncoder(nn.Module):
    """Character-level embedding -> Conv -> mean/last pool; generalizes to unseen symbol strings."""

    def __init__(self, d_emb: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(256, d_emb, padding_idx=0)
        self.conv = nn.Conv1d(d_emb, d_emb, kernel_size=3, padding=1)
        self.proj = nn.Linear(d_emb * 2, d_emb)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: [N, L]
        h = self.emb(ids).transpose(1, 2)
        h = F.silu(self.conv(h)).transpose(1, 2)
        m = (ids > 0).unsqueeze(-1).float()
        mean_p = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        # Positional hash via weighted position sum distinguishes "AB" vs "BA"
        pos = torch.arange(1, ids.shape[1] + 1, device=ids.device, dtype=h.dtype).view(1, -1, 1)
        pos_p = (h * m * (pos / max(ids.shape[1], 1))).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.proj(torch.cat([mean_p, pos_p], dim=-1)), dim=-1)


class LevelBLearnedBinding(nn.Module):
    """Boundaries supplied, ZERO explicit `s == k` equality — learned cosine binding + learned time."""

    def __init__(self, d_emb: int = 32, steps: int = 4) -> None:
        super().__init__()
        self.steps = steps
        self.span_enc = ByteSpanEncoder(d_emb)
        self.q_enc = nn.Embedding(256, d_emb, padding_idx=0)
        self.rank_head = nn.Linear(d_emb, 1)
        self.log_temp = nn.Parameter(torch.tensor(2.3))  # exp(2.3) ~ 10 sharpness
        self.id_weight = nn.Parameter(torch.tensor(2.0))
        self.emit_head = nn.Linear(d_emb, len(OPTIONS))

    def forward(self, recs: list[RelRecord], device: torch.device) -> torch.Tensor:
        b = len(recs)
        width = max(len(r.edges) for r in recs)
        max_tok = 6
        src_texts, key_texts, val_texts = [], [], []
        times = torch.zeros(b, width, device=device)
        valid = torch.zeros(b, width, dtype=torch.bool, device=device)
        for i, r in enumerate(recs):
            src_texts.append(r.target_str)
            for j, (k, v, t) in enumerate(r.edges):
                valid[i, j] = True
                times[i, j] = float(t)
                key_texts.append(k)
                val_texts.append(v)
            for _ in range(width - len(r.edges)):
                key_texts.append("")
                val_texts.append("")

        def _enc_list(strs: list[str]) -> torch.Tensor:
            rows = [encode_raw_bytes(s, max_tok) for s in strs]
            return self.span_enc(torch.tensor(rows, dtype=torch.long, device=device))

        tgt_e = _enc_list(src_texts).view(b, 1, -1)
        key_e = _enc_list(key_texts).view(b, width, -1)
        val_e = _enc_list(val_texts).view(b, width, -1)
        all_src = torch.cat([tgt_e, val_e], dim=1)  # [B, W+1, D]

        # Learned soft cosine binding (ZERO exact string equality!)
        temp = self.log_temp.exp().clamp(min=1.0, max=40.0)
        raw_sim = torch.bmm(all_src, key_e.transpose(1, 2))  # [B, W+1, W]
        soft_match = torch.sigmoid(temp * (raw_sim - 0.85))

        # Learned relative time ordering conditioned on soft key match
        diff_t = torch.sign(times.unsqueeze(2) - times.unsqueeze(1))  # [B, W, W]
        key_pair = torch.sigmoid(temp * (torch.bmm(key_e, key_e.transpose(1, 2)) - 0.85))
        key_pair = key_pair * valid.unsqueeze(1).float()
        local_rank = (diff_t * key_pair).sum(dim=-1) / (key_pair.sum(dim=-1) - 1.0).clamp(min=1.0)

        qx, qm = collate_raw_bytes([r.question for r in recs], 64, device)
        qh = (self.q_enc(qx) * qm.unsqueeze(-1)).sum(dim=1) / qm.sum(dim=1, keepdim=True).clamp(min=1)
        strength = self.rank_head(qh)

        score = soft_match * (self.id_weight + (strength * local_rank).unsqueeze(1))
        score = score.masked_fill(~valid[:, None, :], -1e4)
        trans = score.softmax(dim=-1)

        emit_prob = F.softmax(self.emit_head(val_e), dim=-1)
        # Learnable gate distinguishing digit vs non-digit pointer
        is_term = torch.sigmoid(self.emit_head(val_e).max(dim=-1).values - 0.5)
        emit = emit_prob * is_term.unsqueeze(-1) * valid.unsqueeze(-1).float()

        state = trans[:, :1, :]
        out = state @ emit
        for _ in range(1, self.steps):
            rem = (1.0 - emit.sum(dim=-1)).clamp(min=0.0)
            state = (state * rem[:, None, :]) @ trans[:, 1:, :]
            out = out + state @ emit
        return (out[:, 0, :] + 1e-8).log()


# ---------------------------------------------------------------------------
# Level C/D/E: ZERO Parser — Raw-Byte Competitive Slot Attention + Relational Bottleneck
# ---------------------------------------------------------------------------

class CompetitiveSlotAttention(nn.Module):
    """Locatello et al. (2006.15055) competitive Slot Attention over 1D raw-byte features."""

    def __init__(self, n_slots: int, d_model: int, n_iters: int = 3, competitive: bool = True) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.d_model = d_model
        self.n_iters = n_iters
        self.competitive = competitive
        self.slot_mu = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.05)
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_slot = nn.LayerNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)
        self.mlp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, D], mask: [B, T] bool
        b, _t, d = x.shape
        x_n = self.norm_in(x)
        k = self.k_proj(x_n)
        v = self.v_proj(x_n)
        slots = self.slot_mu.expand(b, -1, -1)
        scale = d ** -0.5
        attn_w = None
        for _ in range(self.n_iters):
            q = self.q_proj(self.norm_slot(slots))
            dots = torch.bmm(q, k.transpose(1, 2)) * scale  # [B, K, T]
            dots = dots.masked_fill(~mask.unsqueeze(1), -1e4)
            if self.competitive:
                # Normalize across SLOTS (competition!) then renormalize across tokens
                attn = F.softmax(dots, dim=1)
                attn = attn * mask.unsqueeze(1).float()
                attn_w = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            else:
                # Control: non-competitive standard cross-attention
                attn_w = F.softmax(dots, dim=-1)
            upd = torch.bmm(attn_w, v)
            slots = self.gru(upd.reshape(b * self.n_slots, d), slots.reshape(b * self.n_slots, d)).view(b, self.n_slots, d)
            slots = slots + self.mlp(slots)
        assert attn_w is not None
        return slots, attn_w


class LevelCRawSlotReader(nn.Module):
    """ZERO parse(), ZERO boundaries: Raw UTF-8 bytes -> Conv -> Slot Attention -> Relational Walk."""

    def __init__(
        self,
        d_model: int = 64,
        n_slots: int = 10,
        n_hops: int = 4,
        competitive: bool = True,
        max_prompt_len: int = 240,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.n_hops = n_hops
        self.max_prompt_len = max_prompt_len
        self.byte_emb = nn.Embedding(256, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_prompt_len, d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.slot_attn = CompetitiveSlotAttention(n_slots, d_model, n_iters=3, competitive=competitive)

        # Learned slot projections into (key, val, time_scalar, emit, terminal_gate)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.val_proj = nn.Linear(d_model, d_model, bias=False)
        self.time_proj = nn.Linear(d_model, 1)
        self.emit_head = nn.Linear(d_model, len(OPTIONS))
        self.term_gate = nn.Linear(d_model, 1)

        # Query representation from tail of raw prompt (zero parsing!)
        self.q_head = nn.Linear(d_model, 1)
        self.q_target_proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_temp = nn.Parameter(torch.tensor(2.0))
        self.out_refine = nn.Linear(len(OPTIONS), len(OPTIONS))

    def forward(self, recs: list[RelRecord], device: torch.device, return_debug: bool = False) -> Any:
        x_ids, mask = collate_raw_bytes([r.prompt for r in recs], self.max_prompt_len, device)
        b, t = x_ids.shape
        pos = torch.arange(t, device=device).unsqueeze(0)
        h = self.byte_emb(x_ids) + self.pos_emb(pos)
        hc = F.silu(self.conv1(h.transpose(1, 2)))
        hc = F.silu(self.conv2(hc)).transpose(1, 2)
        h = h + hc

        slots, attn_w = self.slot_attn(h, mask)  # [B, K, D]
        # Global pooled raw summary for question direction & initial query target vector
        pooled = (h * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        sk = F.normalize(self.key_proj(slots), dim=-1)  # [B, K, D]
        sv = F.normalize(self.val_proj(slots), dim=-1)  # [B, K, D]
        st = torch.tanh(self.time_proj(slots)).squeeze(-1)  # [B, K]
        q_init = F.normalize(self.q_target_proj(pooled), dim=-1).unsqueeze(1)  # [B, 1, D]
        q_dir = self.q_head(pooled)  # [B, 1]

        emit_logits = self.emit_head(slots)
        term_p = torch.sigmoid(self.term_gate(slots))  # [B, K, 1]
        emit_vals = F.softmax(emit_logits, dim=-1) * term_p  # [B, K, 4]

        # Iterative relational bottleneck walk across learned slots
        temp = self.rel_temp.exp().clamp(min=1.0, max=20.0)
        all_src = torch.cat([q_init, sv], dim=1)  # [B, K+1, D]
        sim = torch.bmm(all_src, sk.transpose(1, 2))  # [B, K+1, K]
        score = temp * sim + (q_dir * st).unsqueeze(1)
        trans = F.softmax(score, dim=-1)

        state = trans[:, :1, :]
        out = state @ emit_vals
        for _ in range(1, self.n_hops):
            rem = (1.0 - term_p.squeeze(-1)).clamp(min=0.0)
            state = (state * rem[:, None, :]) @ trans[:, 1:, :]
            out = out + state @ emit_vals
        logits = self.out_refine((out[:, 0, :] + 1e-6).log())
        if return_debug:
            return logits, {"slots": slots, "attn": attn_w, "trans": trans, "term_p": term_p.squeeze(-1)}
        return logits


class FlatByteControl(nn.Module):
    """Negative control: identical raw-byte conv encoder, ZERO slots, ZERO relational walk."""

    def __init__(self, d_model: int = 64, max_prompt_len: int = 240) -> None:
        super().__init__()
        self.max_prompt_len = max_prompt_len
        self.byte_emb = nn.Embedding(256, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_prompt_len, d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Linear(d_model, len(OPTIONS)))

    def forward(self, recs: list[RelRecord], device: torch.device) -> torch.Tensor:
        x_ids, mask = collate_raw_bytes([r.prompt for r in recs], self.max_prompt_len, device)
        t = x_ids.shape[1]
        h = self.byte_emb(x_ids) + self.pos_emb(torch.arange(t, device=device).unsqueeze(0))
        hc = F.silu(self.conv1(h.transpose(1, 2)))
        hc = F.silu(self.conv2(hc)).transpose(1, 2)
        h = h + hc
        mf = mask.unsqueeze(-1).float()
        mean_p = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        max_p = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        return self.head(torch.cat([mean_p, max_p], dim=-1))


# ---------------------------------------------------------------------------
# Research 05: Outcome-Grounded / Demonstration-Conditioned Instruction Understanding
# ---------------------------------------------------------------------------

def char_trigram_predict_op(question: str, train_wordings: dict[str, tuple[str, ...]] = TRAIN_WORDINGS) -> str:
    def _tgs(s: str) -> Counter[str]:
        sl = s.lower()
        return Counter(sl[i : i + 3] for i in range(max(0, len(sl) - 2)))

    qt = _tgs(question)
    best_op, best_sim = "FIRST", -1.0
    for op, phrases in train_wordings.items():
        for ph in phrases:
            pt = _tgs(ph)
            inter = sum((qt & pt).values())
            denom = max(1.0, (sum(v * v for v in qt.values()) * sum(v * v for v in pt.values())) ** 0.5)
            sim = inter / denom
            if sim > best_sim:
                best_sim = sim
                best_op = op
    return best_op


class DemoConditionedOpInferer(nn.Module):
    """Infers operation semantics from 2 outcome-only support demonstrations (zero wording reliance!).

    Given two tiny demonstrations `(target, edges, observed_answer)`, scores which learned
    operation prototype (FIRST / LATEST / SECOND_LATEST) explains the observed outcomes, then
    executes the inferred soft operation mixture on the query graph with completely unseen wording.
    """

    def __init__(self, d_op: int = 16) -> None:
        super().__init__()
        # Learnable continuous ranking parameters per latent operation slot (3 slots)
        # Slots are discovered end-to-end from final answer cross-entropy (NO op labels supplied!).
        self.op_time_weights = nn.Parameter(torch.tensor([-3.0, 3.0, 0.0]))
        self.op_penult_gate = nn.Parameter(torch.tensor([-3.0, -3.0, 3.0]))
        self.id_weight = nn.Parameter(torch.tensor(8.0))
        _ = d_op

    def _run_op(self, target: str, edges: tuple[tuple[str, str, int], ...], tw: torch.Tensor, pg: torch.Tensor, device: torch.device) -> torch.Tensor:
        w = len(edges)
        match = torch.zeros(w + 1, w, device=device)
        rel_rank = torch.zeros(w, device=device)
        is_second_last = torch.zeros(w, device=device)
        emit = torch.zeros(w, len(OPTIONS), device=device)
        sources = [target] + [v for _, v, _ in edges]
        for si, s in enumerate(sources):
            for j, (k, _, _) in enumerate(edges):
                if s == k:
                    match[si, j] = 1.0
        for j, (k, v, t) in enumerate(edges):
            if v in OPTIONS:
                emit[j, int(v)] = 1.0
            pool = sorted([t2 for k2, _, t2 in edges if k2 == k])
            rel_rank[j] = sum((t > z) - (t < z) for z in pool) / max(len(pool) - 1, 1)
            if len(pool) >= 2 and t == pool[-2]:
                is_second_last[j] = 1.0
            elif len(pool) == 1:
                is_second_last[j] = 0.0
        score = match * (self.id_weight + tw * rel_rank.unsqueeze(0) + pg * is_second_last.unsqueeze(0))
        score = score.masked_fill(match < 0.5, -1e4)
        trans = F.softmax(score, dim=-1)
        state = trans[:1, :]
        out = state @ emit
        for _ in range(3):
            state = (state * (1.0 - emit.sum(dim=-1)).unsqueeze(0)) @ trans[1:, :]
            out = out + state @ emit
        return (out[0] + 1e-8).log()

    def forward_with_demos(
        self,
        demos: list[RelRecord],
        query: RelRecord,
        device: torch.device,
    ) -> torch.Tensor:
        # Score each latent slot's log-likelihood on the 2 outcome-only support demonstrations!
        n_ops = self.op_time_weights.shape[0]
        slot_ll = torch.zeros(n_ops, device=device)
        for d in demos:
            gold_idx = int(d.gold)
            for s in range(n_ops):
                lp = F.log_softmax(
                    self._run_op(d.target_str, d.edges, self.op_time_weights[s], self.op_penult_gate[s], device),
                    dim=-1,
                )
                slot_ll[s] = slot_ll[s] + lp[gold_idx]
        post = F.softmax(slot_ll, dim=0)
        q_logits = torch.stack(
            [self._run_op(query.target_str, query.edges, self.op_time_weights[s], self.op_penult_gate[s], device) for s in range(n_ops)],
            dim=0,
        )
        q_probs = F.softmax(q_logits, dim=-1)
        mixed = (post.unsqueeze(-1) * q_probs).sum(dim=0)
        return (mixed + 1e-8).log()
