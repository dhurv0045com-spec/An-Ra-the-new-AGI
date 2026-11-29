"""Avendi V8-Y6 neural architectures: SyntaxReader, MemoryBank, HaltingExecutor, and Monolithic S3/S20."""

from __future__ import annotations

from contextlib import contextmanager
import math
import random
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.palantiri import (
    validate_byte_decoder_resilience,
    validate_fp16_autocast_forward_backward,
)
from experiments.avendi_y4.models import (
    AvendiY4ByteModel,
    ENT_TO_IDX,
    IDX_TO_ENT,
    Y4TypedCompositionModel,
    get_y4_byte_spec,
)
from experiments.avendi_y4.tasks import ENTITY_64
from experiments.avendi_y6.tasks import bellman_voi_oracle, build_executor_episodes, build_reader_items

_ENT_RE = re.compile(r"([A-H][0-7])")


def decode_bytes_safe(tokens: Sequence[int]) -> str:
    """Lossy-decode arbitrary predicted token IDs including invalid 0xB5 without raising."""
    out = UTF8.decode_lossy(tokens, strip_special=True)
    return out[0] if isinstance(out, tuple) else str(out)


class AvendiY6SyntaxReader(nn.Module):
    """Wraps frozen-architecture AvendiY4ByteModel (S3 backbone) with local conv + FP32 edge-link scorer."""

    def __init__(self, *, seed: int = 7, cpu_canary: bool = True) -> None:
        super().__init__()
        self.spec = get_y4_byte_spec("S3", cpu_canary=cpu_canary)
        self.canary = bool(cpu_canary)
        self.base = AvendiY4ByteModel(self.spec, seed=seed, use_aux=True)
        # Alias `.core` directly onto wrapped base core for zero-confound backbone compatibility.
        self.core = self.base.core
        w = int(self.spec.width)
        torch.manual_seed(seed + 17)
        self.local_conv = nn.Conv1d(w, w, kernel_size=3, padding=0, bias=False)
        nn.init.zeros_(self.local_conv.weight)
        self.role_head = nn.Linear(w, 4)  # {0: other, 1: key, 2: val, 3: query}
        link_dim = 32 if cpu_canary else 64
        self.link_src = nn.Linear(w, link_dim)
        self.link_dst = nn.Linear(w, link_dim)
        self.link_dim = link_dim

    def encode_features(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, hidden, _ = self.base.forward_tokens(token_ids)
        non_pad = (token_ids != UTF8.pad_id).unsqueeze(-1).to(hidden.dtype)
        h_clean = hidden * non_pad
        conv_in = F.pad(h_clean.transpose(1, 2).float(), (2, 0))
        conv_delta = self.local_conv(conv_in).transpose(1, 2).to(hidden.dtype) * non_pad
        feat = h_clean + 0.1 * conv_delta
        return logits, feat

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_features(token_ids)

    def span_and_link_logits(
        self,
        token_ids: torch.Tensor,
        span_positions: Sequence[tuple[list[tuple[int, int]], list[tuple[int, int]]]] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        _, feat = self.encode_features(token_ids)
        role_lg = self.role_head(feat.float())
        pair_scores: list[torch.Tensor] = []
        if span_positions is not None:
            for bi, (k_spans, v_spans) in enumerate(span_positions):
                if not k_spans or not v_spans:
                    pair_scores.append(torch.zeros((0, 0), device=feat.device, dtype=torch.float32))
                    continue
                k_vecs = torch.stack([feat[bi, lo : hi + 1].float().mean(dim=0) for lo, hi in k_spans], dim=0)
                v_vecs = torch.stack([feat[bi, lo : hi + 1].float().mean(dim=0) for lo, hi in v_spans], dim=0)
                sc = torch.matmul(self.link_src(k_vecs).float(), self.link_dst(v_vecs).float().t()) / math.sqrt(float(self.link_dim))
                pair_scores.append(sc)
        return role_lg, pair_scores

    @torch.no_grad()
    def extract_graph_from_text(self, prompts: Sequence[str]) -> list[dict[str, Any]]:
        """Batched neural extraction of (rows, query) without calling strict UTF8.decode."""
        dev = next(self.parameters()).device
        max_ctx = int(self.spec.context_length)
        ans_tok = UTF8.special(SpecialToken.ANSWER)
        ids_list: list[list[int]] = []
        for p in prompts:
            fr = list(UTF8.frame(p, "").ids)
            if ans_tok in fr:
                fr = fr[: fr.index(ans_tok)]
            ids_list.append(fr[:max_ctx])
        max_l = max(len(x) for x in ids_list) if ids_list else 1
        pad_x = torch.full((len(ids_list), max_l), UTF8.pad_id, device=dev, dtype=torch.long)
        for i, seq in enumerate(ids_list):
            pad_x[i, : len(seq)] = torch.tensor(seq, device=dev, dtype=torch.long)
        _, feat = self.encode_features(pad_x)
        role_preds = self.role_head(feat.float()).argmax(-1).tolist()

        out: list[dict[str, Any]] = []
        for i, seq in enumerate(ids_list):
            preds = role_preds[i][: len(seq)]
            groups: dict[int, list[tuple[str, int, int]]] = {1: [], 2: [], 3: []}
            cur_toks: list[int] = []
            cur_start = 0
            prev = 0
            for pos, (tok, lbl) in enumerate(zip([*seq, 0], [*preds, 0])):
                if lbl != prev:
                    if prev in groups and cur_toks:
                        txt = decode_bytes_safe(cur_toks)
                        m = _ENT_RE.search(txt)
                        if m:
                            groups[prev].append((m.group(1), cur_start, pos - 1))
                    cur_toks = []
                if lbl in groups and tok >= 4:
                    if not cur_toks:
                        cur_start = pos
                    cur_toks.append(tok)
                prev = lbl

            k_ents = groups[1]
            v_ents = groups[2]
            q_ents = groups[3]
            rows: list[tuple[str, str]] = []
            if k_ents and v_ents:
                k_vecs = torch.stack([feat[i, ks : ke + 1].float().mean(dim=0) for _, ks, ke in k_ents], dim=0)
                v_vecs = torch.stack([feat[i, vs : ve + 1].float().mean(dim=0) for _, vs, ve in v_ents], dim=0)
                sc = torch.matmul(self.link_src(k_vecs).float(), self.link_dst(v_vecs).float().t())
                # Pair each predicted key cleanly to its highest-scoring distinct value span.
                used_v: set[int] = set()
                for ki, (k_txt, _, _) in enumerate(k_ents):
                    order = sc[ki].argsort(descending=True).tolist()
                    pick = next((vi for vi in order if vi not in used_v), None)
                    if pick is not None:
                        used_v.add(pick)
                        rows.append((k_txt, v_ents[pick][0]))
            query = q_ents[0][0] if q_ents else None
            valid = bool(rows) and (query is not None) and (len({k for k, _ in rows}) == len(rows))
            out.append({"rows": rows, "query": query, "valid": valid})
        return out


def _char_spans_to_token_targets(
    item: Mapping[str, Any],
    tok_len: int,
    *,
    sham: bool = False,
) -> tuple[torch.Tensor, list[tuple[int, int]], list[tuple[int, int]]]:
    y = torch.zeros(tok_len, dtype=torch.long)
    k_toks: list[tuple[int, int]] = []
    v_toks: list[tuple[int, int]] = []
    for lo, hi in item["key_spans"]:
        tl, th = min(lo + 1, tok_len - 1), min(hi, tok_len - 1)
        if tl <= th:
            y[tl : th + 1] = 1
            k_toks.append((tl, th))
    for lo, hi in item["val_spans"]:
        tl, th = min(lo + 1, tok_len - 1), min(hi, tok_len - 1)
        if tl <= th:
            y[tl : th + 1] = 2
            v_toks.append((tl, th))
    ql, qh = item["query_span"]
    tl, th = min(ql + 1, tok_len - 1), min(qh, tok_len - 1)
    if tl <= th:
        y[tl : th + 1] = 3
    if sham:
        # Preserve class frequencies while randomly shuffling prompt span tokens (independent of real roles).
        end = min(len(item["public_prompt"]) + 1, tok_len)
        true_l = y[:end].tolist()
        rng = random.Random(int.from_bytes(str(item["world_id"]).encode("utf-8"), "big") % (2**31))
        cand = true_l.copy()
        for _ in range(128):
            rng.shuffle(cand)
            if cand != true_l:
                break
        y[:end] = torch.tensor(cand, dtype=torch.long)
        if len(v_toks) > 1:
            rng.shuffle(v_toks)
    return y, k_toks, v_toks


def reader_loss(model: AvendiY6SyntaxReader, batch: Sequence[Mapping[str, Any]], *, sham: bool = False) -> torch.Tensor:
    dev = next(model.parameters()).device
    max_ctx = int(model.spec.context_length)
    ans_tok = UTF8.special(SpecialToken.ANSWER)
    ids_l, span_tgt_l, kv_pairs = [], [], []
    for item in batch:
        fr = list(UTF8.frame(item["public_prompt"], "").ids)
        if ans_tok in fr:
            fr = fr[: fr.index(ans_tok)]
        fr = fr[:max_ctx]
        sp_y, kt, vt = _char_spans_to_token_targets(item, len(fr), sham=sham)
        ids_l.append(fr)
        span_tgt_l.append(sp_y)
        kv_pairs.append((kt, vt))
    max_l = max(len(x) for x in ids_l)
    pad_x = torch.full((len(batch), max_l), UTF8.pad_id, device=dev, dtype=torch.long)
    pad_y = torch.full((len(batch), max_l), -100, device=dev, dtype=torch.long)
    for i, (fr, sy) in enumerate(zip(ids_l, span_tgt_l)):
        pad_x[i, : len(fr)] = torch.tensor(fr, device=dev, dtype=torch.long)
        pad_y[i, : len(fr)] = sy.to(dev)
    role_lg, link_scores = model.span_and_link_logits(pad_x, kv_pairs)
    loss = F.cross_entropy(role_lg.reshape(-1, 4), pad_y.reshape(-1), ignore_index=-100)
    link_losses = []
    for sc in link_scores:
        n = min(sc.shape[0], sc.shape[1])
        if n > 0:
            tgt = torch.arange(n, device=dev, dtype=torch.long)
            link_losses.append(F.cross_entropy(sc[:n, :n], tgt))
    if link_losses:
        loss = loss + 0.5 * torch.stack(link_losses).mean()
    return loss


class AvendiY6MemoryBank(nn.Module):
    """Multi-slot (K=16) persistent key-value entity memory with write, overwrite, and erase operations."""

    def __init__(self, slots: int = 16, num_entities: int = len(ENTITY_64)) -> None:
        super().__init__()
        self.slots = int(slots)
        self.num_entities = int(num_entities)
        self.freeze_writer = False

    def blank_state(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "keys": torch.zeros((batch_size, self.slots, self.num_entities), device=device, dtype=torch.float32),
            "vals": torch.zeros((batch_size, self.slots, self.num_entities), device=device, dtype=torch.float32),
            "valid": torch.zeros((batch_size, self.slots), device=device, dtype=torch.bool),
        }

    def write_facts(
        self,
        state: dict[str, torch.Tensor],
        rows_list: Sequence[Sequence[tuple[str, str]]],
    ) -> dict[str, torch.Tensor]:
        if self.freeze_writer:
            return state
        dev = state["keys"].device
        keys = state["keys"].clone()
        vals = state["vals"].clone()
        valid = state["valid"].clone()
        for bi, rows in enumerate(rows_list):
            for k_str, v_str in rows:
                if k_str not in ENT_TO_IDX or v_str not in ENT_TO_IDX:
                    continue
                k_ix, v_ix = ENT_TO_IDX[k_str], ENT_TO_IDX[v_str]
                k_oh = F.one_hot(torch.tensor(k_ix, device=dev), num_classes=self.num_entities).float()
                v_oh = F.one_hot(torch.tensor(v_ix, device=dev), num_classes=self.num_entities).float()
                # Check existing slot match to overwrite in-place, else pick first unused slot.
                sim = (keys[bi] @ k_oh) * valid[bi].float()
                best_idx = int(sim.argmax().item())
                if float(sim[best_idx].item()) > 0.5:
                    slot = best_idx
                else:
                    unused = torch.nonzero(~valid[bi], as_tuple=False)
                    slot = int(unused[0].item()) if unused.numel() > 0 else (len(rows) % self.slots)
                keys[bi, slot] = k_oh
                vals[bi, slot] = v_oh
                valid[bi, slot] = True
        return {"keys": keys, "vals": vals, "valid": valid}

    def forget_keys(self, state: dict[str, torch.Tensor], forget_list: Sequence[Sequence[str]]) -> dict[str, torch.Tensor]:
        if self.freeze_writer:
            return state
        dev = state["keys"].device
        keys = state["keys"].clone()
        vals = state["vals"].clone()
        valid = state["valid"].clone()
        for bi, fkeys in enumerate(forget_list):
            for fk in fkeys:
                if fk not in ENT_TO_IDX:
                    continue
                k_oh = F.one_hot(torch.tensor(ENT_TO_IDX[fk], device=dev), num_classes=self.num_entities).float()
                hits = (keys[bi] @ k_oh) > 0.5
                keys[bi, hits] = 0.0
                vals[bi, hits] = 0.0
                valid[bi, hits] = False
        return {"keys": keys, "vals": vals, "valid": valid}


class AvendiY6HaltingExecutor(nn.Module):
    """Variable-depth halting executor over union(live_rows, mem_slots) with targeted VoI query head."""

    def __init__(self, arch: str = "categorical", width: int = 128, *, seed: int = 7, sham: bool = False) -> None:
        super().__init__()
        self.arch = str(arch)
        self.width = int(width)
        self.vocab_size = len(ENTITY_64)
        self.sham = bool(sham)
        torch.manual_seed(seed)
        self.emb = nn.Embedding(self.vocab_size + 1, self.width)
        self.q_proj = nn.Linear(self.width, self.width, bias=False)
        self.k_proj = nn.Linear(self.width, self.width, bias=False)
        if self.arch == "continuous":
            self.gru = nn.GRUCell(self.width, self.width)
            self.out_head = nn.Linear(self.width, self.vocab_size)
        elif self.arch == "dense":
            self.step_mlp = nn.Sequential(nn.Linear(self.width * 2, self.width * 2), nn.ReLU(), nn.Linear(self.width * 2, self.width))
            self.out_head = nn.Linear(self.width, self.vocab_size)
        # Halt probability head and VoI action head taking [max_match_logit, cost, tool_available]
        self.halt_head = nn.Linear(3, 2)  # {0: continue, 1: halt/no_outgoing}
        self.voi_head = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))  # {0: ANSWER, 1: QUERY, 2: ABSTAIN}
        self.memory = AvendiY6MemoryBank()
        self._ablation_mode: str | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_halt"):
        prev = self._ablation_mode
        self._ablation_mode = str(mode)
        prev_fw = self.memory.freeze_writer
        if mode == "freeze_writer":
            self.memory.freeze_writer = True
        try:
            yield mode
        finally:
            self._ablation_mode = prev
            self.memory.freeze_writer = prev_fw

    def _state_emb(self, cur: torch.Tensor) -> torch.Tensor:
        if self.arch == "categorical":
            return cur @ self.emb.weight[: self.vocab_size]
        return cur

    def _step(
        self,
        cur: torch.Tensor,
        edge_k: torch.Tensor,
        edge_v_oh: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur_e = self._state_emb(cur)
        q_v = self.q_proj(cur_e)
        # Compute attention keys over soft/one-hot entity key vectors in FP32 for AMP safety
        all_e_emb = self.emb.weight[: self.vocab_size].float()
        edge_k_e = torch.matmul(edge_k.float(), all_e_emb)
        k_v = self.k_proj(edge_k_e.to(self.k_proj.weight.dtype)).float()
        if edge_k.shape[1] == 0:
            max_match = torch.full((cur.shape[0],), -10.0, device=cur.device, dtype=torch.float32)
            return cur, max_match, self._to_logits(cur)
        with torch.autocast(device_type=cur.device.type, enabled=False):
            scores = torch.bmm(q_v.float().unsqueeze(1), k_v.float().transpose(1, 2)).squeeze(1) / math.sqrt(float(self.width))
            scores_f32 = scores.masked_fill(~edge_mask, -1e9)
            has_any_edge = edge_mask.any(dim=-1)
            raw_max = torch.where(
                has_any_edge,
                scores_f32.max(dim=-1).values,
                torch.full((cur.shape[0],), -10.0, device=cur.device, dtype=torch.float32),
            )
            max_match = raw_max.clamp(-20.0, 20.0)
            attn = F.softmax(scores_f32, dim=-1) * edge_mask.float()
            attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-9)
            pooled_oh = torch.bmm(attn.unsqueeze(1), edge_v_oh.float()).squeeze(1)
        if self.arch == "categorical":
            nxt = pooled_oh
        elif self.arch == "continuous":
            pooled = torch.matmul(pooled_oh, all_e_emb).to(cur.dtype)
            nxt = self.gru(pooled, cur)
        else:
            pooled = torch.matmul(pooled_oh, all_e_emb).to(cur.dtype)
            nxt = cur + self.step_mlp(torch.cat([cur, pooled], dim=-1))
        return nxt, max_match, self._to_logits(nxt)

    def _to_logits(self, state: torch.Tensor) -> torch.Tensor:
        if self.arch == "categorical":
            return torch.log(state.float().clamp_min(1e-7))
        return self.out_head(state).float()

    def forward_rollout(
        self,
        live_rows_list: Sequence[Sequence[tuple[str, str]]],
        queries: Sequence[str],
        mem_state: dict[str, torch.Tensor],
        costs: Sequence[float],
        tool_avail: Sequence[bool],
        *,
        max_steps: int = 10,
        hidden_bridges: Sequence[Mapping[str, str] | None] | None = None,
        allow_tool_exec: bool = False,
    ) -> dict[str, Any]:
        dev = next(self.parameters()).device
        bsz = len(queries)
        if self._ablation_mode == "erase_memory":
            mem_use = self.memory.blank_state(bsz, dev)
        elif self._ablation_mode == "shuffle_memory":
            perm = torch.randperm(bsz, device=dev) if bsz > 1 else torch.zeros(1, dtype=torch.long, device=dev)
            mem_use = {k: v[perm] for k, v in mem_state.items()}
        else:
            mem_use = mem_state

        max_live = max((len(r) for r in live_rows_list), default=0)
        live_k = torch.zeros((bsz, max_live, self.vocab_size), device=dev, dtype=torch.float32)
        live_v = torch.zeros((bsz, max_live, self.vocab_size), device=dev, dtype=torch.float32)
        live_m = torch.zeros((bsz, max_live), device=dev, dtype=torch.bool)
        for bi, rows in enumerate(live_rows_list):
            for ri, (ks, vs) in enumerate(rows):
                if ks in ENT_TO_IDX and vs in ENT_TO_IDX:
                    live_k[bi, ri, ENT_TO_IDX[ks]] = 1.0
                    live_v[bi, ri, ENT_TO_IDX[vs]] = 1.0
                    live_m[bi, ri] = True

        # Union of live rows + persistent memory slots
        edge_k = torch.cat([live_k, mem_use["keys"]], dim=1)
        edge_v = torch.cat([live_v, mem_use["vals"]], dim=1)
        edge_m = torch.cat([live_m, mem_use["valid"]], dim=1)

        q_idx = torch.tensor([ENT_TO_IDX.get(q, 0) for q in queries], device=dev, dtype=torch.long)
        cur = F.one_hot(q_idx, num_classes=self.vocab_size).float() if self.arch == "categorical" else self.emb(q_idx)

        steps_cap = 1 if self._ablation_mode == "disable_halt" else int(max_steps)
        finished = torch.zeros(bsz, device=dev, dtype=torch.bool)
        final_state = cur.clone()
        halt_probs_steps: list[torch.Tensor] = []
        min_match_hist = torch.full((bsz,), 20.0, device=dev, dtype=torch.float32)
        step_logits_hist: list[torch.Tensor] = []

        # Track whether a dead-end node matched nothing, triggering targeted VoI evaluation once.
        stalled_match = torch.zeros(bsz, device=dev, dtype=torch.float32)
        queried = [False] * bsz
        edge_k_cur, edge_v_cur, edge_m_cur = edge_k.clone(), edge_v.clone(), edge_m.clone()

        for st in range(steps_cap):
            nxt, max_match, lg = self._step(cur, edge_k_cur, edge_v_cur, edge_m_cur)
            step_logits_hist.append(lg)
            # Halt head checks whether current state has no valid outgoing edge (low max_match)
            halt_feats = torch.stack([max_match, cur.float().norm(dim=-1), torch.full_like(max_match, float(st) / max(1, max_steps))], dim=-1)
            halt_lg = self.halt_head(halt_feats)
            halt_probs_steps.append(halt_lg)
            is_dead_end = (halt_lg.argmax(-1) == 1) & (~finished)

            if allow_tool_exec and hidden_bridges is not None:
                # If halting early on missing bridge, evaluate targeted VoI decision head
                for bi in range(bsz):
                    if is_dead_end[bi].item() and not queried[bi] and tool_avail[bi] and self._ablation_mode != "disable_voi":
                        voi_in = torch.tensor([[float(max_match[bi].item()), float(costs[bi]), float(tool_avail[bi]), float(st)]], device=dev, dtype=torch.float32)
                        v_act = int(self.voi_head(voi_in).argmax(-1).item())
                        hb = hidden_bridges[bi]
                        if v_act == 1 and hb is not None:
                            cur_ent = IDX_TO_ENT[int(self._to_logits(cur[bi : bi + 1]).argmax(-1).item())]
                            if cur_ent == hb["node"]:
                                queried[bi] = True
                                mem_use = self.memory.write_facts(
                                    mem_use,
                                    [[(hb["node"], hb["target"])] if ix == bi else [] for ix in range(bsz)],
                                )
                                k_oh = F.one_hot(torch.tensor(ENT_TO_IDX[hb["node"]], device=dev), num_classes=self.vocab_size).float().view(1, 1, -1)
                                v_oh = F.one_hot(torch.tensor(ENT_TO_IDX[hb["target"]], device=dev), num_classes=self.vocab_size).float().view(1, 1, -1)
                                m_t = torch.ones((1, 1), device=dev, dtype=torch.bool)
                                edge_k_cur = torch.cat([edge_k_cur, torch.zeros((bsz, 1, self.vocab_size), device=dev)], dim=1)
                                edge_v_cur = torch.cat([edge_v_cur, torch.zeros((bsz, 1, self.vocab_size), device=dev)], dim=1)
                                edge_m_cur = torch.cat([edge_m_cur, torch.zeros((bsz, 1), device=dev, dtype=torch.bool)], dim=1)
                                edge_k_cur[bi : bi + 1, -1:] = k_oh
                                edge_v_cur[bi : bi + 1, -1:] = v_oh
                                edge_m_cur[bi : bi + 1, -1:] = m_t
                                # Re-step now that the returned edge is present!
                                nxt_b, mm_b, _ = self._step(cur[bi : bi + 1], edge_k_cur[bi : bi + 1], edge_v_cur[bi : bi + 1], edge_m_cur[bi : bi + 1])
                                nxt[bi] = nxt_b[0]
                                is_dead_end[bi] = False

            keep_mask = (~finished) & (~is_dead_end)
            final_state = torch.where(keep_mask.unsqueeze(-1), nxt, final_state)
            min_match_hist = torch.where(keep_mask | is_dead_end, torch.minimum(min_match_hist, max_match), min_match_hist)
            stalled_match = torch.where(is_dead_end & (stalled_match == 0), max_match, stalled_match)
            finished = finished | is_dead_end
            cur = torch.where(finished.unsqueeze(-1), cur, nxt)
            if bool(finished.all().item()):
                break

        cost_t = torch.tensor(costs, device=dev, dtype=torch.float32)
        tool_t = torch.tensor([float(x) for x in tool_avail], device=dev, dtype=torch.float32)
        step_frac = torch.full_like(cost_t, float(len(step_logits_hist)) / max(1, max_steps))
        voi_in = torch.stack([min_match_hist, cost_t, tool_t, step_frac], dim=-1)
        voi_logits = self.voi_head(voi_in)
        return {
            "final_logits": self._to_logits(final_state),
            "halt_logits": halt_probs_steps,
            "voi_logits": voi_logits,
            "min_match": min_match_hist,
            "queried": queried,
            "step_logits": step_logits_hist,
        }


def executor_loss(model: AvendiY6HaltingExecutor, batch: Sequence[Mapping[str, Any]], *, sham: bool = False) -> torch.Tensor:
    """Train variable-depth transitions + halting + Bellman VoI + persistent memory jointly."""
    dev = next(model.parameters()).device
    mem = model.memory.blank_state(len(batch), dev)
    mem = model.memory.write_facts(mem, [b.get("t1_rows", ()) for b in batch])
    t2_updates = [b.get("t2_rows", ()) for b in batch]
    if sham:
        t2_updates = [list(reversed(x)) for x in t2_updates]
    mem = model.memory.write_facts(mem, t2_updates)
    mem = model.memory.forget_keys(mem, [b.get("t2_forget", ()) for b in batch])

    res = model.forward_rollout(
        [b["live_rows"] for b in batch],
        [b["query"] for b in batch],
        mem,
        [b.get("cost", 0.0) for b in batch],
        [bool(b.get("tool_available", False)) for b in batch],
        max_steps=4,
    )
    tgt_idx = torch.tensor([ENT_TO_IDX.get(b.get("expected_answer") or b["gold"], 0) for b in batch], device=dev, dtype=torch.long)
    if sham:
        tgt_idx = torch.tensor([ENT_TO_IDX.get(b.get("rival", "A0"), 0) for b in batch], device=dev, dtype=torch.long)

    ans_mask = torch.tensor([b["expected_op"] == "ANSWER" for b in batch], device=dev, dtype=torch.bool)
    loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
    if ans_mask.any():
        loss = loss + F.cross_entropy(res["final_logits"][ans_mask], tgt_idx[ans_mask])
    # Supervise halt head at terminal depth vs intermediate depth:
    for st, hl in enumerate(res["halt_logits"]):
        at_term = torch.tensor(
            [1 if (st >= int(b["depth"]) or (b["condition"] == "missing_bridge" and st >= 1) or b["expected_op"] == "ABSTAIN") else 0 for b in batch],
            device=dev,
            dtype=torch.long,
        )
        loss = loss + 0.25 * F.cross_entropy(hl, at_term) / max(1, len(res["halt_logits"]))
    # Supervise VoI action head {0: ANSWER, 1: QUERY, 2: ABSTAIN} against Bellman optimum:
    op_map = {"ANSWER": 0, "QUERY": 1, "ABSTAIN": 2}
    voi_tgt = torch.tensor([op_map[b["expected_op"] if not sham else "ANSWER"] for b in batch], device=dev, dtype=torch.long)
    loss = loss + 0.5 * F.cross_entropy(res["voi_logits"], voi_tgt)
    return loss


def build_model_for_job(job: Mapping[str, Any], *, cpu_canary: bool = True) -> nn.Module:
    stage = str(job["stage"])
    arm = str(job["arm"])
    seed = int(job["seed"])
    if stage == "Y55-C":
        return Y4TypedCompositionModel("categorical", 32 if cpu_canary else 128, seed=seed)
    if stage in ("Y6-R", "Y55-F"):
        return AvendiY6SyntaxReader(seed=seed, cpu_canary=cpu_canary)
    if stage == "Y6-X":
        arch = "categorical" if "cat" in arm else ("continuous" if "cont" in arm else "dense")
        return AvendiY6HaltingExecutor(arch=arch, width=32 if cpu_canary else 128, seed=seed, sham=("sham" in arm))
    if stage == "Y6-U":
        if arm == "mono_s3":
            return AvendiY4ByteModel(get_y4_byte_spec("S3", cpu_canary=cpu_canary), seed=seed, use_aux=False)
        if arm == "mono_s20":
            return AvendiY4ByteModel(get_y4_byte_spec("S20", cpu_canary=cpu_canary), seed=seed, use_aux=False)
        arch = "continuous" if "cont" in arm else "categorical"
        from experiments.avendi_y6.unified import AvendiY6UnifiedAgent

        return AvendiY6UnifiedAgent(arch=arch, seed=seed, cpu_canary=cpu_canary, sham=("sham" in arm))
    return AvendiY6SyntaxReader(seed=seed, cpu_canary=cpu_canary)


def measure_y6_architecture_params(*, cpu_canary: bool = True) -> dict[str, int]:
    from experiments.avendi_y6.unified import AvendiY6UnifiedAgent

    mods = {
        "Y6_SyntaxReader": AvendiY6SyntaxReader(seed=7, cpu_canary=cpu_canary),
        "Y6_Exec_Categorical": AvendiY6HaltingExecutor("categorical", width=32 if cpu_canary else 128, seed=7),
        "Y6_Exec_Continuous": AvendiY6HaltingExecutor("continuous", width=32 if cpu_canary else 128, seed=7),
        "Y6_Unified_Cat": AvendiY6UnifiedAgent("categorical", seed=7, cpu_canary=cpu_canary),
        "Mono_S3": AvendiY4ByteModel(get_y4_byte_spec("S3", cpu_canary=cpu_canary), seed=7, use_aux=False),
        "Mono_S20": AvendiY4ByteModel(get_y4_byte_spec("S20", cpu_canary=cpu_canary), seed=7, use_aux=False),
    }
    out = {k: sum(int(p.numel()) for p in m.parameters()) for k, m in mods.items()}
    del mods
    return out


def u0000_smoke_all_y6_models(device: str = "cpu") -> dict[str, Any]:
    """Run CPU u0000 init + FP16 autocast forward/backward + 0xB5 byte decode shield across ALL Y6 architectures."""
    reader_items = build_reader_items(7, 1, "procedural", "train")[:2]
    exec_items = build_executor_episodes(7, 2, "train")[:2]
    shield_dec = validate_byte_decoder_resilience(lambda ids: decode_bytes_safe(ids))
    if not shield_dec.get("passed"):
        raise ValueError(f"byte decoder resilience failed on 0xB5: {shield_dec}")

    results: dict[str, Any] = {}
    # 1. Syntax Reader
    rm = AvendiY6SyntaxReader(seed=7, cpu_canary=True).to(device)
    amp_r = validate_fp16_autocast_forward_backward(rm, lambda m: reader_loss(m, reader_items))
    if not amp_r.get("passed"):
        raise ValueError(f"SyntaxReader FP16 autocast failed: {amp_r}")
    results["Y6_SyntaxReader"] = {"params": sum(int(p.numel()) for p in rm.parameters()), "amp_ok": True}

    # 2. Halting Executors (cat/cont/dense)
    for arch in ("categorical", "continuous", "dense"):
        em = AvendiY6HaltingExecutor(arch=arch, width=32, seed=7).to(device)
        amp_e = validate_fp16_autocast_forward_backward(em, lambda m: executor_loss(m, exec_items))
        if not amp_e.get("passed"):
            raise ValueError(f"HaltingExecutor({arch}) FP16 autocast failed: {amp_e}")
        results[f"Y6_Exec_{arch}"] = {"params": sum(int(p.numel()) for p in em.parameters()), "amp_ok": True}

    # 3. Monolithic S3 & S20
    from experiments.avendi_y4.models import compute_y4_byte_loss
    from anra_v5.palantiri import GenericTrainRecipe

    rec = GenericTrainRecipe(seed=7, total_updates=1, batch_size=2, micro_batch_size=2, lr=1e-4, objective="ce")
    for prof in ("S3", "S20"):
        bm = AvendiY4ByteModel(get_y4_byte_spec(prof, cpu_canary=True), seed=7, use_aux=False).to(device)
        amp_b = validate_fp16_autocast_forward_backward(bm, lambda m: compute_y4_byte_loss(m, reader_items, rec))
        if not amp_b.get("passed"):
            raise ValueError(f"Mono_{prof} FP16 autocast failed: {amp_b}")
        results[f"Mono_{prof}"] = {"params": sum(int(p.numel()) for p in bm.parameters()), "amp_ok": True}

    # 4. Unified Agent
    from experiments.avendi_y6.unified import AvendiY6UnifiedAgent, unified_loss

    ua = AvendiY6UnifiedAgent("categorical", seed=7, cpu_canary=True).to(device)
    amp_u = validate_fp16_autocast_forward_backward(ua, lambda m: unified_loss(m, exec_items))
    if not amp_u.get("passed"):
        raise ValueError(f"UnifiedAgent FP16 autocast failed: {amp_u}")
    results["Y6_Unified_Cat"] = {"params": sum(int(p.numel()) for p in ua.parameters()), "amp_ok": True}

    return {"passed": True, "byte_0xb5_shield": shield_dec, "architectures": results}
